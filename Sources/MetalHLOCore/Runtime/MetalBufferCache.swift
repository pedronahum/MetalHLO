// MetalBufferCache.swift
// MetalHLOCore
//
// Device-scoped, size-bucketed MTLBuffer recycling cache.
// Eliminates per-call macOS VM page allocation, zero-fill, and GPU MMU
// page-table mapping overhead when output/temporary MTLBuffers are created
// and destroyed across repeated execute() calls (matching MLX's BufferCache).

import Foundation
@preconcurrency import Metal

/// Thread-safe, exact-size-bucketed `MTLBuffer` free-list cache scoped to a
/// Metal device.
///
/// Buffers acquired from this cache have `buffer.length == requestedLength`
/// and `.storageModeShared`. When their owning `LargeTensorStorage` deallocates,
/// the buffer is returned to the cache so subsequent executions reuse warm,
/// already-GPU-mapped pages with zero VM page faults.
///
/// Eviction uses an O(1) intrusive doubly-linked LRU list so repeated
/// acquire/release cycles never leak tracking metadata.
public final class MetalBufferCache: @unchecked Sendable {

    // MARK: - Shared Registry (per MTLDevice)

    private static let registryLock = NSLock()
    private static nonisolated(unsafe) var cachesByDeviceID: [UInt64: MetalBufferCache] = [:]

    /// Returns the shared buffer cache for the given Metal device.
    public static func shared(for device: MTLDevice) -> MetalBufferCache {
        let id = device.registryID
        registryLock.lock()
        defer { registryLock.unlock() }
        if let existing = cachesByDeviceID[id] {
            return existing
        }
        let created = MetalBufferCache(device: device)
        cachesByDeviceID[id] = created
        return created
    }

    // MARK: - Intrusive LRU Node

    private final class Entry {
        let buffer: MTLBuffer
        let size: Int
        // Intrusive links in global LRU list (oldest at head, newest at tail)
        var prev: Entry?
        var next: Entry?
        // Intrusive links in per-size bucket stack (most recently freed at bucketHead)
        var bucketPrev: Entry?
        var bucketNext: Entry?

        init(buffer: MTLBuffer, size: Int) {
            self.buffer = buffer
            self.size = size
        }
    }

    private struct Bucket {
        var head: Entry?
        var count: Int = 0
    }

    // MARK: - Properties

    private let device: MTLDevice
    private let lock = NSLock()

    /// Exact byte-length -> LIFO list of free entries.
    private var buckets: [Int: Bucket] = [:]

    /// Global LRU doubly-linked list: `lruHead` is oldest, `lruTail` is newest.
    private var lruHead: Entry?
    private var lruTail: Entry?

    /// Current total cached bytes across all buckets.
    private var currentCachedBytes: Int = 0

    /// Current total cached buffer count across all buckets.
    private var currentCachedCount: Int = 0

    /// Maximum bytes held in the free-list before evicting oldest entries.
    private let maxCachedBytes: Int

    /// Maximum cached buffers of any single exact size.
    private let maxPerBucket: Int = 16

    /// Whether caching is enabled (opt out with METALHLO_BUFFER_CACHE_MB=0).
    public let isEnabled: Bool

    // Diagnostics
    public private(set) var hits: Int = 0
    public private(set) var misses: Int = 0

    // MARK: - Initialization

    public init(device: MTLDevice, maxCachedBytes: Int? = nil) {
        self.device = device
        if let explicit = maxCachedBytes {
            self.isEnabled = explicit > 0
            self.maxCachedBytes = max(0, explicit)
        } else if let envMB = ProcessInfo.processInfo.environment["METALHLO_BUFFER_CACHE_MB"],
                  let mb = Int(envMB) {
            self.isEnabled = mb > 0
            self.maxCachedBytes = max(0, mb) * 1024 * 1024
        } else {
            self.isEnabled = true
            // Cap at min(1.5 GB, 1/8 of device recommended working set) so we
            // comfortably cache large 64 MB–1 GB benchmark/training tensors
            // without starving system memory on smaller Macs.
            let eighthWorkingSet = Int(device.recommendedMaxWorkingSetSize / 8)
            self.maxCachedBytes = max(256 * 1024 * 1024, min(1536 * 1024 * 1024, eighthWorkingSet))
        }
    }

    // MARK: - Linked-List Helpers (must hold `lock`)

    private func appendToLRU(_ entry: Entry) {
        entry.prev = lruTail
        entry.next = nil
        if let tail = lruTail {
            tail.next = entry
        } else {
            lruHead = entry
        }
        lruTail = entry
    }

    private func removeFromLRU(_ entry: Entry) {
        let prev = entry.prev
        let next = entry.next
        if let prev {
            prev.next = next
        } else {
            lruHead = next
        }
        if let next {
            next.prev = prev
        } else {
            lruTail = prev
        }
        entry.prev = nil
        entry.next = nil
    }

    private func pushToBucket(_ entry: Entry) {
        var bucket = buckets[entry.size] ?? Bucket()
        entry.bucketPrev = nil
        entry.bucketNext = bucket.head
        bucket.head?.bucketPrev = entry
        bucket.head = entry
        bucket.count += 1
        buckets[entry.size] = bucket
    }

    private func removeFromBucket(_ entry: Entry) {
        guard var bucket = buckets[entry.size] else { return }
        let prev = entry.bucketPrev
        let next = entry.bucketNext
        if let prev {
            prev.bucketNext = next
        } else {
            bucket.head = next
        }
        if let next {
            next.bucketPrev = prev
        }
        entry.bucketPrev = nil
        entry.bucketNext = nil
        bucket.count -= 1
        if bucket.count == 0 {
            buckets.removeValue(forKey: entry.size)
        } else {
            buckets[entry.size] = bucket
        }
    }

    // MARK: - Acquire & Release

    /// Acquires a shared `MTLBuffer` of exact byte length `length`, reusing a
    /// cached buffer when available or allocating a new one from `device`.
    public func acquire(length: Int) -> MTLBuffer? {
        guard length > 0 else { return nil }

        if isEnabled {
            lock.lock()
            if let entry = buckets[length]?.head {
                removeFromBucket(entry)
                removeFromLRU(entry)
                currentCachedBytes -= length
                currentCachedCount -= 1
                hits += 1
                lock.unlock()
                return entry.buffer
            }
            misses += 1
            lock.unlock()
        }

        return device.makeBuffer(length: length, options: .storageModeShared)
    }

    /// Returns an `MTLBuffer` to the free-list for reuse.
    /// Caller MUST guarantee no other owner or in-flight GPU work references `buffer`.
    public func release(_ buffer: MTLBuffer) {
        guard isEnabled else { return }
        let size = buffer.length
        guard size > 0, size <= maxCachedBytes else { return }

        lock.lock()
        defer { lock.unlock() }

        // Avoid letting one size flood the cache
        if let bucket = buckets[size], bucket.count >= maxPerBucket {
            return
        }

        // Evict oldest cached entries in O(1) until there is room
        while currentCachedBytes + size > maxCachedBytes, let oldest = lruHead {
            removeFromLRU(oldest)
            removeFromBucket(oldest)
            currentCachedBytes -= oldest.size
            currentCachedCount -= 1
        }

        if currentCachedBytes + size <= maxCachedBytes {
            let entry = Entry(buffer: buffer, size: size)
            pushToBucket(entry)
            appendToLRU(entry)
            currentCachedBytes += size
            currentCachedCount += 1
        }
    }

    /// Drops all cached buffers, releasing memory back to macOS.
    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        // Break doubly-linked references cleanly to avoid deep recursion on ARC deinit
        var curr = lruHead
        while let node = curr {
            curr = node.next
            node.prev = nil
            node.next = nil
            node.bucketPrev = nil
            node.bucketNext = nil
        }
        buckets.removeAll()
        lruHead = nil
        lruTail = nil
        currentCachedBytes = 0
        currentCachedCount = 0
    }

    /// Current bytes held in the cache.
    public var cachedBytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return currentCachedBytes
    }

    /// Current number of buffers held in the cache.
    public var cachedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return currentCachedCount
    }
}
