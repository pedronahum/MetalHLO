// StaticMemoryPlanner.swift
// MetalHLOCore
//
// Static memory planning for zero-allocation execution.
// Computes all memory requirements at compile time.

import Foundation

// MARK: - Type Aliases

/// Unique identifier for a tensor in the computation graph.
public typealias TensorID = String

/// Unique identifier for an operation.
public typealias OperationID = Int

// MARK: - Scheduled Tensor Lifetime

/// Represents the lifetime of a tensor during execution with scheduling info.
/// Named differently to avoid conflict with existing TensorLifetime in BufferAssignment.
public struct ScheduledTensorLifetime: Sendable {
    /// Operation index where the tensor is created.
    public let createdAt: Int

    /// Operation index where the tensor is last used.
    public let lastUsedAt: Int

    /// Size in bytes.
    public let byteSize: Int

    /// Whether this tensor is an input (never freed).
    public let isInput: Bool

    /// Whether this tensor is an output (kept until end).
    public let isOutput: Bool

    /// Whether this tensor is a constant (stored in separate constant buffer).
    public let isConstant: Bool

    public init(createdAt: Int, lastUsedAt: Int, byteSize: Int, isInput: Bool = false, isOutput: Bool = false, isConstant: Bool = false) {
        self.createdAt = createdAt
        self.lastUsedAt = lastUsedAt
        self.byteSize = byteSize
        self.isInput = isInput
        self.isOutput = isOutput
        self.isConstant = isConstant
    }

    /// Returns true if this tensor is live at the given operation index.
    public func isLiveAt(_ opIndex: Int) -> Bool {
        return opIndex >= createdAt && opIndex <= lastUsedAt
    }
}

// MARK: - Memory Interference Graph

/// Graph representing which tensors cannot share memory (for memory planning).
/// Named differently to avoid conflict with existing InterferenceGraph in BufferAssignment.
public struct MemoryInterferenceGraph: Sendable {
    /// Adjacency list: tensor -> set of conflicting tensors
    private var adjacency: [TensorID: Set<TensorID>]

    public init() {
        self.adjacency = [:]
    }

    /// Adds an interference edge between two tensors.
    public mutating func addEdge(_ a: TensorID, _ b: TensorID) {
        adjacency[a, default: []].insert(b)
        adjacency[b, default: []].insert(a)
    }

    /// Returns true if two tensors conflict (cannot share memory).
    public func conflicts(_ a: TensorID, _ b: TensorID) -> Bool {
        return adjacency[a]?.contains(b) ?? false
    }

    /// Returns all tensors that conflict with the given tensor.
    public func neighbors(_ tensor: TensorID) -> Set<TensorID> {
        return adjacency[tensor] ?? []
    }
}

// MARK: - Memory Plan

/// A byte range within the unified buffer.
public struct ByteRange: Sendable, Hashable {
    public let offset: Int
    public let length: Int

    public init(offset: Int, length: Int) {
        self.offset = offset
        self.length = length
    }
}

/// Complete memory plan for zero-allocation execution.
public struct MemoryPlan: Sendable {
    /// Total bytes needed (allocate once).
    public let totalBytes: Int

    /// Offset for each tensor within the unified buffer.
    public let tensorOffsets: [TensorID: Int]

    /// Which tensors share memory (for debugging).
    public let sharingGroups: [[TensorID]]

    /// Execution order that minimizes peak memory.
    public let executionOrder: [OperationID]

    /// Peak memory usage during execution.
    public let peakMemory: Int

    /// Sub-ranges of the unified buffer that MUST be zeroed before each
    /// execution (e.g. f32 atomic add-scatter destinations). When empty,
    /// the executor skips per-call host `memset` of the unified slab.
    public let zeroInitRanges: [ByteRange]

    /// Output tensors excluded from the unified buffer so the GPU writes
    /// directly into the returned per-output `MTLBuffer` (eliminating the
    /// `extractOutputs` host `memcpy`).
    public let directOutputs: Set<TensorID>

    /// Statistics about the memory plan.
    public var statistics: Statistics {
        Statistics(
            totalBytes: totalBytes,
            peakMemory: peakMemory,
            numTensors: tensorOffsets.count,
            numSharingGroups: sharingGroups.count,
            memoryReuse: Double(sharingGroups.filter { $0.count > 1 }.count) / Double(max(1, tensorOffsets.count))
        )
    }

    /// Memory plan statistics.
    public struct Statistics: Sendable {
        public let totalBytes: Int
        public let peakMemory: Int
        public let numTensors: Int
        public let numSharingGroups: Int
        public let memoryReuse: Double
    }

    public init(
        totalBytes: Int,
        tensorOffsets: [TensorID: Int],
        sharingGroups: [[TensorID]],
        executionOrder: [OperationID],
        peakMemory: Int,
        zeroInitRanges: [ByteRange] = [],
        directOutputs: Set<TensorID> = []
    ) {
        self.totalBytes = totalBytes
        self.tensorOffsets = tensorOffsets
        self.sharingGroups = sharingGroups
        self.executionOrder = executionOrder
        self.peakMemory = peakMemory
        self.zeroInitRanges = zeroInitRanges
        self.directOutputs = directOutputs
    }
}

// MARK: - Static Memory Planner

/// Computes static memory layouts for zero-allocation execution.
///
/// The planner analyzes tensor lifetimes and finds an optimal memory layout
/// where tensors that don't overlap in time can share memory.
public final class StaticMemoryPlanner: @unchecked Sendable {

    /// Configuration for memory planning.
    public struct Config: Sendable {
        /// Buffer alignment requirement (Metal typically needs 256).
        public var bufferAlignment: Int = 256

        /// Page alignment for total buffer size.
        public var pageAlignment: Int = 4096

        /// Whether to optimize execution order for memory.
        public var optimizeExecutionOrder: Bool = true

        /// Maximum iterations for optimization.
        public var maxOptimizationIterations: Int = 100

        /// When true, eligible computed return-value tensors are excluded from
        /// the unified buffer so kernels write directly into per-output
        /// `MTLBuffer`s instead of copying out of the slab.
        public var excludeDirectOutputs: Bool = false

        public init() {}
    }

    private let config: Config

    public init(config: Config = Config()) {
        self.config = config
    }

    // MARK: - Planning

    /// Creates a memory plan for the given HLO function.
    ///
    /// - Parameter function: The function to plan memory for.
    /// - Returns: A complete memory plan.
    public func plan(_ function: HLOFunction) -> MemoryPlan {
        // 1. Compute tensor lifetimes
        let lifetimes = computeLifetimes(function)

        // 2. Optionally optimize execution order
        let order: [OperationID]
        let orderedLifetimes: [TensorID: ScheduledTensorLifetime]

        if config.optimizeExecutionOrder {
            order = optimizeExecutionOrder(function, lifetimes: lifetimes)
            orderedLifetimes = computeLifetimesWithOrder(function, order: order)
        } else {
            order = Array(0..<function.operations.count)
            orderedLifetimes = lifetimes
        }

        // 2b. Keep view-source tensors alive across their views.
        // The code generator folds a reshape of a contiguous source into a
        // zero-copy view aliasing the source's slab slot; the source must
        // therefore outlive the view's readers (see tryGenerateReshapeView).
        let viewSafeLifetimes = extendViewSourceLiveness(function, orderedLifetimes)

        // 3. Identify direct outputs (computed return-value tensors that
        // can be written directly into caller-owned MTLBuffers without
        // passing through the unified buffer and host memcpy).
        // Excludes: inputs, constants, view-folded reshapes, optimization_barriers
        // (folded into zero-copy views of their source tensor), zero-size tensors,
        // and f32 add-scatter outputs (which need pre-zeroed slots).
        // Note: a reshape whose operand is a function input or constant is NOT
        // folded into a view by CodeGenerator.tryGenerateReshapeView — it emits
        // a real reshape kernel, so it IS eligible as a direct output.
        let inputIDs = Set(function.inputs.map(\.name))
        var constantIDs: Set<TensorID> = []
        for op in function.operations where op.kind == .constant {
            constantIDs.insert(op.result)
        }
        var directOutputs: Set<TensorID> = []
        if config.excludeDirectOutputs {
            let returnSet = Set(function.returnValues)
            for op in function.operations {
                guard returnSet.contains(op.result),
                      op.kind != .constant,
                      op.kind != .optimizationBarrier,
                      op.resultType.byteCount > 0,
                      !Self.needsZeroedSlot(op) else { continue }
                if op.kind == .reshape {
                    guard let src = op.operands.first,
                          inputIDs.contains(src) || constantIDs.contains(src) else { continue }
                }
                directOutputs.insert(op.result)
            }
        }

        // 3b. Identify zero-copy optimization_barrier results (every barrier
        // whose pass-through source is not a constant aliases its source at
        // runtime and needs 0 bytes of unified slab space).
        var zeroCopyBarriers: Set<TensorID> = []
        for op in function.operations where op.kind == .optimizationBarrier {
            let passIdx = op.attributes.axis ?? 0
            if passIdx >= 0 && passIdx < op.operands.count,
               !constantIDs.contains(op.operands[passIdx]) {
                zeroCopyBarriers.insert(op.result)
            }
        }

        // 4. Filter out inputs, constants, zero-copy barriers, and direct outputs
        let intermediateLifetimes = viewSafeLifetimes.filter {
            !$0.value.isInput && !$0.value.isConstant
                && !zeroCopyBarriers.contains($0.key)
                && !directOutputs.contains($0.key)
        }

        // 5. Assign offsets.
        //
        // Offset assignment uses the lifetimes computed under the planner's
        // deterministic execution order. METALHLO_NO_REUSE=1 still forces
        // the flat-offset path for bisection.
        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            for (id, lt) in intermediateLifetimes.sorted(by: { $0.key < $1.key }) {
                FileHandle.standardError.write(
                    "[lifetime] \(id): created=\(lt.createdAt) lastUsed=\(lt.lastUsedAt) bytes=\(lt.byteSize)\n"
                        .data(using: .utf8)!)
            }
        }
        let (offsets, totalSize, peakMemory): ([TensorID: Int], Int, Int)
        let reuseOff = ProcessInfo.processInfo.environment["METALHLO_NO_REUSE"] != nil
        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            FileHandle.standardError.write("[planner] reuseOff=\(reuseOff)\n".data(using: .utf8)!)
        }
        if reuseOff {
            var offs: [TensorID: Int] = [:]
            var next = 0
            let a = config.bufferAlignment
            for (id, lt) in intermediateLifetimes.sorted(by: { $0.key < $1.key }) {
                next = ((next + a - 1) / a) * a
                offs[id] = next
                next += lt.byteSize
            }
            offsets = offs
            totalSize = next
            peakMemory = next
        } else {
            (offsets, totalSize, peakMemory) = assignOffsets(intermediateLifetimes)
        }

        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            for (id, off) in offsets.sorted(by: { $0.key < $1.key }) {
                FileHandle.standardError.write(
                    "[offset] \(id): offset=\(off)\n".data(using: .utf8)!)
            }
        }
        // 5. Identify sharing groups
        let groups = findSharingGroups(offsets, lifetimes: viewSafeLifetimes)

        // 6. Record only the unified-buffer slots that genuinely require
        // zero-initialization before execution (f32 atomic add-scatter).
        var zeroInitRanges: [ByteRange] = []
        for op in function.operations where Self.needsZeroedSlot(op) {
            if let off = offsets[op.result], op.resultType.byteCount > 0 {
                zeroInitRanges.append(ByteRange(offset: off, length: op.resultType.byteCount))
            }
        }

        return MemoryPlan(
            totalBytes: align(totalSize, to: config.pageAlignment),
            tensorOffsets: offsets,
            sharingGroups: groups,
            executionOrder: order,
            peakMemory: peakMemory,
            zeroInitRanges: zeroInitRanges,
            directOutputs: directOutputs
        )
    }

    // MARK: - Lifetime Analysis

    /// Computes tensor lifetimes for a function in O(N) time.
    private func computeLifetimes(_ function: HLOFunction) -> [TensorID: ScheduledTensorLifetime] {
        let opCount = function.operations.count
        let returnSet = Set(function.returnValues)

        // Single pass to record each tensor's last operand use.
        var lastUseByTensor: [TensorID: Int] = [:]
        lastUseByTensor.reserveCapacity(function.inputs.count + opCount)
        for (index, op) in function.operations.enumerated() {
            for operand in op.operands {
                lastUseByTensor[operand] = index
            }
        }

        var lifetimes: [TensorID: ScheduledTensorLifetime] = [:]
        lifetimes.reserveCapacity(function.inputs.count + opCount)

        // Inputs are live from -1 (before all ops) to their last use
        for input in function.inputs {
            let lastUse = returnSet.contains(input.name) ? opCount : (lastUseByTensor[input.name] ?? 0)
            let byteSize = input.type.byteCount
            lifetimes[input.name] = ScheduledTensorLifetime(
                createdAt: -1,
                lastUsedAt: lastUse,
                byteSize: byteSize,
                isInput: true
            )
        }

        // Track operation results
        for (index, op) in function.operations.enumerated() {
            let isOutput = returnSet.contains(op.result)
            let lastUse = isOutput ? opCount : max(index, lastUseByTensor[op.result] ?? index)
            let byteSize = op.resultType.byteCount
            let isConstant = op.kind == .constant

            lifetimes[op.result] = ScheduledTensorLifetime(
                createdAt: Self.needsZeroedSlot(op) ? -1 : index,
                lastUsedAt: lastUse,
                byteSize: byteSize,
                isOutput: isOutput,
                isConstant: isConstant
            )
        }

        return lifetimes
    }

    /// Whether `op`'s kernel accumulates into its output with atomics and so
    /// needs the slot zeroed when it starts (the f32 add-scatter of
    /// `CodeGenerator.generateScatterKernel`). Such a result is treated as live
    /// from before the first op, so no earlier tensor shares its slot and the
    /// executor's per-call slab memset leaves it at zero.
    static func needsZeroedSlot(_ op: HLOOperation) -> Bool {
        op.kind == .scatter && op.attributes.scatterComputationKind == .add
            && op.resultType.elementType == .float32
    }

    /// Extends the lifetime of any tensor feeding a `reshape` to cover the
    /// reshape result's last use.
    ///
    /// The code generator folds a reshape of a contiguous source (a compute
    /// kernel output or a function input) into a zero-copy view that aliases the
    /// source's slab slot (`tryGenerateReshapeView`). The source must stay live
    /// for as long as the view is read; otherwise the offset assigner — seeing
    /// the source "die" at the reshape op — would reuse its slot for a later
    /// tensor and silently corrupt the view (the documented prior regression:
    /// loss 4.567 → 4.239). Extending the source's lifetime makes the
    /// interference check keep the slot reserved.
    ///
    /// Reshapes are processed by result-creation time, latest first, so the
    /// extension propagates through chains (reshape-of-reshape): a later view's
    /// readers extend its immediate source, which in turn extends the base.
    /// Extending a source whose reshape does NOT fold to a view (none today, but
    /// future copy-reshapes) is harmless — it only reserves the slot longer.
    ///
    /// Internal (not private) so the mechanism can be unit-tested directly.
    func extendViewSourceLiveness(
        _ function: HLOFunction,
        _ lifetimes: [TensorID: ScheduledTensorLifetime]
    ) -> [TensorID: ScheduledTensorLifetime] {
        var views: [(source: TensorID, result: TensorID)] = []
        for op in function.operations {
            if op.kind == .reshape {
                guard let source = op.operands.first else { continue }
                views.append((source: source, result: op.result))
            } else if op.kind == .optimizationBarrier {
                let passIdx = op.attributes.axis ?? 0
                guard passIdx >= 0 && passIdx < op.operands.count else { continue }
                views.append((source: op.operands[passIdx], result: op.result))
            }
        }
        guard !views.isEmpty else { return lifetimes }

        var out = lifetimes
        views.sort { (out[$0.result]?.createdAt ?? 0) > (out[$1.result]?.createdAt ?? 0) }
        for (source, result) in views {
            guard let src = out[source], let res = out[result] else { continue }
            guard res.lastUsedAt > src.lastUsedAt else { continue }
            out[source] = ScheduledTensorLifetime(
                createdAt: src.createdAt,
                lastUsedAt: res.lastUsedAt,
                byteSize: src.byteSize,
                isInput: src.isInput,
                isOutput: src.isOutput,
                isConstant: src.isConstant
            )
        }
        return out
    }

    /// Computes lifetimes with a specific execution order in O(N) time.
    private func computeLifetimesWithOrder(_ function: HLOFunction, order: [OperationID]) -> [TensorID: ScheduledTensorLifetime] {
        let opCount = function.operations.count
        let returnSet = Set(function.returnValues)

        // Build contiguous index mapping: originalIndex -> scheduledIndex
        var orderIndex = Array(0..<opCount)
        var maxScheduled = 0
        for (i, opID) in order.enumerated() where opID >= 0 && opID < opCount {
            orderIndex[opID] = i
            if i > maxScheduled { maxScheduled = i }
        }
        let returnInputLastUse = order.isEmpty ? opCount : maxScheduled

        // Single pass to record each tensor's last use in scheduled order
        var lastUseByTensor: [TensorID: Int] = [:]
        lastUseByTensor.reserveCapacity(function.inputs.count + opCount)
        for (originalIndex, op) in function.operations.enumerated() {
            let scheduledIndex = orderIndex[originalIndex]
            for operand in op.operands {
                if let prev = lastUseByTensor[operand] {
                    if scheduledIndex > prev {
                        lastUseByTensor[operand] = scheduledIndex
                    }
                } else {
                    lastUseByTensor[operand] = scheduledIndex
                }
            }
        }

        var lifetimes: [TensorID: ScheduledTensorLifetime] = [:]
        lifetimes.reserveCapacity(function.inputs.count + opCount)

        // Inputs
        for input in function.inputs {
            let lastUse = returnSet.contains(input.name) ? returnInputLastUse : (lastUseByTensor[input.name] ?? 0)
            lifetimes[input.name] = ScheduledTensorLifetime(
                createdAt: -1,
                lastUsedAt: lastUse,
                byteSize: input.type.byteCount,
                isInput: true
            )
        }

        // Operations
        for (originalIndex, op) in function.operations.enumerated() {
            let scheduledIndex = orderIndex[originalIndex]
            let isOutput = returnSet.contains(op.result)
            let lastUse = isOutput ? order.count : max(scheduledIndex, lastUseByTensor[op.result] ?? scheduledIndex)
            let isConstant = op.kind == .constant

            lifetimes[op.result] = ScheduledTensorLifetime(
                createdAt: Self.needsZeroedSlot(op) ? -1 : scheduledIndex,
                lastUsedAt: lastUse,
                byteSize: op.resultType.byteCount,
                isOutput: isOutput,
                isConstant: isConstant
            )
        }

        return lifetimes
    }

    // MARK: - Execution Order Optimization

    /// Deterministic binary min-heap ordered by `(delta, opID)`.
    private struct ReadyOpHeap {
        private var items: [(delta: Int, opID: OperationID)] = []

        var isEmpty: Bool { items.isEmpty }

        mutating func reserveCapacity(_ n: Int) {
            items.reserveCapacity(n)
        }

        @inline(__always)
        private func less(_ a: (delta: Int, opID: OperationID), _ b: (delta: Int, opID: OperationID)) -> Bool {
            if a.delta != b.delta { return a.delta < b.delta }
            return a.opID < b.opID
        }

        mutating func push(_ item: (delta: Int, opID: OperationID)) {
            var i = items.count
            items.append(item)
            while i > 0 {
                let parent = (i - 1) >> 1
                if less(items[i], items[parent]) {
                    items.swapAt(i, parent)
                    i = parent
                } else {
                    break
                }
            }
        }

        mutating func popMin() -> OperationID {
            let top = items[0].opID
            let last = items.removeLast()
            if !items.isEmpty {
                items[0] = last
                var i = 0
                let count = items.count
                while true {
                    let left = (i << 1) + 1
                    let right = left + 1
                    var smallest = i
                    if left < count && less(items[left], items[smallest]) {
                        smallest = left
                    }
                    if right < count && less(items[right], items[smallest]) {
                        smallest = right
                    }
                    if smallest != i {
                        items.swapAt(i, smallest)
                        i = smallest
                    } else {
                        break
                    }
                }
            }
            return top
        }
    }

    /// Optimizes execution order to minimize peak memory in O(N log N) time.
    /// Preserves exact deterministic tie-breaking by lowest `opID`.
    private func optimizeExecutionOrder(_ function: HLOFunction, lifetimes: [TensorID: ScheduledTensorLifetime]) -> [OperationID] {
        let opCount = function.operations.count
        guard opCount > 0 else { return [] }

        // Map tensors to their producing operations
        var produced: [TensorID: OperationID] = [:]
        produced.reserveCapacity(opCount)
        for (index, op) in function.operations.enumerated() {
            produced[op.result] = index
        }

        // Build Kahn's algorithm in-degree counts, consumer lists, and precomputed memory deltas
        var inDegree = [Int](repeating: 0, count: opCount)
        var consumers = [[OperationID]](repeating: [], count: opCount)
        var opDelta = [Int](repeating: 0, count: opCount)

        for (index, op) in function.operations.enumerated() {
            let allocate = (op.kind == .optimizationBarrier) ? 0 : op.resultType.byteCount
            var freed = 0
            // Small inline deduplication of producer IDs for this op
            var seenProducers: [OperationID] = []
            seenProducers.reserveCapacity(op.operands.count)

            for operand in op.operands {
                if let producer = produced[operand], producer != index {
                    if !seenProducers.contains(producer) {
                        seenProducers.append(producer)
                        inDegree[index] += 1
                        consumers[producer].append(index)
                    }
                }
                if let lifetime = lifetimes[operand],
                   lifetime.lastUsedAt == index,
                   !lifetime.isOutput {
                    freed += lifetime.byteSize
                }
            }
            opDelta[index] = allocate - freed
        }

        var ready = ReadyOpHeap()
        ready.reserveCapacity(opCount)
        for opID in 0..<opCount where inDegree[opID] == 0 {
            ready.push((delta: opDelta[opID], opID: opID))
        }

        var scheduled: [OperationID] = []
        scheduled.reserveCapacity(opCount)

        while !ready.isEmpty {
            let bestOp = ready.popMin()
            scheduled.append(bestOp)
            for consumer in consumers[bestOp] {
                inDegree[consumer] -= 1
                if inDegree[consumer] == 0 {
                    ready.push((delta: opDelta[consumer], opID: consumer))
                }
            }
        }

        return scheduled
    }

    // MARK: - Interference Helpers

    /// Checks if two lifetimes overlap.
    @inline(__always)
    private func lifetimesOverlap(_ a: ScheduledTensorLifetime, _ b: ScheduledTensorLifetime) -> Bool {
        return a.createdAt <= b.lastUsedAt && b.createdAt <= a.lastUsedAt
    }

    // MARK: - Offset Assignment

    private struct AllocatedRegion {
        let start: Int
        let end: Int
        let createdAt: Int
        let lastUsedAt: Int
    }

    /// Assigns memory offsets using exact minimum-offset first-fit decreasing bin packing.
    ///
    /// Maintains `allocatedRegions` sorted by `start` and scans interfering regions
    /// directly via integer lifetime checks, breaking early once `candidate + size <= region.start`.
    private func assignOffsets(
        _ lifetimes: [TensorID: ScheduledTensorLifetime]
    ) -> (offsets: [TensorID: Int], totalSize: Int, peakMemory: Int) {
        var offsets: [TensorID: Int] = [:]
        offsets.reserveCapacity(lifetimes.count)
        var allocatedRegions: [AllocatedRegion] = []
        allocatedRegions.reserveCapacity(lifetimes.count)

        let alignment = config.bufferAlignment

        // Sort tensors by size (largest first) for better packing.
        // Use tensor ID as tiebreaker for deterministic ordering.
        let sortedTensors = lifetimes.sorted {
            if $0.value.byteSize != $1.value.byteSize {
                return $0.value.byteSize > $1.value.byteSize
            }
            return $0.key < $1.key
        }

        var totalSize = 0

        for (tensorID, lifetime) in sortedTensors {
            let size = lifetime.byteSize
            let createdAt = lifetime.createdAt
            let lastUsedAt = lifetime.lastUsedAt

            // Single sorted scan for the smallest aligned offset >= 0 that does
            // not spatially overlap any temporally interfering region.
            var candidate = 0
            for region in allocatedRegions {
                // Non-interfering tensors may share memory
                if region.createdAt > lastUsedAt || createdAt > region.lastUsedAt {
                    continue
                }
                // Regions are sorted by `start`: once `candidate + size <= region.start`,
                // no subsequent region can overlap `[candidate, candidate + size)`.
                if candidate + size <= region.start {
                    break
                }
                if region.end > candidate {
                    candidate = align(region.end, to: alignment)
                }
            }

            let finalOffset = candidate
            let regionEnd = finalOffset + size
            offsets[tensorID] = finalOffset
            if regionEnd > totalSize {
                totalSize = regionEnd
            }

            // Binary-search insertion to keep `allocatedRegions` sorted by `start`.
            let newRegion = AllocatedRegion(
                start: finalOffset,
                end: regionEnd,
                createdAt: createdAt,
                lastUsedAt: lastUsedAt
            )
            var lo = 0
            var hi = allocatedRegions.count
            while lo < hi {
                let mid = (lo + hi) >> 1
                if allocatedRegions[mid].start <= finalOffset {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            allocatedRegions.insert(newRegion, at: lo)
        }

        // Compute peak memory (maximum live memory at any point)
        let peakMemory = computePeakMemory(lifetimes)

        return (offsets, totalSize, peakMemory)
    }

    /// Computes the peak memory usage in O(N + maxOp) time using a difference array.
    private func computePeakMemory(_ lifetimes: [TensorID: ScheduledTensorLifetime]) -> Int {
        guard !lifetimes.isEmpty else { return 0 }

        var minOp = 0
        var maxOp = 0
        for (_, lifetime) in lifetimes {
            if lifetime.createdAt < minOp { minOp = lifetime.createdAt }
            if lifetime.lastUsedAt > maxOp { maxOp = lifetime.lastUsedAt }
        }
        guard maxOp >= minOp else { return 0 }

        let span = maxOp - minOp + 2
        var delta = [Int](repeating: 0, count: span)
        for (_, lifetime) in lifetimes {
            guard lifetime.byteSize > 0 && lifetime.createdAt <= lifetime.lastUsedAt else { continue }
            delta[lifetime.createdAt - minOp] += lifetime.byteSize
            delta[lifetime.lastUsedAt - minOp + 1] -= lifetime.byteSize
        }

        var current = 0
        var peak = 0
        for d in delta {
            current += d
            if current > peak {
                peak = current
            }
        }
        return peak
    }

    // MARK: - Sharing Groups

    /// Finds groups of tensors that share memory.
    private func findSharingGroups(
        _ offsets: [TensorID: Int],
        lifetimes: [TensorID: ScheduledTensorLifetime]
    ) -> [[TensorID]] {
        // Group tensors by their offset
        var offsetGroups: [Int: [TensorID]] = [:]
        for (tensorID, offset) in offsets {
            offsetGroups[offset, default: []].append(tensorID)
        }

        // Only report groups where tensors actually share memory (same offset, no interference)
        var sharingGroups: [[TensorID]] = []

        for (_, tensors) in offsetGroups {
            if tensors.count > 1 {
                // Verify they don't interfere
                var canShare = true
                for i in 0..<tensors.count {
                    guard let ltA = lifetimes[tensors[i]] else { continue }
                    for j in (i + 1)..<tensors.count {
                        if let ltB = lifetimes[tensors[j]], lifetimesOverlap(ltA, ltB) {
                            canShare = false
                            break
                        }
                    }
                    if !canShare { break }
                }

                if canShare {
                    sharingGroups.append(tensors)
                }
            }
        }

        return sharingGroups
    }

    // MARK: - Utilities

    /// Aligns a value to the given alignment.
    private func align(_ value: Int, to alignment: Int) -> Int {
        guard alignment > 0 else { return value }
        return (value + alignment - 1) / alignment * alignment
    }
}
