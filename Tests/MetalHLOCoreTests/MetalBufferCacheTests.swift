// MetalBufferCacheTests.swift
// MetalHLOCoreTests

import Metal
import Testing
@testable import MetalHLOCore
@testable import MetalHLO

@Suite("MetalBufferCache Tests")
struct MetalBufferCacheTests {

    @Test("Acquire and release recycles the exact same MTLBuffer")
    func acquireAndReleaseRecycles() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let cache = MetalBufferCache(device: device, maxCachedBytes: 4 * 1024 * 1024)

        let buf1 = try #require(cache.acquire(length: 4096))
        #expect(buf1.length == 4096)
        #expect(cache.misses == 1)
        #expect(cache.hits == 0)

        cache.release(buf1)
        #expect(cache.cachedBytes == 4096)
        #expect(cache.cachedCount == 1)

        let buf2 = try #require(cache.acquire(length: 4096))
        #expect(buf2 === buf1)
        #expect(cache.hits == 1)
        #expect(cache.cachedBytes == 0)
        #expect(cache.cachedCount == 0)
    }

    @Test("Repeated acquire/release cycles do not leak tracking state")
    func repeatedCyclesStayBounded() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let cache = MetalBufferCache(device: device, maxCachedBytes: 1024 * 1024)

        for _ in 0..<500 {
            let b = try #require(cache.acquire(length: 8192))
            cache.release(b)
        }
        #expect(cache.cachedBytes == 8192)
        #expect(cache.cachedCount == 1)
        #expect(cache.misses == 1)
        #expect(cache.hits == 499)
    }

    @Test("LRU eviction drops oldest cached buffers when capacity is exceeded")
    func lruEvictionDropsOldest() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        // Room for 2 × 4096 bytes
        let cache = MetalBufferCache(device: device, maxCachedBytes: 8192)

        let b1 = try #require(cache.acquire(length: 4096))
        let b2 = try #require(cache.acquire(length: 2048))
        let b3 = try #require(cache.acquire(length: 4096))

        cache.release(b1) // LRU: [b1(4096)] -> 4096
        cache.release(b2) // LRU: [b1(4096), b2(2048)] -> 6144
        #expect(cache.cachedBytes == 6144)

        // Releasing b3(4096) needs 10240 > 8192, so b1 (oldest) must be evicted -> [b2(2048), b3(4096)] = 6144
        cache.release(b3)
        #expect(cache.cachedBytes == 6144)
        #expect(cache.cachedCount == 2)

        let got2048 = try #require(cache.acquire(length: 2048))
        #expect(got2048 === b2)
        let got4096 = try #require(cache.acquire(length: 4096))
        #expect(got4096 === b3)
        #expect(cache.cachedBytes == 0)
    }

    @Test("LargeTensorStorage deinit recycles owned buffer into shared cache")
    func largeTensorDeinitRecycles() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let cache = MetalBufferCache.shared(for: device)
        cache.clear()

        let uniqueSize = 16384 + 128 // 4128 floats = 16512 bytes (unlikely to collide)
        let numFloats = uniqueSize / 4
        var origID: ObjectIdentifier?
        do {
            let storage = try LargeTensorStorage(device: device, shape: [numFloats], elementType: .float32)
            origID = ObjectIdentifier(storage.buffer)
        }
        // After storage goes out of scope, its buffer should be in the cache
        let recycled = try #require(cache.acquire(length: uniqueSize))
        #expect(ObjectIdentifier(recycled) == origID)
    }

    @Test("Aliased outputs (return %0, %0) and input passthrough are safe under recycling")
    func aliasedAndPassthroughOutputsAreSafe() throws {
        let client = try Client.create()
        let mlir = """
        module @alias_test {
          func.func @main(%arg0: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) {
            %0 = stablehlo.add %arg0, %arg0 : tensor<64xf32>
            return %0, %0, %arg0 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>
          }
        }
        """
        let config = CompilationConfig(optimizationLevel: .O2, enableCaching: false)
        let exec = try client.compile(mlir, config: config)
        let inputVals = (0..<64).map { Float($0) }
        let inputBuf = try client.createBuffer(inputVals, shape: [64], elementType: .float32)

        // Execute repeatedly while dropping outputs each time to exercise recycling
        for _ in 0..<5 {
            let outs = try exec.execute([inputBuf])
            #expect(outs.count == 3)
            let o0 = try outs[0].toFloatArray()
            let o1 = try outs[1].toFloatArray()
            let o2 = try outs[2].toFloatArray()
            for i in 0..<64 {
                #expect(o0[i] == Float(i * 2))
                #expect(o1[i] == Float(i * 2))
                #expect(o2[i] == Float(i))
            }
        }
    }
}
