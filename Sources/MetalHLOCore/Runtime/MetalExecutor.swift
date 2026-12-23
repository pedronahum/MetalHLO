// MetalExecutor.swift
// MetalHLOCore
//
// Manages Metal device and execution.

import Foundation
import CryptoKit
import Metal
@preconcurrency import MetalPerformanceShadersGraph
import Accelerate

/// Global semaphore to serialize Metal shader compilation.
/// Metal shader compilation can crash when multiple instances compile concurrently.
/// This is only needed during compilation, NOT during execution of compiled pipelines.
/// Metal command queues handle concurrent command buffer submission safely.
public let metalExecutionSemaphore = DispatchSemaphore(value: 1)

/// Manages Metal device, compilation, and execution.
///
/// `MetalExecutor` is the central runtime component that handles
/// device management, graph compilation, buffer creation, and execution.
public final class MetalExecutor: @unchecked Sendable {

    // MARK: - Properties

    /// The Metal device.
    public let device: MTLDevice

    /// The command queue for execution (shared across executors on this device).
    public let commandQueue: MTLCommandQueue

    /// Cached env flag for GPU profiling on the MPSGraph path.
    private let profileGPU: Bool

    /// The MPSGraph device wrapper.
    private let mpsDevice: MPSGraphDevice

    /// Cache for compiled graphs.
    private let compilationCache: CompilationCache

    // MARK: - Initialization

    /// Creates an executor for the default Metal device.
    ///
    /// - Throws: `ExecutorError.noMetalDevice` if no device is available.
    public convenience init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw ExecutorError.noMetalDevice
        }
        try self.init(device: device)
    }

    /// Creates an executor for a specific Metal device.
    ///
    /// - Parameter device: The Metal device to use.
    /// - Throws: `ExecutorError.unsupportedDevice` if the device doesn't support required features.
    public init(device: MTLDevice) throws {
        // Verify device supports required features
        guard device.supportsFamily(.apple7) || device.supportsFamily(.mac2) else {
            throw ExecutorError.unsupportedDevice(
                "Device must support Apple7 (M1+) or Mac2 family"
            )
        }

        guard let queue = device.makeCommandQueue() else {
            throw ExecutorError.commandQueueCreationFailed
        }

        self.device = device
        self.commandQueue = queue
        self.profileGPU = ProcessInfo.processInfo.environment["METALHLO_PROFILE_GPU"] == "1"
        self.mpsDevice = MPSGraphDevice(mtlDevice: device)
        self.compilationCache = CompilationCache()
    }

    // MARK: - Compilation

    /// Compiles an HLO module to a CompiledGraph.
    ///
    /// - Parameters:
    ///   - module: The HLO module to compile.
    ///   - source: The program text the module was parsed from, when there is
    ///     one. Compiled graphs are cached by its SHA-256: the module's
    ///     `description` leaves out constant values and region bodies, so two
    ///     programs differing only there (one constant inside a loop) would
    ///     share a cache entry and run each other's graph.
    /// - Throws: `CompilationError` if compilation fails.
    /// - Returns: A compiled graph.
    public func compile(module: HLOModule, source: String? = nil) throws -> CompiledGraph {
        let cacheKey: String
        if let source {
            cacheKey = "src_" + SHA256.hash(data: Data(source.utf8)).map { String(format: "%02x", $0) }.joined()
        } else {
            cacheKey = "\(module.name)_\(module.description.hashValue)"
        }
        if let cached = compilationCache.get(key: cacheKey) {
            return cached
        }

        // Serialize MPSGraph compilation to prevent concurrent access crashes
        metalExecutionSemaphore.wait()
        defer { metalExecutionSemaphore.signal() }

        // Double-check cache after acquiring semaphore (another thread may have compiled)
        if let cached = compilationCache.get(key: cacheKey) {
            return cached
        }

        // Compile
        let compiler = MPSGraphCompiler(device: device)
        let compiled = try compiler.compile(module: module)

        // Cache the result
        compilationCache.set(key: cacheKey, value: compiled)

        return compiled
    }

    // MARK: - Buffer Creation

    /// Creates a buffer storage from Float data (optimized fast path).
    public func createBufferStorage(
        _ data: [Float],
        shape: [Int]
    ) -> BufferStorage {
        BufferStorage(
            floatData: data,
            shape: shape,
            device: device
        )
    }

    /// Creates a buffer storage from Int32 data (optimized fast path).
    public func createBufferStorage(
        _ data: [Int32],
        shape: [Int]
    ) -> BufferStorage {
        BufferStorage(
            int32Data: data,
            shape: shape,
            device: device
        )
    }

    /// Creates a buffer storage from Int64 data (optimized fast path).
    public func createBufferStorage(
        _ data: [Int64],
        shape: [Int]
    ) -> BufferStorage {
        BufferStorage(
            int64Data: data,
            shape: shape,
            device: device
        )
    }

    /// Creates a buffer storage from numeric data (generic path).
    public func createBufferStorage<T: Numeric>(
        _ data: [T],
        shape: [Int],
        elementType: ElementType
    ) throws -> BufferStorage {
        try BufferStorage(
            data: data,
            shape: shape,
            elementType: elementType,
            device: device
        )
    }

    /// Creates a buffer storage from raw bytes.
    public func createBufferStorage(
        bytes data: Data,
        shape: [Int],
        elementType: ElementType
    ) throws -> BufferStorage {
        try BufferStorage(
            bytes: data,
            shape: shape,
            elementType: elementType,
            device: device
        )
    }

    /// Creates a buffer storage directly from a raw pointer without an intermediate `Data` copy.
    public func createBufferStorage(
        rawPointer: UnsafeRawPointer,
        byteCount: Int,
        shape: [Int],
        elementType: ElementType
    ) throws -> BufferStorage {
        try BufferStorage(
            rawPointer: rawPointer,
            byteCount: byteCount,
            shape: shape,
            elementType: elementType,
            device: device
        )
    }

    /// Creates an uninitialized buffer storage.
    public func createBufferStorage(
        shape: [Int],
        elementType: ElementType
    ) throws -> BufferStorage {
        try BufferStorage(
            shape: shape,
            elementType: elementType,
            device: device
        )
    }

    // MARK: - Execution

    /// Executes a compiled graph with the given inputs.
    ///
    /// - Parameters:
    ///   - compiled: The compiled graph.
    ///   - inputs: The input buffer storages.
    /// - Throws: `ExecutorError` if execution fails.
    /// - Returns: The output buffer storages.
    public func execute(compiled: CompiledGraph, inputs: [BufferStorage]) throws -> [BufferStorage] {
        let (outputs, _) = try executeWithTiming(compiled: compiled, inputs: inputs)
        return outputs
    }

    /// Executes a compiled graph with timing information.
    ///
    /// - Parameters:
    ///   - compiled: The compiled graph.
    ///   - inputs: The input buffer storages.
    /// - Throws: `ExecutorError` if execution fails.
    /// - Returns: The output buffer storages and timing information.
    public func executeWithTiming(
        compiled: CompiledGraph,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        // Host path: jnp.linalg.svd executed via Accelerate LAPACK (sgesdd).
        // MPSGraph has no SVD kernel, so the whole function runs host-side against
        // the shared (unified-memory) input buffer.
        if let svd = compiled.hostSvdShortcut {
            return try executeHostSvd(shortcut: svd, inputs: inputs)
        }

        // Host path: jnp.linalg.qr executed via Accelerate LAPACK (sgeqrf + sorgqr).
        if let qr = compiled.hostQrShortcut {
            return try executeHostQr(shortcut: qr, inputs: inputs)
        }

        // Host path: jnp.linalg.eigh executed via Accelerate LAPACK (ssyevd).
        if let eigh = compiled.hostEighShortcut {
            return try executeHostEigh(shortcut: eigh, inputs: inputs)
        }

        // Fast path: embedded attention split — pre MPSGraph → Flash Attention → post MPSGraph.
        if let split = compiled.embeddedAttentionSplit {
            if let result = try? executeEmbeddedAttentionSplit(split: split, inputs: inputs) {
                return result
            }
            // Fall through to MPSGraph path on failure (e.g. non-MTLBuffer inputs)
        }

        // Fast path: single elementwise op (softmax, gelu, tanh, sigmoid, exp) — bypass MPSGraph.
        if let shortcut = compiled.elementwiseShortcut {
            if let result = try? executeElementwiseDirect(shortcut: shortcut, inputs: inputs) {
                return result
            }
            // Fall through to MPSGraph path if direct execution fails (e.g. non-MTLBuffer inputs)
        }

        // Fast path: if the function is a single attention op with direct MTLBuffer inputs,
        // bypass MPSGraph and execute FlashAttentionTiledKernel directly.
        if let shortcut = compiled.flashAttentionShortcut {
            if let result = try? executeFlashAttentionDirect(shortcut: shortcut, inputs: inputs) {
                return result
            }
            // Fall through to MPSGraph path if direct execution fails (e.g. non-MTLBuffer inputs)
        }

        // Validate input count
        guard inputs.count == compiled.inputTensors.count else {
            throw ExecutorError.inputMismatch(
                expected: compiled.inputTensors.count,
                got: inputs.count
            )
        }

        // Validate input types (zero-allocation shape/elementType comparison)
        for index in 0..<inputs.count {
            let input = inputs[index]
            let expectedType = compiled.inputTypes[index]
            if input.elementType != expectedType.elementType || input.shape != expectedType.shape {
                throw ExecutorError.inputTypeMismatch(
                    index: index,
                    expected: expectedType,
                    got: TensorType(shape: input.shape, elementType: input.elementType)
                )
            }
        }

        let startTime = CFAbsoluteTimeGetCurrent()

        // Note: Semaphore removed - MPSGraph execution is thread-safe once compiled.
        // The command queue handles concurrent command buffer submission safely.

        // Create input tensor data array directly (no Dictionary or per-call NSNumber boxing).
        // When an MTLBuffer is available (large tensors), create MPSGraphTensorData
        // directly from the buffer to avoid GPU→CPU→GPU round-trip copies.
        var inputDataArray: [MPSGraphTensorData] = []
        inputDataArray.reserveCapacity(inputs.count)
        for index in 0..<inputs.count {
            let storage = inputs[index]
            let tensorData: MPSGraphTensorData
            if let ndarray = storage.mpsNDArray {
                // Zero-copy: reuse the MPSNDArray from a previous execution directly.
                tensorData = MPSGraphTensorData(ndarray)
            } else {
                let shape = compiled.cachedInputNSShapes[index]
                let dataType = compiled.cachedInputMPSDataTypes[index]
                if let buffer = storage.metalBuffer {
                    // Zero-copy: MPSGraphTensorData aliases the MTLBuffer directly.
                    tensorData = MPSGraphTensorData(buffer, shape: shape, dataType: dataType)
                } else {
                    tensorData = MPSGraphTensorData(
                        device: mpsDevice,
                        data: storage.data,
                        shape: shape,
                        dataType: dataType
                    )
                }
            }
            inputDataArray.append(tensorData)
        }

        let encodeEndTime = CFAbsoluteTimeGetCurrent()

        // Execute: synchronous run() ensures GPU work completes before reading results.
        // When METALHLO_PROFILE_GPU=1 is set, attach scheduled/completion handlers to
        // split CPU dispatch time (startTime → scheduled) from GPU compute (scheduled
        // → completion). Prints one line per call to stderr; aggregate externally.
        let profileGPU = self.profileGPU
        let outputDataArray: [MPSGraphTensorData]
        if profileGPU {
            var scheduledTime: CFAbsoluteTime = 0
            var completedTime: CFAbsoluteTime = 0
            let descriptor = MPSGraphExecutableExecutionDescriptor()
            descriptor.waitUntilCompleted = true
            descriptor.scheduledHandler = { _, _ in
                scheduledTime = CFAbsoluteTimeGetCurrent()
            }
            descriptor.completionHandler = { _, _ in
                completedTime = CFAbsoluteTimeGetCurrent()
            }
            outputDataArray = compiled.executable.run(
                with: commandQueue,
                inputs: inputDataArray,
                results: nil,
                executionDescriptor: descriptor
            )
            let dispatchMs = (scheduledTime - encodeEndTime) * 1000
            let gpuMs = (completedTime - scheduledTime) * 1000
            let encodeMs = (encodeEndTime - startTime) * 1000
            FileHandle.standardError.write(
                "[prof] encode=\(String(format: "%.2f", encodeMs))ms dispatch=\(String(format: "%.2f", dispatchMs))ms gpu=\(String(format: "%.2f", gpuMs))ms\n"
                    .data(using: .utf8)!)
        } else {
            outputDataArray = compiled.executable.run(
                with: commandQueue,
                inputs: inputDataArray,
                results: nil,
                executionDescriptor: nil
            )
        }

        let gpuEndTime = CFAbsoluteTimeGetCurrent()

        // Convert results to buffer storages.
        // Outputs use readBytes into an MTLBuffer — a single memcpy on unified memory.
        // (Pre-allocating output buffers via `results` is unsafe: MPSGraph may produce
        // shapes that differ from compiled.outputTypes for ops like pad/concat.)
        var outputStorages: [BufferStorage] = []
        outputStorages.reserveCapacity(compiled.outputTypes.count)
        for (index, outputType) in compiled.outputTypes.enumerated() {
            let storage = try BufferStorage(
                tensorData: outputDataArray[index],
                type: outputType,
                device: device
            )
            outputStorages.append(storage)
        }

        let timing = ExecutionTiming(
            encodeTime: encodeEndTime - startTime,
            gpuTime: gpuEndTime - encodeEndTime,
            totalTime: gpuEndTime - startTime
        )

        return (outputStorages, timing)
    }

    /// Executes a function that contains an embedded SDPA op by splitting into three stages:
    /// pre-graph (MPSGraph) → Flash Attention (Metal) → post-graph (MPSGraph).
    private func executeEmbeddedAttentionSplit(
        split: EmbeddedAttentionSplit,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        // ---- Stage 1: pre-graph → Q, K, V -------------------------------------------

        var preOutputs: [BufferStorage] = []
        if let preGraph = split.preGraph {
            var preInputs = [BufferStorage](repeating: inputs[0], count: preGraph.inputTensors.count)
            for (origIdx, preIdx) in split.originalToPreInputMap {
                guard origIdx < inputs.count else {
                    throw ExecutorError.inputMismatch(expected: origIdx + 1, got: inputs.count)
                }
                preInputs[preIdx] = inputs[origIdx]
            }
            preOutputs = try execute(compiled: preGraph, inputs: preInputs)
        }

        // Resolve Q, K, V buffers
        func resolve(_ source: QKVSource) throws -> MTLBuffer {
            let storage = source.isOriginalInput ? inputs[source.index] : preOutputs[source.index]
            guard let buf = storage.metalBuffer else {
                throw ExecutorError.generalError("Embedded attention split requires MTLBuffer QKV")
            }
            return buf
        }

        guard !split.isFloat16 else {
            throw ExecutorError.generalError("Embedded attention split: float16 not yet supported")
        }

        let qBuffer = try resolve(split.qSource)
        let kBuffer = try resolve(split.kSource)
        let vBuffer = try resolve(split.vSource)

        // ---- Stage 2: Flash Attention kernel ----------------------------------------

        let outShape = [split.batchSize, split.numHeads, split.seqLenQ, split.headDim]
        let outByteCount = outShape.reduce(1, *) * 4  // float32
        guard let attnBuffer = device.makeBuffer(length: outByteCount, options: .storageModeShared) else {
            throw ExecutorError.generalError("Failed to allocate attention output buffer")
        }

        let flashParams = FlashAttentionParams(
            batchSize: split.batchSize,
            seqLenQ:   split.seqLenQ,
            seqLenKV:  split.seqLenKV,
            numHeads:  split.numHeads,
            headDim:   split.headDim,
            scale:     split.scale,
            isCausal:  split.isCausal,
            blockSize: 32
        )
        try MetalKernelRegistry.shared.execute(
            kernelName: "flash_attention_tiled",
            inputs:  [qBuffer, kBuffer, vBuffer],
            outputs: [attnBuffer],
            params:  flashParams,
            device:  device,
            commandQueue: commandQueue
        )

        let attnStorage = BufferStorage(
            largeTensor: LargeTensorStorage(buffer: attnBuffer, shape: outShape, elementType: .float32),
            device: device
        )

        // ---- Stage 3: post-graph -------------------------------------------------------

        let finalOutputs: [BufferStorage]
        if let postGraph = split.postGraph {
            var postInputs = [BufferStorage](repeating: inputs[0], count: postGraph.inputTensors.count)
            postInputs[split.postAttentionInputIndex] = attnStorage
            for (origIdx, postIdx) in split.originalToPostInputMap {
                guard origIdx < inputs.count else { continue }
                postInputs[postIdx] = inputs[origIdx]
            }
            finalOutputs = try execute(compiled: postGraph, inputs: postInputs)
        } else {
            finalOutputs = [attnStorage]
        }

        let end = CFAbsoluteTimeGetCurrent()
        let timing = ExecutionTiming(encodeTime: 0, gpuTime: end - start, totalTime: end - start)
        return (finalOutputs, timing)
    }

    /// Executes a `jnp.linalg.svd` decomposition host-side via Accelerate LAPACK
    /// (`sgesdd`), mirroring how JAX-CPU itself lowers SVD.
    ///
    /// Marshalling: StableHLO buffers are row-major, LAPACK is column-major. A
    /// row-major M×N matrix, read as a column-major matrix, is exactly Aᵀ (N×M).
    /// We therefore call `sgesdd` with the dimensions swapped (`m = N`, `n = M`) on
    /// the untouched input bytes, which decomposes Aᵀ = U_t·Σ·Vt_t. Since
    /// A = Vt_tᵀ·Σ·U_tᵀ:
    ///   - LAPACK's `VT` output buffer (column-major) is exactly JAX's U in
    ///     row-major order — written through verbatim.
    ///   - LAPACK's `U` output buffer (column-major) is exactly JAX's Vh in
    ///     row-major order — written through verbatim.
    ///   - The singular values Σ are returned directly.
    /// This avoids any explicit transpose of the U/Vh buffers.
    private func executeHostSvd(
        shortcut: HostSvdShortcut,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        guard shortcut.inputIndex < inputs.count else {
            throw ExecutorError.inputMismatch(expected: shortcut.inputIndex + 1, got: inputs.count)
        }
        let input = inputs[shortcut.inputIndex]
        let M = shortcut.rows
        let N = shortcut.cols
        let minMN = Swift.min(M, N)
        let full = shortcut.fullMatrices

        // LAPACK overwrites the input, so work on a private copy of the row-major
        // bytes. Treated as a column-major N×M matrix (= Aᵀ).
        var a = [Float](repeating: 0, count: M * N)
        input.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Float.self)
            for i in 0..<(M * N) { a[i] = src[i] }
        }

        // Swapped dimensions: decompose Aᵀ (dims N×M in LAPACK's view).
        var lm = __CLPK_integer(N)          // rows of Aᵀ
        var ln = __CLPK_integer(M)          // cols of Aᵀ
        var lda = __CLPK_integer(N)
        var jobz = Int8(UInt8(ascii: full ? "A" : "S"))

        var s = [Float](repeating: 0, count: minMN)
        // U_t is lm × (lm or min); VT_t is (ln or min) × ln.
        let uCols = full ? Int(lm) : minMN
        let vtRows = full ? Int(ln) : minMN
        var u = [Float](repeating: 0, count: Int(lm) * uCols)
        var ldu = __CLPK_integer(lm)
        var vt = [Float](repeating: 0, count: vtRows * Int(ln))
        var ldvt = __CLPK_integer(vtRows)
        var iwork = [__CLPK_integer](repeating: 0, count: 8 * minMN)
        var info = __CLPK_integer(0)

        // Workspace query (lwork = -1) then the real factorization.
        var wkopt = Float(0)
        var lwork = __CLPK_integer(-1)
        sgesdd_(&jobz, &lm, &ln, &a, &lda, &s, &u, &ldu, &vt, &ldvt, &wkopt, &lwork, &iwork, &info)
        lwork = __CLPK_integer(wkopt)
        var work = [Float](repeating: 0, count: Int(max(1, lwork)))
        sgesdd_(&jobz, &lm, &ln, &a, &lda, &s, &u, &ldu, &vt, &ldvt, &work, &lwork, &iwork, &info)

        guard info == 0 else {
            throw ExecutorError.generalError("LAPACK sgesdd failed with info=\(info)")
        }

        // Map LAPACK outputs to JAX components (see method doc):
        //   JAX U  (row-major) == LAPACK VT buffer; shape M×M (full) or M×min (thin)
        //   JAX Vh (row-major) == LAPACK U  buffer; shape N×N (full) or min×N (thin)
        let uShape  = [M, full ? M : minMN]
        let vhShape = [full ? N : minMN, N]
        let uStorage  = BufferStorage(floatData: vt, shape: uShape,  device: device)
        let sStorage  = BufferStorage(floatData: s,  shape: [minMN], device: device)
        let vhStorage = BufferStorage(floatData: u,  shape: vhShape, device: device)

        // Emit outputs in the exact order the function returns them.
        var outputs: [BufferStorage] = []
        for comp in shortcut.outputComponents {
            switch comp {
            case 0: outputs.append(uStorage)
            case 1: outputs.append(sStorage)
            case 2: outputs.append(vhStorage)
            default:
                throw ExecutorError.generalError("Host SVD: unknown output component \(comp)")
            }
        }

        let end = CFAbsoluteTimeGetCurrent()
        let timing = ExecutionTiming(encodeTime: 0, gpuTime: end - start, totalTime: end - start)
        return (outputs, timing)
    }

    /// Executes a `jnp.linalg.qr` decomposition host-side via Accelerate LAPACK
    /// (`sgeqrf` then `sorgqr`), mirroring how JAX-CPU itself lowers QR.
    ///
    /// A = Q·R with A an M×N row-major matrix and k = min(M,N) reflectors. The
    /// caller's `qColumns` is min(M,N) for reduced mode or M for complete mode;
    /// Q is M×qColumns and R is qColumns×N.
    ///
    /// Marshalling: StableHLO is row-major, LAPACK column-major. Rather than rely
    /// on the transpose-duality trick (which doesn't compose cleanly with the
    /// in-place geqrf→orgqr handoff and the R upper-triangle extraction), we copy A
    /// explicitly into a column-major buffer (`a[i + j*lda]`, lda = M), run the
    /// factorization in place, read R out of the upper triangle, then run sorgqr to
    /// overwrite the buffer with Q's columns, and transpose Q back to row-major.
    private func executeHostQr(
        shortcut: HostQrShortcut,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        guard shortcut.inputIndex < inputs.count else {
            throw ExecutorError.inputMismatch(expected: shortcut.inputIndex + 1, got: inputs.count)
        }
        let input = inputs[shortcut.inputIndex]
        let M = shortcut.rows
        let N = shortcut.cols
        let k = Swift.min(M, N)
        let qCols = shortcut.qColumns

        // Column-major work buffer wide enough for both the M×N factorization and
        // the M×qCols Q materialization. lda = M throughout.
        let storageCols = Swift.max(N, qCols)
        var a = [Float](repeating: 0, count: M * storageCols)
        input.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Float.self)
            // a[i + j*M] = A[i, j]  (row-major src index i*N + j)
            for i in 0..<M {
                for j in 0..<N {
                    a[i + j * M] = src[i * N + j]
                }
            }
        }

        var lm = __CLPK_integer(M)
        var ln = __CLPK_integer(N)
        var lda = __CLPK_integer(M)
        var lk = __CLPK_integer(k)
        var tau = [Float](repeating: 0, count: Swift.max(1, k))
        var info = __CLPK_integer(0)

        // sgeqrf workspace query + factorization.
        var wkopt = Float(0)
        var lwork = __CLPK_integer(-1)
        sgeqrf_(&lm, &ln, &a, &lda, &tau, &wkopt, &lwork, &info)
        lwork = __CLPK_integer(wkopt)
        var work = [Float](repeating: 0, count: Int(max(1, lwork)))
        sgeqrf_(&lm, &ln, &a, &lda, &tau, &work, &lwork, &info)
        guard info == 0 else {
            throw ExecutorError.generalError("LAPACK sgeqrf failed with info=\(info)")
        }

        // Extract R (qCols×N, row-major) from the upper triangle of the factored
        // column-major matrix BEFORE sorgqr overwrites it with Q.
        var r = [Float](repeating: 0, count: qCols * N)
        for row in 0..<qCols {
            for col in 0..<N where row <= col {
                r[row * N + col] = a[row + col * M]   // row < qCols ≤ M, col < N
            }
        }

        // sorgqr: materialize the first qCols columns of Q in place. Number of
        // reflectors is k = min(M, N).
        var lqcols = __CLPK_integer(qCols)
        wkopt = 0
        lwork = __CLPK_integer(-1)
        sorgqr_(&lm, &lqcols, &lk, &a, &lda, &tau, &wkopt, &lwork, &info)
        lwork = __CLPK_integer(wkopt)
        work = [Float](repeating: 0, count: Int(max(1, lwork)))
        sorgqr_(&lm, &lqcols, &lk, &a, &lda, &tau, &work, &lwork, &info)
        guard info == 0 else {
            throw ExecutorError.generalError("LAPACK sorgqr failed with info=\(info)")
        }

        // Transpose Q back to row-major: Q[i, j] = a[i + j*M], shape M×qCols.
        var q = [Float](repeating: 0, count: M * qCols)
        for i in 0..<M {
            for j in 0..<qCols {
                q[i * qCols + j] = a[i + j * M]
            }
        }

        let qStorage = BufferStorage(floatData: q, shape: [M, qCols], device: device)
        let rStorage = BufferStorage(floatData: r, shape: [qCols, N], device: device)

        // Emit outputs in the exact order the function returns them.
        var outputs: [BufferStorage] = []
        for comp in shortcut.outputComponents {
            switch comp {
            case 0: outputs.append(qStorage)   // Q
            case 1: outputs.append(rStorage)   // R
            default:
                throw ExecutorError.generalError("Host QR: unknown output component \(comp)")
            }
        }

        let end = CFAbsoluteTimeGetCurrent()
        let timing = ExecutionTiming(encodeTime: 0, gpuTime: end - start, totalTime: end - start)
        return (outputs, timing)
    }

    /// Executes a `jnp.linalg.eigh` symmetric eigendecomposition host-side via
    /// Accelerate LAPACK (`ssyevd`, `jobz = 'V'`), mirroring how JAX-CPU itself
    /// lowers eigh.
    ///
    /// A = v·diag(w)·vᵀ with A an N×N symmetric matrix. `ssyevd` returns the
    /// eigenvalues `w` in ascending order and the orthonormal eigenvectors as the
    /// columns of the (overwritten) `a` buffer.
    ///
    /// Marshalling: StableHLO is row-major, LAPACK column-major. The input is
    /// symmetric (the lowering computes `(A + Aᵀ)/2` before the custom_call), so we
    /// additionally symmetrize host-side for robustness, then the row-major bytes
    /// read as column-major are the same symmetric matrix. `ssyevd` writes the
    /// eigenvectors as columns in column-major order; transposing that buffer to
    /// row-major yields JAX's `v` (one eigenvector per column, row-major).
    private func executeHostEigh(
        shortcut: HostEighShortcut,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        guard shortcut.inputIndex < inputs.count else {
            throw ExecutorError.inputMismatch(expected: shortcut.inputIndex + 1, got: inputs.count)
        }
        let input = inputs[shortcut.inputIndex]
        let N = shortcut.n

        // Read the row-major input and build a symmetric column-major work buffer.
        // For a symmetric matrix the row-major and column-major layouts coincide,
        // so a[i + j*N] = (src[i*N+j] + src[j*N+i]) / 2 is both the symmetrized
        // value and the correct column-major placement.
        var a = [Float](repeating: 0, count: N * N)
        input.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Float.self)
            for i in 0..<N {
                for j in 0..<N {
                    a[i + j * N] = 0.5 * (src[i * N + j] + src[j * N + i])
                }
            }
        }

        var jobz = Int8(UInt8(ascii: "V"))           // compute eigenvalues + eigenvectors
        var uplo = Int8(UInt8(ascii: shortcut.lower ? "L" : "U"))
        var ln = __CLPK_integer(N)
        var lda = __CLPK_integer(N)
        var w = [Float](repeating: 0, count: N)
        var info = __CLPK_integer(0)

        // Workspace query (lwork = liwork = -1) then the real factorization.
        var wkopt = Float(0)
        var iwkopt = __CLPK_integer(0)
        var lwork = __CLPK_integer(-1)
        var liwork = __CLPK_integer(-1)
        ssyevd_(&jobz, &uplo, &ln, &a, &lda, &w, &wkopt, &lwork, &iwkopt, &liwork, &info)
        lwork = __CLPK_integer(wkopt)
        liwork = iwkopt
        var work = [Float](repeating: 0, count: Int(max(1, lwork)))
        var iwork = [__CLPK_integer](repeating: 0, count: Int(max(1, liwork)))
        ssyevd_(&jobz, &uplo, &ln, &a, &lda, &w, &work, &lwork, &iwork, &liwork, &info)

        guard info == 0 else {
            throw ExecutorError.generalError("LAPACK ssyevd failed with info=\(info)")
        }

        // Transpose the column-major eigenvector matrix to row-major: JAX's `v`
        // has one eigenvector per column, so v[row, col] = a_colmajor[row + col*N].
        var v = [Float](repeating: 0, count: N * N)
        for row in 0..<N {
            for col in 0..<N {
                v[row * N + col] = a[row + col * N]
            }
        }

        let wStorage = BufferStorage(floatData: w, shape: [N], device: device)
        let vStorage = BufferStorage(floatData: v, shape: [N, N], device: device)

        // Emit outputs in the exact order the function returns them.
        var outputs: [BufferStorage] = []
        for comp in shortcut.outputComponents {
            switch comp {
            case 0: outputs.append(wStorage)   // eigenvalues (ascending)
            case 1: outputs.append(vStorage)   // eigenvectors (columns)
            default:
                throw ExecutorError.generalError("Host eigh: unknown output component \(comp)")
            }
        }

        let end = CFAbsoluteTimeGetCurrent()
        let timing = ExecutionTiming(encodeTime: 0, gpuTime: end - start, totalTime: end - start)
        return (outputs, timing)
    }

    /// Executes a single elementwise op directly via a Metal kernel, bypassing MPSGraph.
    ///
    /// Called when `compiled.elementwiseShortcut` is non-nil and the input has MTLBuffer backing.
    /// Eliminates MPSGraph dispatch overhead for cheap single-op functions.
    private func executeElementwiseDirect(
        shortcut: ElementwiseShortcut,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        guard shortcut.inputIndex < inputs.count else {
            throw ExecutorError.inputMismatch(expected: shortcut.inputIndex + 1, got: inputs.count)
        }

        // Float16 not currently supported in Metal kernel shortcut; fall back to MPSGraph.
        guard !shortcut.isFloat16 else {
            throw ExecutorError.generalError("Elementwise shortcut: float16 not supported")
        }

        let inputStorage = inputs[shortcut.inputIndex]

        guard let inputBuffer = inputStorage.metalBuffer else {
            throw ExecutorError.generalError("Elementwise shortcut requires MTLBuffer input")
        }

        let bytesPerElem = shortcut.isFloat16 ? 2 : 4
        let outByteCount = shortcut.totalElements * bytesPerElem
        guard let outBuffer = device.makeBuffer(length: outByteCount, options: .storageModeShared) else {
            throw ExecutorError.generalError("Failed to allocate elementwise output buffer")
        }

        let params: any KernelParams
        switch shortcut.op {
        case .softmax(let batchSize, let seqLen):
            params = SoftmaxParams(batchSize: batchSize, seqLen: seqLen)
        default:
            params = ElementwiseParams(totalElements: shortcut.totalElements, shape: shortcut.shape)
        }

        try MetalKernelRegistry.shared.execute(
            kernelName: shortcut.op.kernelName,
            inputs:  [inputBuffer],
            outputs: [outBuffer],
            params:  params,
            device:  device,
            commandQueue: commandQueue
        )

        let end = CFAbsoluteTimeGetCurrent()

        let elementType: ElementType = shortcut.isFloat16 ? .float16 : .float32
        let largeTensor = LargeTensorStorage(buffer: outBuffer, shape: shortcut.shape, elementType: elementType)
        let outputStorage = BufferStorage(largeTensor: largeTensor, device: device)
        let timing = ExecutionTiming(encodeTime: 0, gpuTime: end - start, totalTime: end - start)
        return ([outputStorage], timing)
    }

    /// Executes a Flash Attention function directly via FlashAttentionTiledKernel,
    /// bypassing MPSGraph. Called when `compiled.flashAttentionShortcut` is non-nil
    /// and all inputs have MTLBuffer backing.
    private func executeFlashAttentionDirect(
        shortcut: FlashAttentionShortcut,
        inputs: [BufferStorage]
    ) throws -> ([BufferStorage], ExecutionTiming) {
        let start = CFAbsoluteTimeGetCurrent()

        guard shortcut.qIndex < inputs.count,
              shortcut.kIndex < inputs.count,
              shortcut.vIndex < inputs.count
        else { throw ExecutorError.inputMismatch(expected: 3, got: inputs.count) }

        let qStorage = inputs[shortcut.qIndex]
        let kStorage = inputs[shortcut.kIndex]
        let vStorage = inputs[shortcut.vIndex]

        guard let qBuffer = qStorage.metalBuffer,
              let kBuffer = kStorage.metalBuffer,
              let vBuffer = vStorage.metalBuffer
        else { throw ExecutorError.generalError("Flash attention direct path requires MTLBuffer inputs") }

        // Allocate output buffer
        let outShape    = [shortcut.batchSize, shortcut.numHeads, shortcut.seqLenQ, shortcut.headDim]
        let outElements = outShape.reduce(1, *)
        let bytesPerElem = shortcut.isFloat16 ? 2 : 4
        let outByteCount = outElements * bytesPerElem
        guard let outBuffer = device.makeBuffer(length: outByteCount, options: .storageModeShared) else {
            throw ExecutorError.generalError("Failed to allocate Flash Attention output buffer")
        }

        // Build kernel params (blockSize=32 is the tiled kernel's Br=Bc)
        let flashParams = FlashAttentionParams(
            batchSize:  shortcut.batchSize,
            seqLenQ:    shortcut.seqLenQ,
            seqLenKV:   shortcut.seqLenKV,
            numHeads:   shortcut.numHeads,
            headDim:    shortcut.headDim,
            scale:      shortcut.scale,
            isCausal:   shortcut.isCausal,
            blockSize:  32
        )

        try MetalKernelRegistry.shared.execute(
            kernelName: "flash_attention_tiled",
            inputs:  [qBuffer, kBuffer, vBuffer],
            outputs: [outBuffer],
            params:  flashParams,
            device:  device,
            commandQueue: commandQueue
        )

        let end = CFAbsoluteTimeGetCurrent()

        // Wrap output in BufferStorage
        let elementType: ElementType = shortcut.isFloat16 ? .float16 : .float32
        let largeTensor = LargeTensorStorage(buffer: outBuffer, shape: outShape, elementType: elementType)
        let outputStorage = BufferStorage(largeTensor: largeTensor, device: device)
        let timing = ExecutionTiming(
            encodeTime: 0,
            gpuTime:    end - start,
            totalTime:  end - start
        )
        return ([outputStorage], timing)
    }
}

// MARK: - Executor Errors

/// Errors that can occur during execution.
public enum ExecutorError: Error, Sendable, CustomStringConvertible {
    case noMetalDevice
    case unsupportedDevice(String)
    case commandQueueCreationFailed
    case commandBufferCreationFailed
    case inputMismatch(expected: Int, got: Int)
    case inputTypeMismatch(index: Int, expected: TensorType, got: TensorType)
    case executionFailed(String)
    case bufferCreationFailed(String)
    case transferFailed(String)
    case generalError(String)

    public var description: String {
        switch self {
        case .noMetalDevice:
            return "No Metal device available"
        case .unsupportedDevice(let reason):
            return "Unsupported device: \(reason)"
        case .commandQueueCreationFailed:
            return "Failed to create command queue"
        case .commandBufferCreationFailed:
            return "Failed to create command buffer"
        case .inputMismatch(let expected, let got):
            return "Input count mismatch: expected \(expected), got \(got)"
        case .inputTypeMismatch(let index, let expected, let got):
            return "Input type mismatch at index \(index): expected \(expected), got \(got)"
        case .executionFailed(let reason):
            return "Execution failed: \(reason)"
        case .bufferCreationFailed(let reason):
            return "Buffer creation failed: \(reason)"
        case .transferFailed(let reason):
            return "Transfer failed: \(reason)"
        case .generalError(let reason):
            return "Error: \(reason)"
        }
    }
}

// MARK: - Execution Timing (Core)

/// Timing information for an execution.
public struct ExecutionTiming: Sendable {
    /// Time to encode commands (seconds).
    public let encodeTime: Double

    /// Time for GPU execution (seconds).
    public let gpuTime: Double

    /// Total wall-clock time (seconds).
    public let totalTime: Double

    public init(encodeTime: Double, gpuTime: Double, totalTime: Double) {
        self.encodeTime = encodeTime
        self.gpuTime = gpuTime
        self.totalTime = totalTime
    }
}
