// Executable.swift
// MetalHLO
//
// A compiled program ready for execution.

import Metal
import MetalHLOCore

/// A compiled StableHLO program ready for execution on Metal.
///
/// `Executable` encapsulates either an MPSGraph-based executable or an
/// optimized Metal kernel-based executable, and provides methods to execute
/// the program with input buffers.
///
/// ## Example
/// ```swift
/// // Basic compilation (MPSGraph backend)
/// let executable = try client.compile(mlirString)
///
/// // Optimized compilation with custom config
/// let config = CompilationConfig(optimizationLevel: .O3)
/// let optimizedExe = try client.compile(mlirString, config: config)
///
/// let outputs = try executable.execute([inputA, inputB])
/// let result = try outputs[0].toFloatArray()
/// ```
public final class Executable: @unchecked Sendable {

    // MARK: - Backend Types

    private enum Backend {
        /// MPSGraph-based execution (default path)
        case mpsGraph(CompiledGraph, MetalExecutor)

        /// Optimized Metal kernels via integrated executor
        case integrated(CompiledExecutable, IntegratedExecutor)

        /// Heterogeneous GPU+ANE execution
        case heterogeneous(HLOFunction, HeterogeneousExecutor)
    }

    // MARK: - Properties

    private let backend: Backend

    /// Cached environment flags (read once at init instead of copying the
    /// process environment dictionary on every execute()).
    private let profileExec: Bool
    private let zeroCopyOutputs: Bool

    /// Precomputed output types & narrow/f64 boundary check so execute() avoids
    /// rebuilding `outputTypes` on every call.
    private let cachedComputedOutputTypes: [TensorType]
    private var cachedOutputTypes: [TensorType]
    private var cachedHasNarrowOrF64Outputs: Bool

    /// Precomputed integrated-backend output specs in signature order + cache handle.
    private let integratedOutputSpecs: [TensorSpec?]
    private let integratedBufferCache: MetalBufferCache?

    /// Peak intermediate workspace bytes planned for this executable (unified
    /// buffer size on the integrated backend, 0 when not statically planned).
    public var workspacePeakBytes: Int {
        switch backend {
        case .integrated(let compiled, _):
            return compiled.memoryPlan.totalBytes
        case .mpsGraph, .heterogeneous:
            return 0
        }
    }

    /// The number of input arguments expected.
    public var inputCount: Int {
        switch backend {
        case .mpsGraph(let compiled, _):
            return compiled.inputTypes.count
        case .integrated(let executable, _):
            return executable.inputOrder.count
        case .heterogeneous(let function, _):
            return function.inputs.count
        }
    }

    /// The number of outputs produced.
    public var outputCount: Int {
        switch backend {
        case .mpsGraph(let compiled, _):
            return compiled.outputTypes.count
        case .integrated(let executable, _):
            // outputSpecs is keyed by name: a value returned twice is one entry.
            return executable.outputOrder.count
        case .heterogeneous(let function, _):
            return function.outputTypes.count
        }
    }

    /// The input tensor types (shape and element type).
    public var inputTypes: [TensorType] {
        switch backend {
        case .mpsGraph(let compiled, _):
            return compiled.inputTypes.map { coreType in
                TensorType(
                    shape: coreType.shape,
                    elementType: ElementType.fromCoreType(coreType.elementType)
                )
            }
        case .integrated(let executable, _):
            // In signature order: inputSpecs is keyed by name.
            return executable.inputOrder.compactMap { executable.inputSpecs[$0] }.map { spec in
                TensorType(
                    shape: spec.shape,
                    elementType: ElementType.fromCoreType(spec.elementType)
                )
            }
        case .heterogeneous(let function, _):
            return function.inputs.map { arg in
                TensorType(
                    shape: arg.type.shape,
                    elementType: ElementType.fromCoreType(arg.type.elementType)
                )
            }
        }
    }

    /// The output tensor types (shape and element type), as the program
    /// declares them.
    public var outputTypes: [TensorType] {
        let computed = computedOutputTypes
        guard narrowOutputTypes.contains(where: { $0 != nil }) else { return computed }
        return computed.enumerated().map { i, t in
            i < narrowOutputTypes.count && narrowOutputTypes[i] != nil
                ? TensorType(shape: t.shape, elementType: narrowOutputTypes[i]!) : t
        }
    }

    /// The output types the backend computes (narrow floats as f32).
    private var computedOutputTypes: [TensorType] {
        switch backend {
        case .mpsGraph(let compiled, _):
            return compiled.outputTypes.map { coreType in
                TensorType(
                    shape: coreType.shape,
                    elementType: ElementType.fromCoreType(coreType.elementType)
                )
            }
        case .integrated(let executable, _):
            // In signature order: outputSpecs is keyed by name.
            return executable.outputOrder.compactMap { executable.outputSpecs[$0] }.map { spec in
                TensorType(
                    shape: spec.shape,
                    elementType: ElementType.fromCoreType(spec.elementType)
                )
            }
        case .heterogeneous(let function, _):
            return function.outputTypes.map { coreType in
                TensorType(
                    shape: coreType.shape,
                    elementType: ElementType.fromCoreType(coreType.elementType)
                )
            }
        }
    }

    // MARK: - Initialization

    /// Internal initializer for MPSGraph-based execution.
    internal init(compiled: CompiledGraph, executor: MetalExecutor) {
        self.backend = .mpsGraph(compiled, executor)
        let env = ProcessInfo.processInfo.environment
        self.profileExec = env["METALHLO_PROFILE_EXEC"] == "1"
        self.zeroCopyOutputs = env["METALHLO_ZEROCOPY_OUTPUTS"] != "0"
        let computed = compiled.outputTypes.map { coreType in
            TensorType(
                shape: coreType.shape,
                elementType: ElementType.fromCoreType(coreType.elementType)
            )
        }
        self.cachedComputedOutputTypes = computed
        self.cachedOutputTypes = computed
        self.cachedHasNarrowOrF64Outputs = computed.contains { $0.elementType == .float64 || $0.elementType == .float8E4M3FN }
        self.integratedOutputSpecs = []
        self.integratedBufferCache = nil
    }

    /// Internal initializer for integrated (optimized) execution.
    internal init(compiled: CompiledExecutable, executor: IntegratedExecutor) {
        self.backend = .integrated(compiled, executor)
        let env = ProcessInfo.processInfo.environment
        self.profileExec = env["METALHLO_PROFILE_EXEC"] == "1"
        let zc = env["METALHLO_ZEROCOPY_OUTPUTS"] != "0"
        self.zeroCopyOutputs = zc
        let specs = compiled.outputOrder.map { compiled.outputSpecs[$0] }
        let computed = specs.compactMap { $0 }.map { spec in
            TensorType(
                shape: spec.shape,
                elementType: ElementType.fromCoreType(spec.elementType)
            )
        }
        self.cachedComputedOutputTypes = computed
        self.cachedOutputTypes = computed
        self.cachedHasNarrowOrF64Outputs = computed.contains { $0.elementType == .float64 || $0.elementType == .float8E4M3FN }
        self.integratedOutputSpecs = specs
        self.integratedBufferCache = zc ? MetalBufferCache.shared(for: executor.device) : nil
    }

    /// Internal initializer for heterogeneous GPU+ANE execution.
    internal init(function: HLOFunction, executor: HeterogeneousExecutor) {
        self.backend = .heterogeneous(function, executor)
        let env = ProcessInfo.processInfo.environment
        self.profileExec = env["METALHLO_PROFILE_EXEC"] == "1"
        self.zeroCopyOutputs = env["METALHLO_ZEROCOPY_OUTPUTS"] != "0"
        let computed = function.outputTypes.map { coreType in
            TensorType(
                shape: coreType.shape,
                elementType: ElementType.fromCoreType(coreType.elementType)
            )
        }
        self.cachedComputedOutputTypes = computed
        self.cachedOutputTypes = computed
        self.cachedHasNarrowOrF64Outputs = computed.contains { $0.elementType == .float64 || $0.elementType == .float8E4M3FN }
        self.integratedOutputSpecs = []
        self.integratedBufferCache = nil
    }

    // MARK: - Execution

    /// Executes the program with the given inputs.
    ///
    /// - Parameter inputs: Input buffers (must match `inputCount` and `inputTypes`).
    /// - Throws: `MetalHLOError.executionFailed` or `MetalHLOError.inputMismatch`.
    /// - Returns: Output buffers.
    public func execute(_ inputs: [Buffer]) throws -> [Buffer] {
        let inputs = try float64ForExecutor(inputs)
        let outputs: [Buffer]
        switch backend {
        case .mpsGraph(let compiled, let executor):
            outputs = try executeMPSGraph(inputs, compiled: compiled, executor: executor)
        case .integrated(_, let executor):
            outputs = try executeIntegrated(inputs, executor: executor)
        case .heterogeneous(let function, let executor):
            outputs = try executeHeterogeneous(inputs, function: function, executor: executor)
        }
        return try float64FromExecutor(outputs)
    }

    // MARK: - Float64 and narrow-float boundary

    /// Main's results declared f8E4M3FN, by position (nil elsewhere). The
    /// program computes them as f32 (NarrowFloatLegalization); they are
    /// encoded to one byte per element on the way out.
    internal var narrowOutputTypes: [ElementType?] = [] {
        didSet {
            if narrowOutputTypes.contains(where: { $0 != nil }) {
                cachedOutputTypes = cachedComputedOutputTypes.enumerated().map { i, t in
                    i < narrowOutputTypes.count && narrowOutputTypes[i] != nil
                        ? TensorType(shape: t.shape, elementType: narrowOutputTypes[i]!) : t
                }
            } else {
                cachedOutputTypes = cachedComputedOutputTypes
            }
            cachedHasNarrowOrF64Outputs = cachedOutputTypes.contains {
                $0.elementType == .float64 || $0.elementType == .float8E4M3FN
            }
        }
    }

    /// Executors compute f64 as f32 (Metal has no double); callers' f64 buffers
    /// hold 8-byte doubles. Narrow f64 inputs on the way in, and decode
    /// f8E4M3FN bytes to the f32 values the legalized program takes...
    private func float64ForExecutor(_ inputs: [Buffer]) throws -> [Buffer] {
        guard inputs.contains(where: { $0.elementType == .float64 || $0.elementType == .float8E4M3FN })
        else { return inputs }
        return try inputs.map { input in
            switch input.elementType {
            case .float64: return Buffer(storage: try input.storage.float64ForExecutor())
            case .float8E4M3FN: return Buffer(storage: try input.storage.float8E4M3FNForExecutor())
            default: return input
            }
        }
    }

    /// ...and widen every output the program declares f64, and encode the
    /// declared f8E4M3FN ones, on the way out.
    private func float64FromExecutor(_ outputs: [Buffer]) throws -> [Buffer] {
        guard cachedHasNarrowOrF64Outputs else { return outputs }
        let declared = cachedOutputTypes
        return try outputs.enumerated().map { i, out in
            guard i < declared.count else { return out }
            switch declared[i].elementType {
            case .float64: return Buffer(storage: try out.storage.float64FromExecutor())
            case .float8E4M3FN: return Buffer(storage: try out.storage.float8E4M3FNFromExecutor())
            default: return out
            }
        }
    }

    /// Executes the program with timing information.
    ///
    /// - Parameter inputs: Input buffers.
    /// - Throws: `MetalHLOError.executionFailed` or `MetalHLOError.inputMismatch`.
    /// - Returns: A tuple of (outputs, timing).
    public func executeWithTiming(_ inputs: [Buffer]) throws -> ([Buffer], ExecutionTiming) {
        let (outputs, timing) = try executeWithTimingUnconverted(try float64ForExecutor(inputs))
        return (try float64FromExecutor(outputs), timing)
    }

    private func executeWithTimingUnconverted(_ inputs: [Buffer]) throws -> ([Buffer], ExecutionTiming) {
        switch backend {
        case .mpsGraph(let compiled, let executor):
            return try executeWithTimingMPSGraph(inputs, compiled: compiled, executor: executor)
        case .integrated(_, let executor):
            return try executeWithTimingIntegrated(inputs, executor: executor)
        case .heterogeneous(let function, let executor):
            // Reset stats before execution so we measure a single call,
            // not cumulative time across all previous executions.
            executor.resetStats()
            let buffers = try executeHeterogeneous(inputs, function: function, executor: executor)
            let stats = executor.getStats()
            let timing = ExecutionTiming(
                encodeTime: 0,
                gpuTime: stats.gpuTimeMs / 1000.0,
                totalTime: stats.totalTimeMs / 1000.0
            )
            return (buffers, timing)
        }
    }

    // MARK: - MPSGraph Execution

    private func executeMPSGraph(
        _ inputs: [Buffer],
        compiled: CompiledGraph,
        executor: MetalExecutor
    ) throws -> [Buffer] {
        let inputStorages = inputs.map { $0.storage }
        let outputStorages: [BufferStorage]
        do {
            outputStorages = try executor.execute(compiled: compiled, inputs: inputStorages)
        } catch let error as ExecutorError {
            throw Self.convertExecutorError(error)
        }
        return outputStorages.map { Buffer(storage: $0) }
    }

    private func executeWithTimingMPSGraph(
        _ inputs: [Buffer],
        compiled: CompiledGraph,
        executor: MetalExecutor
    ) throws -> ([Buffer], ExecutionTiming) {
        let inputStorages = inputs.map { $0.storage }
        let outputStorages: [BufferStorage]
        let coreTiming: MetalHLOCore.ExecutionTiming
        do {
            (outputStorages, coreTiming) = try executor.executeWithTiming(compiled: compiled, inputs: inputStorages)
        } catch let error as ExecutorError {
            throw Self.convertExecutorError(error)
        }
        let buffers = outputStorages.map { Buffer(storage: $0) }
        let timing = ExecutionTiming(
            encodeTime: coreTiming.encodeTime,
            gpuTime: coreTiming.gpuTime,
            totalTime: coreTiming.totalTime
        )
        return (buffers, timing)
    }

    // MARK: - Integrated Execution

    private func executeIntegrated(
        _ inputs: [Buffer],
        executor: IntegratedExecutor
    ) throws -> [Buffer] {
        let prof = profileExec
        let t0 = prof ? DispatchTime.now().uptimeNanoseconds : 0
        let metalInputs = buildMetalInputArray(inputs, executable: executor.executable, device: executor.device)
        let t1 = prof ? DispatchTime.now().uptimeNanoseconds : 0
        let result: IntegratedExecutor.ArrayExecutionResult
        do {
            result = try executor.execute(inputBuffers: metalInputs)
        } catch let error as IntegratedExecutorError {
            throw Self.convertIntegratedError(error)
        }
        let t2 = prof ? DispatchTime.now().uptimeNanoseconds : 0
        let out = try buildOutputBuffers(from: result, executor: executor, inputs: inputs)
        if prof {
            let t3 = DispatchTime.now().uptimeNanoseconds
            let ms = { (a: UInt64, b: UInt64) in Double(b - a) / 1_000_000 }
            FileHandle.standardError.write("[exec-integrated] buildInputs=\(String(format: "%.2f", ms(t0,t1)))ms execute=\(String(format: "%.2f", ms(t1,t2)))ms buildOutputs=\(String(format: "%.2f", ms(t2,t3)))ms (nOut=\(out.count))\n".data(using: .utf8)!)
        }
        return out
    }

    private func executeWithTimingIntegrated(
        _ inputs: [Buffer],
        executor: IntegratedExecutor
    ) throws -> ([Buffer], ExecutionTiming) {
        let metalInputs = buildMetalInputArray(inputs, executable: executor.executable, device: executor.device)
        let result: IntegratedExecutor.ArrayExecutionResult
        do {
            result = try executor.execute(inputBuffers: metalInputs)
        } catch let error as IntegratedExecutorError {
            throw Self.convertIntegratedError(error)
        }
        let buffers = try buildOutputBuffers(from: result, executor: executor, inputs: inputs)
        let timing = ExecutionTiming(
            encodeTime: 0,  // Not separately tracked in integrated executor
            gpuTime: result.gpuTimeMs / 1000.0,  // GPU-only time (excludes output extraction)
            totalTime: result.executionTimeMs / 1000.0
        )
        return (buffers, timing)
    }

    private func buildMetalInputArray(_ inputs: [Buffer], executable: CompiledExecutable, device: MTLDevice) -> [MTLBuffer] {
        let count = min(executable.inputOrder.count, inputs.count)
        var metalInputs: [MTLBuffer] = []
        metalInputs.reserveCapacity(count)

        for index in 0..<count {
            let storage = inputs[index].storage
            if let buffer = storage.metalBuffer {
                metalInputs.append(buffer)
                continue
            }
            let data = (try? storage.toData()) ?? Data()
            if let buffer = device.makeBuffer(bytes: (data as NSData).bytes, length: data.count, options: .storageModeShared) {
                metalInputs.append(buffer)
            }
        }
        return metalInputs
    }

    private func buildOutputBuffers(
        from result: IntegratedExecutor.ArrayExecutionResult, executor: IntegratedExecutor, inputs: [Buffer]
    ) throws -> [Buffer] {
        let device = executor.device
        let zeroCopy = zeroCopyOutputs
        let bufferCache = integratedBufferCache

        // Ultra-fast path: every output is a freshly allocated, exclusively-owned
        // direct output buffer — zero Dictionary, Set, or ObjectIdentifier hashing.
        if zeroCopy && result.allOutputsExclusivelyOwned {
            var buffers: [Buffer] = []
            buffers.reserveCapacity(result.outputs.count)
            for i in 0..<result.outputs.count {
                guard let metalBuffer = result.outputs[i],
                      let spec = integratedOutputSpecs[i] else {
                    throw MetalHLOError.executionFailed("output \(executor.executable.outputOrder[i]) was not produced")
                }
                let large = LargeTensorStorage(
                    buffer: metalBuffer,
                    shape: spec.shape,
                    elementType: spec.elementType,
                    recycleCache: bufferCache
                )
                buffers.append(Buffer(storage: BufferStorage(largeTensor: large, device: device)))
            }
            return buffers
        }

        let outputNames = executor.executable.outputOrder
        // Track input and constant MTLBuffers so aliased outputs NEVER drop ARC
        // ownership of an input's cache-recycled LargeTensorStorage (which would
        // cause premature recycling into MetalBufferCache when the input is freed)
        // and never double-recycle a constant or multi-returned output buffer.
        var inputByBufferID: [ObjectIdentifier: Buffer] = [:]
        var constantBufferIDs = Set<ObjectIdentifier>()
        var sharedOutputOwners: [ObjectIdentifier: LargeTensorStorage] = [:]
        if zeroCopy {
            for input in inputs {
                if let mb = input.storage.metalBuffer {
                    inputByBufferID[ObjectIdentifier(mb)] = input
                }
            }
            for (_, cb) in executor.executable.constantBuffers {
                constantBufferIDs.insert(ObjectIdentifier(cb))
            }
        }

        var buffers: [Buffer] = []
        buffers.reserveCapacity(outputNames.count)
        for (i, name) in outputNames.enumerated() {
            let produced = i < result.outputs.count ? result.outputs[i] : nil
            guard let metalBuffer = produced ?? executor.executable.constantBuffers[name],
                  let spec = integratedOutputSpecs[i] ?? executor.executable.outputSpecs[name] else {
                if let inIdx = executor.executable.inputOrder.firstIndex(of: name), inIdx < inputs.count {
                    buffers.append(inputs[inIdx])
                    continue
                }
                throw MetalHLOError.executionFailed("output \(name) was not produced")
            }
            if zeroCopy {
                let objID = ObjectIdentifier(metalBuffer)
                if let inputBuf = inputByBufferID[objID] {
                    // Output aliases an input buffer: retain the input's storage so its
                    // LargeTensorStorage cannot recycle the MTLBuffer while this output lives.
                    let expectedType = ElementType.fromCoreType(spec.elementType)
                    if inputBuf.shape == spec.shape && inputBuf.elementType == expectedType {
                        buffers.append(inputBuf)
                    } else {
                        let large = LargeTensorStorage(
                            buffer: metalBuffer,
                            shape: spec.shape,
                            elementType: spec.elementType,
                            recycleCache: nil,
                            owner: inputBuf.storage
                        )
                        buffers.append(Buffer(storage: BufferStorage(largeTensor: large, device: device)))
                    }
                } else if constantBufferIDs.contains(objID) {
                    let large = LargeTensorStorage(
                        buffer: metalBuffer,
                        shape: spec.shape,
                        elementType: spec.elementType,
                        recycleCache: nil
                    )
                    buffers.append(Buffer(storage: BufferStorage(largeTensor: large, device: device)))
                } else if let existingOwner = sharedOutputOwners[objID] {
                    // Same freshly computed output returned in multiple slots (e.g. `return %0, %0`).
                    let large = LargeTensorStorage(
                        buffer: metalBuffer,
                        shape: spec.shape,
                        elementType: spec.elementType,
                        recycleCache: nil,
                        owner: existingOwner
                    )
                    buffers.append(Buffer(storage: BufferStorage(largeTensor: large, device: device)))
                } else {
                    let large = LargeTensorStorage(
                        buffer: metalBuffer,
                        shape: spec.shape,
                        elementType: spec.elementType,
                        recycleCache: bufferCache
                    )
                    sharedOutputOwners[objID] = large
                    buffers.append(Buffer(storage: BufferStorage(largeTensor: large, device: device)))
                }
            } else {
                let byteCount = metalBuffer.length
                let data = Data(bytes: metalBuffer.contents(), count: byteCount)
                let storage = try BufferStorage(
                    bytes: data,
                    shape: spec.shape,
                    elementType: spec.elementType,
                    device: device
                )
                buffers.append(Buffer(storage: storage))
            }
        }
        return buffers
    }

    // MARK: - Heterogeneous Execution

    private func executeHeterogeneous(
        _ inputs: [Buffer],
        function: HLOFunction,
        executor: HeterogeneousExecutor
    ) throws -> [Buffer] {
        // Build named input storages
        var namedInputs: [String: BufferStorage] = [:]
        for (i, arg) in function.inputs.enumerated() where i < inputs.count {
            namedInputs[arg.name] = inputs[i].storage
        }

        let result = try executor.execute(function, inputs: namedInputs)

        // Collect outputs in return value order
        var outputBuffers: [Buffer] = []
        for retVal in function.returnValues {
            if let storage = result.outputStorages[retVal] {
                outputBuffers.append(Buffer(storage: storage))
            }
        }
        return outputBuffers
    }

    // MARK: - Error Conversion

    private static func convertExecutorError(_ error: ExecutorError) -> MetalHLOError {
        switch error {
        case .noMetalDevice:
            return .noMetalDevice
        case .unsupportedDevice(let reason):
            return .unsupportedDevice(reason)
        case .inputMismatch(let expected, let got):
            return .inputMismatch(expected: expected, got: got)
        case .inputTypeMismatch(let index, let expected, let got):
            return .inputTypeMismatch(
                index: index,
                expected: TensorType(shape: expected.shape, elementType: ElementType.fromCoreType(expected.elementType)),
                got: TensorType(shape: got.shape, elementType: ElementType.fromCoreType(got.elementType))
            )
        case .executionFailed(let reason):
            return .executionFailed(reason)
        case .bufferCreationFailed(let reason):
            return .bufferCreationFailed(reason)
        case .transferFailed(let reason):
            return .transferFailed(reason)
        case .commandQueueCreationFailed:
            return .executionFailed("Command queue creation failed")
        case .commandBufferCreationFailed:
            return .executionFailed("Command buffer creation failed")
        case .generalError(let reason):
            return .executionFailed(reason)
        }
    }

    private static func convertIntegratedError(_ error: IntegratedExecutorError) -> MetalHLOError {
        switch error {
        case .commandQueueCreationFailed:
            return .executionFailed("Command queue creation failed")
        case .commandBufferCreationFailed:
            return .executionFailed("Command buffer creation failed")
        case .encoderCreationFailed:
            return .executionFailed("Command encoder creation failed")
        case .bufferAllocationFailed(let size):
            return .bufferCreationFailed("Failed to allocate buffer of size \(size) bytes")
        case .missingPipeline(let opID):
            return .executionFailed("Missing pipeline for operation: \(opID)")
        case .missingDispatch(let opID):
            return .executionFailed("Missing dispatch for operation: \(opID)")
        case .missingBindings(let opID):
            return .executionFailed("Missing bindings for operation: \(opID)")
        case .missingInput(let name):
            return .executionFailed("Missing input: \(name)")
        case .missingConstant(let id):
            return .executionFailed("Missing constant: \(id)")
        case .invalidBinding(let reason):
            return .executionFailed("Invalid binding: \(reason)")
        case .executionFailed(let reason):
            return .executionFailed(reason)
        }
    }
}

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
