// Client.swift
// MetalHLO
//
// Main entry point for compilation and buffer creation.

import Metal
import MetalHLOCore

/// The main entry point for MetalHLO operations.
///
/// `Client` manages the Metal device and provides methods for compiling
/// StableHLO MLIR programs and creating device buffers.
///
/// ## Example
/// ```swift
/// let client = try Client.create()
/// let executable = try client.compile(mlirString)
/// let buffer = try client.createBuffer([1.0, 2.0], shape: [2], elementType: .float32)
/// ```
public final class Client: @unchecked Sendable {

    // MARK: - Properties

    private let executor: MetalExecutor

    /// Shared compilation cache persisted across `compile(_:config:)` calls on
    /// this client so repeated compilations reuse compiled pipelines & executables.
    private let compilerCache = SharedCompilationCache()

    /// The underlying Metal device.
    public var device: MTLDevice {
        executor.device
    }

    /// The device name (e.g., "Apple M1 Pro").
    public var deviceName: String {
        device.name
    }

    // MARK: - Initialization

    private init(executor: MetalExecutor) {
        self.executor = executor
    }

    /// Creates a client for the default Metal device.
    ///
    /// - Throws: `MetalHLOError.noMetalDevice` if no Metal device is available.
    /// - Returns: A new `Client` instance.
    public static func create() throws -> Client {
        let executor = try MetalExecutor()
        return Client(executor: executor)
    }

    /// Creates a client for a specific Metal device.
    ///
    /// - Parameter device: The `MTLDevice` to use.
    /// - Throws: `MetalHLOError.unsupportedDevice` if the device doesn't support required features.
    /// - Returns: A new `Client` instance.
    public static func create(device: MTLDevice) throws -> Client {
        let executor = try MetalExecutor(device: device)
        return Client(executor: executor)
    }

    // MARK: - Compilation

    /// Compiles StableHLO MLIR text to an executable.
    ///
    /// This uses the default compilation path with standard optimization (O2).
    ///
    /// - Parameter mlir: The StableHLO MLIR module text.
    /// - Throws: `MetalHLOError.parseFailed` or `MetalHLOError.compilationFailed`.
    /// - Returns: A compiled `Executable` ready for execution.
    public func compile(_ mlir: String) throws -> Executable {
        let config = CompilationConfig(optimizationLevel: .O2)
        return try compile(mlir, config: config)
    }

    /// Records which of the program's results are declared f8E4M3FN, so the
    /// executable encodes them (the compiled program computes them as f32).
    private func withNarrowOutputs(_ executable: Executable, source mlir: String) -> Executable {
        guard mlir.contains("f8E4M3FN") else { return executable }
        let parser = Parser(source: mlir)
        guard (try? parser.parse()) != nil else { return executable }
        executable.narrowOutputTypes = parser.declaredNarrowOutputs.map { t in
            t == .float8E4M3FN ? .float8E4M3FN : nil
        }
        return executable
    }

    private func compileMPSGraph(_ mlir: String) throws -> Executable {
        // Parse MLIR to HLOModule
        let parser = Parser(source: mlir)
        let module: HLOModule
        do {
            module = try parser.parse()
        } catch let error as ParseError {
            let location = error.location ?? SourceLocation(line: 1, column: 1, offset: 0)
            throw MetalHLOError.parseFailed(
                line: location.line,
                column: location.column,
                message: error.description
            )
        }

        // Run pattern-based optimizer: fuses attention, softmax, GELU, layerNorm
        // before lowering to MPSGraph so the compiler sees fused custom_calls.
        // Restrict to pattern-only passes — structural transforms (TransposeMatmulFolding,
        // LayoutAssignment, SiblingFusion, HorizontalFusion) assume the integrated
        // executor and corrupt the graph for the MPSGraph backend.
        //
        // Skip optimization for large functions (>200 ops) to avoid optimizer bugs
        // that can incorrectly drop operations from complex graphs (e.g., LBM simulations
        // with scatter/gather/while patterns). The pattern fusions are designed for
        // transformer-like models and don't apply to these workloads anyway.
        let optimizedModule: HLOModule
        if module.function.operations.count > 200 {
            optimizedModule = module
        } else {
            let optimizerConfig = HLOOptimizerConfig(
                enableFusion: true,
                enableConstantFolding: false,
                enableProducerConsumerFusion: false,
                enableSiblingFusion: false,
                enableHorizontalFusion: false,
                enableLayoutAssignment: false,
                enableTransposeMatmulFolding: false,
                emitFusedCustomCalls: true
            )
            let optimizer = HLOOptimizer(config: optimizerConfig)
            let optimizedFunction = optimizer.optimize(module.function)
            // Preserve all functions (main + private helpers needed by call ops)
            var allFunctions = module.functions.filter { $0.isPrivate }
            allFunctions.insert(optimizedFunction, at: 0)
            optimizedModule = HLOModule(name: module.name, functions: allFunctions)
        }

        // Compile HLOModule to MPSGraph executable
        let compiled = try executor.compile(module: optimizedModule, source: mlir)

        return Executable(compiled: compiled, executor: executor)
    }

    /// Compiles StableHLO MLIR text with explicit compilation configuration.
    ///
    /// This method uses the full MetalHLO compiler pipeline with the specified
    /// optimization level. Higher optimization levels enable more aggressive
    /// transformations like operator fusion and algebraic simplification.
    ///
    /// When `devicePolicy` is not `.gpuOnly`, the compiler will analyze the
    /// computation graph and partition it between GPU and Apple Neural Engine
    /// for heterogeneous execution.
    ///
    /// ## Example
    /// ```swift
    /// // Aggressive optimization for production
    /// let config = CompilationConfig(optimizationLevel: .O3)
    /// let exe = try client.compile(mlir, config: config)
    ///
    /// // Heterogeneous GPU+ANE execution
    /// let hetConfig = CompilationConfig(devicePolicy: .auto)
    /// let hetExe = try client.compile(mlir, config: hetConfig)
    /// ```
    ///
    /// - Parameters:
    ///   - mlir: The StableHLO MLIR module text.
    ///   - config: Compilation configuration specifying optimization level and options.
    /// - Throws: `MetalHLOError.parseFailed` or `MetalHLOError.compilationFailed`.
    /// - Returns: A compiled `Executable` ready for execution.
    public func compile(_ mlir: String, config: CompilationConfig) throws -> Executable {
        try withNarrowOutputs(try compileConfigured(mlir, config: config), source: mlir)
    }

    private func compileConfigured(_ mlir: String, config: CompilationConfig) throws -> Executable {
        // Check if heterogeneous execution is requested
        if config.devicePolicy != .gpuOnly {
            return try compileHeterogeneous(mlir, config: config)
        }
        return try compileGPUOnly(mlir, config: config, allowConvHeterogeneous: true)
    }

    /// GPU-only compilation with fast-path routing for attention (O3 MPP
    /// FlashAttention-2 / MPSGraph SDPA) and convolutions (MPP 1×1 / small
    /// spatial / MPSGraph). `allowConvHeterogeneous` prevents recursing back
    /// into `compileHeterogeneous` when invoked as its fallback.
    private func compileGPUOnly(
        _ mlir: String,
        config: CompilationConfig,
        allowConvHeterogeneous: Bool
    ) throws -> Executable {

        // Convolution and scaled-dot-product attention run far faster on Apple's
        // MPSGraph kernels than on the codegen path. Route them to an
        // MPSGraph-backed compile; everything else uses compileGPUOnlyCodegen.
        // This routing runs ONLY for a top-level gpuOnly request —
        // compileHeterogeneous's own fall-backs call compileGPUOnlyCodegen
        // directly, so a graph whose heterogeneous compile bails out cannot bounce
        // back here and recurse (the bug that stack-overflowed on 4-D attention).
        let env = ProcessInfo.processInfo.environment

        // Control-flow ops (stablehlo.if, stablehlo.case, and data-dependent
        // stablehlo.while loops that WhileLoopUnroller cannot flatten) have no
        // runtime control flow in IntegratedExecutor's straight-line dispatch
        // loop. Route those programs to MPSGraph, which executes native control
        // flow (while counted while loops still unroll onto the fast path).
        if mlir.contains("stablehlo.if") || mlir.contains("stablehlo.case") || mlir.contains("stablehlo.while") {
            if let parsed = try? Parser(source: mlir).parse() {
                let inlined = FunctionInliner.inline(WhileLoopUnroller.unroll(FunctionInliner.inline(parsed)))
                if inlined.function.operations.contains(where: {
                    $0.kind == .ifOp || $0.kind == .caseOp || $0.kind == .whileOp
                }) {
                    return try compileMPSGraph(mlir)
                }
            }
        }

        // Attention = a (batched) dot_general feeding a softmax. `exponential`
        // identifies the softmax and distinguishes it from FFN activations
        // (ReLU = maximum, SiLU = logistic), so FFN graphs keep their codegen
        // fusion.
        // - At O3 on Apple9+ (macOS 26+ MPP), pure-forward 4D fp32 D=64 self-attention
        //   routes to our register-resident MPP TF32 FlashAttention-2 kernel on the
        //   integrated Metal path (lower host dispatch overhead + faster compute).
        // - At O0–O2 (or other shapes / when METALHLO_ATTN_MPSGRAPH=1), route to
        //   MPSGraph's native `scaledDotProductAttention`.
        let hasAttention = env["METALHLO_ATTN_MPSGRAPH"] != "0"
            && mlir.contains("stablehlo.dot_general")
            && mlir.contains("stablehlo.exponential")
        if hasAttention {
            // Only route to MPSGraph attention when the graph actually contains a
            // detected attention pattern AND fits within compileMPSGraph's pattern-
            // fusion threshold (<= 200 ops). Full training steps / large models that
            // merely contain dot_general + cross-entropy softmax belong on the
            // IntegratedExecutor codegen path (O2/O3 fusion, MPP GEMM, StaticMemoryPlanner).
            if let parsed = try? Parser(source: mlir).parse(),
               parsed.function.operations.count <= 200 {
                let fn = parsed.function
                let analyzer = Analyzer()
                let analysis = analyzer.analyze(fn)
                let attnPatterns = analysis.patterns.filter { $0.type == .attention || $0.type == .multiHeadAttention }
                if !attnPatterns.isEmpty {
                    let useO3FlashAttention: Bool = {
                        guard config.optimizationLevel == .O3,
                              env["METALHLO_ATTN_MPSGRAPH"] != "1",
                              env["METALHLO_DISABLE_MPP"] != "1",
                              env["METALHLO_EXACT_FP32"] != "1" else { return false }
                        if #available(macOS 26.0, iOS 26.0, *) {
                            guard device.supportsFamily(.apple9) else { return false }
                        } else {
                            return false
                        }
                        return attnPatterns.allSatisfy { p in
                            guard p.metadata.headDim == 64,
                                  p.operationIndices.count >= 3 else { return false }
                            let qk = fn.operations[p.operationIndices[0]]
                            let root = fn.operations[p.rootIndex]
                            return qk.resultType.elementType == .float32
                                && root.resultType.elementType == .float32
                                && root.resultType.shape.count == 4
                                && root.resultType.shape[3] == 64
                        }
                    }()
                    if useO3FlashAttention {
                        return try compileGPUOnlyCodegen(mlir, config: config)
                    }
                    return try compileMPSGraph(mlir)
                }
            }
        }

        // Pointwise 1×1 NHWC stride-1 pad-0 ungrouped fp32 convolutions lower
        // directly to our MPP cooperative-tensor GEMM on the integrated Metal
        // path (0.15ms host floor vs MPSGraph's ~0.25ms). Other spatial convs
        // route to MPSGraph (or heterogeneous GPU+ANE when profitable).
        if env["METALHLO_CONV_MPSGRAPH"] != "0", mlir.contains("stablehlo.convolution") {
            let parser = Parser(source: mlir)
            if let parsed = try? parser.parse() {
                let convOps = parsed.function.operations.filter { $0.kind == .convolution }
                let supportsMPP: Bool = {
                    if env["METALHLO_DISABLE_MPP"] == "1" { return false }
                    if #available(macOS 26.0, iOS 26.0, *) {
                        return device.supportsFamily(.apple9)
                    }
                    return false
                }()
                let allCodegenConv = !convOps.isEmpty && convOps.allSatisfy { op in
                    (supportsMPP && Self.isFastPointwise1x1Conv(op, function: parsed.function))
                    || Self.isFastSmallSpatialConv(op, function: parsed.function)
                }
                // MPSGraph's conv/pad emitter does not support interior padding
                // (used by conv_transpose2d), grouped/depthwise convs, batch groups,
                // lhs dilation, window reversal, or non-4D (1D/3D) convs — keep
                // those on the IntegratedExecutor codegen path which handles all of them.
                let hasInteriorPad = parsed.function.operations.contains { op in
                    op.kind == .pad && (op.attributes.padInterior?.contains(where: { $0 > 0 }) ?? false)
                }
                let allMPSGraphSafeConv = !hasInteriorPad && !convOps.isEmpty && convOps.allSatisfy { op in
                    op.resultType.shape.count == 4
                        && (op.attributes.featureGroupCount ?? 1) == 1
                        && (op.attributes.batchGroupCount ?? 1) == 1
                        && (op.attributes.lhsDilation ?? [1, 1]).allSatisfy { $0 == 1 }
                        && !(op.attributes.windowReversal ?? []).contains(true)
                }
                if allCodegenConv || !allMPSGraphSafeConv {
                    return try compileGPUOnlyCodegen(mlir, config: config)
                }
                if !allowConvHeterogeneous {
                    return try compileMPSGraph(mlir)
                }
                // Check if the heterogeneous partitioner actually splits work onto ANE;
                // if all ops land in a single GPU partition, compile directly to MPSGraph
                // to skip HeterogeneousExecutor's per-call dictionary & lock overhead.
                let plan = GPUANEPartitioner().partition(parsed.function)
                if plan.partitions.count == 1 && plan.partitions[0].device == .gpu {
                    return try compileMPSGraph(mlir)
                }
            }
            if !allowConvHeterogeneous {
                return try compileMPSGraph(mlir)
            }
            var hetConfig = config
            hetConfig.devicePolicy = .auto
            return try compileHeterogeneous(mlir, config: hetConfig)
        }

        return try compileGPUOnlyCodegen(mlir, config: config)
    }

    /// Returns true if `op` is a 1×1 NHWC stride-1 pad-0 ungrouped fp32 conv2d
    /// that maps directly to `CodeGenerator.generatePointwise1x1ConvMPPSource`.
    private static func isFastPointwise1x1Conv(_ op: HLOOperation, function: HLOFunction) -> Bool {
        guard op.kind == .convolution,
              op.operands.count >= 2,
              op.resultType.elementType == .float32,
              op.resultType.shape.count == 4 else { return false }
        func shapeOf(_ tid: TensorID) -> [Int]? {
            if let def = function.operations.first(where: { $0.result == tid }) {
                return def.resultType.shape
            }
            return function.inputs.first(where: { $0.name == tid })?.type.shape
        }
        guard let inShape = shapeOf(op.operands[0]),
              let wShape = shapeOf(op.operands[1]),
              inShape.count == 4, wShape.count == 4 else { return false }
        let dn = op.attributes.convolutionDimensionNumbers
        let inBatch = dn?.inputBatchDimension ?? 0
        let inFeat = dn?.inputFeatureDimension ?? 3
        let inSpat = dn?.inputSpatialDimensions ?? [1, 2]
        let kInFeat = dn?.kernelInputFeatureDimension ?? 2
        let kOutFeat = dn?.kernelOutputFeatureDimension ?? 3
        let kSpat = dn?.kernelSpatialDimensions ?? [0, 1]
        let outBatch = dn?.outputBatchDimension ?? 0
        let outFeat = dn?.outputFeatureDimension ?? 3
        let outSpat = dn?.outputSpatialDimensions ?? [1, 2]
        let strides = op.attributes.windowStrides ?? [1, 1]
        let padding = op.attributes.convPadding ?? [[0, 0], [0, 0]]
        let rhsDil = op.attributes.rhsDilation ?? [1, 1]
        let lhsDil = op.attributes.lhsDilation ?? [1, 1]
        let fgc = op.attributes.featureGroupCount ?? 1
        let bgc = op.attributes.batchGroupCount ?? 1
        guard strides == [1, 1], padding == [[0, 0], [0, 0]],
              rhsDil == [1, 1], lhsDil == [1, 1],
              fgc == 1, bgc == 1 else { return false }
        let isNHWC = inBatch == 0 && inSpat == [1, 2] && inFeat == 3
            && kSpat == [0, 1] && kInFeat == 2 && kOutFeat == 3
            && outBatch == 0 && outSpat == [1, 2] && outFeat == 3
            && wShape[0] == 1 && wShape[1] == 1
        let isNCHW = inBatch == 0 && inFeat == 1 && inSpat == [2, 3]
            && kOutFeat == 0 && kInFeat == 1 && kSpat == [2, 3]
            && outBatch == 0 && outFeat == 1 && outSpat == [2, 3]
            && inShape[0] == 1 && wShape[2] == 1 && wShape[3] == 1
        if isNHWC {
            let M = op.resultType.shape[0] * op.resultType.shape[1] * op.resultType.shape[2]
            let K = inShape[3]
            let N = op.resultType.shape[3]
            return M >= 32 && K >= 16 && K % 16 == 0 && N >= 16
        }
        if isNCHW {
            let M = op.resultType.shape[1]
            let K = inShape[1]
            let N = op.resultType.shape[2] * op.resultType.shape[3]
            return M >= 16 && K >= 16 && K % 16 == 0 && N >= 32
        }
        return false
    }

    /// Returns true if `op` is a small batch=1 NHWC fp32 spatial conv2d
    /// (<= 150M MACs, `Cout >= 64 && Cout % 8 == 0`) where our custom Metal
    /// implicit-GEMM simdgroup_float8x8 kernel beats MPSGraph's host dispatch floor.
    private static func isFastSmallSpatialConv(_ op: HLOOperation, function: HLOFunction) -> Bool {
        guard op.kind == .convolution,
              op.operands.count >= 2,
              op.resultType.elementType == .float32,
              op.resultType.shape.count == 4,
              op.resultType.shape[0] == 1 else { return false }
        func shapeOf(_ tid: TensorID) -> [Int]? {
            if let def = function.operations.first(where: { $0.result == tid }) {
                return def.resultType.shape
            }
            return function.inputs.first(where: { $0.name == tid })?.type.shape
        }
        guard let inShape = shapeOf(op.operands[0]),
              let wShape = shapeOf(op.operands[1]),
              inShape.count == 4, wShape.count == 4 else { return false }
        let dn = op.attributes.convolutionDimensionNumbers
        let inBatch = dn?.inputBatchDimension ?? 0
        let inFeat = dn?.inputFeatureDimension ?? 3
        let inSpat = dn?.inputSpatialDimensions ?? [1, 2]
        let kInFeat = dn?.kernelInputFeatureDimension ?? 2
        let kOutFeat = dn?.kernelOutputFeatureDimension ?? 3
        let kSpat = dn?.kernelSpatialDimensions ?? [0, 1]
        let outBatch = dn?.outputBatchDimension ?? 0
        let outFeat = dn?.outputFeatureDimension ?? 3
        let outSpat = dn?.outputSpatialDimensions ?? [1, 2]
        guard inBatch == 0, inSpat == [1, 2], inFeat == 3,
              kSpat == [0, 1], kInFeat == 2, kOutFeat == 3,
              outBatch == 0, outSpat == [1, 2], outFeat == 3 else { return false }
        let fgc = op.attributes.featureGroupCount ?? 1
        let bgc = op.attributes.batchGroupCount ?? 1
        let lhsDil = op.attributes.lhsDilation ?? [1, 1]
        guard fgc == 1, bgc == 1, lhsDil == [1, 1] else { return false }
        let M = op.resultType.shape[0] * op.resultType.shape[1] * op.resultType.shape[2]
        let K = wShape[0] * wShape[1] * inShape[3]
        let N = op.resultType.shape[3]
        guard M >= 32, K >= 1, N >= 64, N % 8 == 0 else { return false }
        let macs = M * K * N
        return macs <= 500_000_000
    }

    /// The pure-codegen (Metal kernel) compile path. Separated from
    /// `compile(_:config:)` so compileHeterogeneous's fall-backs can reach it
    /// WITHOUT re-running the conv/attention → MPSGraph routing — otherwise a
    /// graph that routes to heterogeneous and then falls back would re-route and
    /// recurse until the stack overflows (SIGBUS).
    private func compileGPUOnlyCodegen(_ mlir: String, config: CompilationConfig) throws -> Executable {
        let optLevel = config.optimizationLevel

        // Map optimization level to appropriate pass set if user hasn't specified
        let effectiveEnabledPasses: Set<String>?
        if let userPasses = config.enabledPasses {
            // User explicitly specified passes, use those
            effectiveEnabledPasses = userPasses
        } else {
            // Map optimization level to pass set
            switch optLevel {
            case .O0:
                effectiveEnabledPasses = Set()  // No passes
            case .O1:
                effectiveEnabledPasses = OptimizationPass.basicPasses
            case .O2:
                effectiveEnabledPasses = OptimizationPass.standardPasses
            case .O3:
                effectiveEnabledPasses = OptimizationPass.aggressivePasses
            }
        }

        // Convert public config to internal compiler config
        let passManagerConfig = PassManager.Config(
            enabledPasses: effectiveEnabledPasses,
            disabledPasses: config.disabledPasses
        )

        let compilerConfig = MetalHLOCompiler.Config(
            optimizationLevel: optLevel.toCompilerLevel(),
            enableCaching: config.enableCaching,
            generateDebugInfo: config.generateDebugInfo,
            passManagerConfig: passManagerConfig
        )

        // Create compiler sharing this client's persistent pipeline & executable cache
        let compiler = MetalHLOCompiler(
            device: device,
            config: compilerConfig,
            sharedCache: compilerCache
        )

        // Compile through the full optimization pipeline
        let compiled: CompiledExecutable
        do {
            compiled = try compiler.compile(mlir)
        } catch let error as MetalCompilationError {
            throw Self.convertCompilationError(error)
        }

        // Create integrated executor sharing this client's MTLCommandQueue
        let integratedExecutor: IntegratedExecutor
        do {
            integratedExecutor = try IntegratedExecutor(
                device: device,
                commandQueue: executor.commandQueue,
                executable: compiled
            )
        } catch let error as IntegratedExecutorError {
            throw Self.convertExecutorError(error)
        }

        return Executable(compiled: compiled, executor: integratedExecutor)
    }

    // MARK: - Heterogeneous Compilation

    /// Compiles with GPU+ANE heterogeneous execution.
    private func compileHeterogeneous(_ mlir: String, config: CompilationConfig) throws -> Executable {
        // Parse MLIR to get the HLO function
        let parser = Parser(source: mlir)
        let parsedModule: HLOModule
        do {
            parsedModule = try parser.parse()
        } catch let error as ParseError {
            let location = error.location ?? SourceLocation(line: 1, column: 1, offset: 0)
            throw MetalHLOError.parseFailed(
                line: location.line,
                column: location.column,
                message: error.description
            )
        }

        // Flatten any func.call into the entry function. The heterogeneous
        // executor runs a single function and has no cross-function call
        // support, so unresolved calls would silently produce no output (JAX
        // lowers composites like jnp.cumsum through nested private helpers).
        //
        // Some composites (jax.random.bits, jnp.searchsorted) lower through a
        // counted `while` whose body is a `func.call`. Mirror the gpuOnly fast
        // path's inline→unroll→inline sequence: a bare inline would leave the
        // `while` op (and its `%result#k` references) in the entry, which the
        // heterogeneous executor cannot run — every loop-carried result then
        // resolves to a missing input. Unrolling flattens the loop to
        // straight-line ops and the second inline flattens the body calls it
        // exposes. Each step is a no-op when its pattern is absent.
        let inlined1 = FunctionInliner.inline(parsedModule)
        let unrolled = WhileLoopUnroller.unroll(inlined1)
        let module = FunctionInliner.inline(unrolled)

        // If the entry still carries a `while`, `if`, or `case` (control flow
        // that cannot be flattened into straight-line ops), neither the
        // heterogeneous executor nor IntegratedExecutor has runtime control
        // flow — route directly to MPSGraph with native control flow.
        if module.function.operations.contains(where: {
            $0.kind == .whileOp || $0.kind == .ifOp || $0.kind == .caseOp
        }) {
            return try compileMPSGraph(mlir)
        }

        // Analyze whether heterogeneous execution is beneficial
        let analyzer = ANEAnalyzer()
        let analysis = analyzer.analyzeFunction(module.function)

        // If no ops benefit from ANE, fall back to GPU-only codegen (which runs
        // MetalHLO's full O2/O3 custom Metal & Metal 4 MPP pipeline + StaticMemoryPlanner,
        // without routing interior-padded convs/pooling to MPSGraph).
        if analysis.aneRecommendedOps.isEmpty && config.devicePolicy != .aneOnly {
            var gpuConfig = config
            gpuConfig.devicePolicy = .gpuOnly
            return try compileGPUOnlyCodegen(mlir, config: gpuConfig)
        }

        // Create heterogeneous executor
        let hetExecutor = HeterogeneousExecutor(metalExecutor: executor)
        return Executable(function: module.function, executor: hetExecutor)
    }

    // MARK: - Error Conversion

    private static func convertCompilationError(_ error: MetalCompilationError) -> MetalHLOError {
        switch error {
        case .parseError(let message):
            return .parseFailed(line: 1, column: 1, message: message)
        case .metalCompilationFailed(let kernel, let errorMsg):
            return .compilationFailed("Metal compilation failed for kernel '\(kernel)': \(errorMsg)")
        case .kernelNotFound(let name):
            return .compilationFailed("Kernel not found: \(name)")
        case .pipelineCreationFailed(let kernel, let errorMsg):
            return .compilationFailed("Pipeline creation failed for kernel '\(kernel)': \(errorMsg)")
        case .timeout:
            return .compilationFailed("Compilation timeout")
        case .invalidInput(let reason):
            return .compilationFailed("Invalid input: \(reason)")
        }
    }

    private static func convertExecutorError(_ error: IntegratedExecutorError) -> MetalHLOError {
        switch error {
        case .commandQueueCreationFailed:
            return .executionFailed("Failed to create Metal command queue")
        case .bufferAllocationFailed(let size):
            return .bufferCreationFailed("Failed to allocate buffer of size \(size) bytes")
        case .commandBufferCreationFailed:
            return .executionFailed("Failed to create command buffer")
        case .encoderCreationFailed:
            return .executionFailed("Failed to create command encoder")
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

    // MARK: - Buffer Creation

    /// Creates a buffer from Float data (optimized fast path).
    ///
    /// This method bypasses type conversion and directly copies the bytes,
    /// providing ~100x faster buffer creation for large arrays.
    ///
    /// - Parameters:
    ///   - data: The Float data array.
    ///   - shape: The tensor shape.
    /// - Returns: A device buffer containing the data.
    public func createBuffer(
        _ data: [Float],
        shape: [Int]
    ) -> Buffer {
        let storage = executor.createBufferStorage(data, shape: shape)
        return Buffer(storage: storage)
    }

    /// Creates a buffer from Int32 data (optimized fast path).
    public func createBuffer(
        _ data: [Int32],
        shape: [Int]
    ) -> Buffer {
        let storage = executor.createBufferStorage(data, shape: shape)
        return Buffer(storage: storage)
    }

    /// Creates a buffer from Int64 data (optimized fast path).
    public func createBuffer(
        _ data: [Int64],
        shape: [Int]
    ) -> Buffer {
        let storage = executor.createBufferStorage(data, shape: shape)
        return Buffer(storage: storage)
    }

    /// Creates a buffer from host data (generic path with type conversion).
    ///
    /// - Parameters:
    ///   - data: The host data array.
    ///   - shape: The tensor shape.
    ///   - elementType: The element type.
    /// - Throws: `MetalHLOError.bufferCreationFailed` on failure.
    /// - Returns: A device buffer containing the data.
    public func createBuffer<T: Numeric>(
        _ data: [T],
        shape: [Int],
        elementType: ElementType
    ) throws -> Buffer {
        let coreElementType = elementType.toCoreType()
        let storage = try executor.createBufferStorage(data, shape: shape, elementType: coreElementType)
        return Buffer(storage: storage)
    }

    /// Creates a buffer from raw bytes.
    ///
    /// - Parameters:
    ///   - data: The raw byte data.
    ///   - shape: The tensor shape.
    ///   - elementType: The element type.
    /// - Throws: `MetalHLOError.bufferCreationFailed` on failure.
    /// - Returns: A device buffer containing the data.
    public func createBuffer(
        bytes data: Data,
        shape: [Int],
        elementType: ElementType
    ) throws -> Buffer {
        let coreElementType = elementType.toCoreType()
        let storage = try executor.createBufferStorage(bytes: data, shape: shape, elementType: coreElementType)
        return Buffer(storage: storage)
    }

    /// Creates a buffer directly from a raw pointer without an intermediate `Data` copy.
    public func createBuffer(
        rawPointer: UnsafeRawPointer,
        byteCount: Int,
        shape: [Int],
        elementType: ElementType
    ) throws -> Buffer {
        let coreElementType = elementType.toCoreType()
        let storage = try executor.createBufferStorage(
            rawPointer: rawPointer,
            byteCount: byteCount,
            shape: shape,
            elementType: coreElementType
        )
        return Buffer(storage: storage)
    }

    /// Creates an uninitialized buffer.
    ///
    /// - Parameters:
    ///   - shape: The tensor shape.
    ///   - elementType: The element type.
    /// - Throws: `MetalHLOError.bufferCreationFailed` on failure.
    /// - Returns: An uninitialized device buffer.
    public func createBuffer(
        shape: [Int],
        elementType: ElementType
    ) throws -> Buffer {
        let coreElementType = elementType.toCoreType()
        let storage = try executor.createBufferStorage(shape: shape, elementType: coreElementType)
        return Buffer(storage: storage)
    }

    /// Creates a float32 buffer and fills it in-place via a closure.
    /// This avoids allocating an intermediate Swift array, which is critical
    /// for large tensors where a temporary copy would double memory usage.
    public func createBufferDirect(
        shape: [Int],
        fill: (UnsafeMutableRawBufferPointer) -> Void
    ) throws -> Buffer {
        let largeTensor = try LargeTensorStorage(device: device, shape: shape, elementType: .float32)
        largeTensor.withUnsafeMutableBytes { ptr in
            fill(ptr)
        }
        let storage = BufferStorage(largeTensor: largeTensor, device: device)
        return Buffer(storage: storage)
    }
}
