// MetalHLOCompiler.swift
// MetalHLOCore
//
// Main compiler class that orchestrates the complete compilation pipeline.

import Foundation
import Metal

// MARK: - MetalHLO Compiler

/// The main compiler for MetalHLO.
///
/// `MetalHLOCompiler` orchestrates the complete compilation pipeline:
/// 1. Parse StableHLO MLIR
/// 2. Analyze the IR (shapes, dependencies, lifetimes, patterns)
/// 3. Optimize (simplification, canonicalization, fusion)
/// 4. Plan memory layout
/// 5. Generate Metal kernels
/// 6. Compile to pipeline states
/// 7. Package into executable
///
/// Example:
/// ```swift
/// let device = MTLCreateSystemDefaultDevice()!
/// let compiler = MetalHLOCompiler(device: device)
///
/// let mlir = """
/// module {
///   func.func @forward(%x: tensor<1x512x768xf32>) -> tensor<1x512x768xf32> {
///     %0 = stablehlo.tanh %x : tensor<1x512x768xf32>
///     return %0
///   }
/// }
/// """
///
/// let executable = try compiler.compile(mlir)
/// let executor = IntegratedExecutor(device: device, executable: executable)
/// let outputs = try executor.execute(inputs: ["x": inputBuffer])
/// ```
public final class MetalHLOCompiler: @unchecked Sendable {

    // MARK: - Properties

    /// Metal device for compilation.
    public let device: MTLDevice

    /// Compilation configuration.
    public let config: Config

    /// Compilation cache (may be shared across compiler instances owned by a `Client`).
    private let cache: SharedCompilationCache

    /// Analyzer for computing analysis results.
    private let analyzer: Analyzer

    /// Pass manager for optimization.
    private let passManager: PassManager

    /// Memory planner.
    private let memoryPlanner: StaticMemoryPlanner

    /// Code generator.
    private let codeGenerator: CodeGenerator

    // MARK: - Configuration

    /// Configuration for the compiler.
    public struct Config: Sendable {
        /// Optimization level.
        public var optimizationLevel: OptimizationLevel

        /// Whether to enable caching.
        public var enableCaching: Bool

        /// Cache directory path.
        public var cacheDirectory: String?

        /// Whether to generate debug info.
        public var generateDebugInfo: Bool

        /// Maximum compilation timeout in seconds.
        public var timeoutSeconds: Double

        /// Pass manager configuration.
        public var passManagerConfig: PassManager.Config

        /// Code generator configuration.
        public var codeGeneratorConfig: CodeGenerator.Config

        /// Memory planner configuration.
        public var memoryPlannerConfig: StaticMemoryPlanner.Config

        public enum OptimizationLevel: Int, Sendable {
            case O0 = 0  // No optimization
            case O1 = 1  // Basic optimization
            case O2 = 2  // Standard optimization (default)
            case O3 = 3  // Aggressive optimization
        }

        public init(
            optimizationLevel: OptimizationLevel = .O2,
            enableCaching: Bool = true,
            cacheDirectory: String? = nil,
            generateDebugInfo: Bool = false,
            timeoutSeconds: Double = 60.0,
            passManagerConfig: PassManager.Config = .default,
            codeGeneratorConfig: CodeGenerator.Config = .default,
            memoryPlannerConfig: StaticMemoryPlanner.Config = .init()
        ) {
            self.optimizationLevel = optimizationLevel
            self.enableCaching = enableCaching
            self.cacheDirectory = cacheDirectory
            self.generateDebugInfo = generateDebugInfo
            self.timeoutSeconds = timeoutSeconds
            self.passManagerConfig = passManagerConfig
            self.codeGeneratorConfig = codeGeneratorConfig
            self.memoryPlannerConfig = memoryPlannerConfig
        }

        public static let `default` = Config()

        public static let debug = Config(
            optimizationLevel: .O0,
            generateDebugInfo: true,
            passManagerConfig: .debug
        )

        public static let release = Config(
            optimizationLevel: .O3,
            enableCaching: true
        )
    }

    // MARK: - Initialization

    /// Creates a new compiler.
    public init(
        device: MTLDevice,
        config: Config = .default,
        sharedCache: SharedCompilationCache? = nil
    ) {
        self.device = device
        self.config = config
        self.cache = sharedCache ?? SharedCompilationCache()
        self.analyzer = Analyzer()
        self.passManager = PassManager(config: config.passManagerConfig)
        var plannerConfig = config.memoryPlannerConfig
        if ProcessInfo.processInfo.environment["METALHLO_DIRECT_OUTPUTS"] != "0" {
            plannerConfig.excludeDirectOutputs = true
        }
        self.memoryPlanner = StaticMemoryPlanner(config: plannerConfig)
        self.codeGenerator = CodeGenerator(device: device, config: config.codeGeneratorConfig)
    }

    // MARK: - Compilation

    /// Compiles StableHLO MLIR to a compiled executable.
    ///
    /// - Parameter mlir: StableHLO MLIR source code.
    /// - Returns: A compiled executable ready for execution.
    /// - Throws: `CompilationError` if compilation fails.
    /// Builds a collision-free cache key capturing the MLIR source and all
    /// compilation settings that affect the generated executable.
    private func executableCacheKey(for mlir: String) -> String {
        let enabled = config.passManagerConfig.enabledPasses?.sorted().joined(separator: ",") ?? "<default>"
        let disabled = config.passManagerConfig.disabledPasses.sorted().joined(separator: ",")
        let env = ProcessInfo.processInfo.environment
        let envFlags = [
            env["METALHLO_DIRECT_OUTPUTS"] ?? "",
            env["METALHLO_FUSE_LAYERNORM"] ?? "",
            env["METALHLO_FUSE_SOFTMAX"] ?? "",
            env["METALHLO_FUSE_MATMUL_EPILOGUE"] ?? "",
            env["METALHLO_FUSE_REDUCE"] ?? "",
            env["METALHLO_FUSE_BATCHNORM"] ?? "",
            env["METALHLO_FUSE_STRICT"] ?? "",
            env["METALHLO_FUSE_SELECT"] ?? "",
            env["METALHLO_NO_REUSE"] ?? "",
        ].joined(separator: "|")
        return "\(config.optimizationLevel.rawValue)\0\(enabled)\0\(disabled)\0\(config.codeGeneratorConfig.fastMath)\0\(envFlags)\0\(mlir)"
    }

    public func compile(_ mlir: String) throws -> CompiledExecutable {
        // Check cache first
        let execKey = config.enableCaching ? executableCacheKey(for: mlir) : ""
        if config.enableCaching, let cached = cache.getCachedExecutable(key: execKey) {
            return cached
        }

        // ═══════════════════════════════════════════════════════════════
        // STAGE 1: PARSE
        // ═══════════════════════════════════════════════════════════════
        // STAGE 1.1: INLINE CALLS
        // The fast path compiles a single function and has no cross-function
        // call support, so flatten any func.call into the entry function. JAX
        // lowers composites like jnp.cumsum through private helper functions
        // (main -> call @cumsum -> call @cumsum_0); without inlining these the
        // calls produce no output. No-op when the entry has no calls.
        let parsedModule = try parseFullModule(mlir)
        // STAGE 1.05: INLINE → UNROLL COUNTED WHILE LOOPS → INLINE.
        // The fast path has no runtime control flow. JAX lowers some composites
        // (notably jax.random's threefry2x32 block) through a private helper
        // that wraps a `while` with a static trip count around a nested
        // func.call. Three steps flatten this for the fast path:
        //   1. inline the helper so the entry contains the while op;
        //   2. unroll the counted loop, hoisting its body (incl. the nested
        //      func.call) to the entry as straight-line ops;
        //   3. inline again to flatten the now-top-level body calls.
        // Each step is a no-op when its pattern is absent (no calls / no while
        // loops), so non-RNG programs pay nothing. Non-counted loops are left
        // untouched for the MPSGraph path.
        let inlined1 = FunctionInliner.inline(parsedModule)
        let unrolled = WhileLoopUnroller.unroll(inlined1)
        let parsed = FunctionInliner.inline(unrolled).function

        // ═══════════════════════════════════════════════════════════════
        // STAGE 1.5: TF32 MATMUL TRANSFORM (env-gated, no-op if disabled)
        // Wraps fp32 dot/dot_general with convert ops so matmul runs at fp16.
        // Inserted before optimize/analyze so downstream stages see the
        // transformed graph; the parameterized simdgroup matmul kernel in
        // CodeGenerator then emits a fp16 (simdgroup_half8x8) variant.
        // ═══════════════════════════════════════════════════════════════
        // On Apple9-class devices (M3+) running macOS 26+, we can fuse the
        // trailing fp16→fp32 convert into the matmul itself by emitting the
        // dot directly at fp32 (mixed-precision: fp16 inputs, fp32 output).
        // The codegen then picks the MPP `half × half → float` kernel which
        // does the cast in-register, saving one device-memory round-trip per
        // matmul. The fusion gate must match the codegen's MPP eligibility
        // gate exactly so that mixed-precision dots only appear when the MPP
        // kernel is the one that handles them.
        let supportsFusion: Bool
        if #available(macOS 26.0, iOS 26.0, *) {
            supportsFusion = device.supportsFamily(.apple9)
                && ProcessInfo.processInfo.environment["METALHLO_DISABLE_MPP"] != "1"
        } else {
            supportsFusion = false
        }
        // TF32 transform: wrap fp32 dot ops with fp16 convert + fp32 output
        // ONLY if the resulting matmul will go through Apple's `matmul2d`
        // (which can fuse the output convert in-register on the matrix
        // coprocessor). With the new Steel fp32 path, fp32 matmuls don't
        // go through `matmul2d` at all — so the fusion gate has to remain
        // false for fp32. Half / bfloat large enough for the MPP tile
        // gates still get the fusion.
        let mppGate: @Sendable (Int, Int, Int, Int) -> Bool = { M, N, K, batchSize in
            guard supportsFusion else { return false }
            let tg128 = (M / 128) * (N / 128) * batchSize
            let tg64  = (M / 64)  * (N / 64)  * batchSize
            let use128 = M % 128 == 0 && N % 128 == 0 && tg128 >= 128
            let use64  = M % 64  == 0 && N % 64  == 0 && tg64  >= 16 && !use128
            return use128 || use64
        }

        let tf32Module = applyTF32MatmulTransformIfEnabled(parsed, fuseOutputConvert: mppGate)

        // Split large global reductions into two cooperating reduce stages so
        // they fill the GPU instead of running in a single threadgroup.
        let module = applyReductionSplitIfEnabled(tf32Module)

        // ═══════════════════════════════════════════════════════════════
        // STAGE 2: ANALYZE
        // ═══════════════════════════════════════════════════════════════
        let analysis = analyzer.analyze(module)

        // ═══════════════════════════════════════════════════════════════
        // STAGE 3: OPTIMIZE
        // ═══════════════════════════════════════════════════════════════
        let optimized = optimize(module, analysis: analysis)
        if let dumpPath = ProcessInfo.processInfo.environment["METALHLO_DUMP_OPTIMIZED"] {
            // Diagnostic: dump the optimized fused-op IR (post-passes, pre-codegen)
            // so traces can be diffed across programs to locate where two
            // related programs diverge in their build sequence.
            let header = "// optimized IR — \(optimized.operations.count) fused ops\n"
            var body = ""
            for op in optimized.operations {
                let outs = op.outputs.map { $0.id }.joined(separator: ",")
                let ins = op.inputs.joined(separator: ",")
                body += "\(outs) = \(op.type) inputs=[\(ins)]\n"
            }
            let path = "\(dumpPath)/optimized_\(optimized.operations.count)_\(ProcessInfo.processInfo.systemUptime).txt"
            try? (header + body).write(toFile: path, atomically: true, encoding: .utf8)
        }

        // ═══════════════════════════════════════════════════════════════
        // STAGE 4: PLAN MEMORY
        // ═══════════════════════════════════════════════════════════════
        let memoryPlan = planMemory(optimized)

        // ═══════════════════════════════════════════════════════════════
        // STAGE 5: GENERATE KERNELS (with view detection)
        // ═══════════════════════════════════════════════════════════════
        let codeGenResult = codeGenerator.generateWithViews(module: optimized, memoryPlan: memoryPlan)

        // ═══════════════════════════════════════════════════════════════
        // STAGE 6: COMPILE METAL
        // ═══════════════════════════════════════════════════════════════
        let pipelines = try compileKernels(codeGenResult.kernelSpecs)

        // ═══════════════════════════════════════════════════════════════
        // STAGE 7: PACKAGE
        // ═══════════════════════════════════════════════════════════════
        let executable = packageExecutable(
            pipelines: pipelines,
            kernelSpecs: codeGenResult.kernelSpecs,
            memoryPlan: memoryPlan,
            optimized: optimized,
            viewMappings: codeGenResult.viewMappings
        )

        // Cache the result
        if config.enableCaching {
            cache.cacheExecutable(key: execKey, executable: executable)
        }

        return executable
    }

    /// Compiles an HLO function directly (for testing).
    public func compile(function: HLOFunction) throws -> CompiledExecutable {
        let analysis = analyzer.analyze(function)
        let optimized = optimize(function, analysis: analysis)
        let memoryPlan = planMemory(optimized)
        let codeGenResult = codeGenerator.generateWithViews(module: optimized, memoryPlan: memoryPlan)
        let pipelines = try compileKernels(codeGenResult.kernelSpecs)

        return packageExecutable(
            pipelines: pipelines,
            kernelSpecs: codeGenResult.kernelSpecs,
            memoryPlan: memoryPlan,
            optimized: optimized,
            viewMappings: codeGenResult.viewMappings
        )
    }

    // MARK: - Pipeline Stages

    /// Parses MLIR to an HLO function.
    private func parseModule(_ mlir: String) throws -> HLOFunction {
        let parser = Parser(source: mlir)
        do {
            let module = try parser.parse()
            return module.function
        } catch {
            throw MetalCompilationError.parseError(error.localizedDescription)
        }
    }

    /// Parses MLIR to the full module (entry + private helper functions),
    /// preserving call targets needed for inlining.
    private func parseFullModule(_ mlir: String) throws -> HLOModule {
        let parser = Parser(source: mlir)
        do {
            return try parser.parse()
        } catch {
            throw MetalCompilationError.parseError(error.localizedDescription)
        }
    }

    /// Optimizes the function based on optimization level.
    ///
    /// Pass selection is controlled by the PassManager configuration set in Client.swift:
    /// - O0: No passes (enabledPasses = empty set)
    /// - O1: Basic passes (constant-folding, algebraic-simplifier, dead-code-elimination)
    /// - O2: Standard passes (basic + CSE, canonicalizers, producer-consumer fusion)
    /// - O3: All passes with multiple iterations
    private func optimize(_ function: HLOFunction, analysis: AnalysisResults) -> OptimizedModule {
        switch config.optimizationLevel {
        case .O0:
            // No optimization - just convert to module
            return OptimizedModule.from(function)

        case .O1, .O2:
            // Run configured passes (controlled by PassManager.Config.enabledPasses)
            return passManager.runAllPasses(module: function, analysis: analysis)

        case .O3:
            // Aggressive optimization: all passes including pattern fusion,
            // cross-layer fusion, layout optimization, and scheduling.
            // Single pass — iterating corrupts fused ops during reconstruction.
            return passManager.runAllPasses(module: function, analysis: analysis)
        }
    }

    /// Plans memory layout.
    private func planMemory(_ module: OptimizedModule) -> MemoryPlan {
        // Convert OptimizedModule to HLOFunction for memory planning
        let function = reconstructFunction(from: module)
        return memoryPlanner.plan(function)
    }

    /// Compiles kernel specs to Metal pipeline states.
    private func compileKernels(_ specs: [OpID: KernelSpec]) throws -> [OpID: MTLComputePipelineState] {
        var pipelines: [OpID: MTLComputePipelineState] = [:]

        for (opID, spec) in specs {
            let pipeline = try compileKernel(spec)
            pipelines[opID] = pipeline
        }

        return pipelines
    }

    /// Compiles a single kernel to a pipeline state.
    private func compileKernel(_ spec: KernelSpec) throws -> MTLComputePipelineState {
        let isSteel = spec.metalSource.contains("Faithful port of mlx::steel::BlockMMA")
        let isNAX = spec.metalSource.contains("NAX_GEMM_KERNEL")
        // Pure arithmetic fused elementwise chains without transcendentals or
        // divides are memory-bandwidth bound; disabling fastMath prevents FP
        // reassociation (e.g. `(val * groupScale) * tableScale` in NVFP4
        // dequantization) with zero throughput impact.
        let isExactArithmeticChain = spec.metalSource.contains("METALHLO_EXACT_ARITHMETIC")
        // MLX compiles NAX cooperative-tensor GEMMs with -fno-fast-math; match
        // that default (allow opt-in with METALHLO_NAX_FASTMATH=1).
        let naxFastMath = ProcessInfo.processInfo.environment["METALHLO_NAX_FASTMATH"] == "1"
        let fastMath = isNAX ? naxFastMath : (isExactArithmeticChain ? false : (config.codeGeneratorConfig.fastMath || isSteel))
        let useMetal4 = spec.metalSource.contains("<MetalPerformancePrimitives/") || isSteel || isNAX
        let pipelineKey = "\(spec.entryPoint)\0\(fastMath)\0\(useMetal4)\0\(spec.sharedMemorySize > 0)\0\(spec.metalSource)"

        // Check kernel cache (shared across compilations on the same Client)
        if config.enableCaching, let cached = cache.getCachedPipeline(key: pipelineKey) {
            return cached
        }

        // Serialize Metal compilation to prevent concurrent access crashes
        metalExecutionSemaphore.wait()
        defer { metalExecutionSemaphore.signal() }

        // Double-check cache after acquiring semaphore
        if config.enableCaching, let cached = cache.getCachedPipeline(key: pipelineKey) {
            return cached
        }

        // Compile Metal source
        let compileOptions = MTLCompileOptions()
        compileOptions.fastMathEnabled = fastMath

        // Kernels that include MetalPerformancePrimitives need Metal language
        // 4.0 (the matmul2d / cooperative_tensor APIs are gated on
        // __HAVE_TENSOR__, which the metalfe driver sets only for -std=metal4+).
        // The Steel-style matmul also benefits from Metal 4.0 + fast-math:
        // the matrix-coprocessor lowering of `simdgroup_multiply_accumulate`
        // on Apple9-class GPUs requires the newer language; fast-math lets
        // the compiler reassociate the FMA chain inside the inner kk loop.
        // Use the include line as a sentinel so other kernels keep the default.
        if useMetal4 {
            if #available(macOS 26.0, iOS 26.0, *) {
                compileOptions.languageVersion = .version4_0
            }
        }

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: spec.metalSource, options: compileOptions)
        } catch {
            throw MetalCompilationError.metalCompilationFailed(
                kernel: spec.entryPoint,
                error: error.localizedDescription
            )
        }

        // Get kernel function
        guard let function = library.makeFunction(name: spec.entryPoint) else {
            throw MetalCompilationError.kernelNotFound(spec.entryPoint)
        }

        // Create pipeline state
        let pipelineDescriptor = MTLComputePipelineDescriptor()
        pipelineDescriptor.computeFunction = function
        // Include shape info in the matmul label so the per-op profiler
        // (`METALHLO_PROFILE_PER_OP=1`) can break down matmul time by
        // shape. Two matmul ops with identical M/N/K/batch share a label
        // and aggregate; different shapes show up separately.
        if spec.entryPoint == "kernel_matmul",
           let aShape = spec.inputShapes.first,
           let bShape = spec.inputShapes.dropFirst().first,
           let outShape = spec.outputShapes.first {
            pipelineDescriptor.label = "kernel_matmul|A=\(aShape)|B=\(bShape)|C=\(outShape)"
        } else {
            pipelineDescriptor.label = spec.entryPoint
        }

        if spec.sharedMemorySize > 0 || isNAX {
            pipelineDescriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        }

        let pipeline: MTLComputePipelineState
        do {
            pipeline = try device.makeComputePipelineState(
                descriptor: pipelineDescriptor,
                options: [],
                reflection: nil
            )
        } catch {
            throw MetalCompilationError.pipelineCreationFailed(
                kernel: spec.entryPoint,
                error: error.localizedDescription
            )
        }

        // Cache the pipeline
        if config.enableCaching {
            cache.cachePipeline(key: pipelineKey, pipeline: pipeline)
        }

        return pipeline
    }

    /// Packages everything into a compiled executable.
    private func packageExecutable(
        pipelines: [OpID: MTLComputePipelineState],
        kernelSpecs: [OpID: KernelSpec],
        memoryPlan: MemoryPlan,
        optimized: OptimizedModule,
        viewMappings: [TensorID: StridedTensorView] = [:]
    ) -> CompiledExecutable {
        // Build dispatch configs and shared memory sizes
        var dispatches: [OpID: DispatchConfig] = [:]
        var bindings: [OpID: [BufferBinding]] = [:]
        var sharedMemorySizes: [OpID: Int] = [:]
        var threadgroupBufferCounts: [OpID: Int] = [:]

        for (opID, spec) in kernelSpecs {
            dispatches[opID] = spec.dispatch
            bindings[opID] = spec.bindings
            if spec.sharedMemorySize > 0 {
                sharedMemorySizes[opID] = spec.sharedMemorySize
                threadgroupBufferCounts[opID] = spec.threadgroupBufferCount
            }
        }

        // Build input/output specs (preserving order from optimized module)
        var inputSpecs: [String: TensorSpec] = [:]
        let inputOrder = optimized.inputs.map { $0.name }
        for input in optimized.inputs {
            inputSpecs[input.name] = TensorSpec(from: input)
        }

        var outputSpecs: [String: TensorSpec] = [:]
        let outputOrder = optimized.outputs
        for outputID in optimized.outputs {
            if let info = optimized.tensors[outputID] {
                outputSpecs[outputID] = TensorSpec(from: info)
            }
        }

        // Create Metal buffers for constants
        let constantBuffers = createConstantBuffers(optimized.constants, tensors: optimized.tensors)

        return CompiledExecutable(
            pipelines: pipelines,
            dispatches: dispatches,
            bindings: bindings,
            sharedMemorySizes: sharedMemorySizes,
            threadgroupBufferCounts: threadgroupBufferCounts,
            memoryPlan: memoryPlan,
            inputSpecs: inputSpecs,
            inputOrder: inputOrder,
            outputSpecs: outputSpecs,
            outputOrder: outputOrder,
            constantBuffers: constantBuffers,
            viewMappings: viewMappings
        )
    }

    /// Creates Metal buffers for constant values.
    private func createConstantBuffers(
        _ constants: [TensorID: ConstantValue],
        tensors: [TensorID: TensorInfo]
    ) -> [String: MTLBuffer] {
        var buffers: [String: MTLBuffer] = [:]

        for (tensorID, constantValue) in constants {
            guard let tensorInfo = tensors[tensorID] else { continue }

            let byteSize = tensorInfo.byteSize
            guard byteSize > 0 else { continue }

            // Serialize constant value to bytes
            let data = serializeConstant(constantValue, tensorInfo: tensorInfo)

            // Create Metal buffer
            if let buffer = device.makeBuffer(bytes: data, length: data.count, options: .storageModeShared) {
                buffer.label = "constant_\(tensorID)"
                buffers[tensorID] = buffer
            }
        }

        return buffers
    }

    /// Serializes a constant value to raw bytes.
    private func serializeConstant(_ value: ConstantValue, tensorInfo: TensorInfo) -> [UInt8] {
        let elementCount = tensorInfo.shape.isEmpty ? 1 : tensorInfo.shape.reduce(1, *)
        let elementSize = tensorInfo.elementType.byteSize

        switch value {
        case .scalar(let doubleValue):
            // Scalar value - replicate for all elements if tensor is not rank-0
            let scalarBytes = serializeScalar(doubleValue, elementType: tensorInfo.elementType)
            if elementCount == 1 {
                return scalarBytes
            }
            // Non-scalar tensor with single value = splat
            var result = [UInt8]()
            result.reserveCapacity(elementCount * elementSize)
            for _ in 0..<elementCount {
                result.append(contentsOf: scalarBytes)
            }
            return result

        case .splat(let doubleValue, _):
            // Same value repeated for all elements
            let scalarBytes = serializeScalar(doubleValue, elementType: tensorInfo.elementType)
            var result = [UInt8]()
            result.reserveCapacity(elementCount * elementSize)
            for _ in 0..<elementCount {
                result.append(contentsOf: scalarBytes)
            }
            return result

        case .dense(let values, _):
            // Dense array of values
            var result = [UInt8]()
            result.reserveCapacity(elementCount * elementSize)
            for i in 0..<min(values.count, elementCount) {
                result.append(contentsOf: serializeScalar(values[i], elementType: tensorInfo.elementType))
            }
            // Pad with zeros if needed
            while result.count < elementCount * elementSize {
                result.append(0)
            }
            return result

        case .hexBytes(let hexStr):
            // Hex-encoded raw bytes - decode directly (strip optional "0x" prefix)
            let hex = hexStr.hasPrefix("0x") ? String(hexStr.dropFirst(2)) : hexStr
            var result = [UInt8]()
            result.reserveCapacity(elementCount * elementSize)
            var index = hex.startIndex
            while index < hex.endIndex {
                let nextIndex = hex.index(index, offsetBy: 2, limitedBy: hex.endIndex) ?? hex.endIndex
                if let byte = UInt8(hex[index..<nextIndex], radix: 16) {
                    result.append(byte)
                }
                index = nextIndex
            }
            // Pad with zeros if needed
            while result.count < elementCount * elementSize {
                result.append(0)
            }
            return result
        }
    }

    /// Serializes a single scalar value to bytes.
    private func serializeScalar(_ value: Double, elementType: ElementType) -> [UInt8] {
        switch elementType {
        case .float32:
            var floatValue = Float(value)
            return withUnsafeBytes(of: &floatValue) { Array($0) }

        case .float64:
            // Kernels compute f64 as `float` (Metal has no double), so f64
            // constants are stored as f32.
            var floatValue = Float(value)
            return withUnsafeBytes(of: &floatValue) { Array($0) }

        case .float16:
            // Convert to float16 (IEEE 754 half precision)
            let floatValue = Float(value)
            var halfValue = floatToHalf(floatValue)
            return withUnsafeBytes(of: &halfValue) { Array($0) }

        case .bfloat16:
            // BFloat16: truncate float32's lower 16 bits
            var floatValue = Float(value)
            var bfValue: UInt16 = 0
            withUnsafeBytes(of: &floatValue) { bytes in
                // Take the upper 16 bits of the float32
                bfValue = UInt16(bytes[2]) | (UInt16(bytes[3]) << 8)
            }
            return withUnsafeBytes(of: &bfValue) { Array($0) }

        case .int8:
            var intValue = Int8(clamping: Int(value))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .int16:
            var intValue = Int16(clamping: Int(value))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .int32:
            var intValue = Int32(clamping: Int(value))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .int64:
            var intValue = Int64(value)
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .uint8:
            var intValue = UInt8(clamping: UInt(max(0, value)))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .float8E4M3FN:
            return [NarrowFloat.encodeF8E4M3FN(Float(value))]

        case .float4E2M1FN:
            return [NarrowFloat.encodeF4E2M1FN(Float(value))]

        case .uint16:
            var intValue = UInt16(clamping: UInt(max(0, value)))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .uint32:
            var intValue = UInt32(clamping: UInt(max(0, value)))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .uint64:
            var intValue = UInt64(max(0, value))
            return withUnsafeBytes(of: &intValue) { Array($0) }

        case .int1:
            // int1 is used for booleans - store as single byte
            let boolValue: UInt8 = value != 0 ? 1 : 0
            return [boolValue]
        }
    }

    /// Converts float32 to float16 (IEEE 754).
    private func floatToHalf(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = (bits >> 31) & 0x1
        let exp = Int((bits >> 23) & 0xFF) - 127
        var mantissa = bits & 0x7FFFFF

        if exp == 128 {
            // Infinity or NaN
            return UInt16((sign << 15) | 0x7C00 | (mantissa != 0 ? 0x200 : 0))
        }

        if exp < -24 {
            // Too small, return zero
            return UInt16(sign << 15)
        }

        if exp < -14 {
            // Denormalized number
            mantissa |= 0x800000
            let shift = -14 - exp
            mantissa >>= shift
            return UInt16((sign << 15) | (mantissa >> 13))
        }

        if exp > 15 {
            // Overflow to infinity
            return UInt16((sign << 15) | 0x7C00)
        }

        // Normalized number
        let halfExp = UInt16(exp + 15)
        let halfMantissa = UInt16(mantissa >> 13)
        return UInt16((sign << 15) | (UInt32(halfExp) << 10) | UInt32(halfMantissa))
    }

    /// Reconstructs an HLOFunction from an OptimizedModule.
    private func reconstructFunction(from module: OptimizedModule) -> HLOFunction {
        let operations = module.operations.map { fusedOp -> HLOOperation in
            let resultType: TensorType
            if let output = fusedOp.outputs.first {
                resultType = TensorType(shape: output.shape, elementType: output.elementType)
            } else {
                resultType = TensorType(shape: [], elementType: .float32)
            }

            let kind: HLOOpKind
            switch fusedOp.type {
            case .original(let opKind):
                kind = opKind
            case .fusedAttention, .fusedMultiHeadAttention:
                kind = .customCall
            case .fusedRMSNorm, .fusedLayerNorm, .fusedBatchNorm:
                kind = .customCall
            case .fusedMatMulBiasAct:
                kind = .dot
            case .fusedGELU, .fusedSiLU:
                kind = .customCall
            case .fusedElementwise, .fusedReduce:
                kind = .customCall
            case .fusedFFN:
                kind = .customCall
            case .fusedTransformerBlock:
                kind = .customCall
            case .fusedRoPE:
                kind = .customCall
            case .fusedSoftmax:
                kind = .customCall
            case .fusedConvBiasAct:
                kind = .customCall
            }

            return HLOOperation(
                result: fusedOp.id,
                kind: kind,
                operands: fusedOp.inputs,
                resultType: resultType,
                attributes: fusedOp.attributes
            )
        }

        let inputs = module.inputs.map { param in
            HLOArgument(name: param.name, type: param.type)
        }

        let outputTypes = module.outputs.compactMap { id -> TensorType? in
            guard let info = module.tensors[id] else { return nil }
            return TensorType(shape: info.shape, elementType: info.elementType)
        }

        return HLOFunction(
            name: "main",
            inputs: inputs,
            outputTypes: outputTypes,
            operations: operations,
            returnValues: module.outputs
        )
    }

    // MARK: - Statistics

    /// Returns compilation statistics from the last compilation.
    public var statistics: CompilationStatistics {
        CompilationStatistics(
            passManagerStats: passManager.statistics,
            cacheHits: cache.hitCount,
            cacheMisses: cache.missCount
        )
    }
}

// MARK: - Shared Compilation Cache

/// Thread-safe cache for compiled Metal pipelines and executables, shared
/// across `MetalHLOCompiler` instances owned by a `Client`.
public final class SharedCompilationCache: @unchecked Sendable {
    private var pipelineCache: [String: MTLComputePipelineState] = [:]
    private var executableCache: [String: CompiledExecutable] = [:]
    private let lock = NSLock()

    public private(set) var hitCount: Int = 0
    public private(set) var missCount: Int = 0

    public init() {}

    func getCachedPipeline(key: String) -> MTLComputePipelineState? {
        lock.lock()
        defer { lock.unlock() }

        if let cached = pipelineCache[key] {
            hitCount += 1
            return cached
        }
        missCount += 1
        return nil
    }

    func cachePipeline(key: String, pipeline: MTLComputePipelineState) {
        lock.lock()
        defer { lock.unlock() }
        pipelineCache[key] = pipeline
    }

    func getCachedExecutable(key: String) -> CompiledExecutable? {
        lock.lock()
        defer { lock.unlock() }

        if let cached = executableCache[key] {
            hitCount += 1
            return cached
        }
        missCount += 1
        return nil
    }

    func cacheExecutable(key: String, executable: CompiledExecutable) {
        lock.lock()
        defer { lock.unlock() }
        executableCache[key] = executable
    }

    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        pipelineCache.removeAll()
        executableCache.removeAll()
        hitCount = 0
        missCount = 0
    }
}

// MARK: - Metal Compilation Errors

/// Errors that can occur during Metal kernel compilation.
public enum MetalCompilationError: Error, Sendable {
    case parseError(String)
    case metalCompilationFailed(kernel: String, error: String)
    case kernelNotFound(String)
    case pipelineCreationFailed(kernel: String, error: String)
    case timeout
    case invalidInput(String)
}

// MARK: - Compilation Statistics

/// Statistics from compilation.
public struct CompilationStatistics: Sendable {
    public let passManagerStats: PassManager.Statistics
    public let cacheHits: Int
    public let cacheMisses: Int

    public var cacheHitRate: Double {
        let total = cacheHits + cacheMisses
        return total > 0 ? Double(cacheHits) / Double(total) : 0
    }
}
