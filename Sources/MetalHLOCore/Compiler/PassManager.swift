// PassManager.swift
// MetalHLOCore
//
// Unified pass manager that orchestrates all optimization passes in correct order.

import Foundation

// MARK: - Pass Phase

/// Phases of the optimization pipeline.
public enum PassPhase: String, Sendable, CaseIterable {
    case analysis
    case simplification
    case canonicalization
    case patternFusion
    case genericFusion
    case crossLayer
    case layout
    case scheduling
    case cleanup
}

// MARK: - Pass Registration

/// Registration entry for a pass.
public struct PassRegistration: Sendable {
    public let name: String
    public let phase: PassPhase
    public let factory: @Sendable () -> any OptimizationPass

    public init(name: String, phase: PassPhase, factory: @escaping @Sendable () -> any OptimizationPass) {
        self.name = name
        self.phase = phase
        self.factory = factory
    }
}

// MARK: - Pass Manager

/// Manages and runs optimization passes in the correct order.
public final class PassManager: @unchecked Sendable {

    // MARK: - Properties

    /// Registered passes in execution order.
    private var registeredPasses: [PassRegistration] = []

    /// Pass instances (created lazily).
    private var passInstances: [String: any OptimizationPass] = [:]

    /// Configuration.
    public var config: Config

    /// Statistics from the last run.
    public private(set) var statistics: Statistics = Statistics()

    // MARK: - Configuration

    public struct Config: Sendable {
        /// Which passes to enable (nil = all).
        public var enabledPasses: Set<String>?

        /// Which passes to disable.
        public var disabledPasses: Set<String>

        /// Maximum iterations for convergent passes.
        public var maxIterations: Int

        /// Whether to collect statistics.
        public var collectStatistics: Bool

        /// Whether to verify IR after each pass.
        public var verifyAfterEachPass: Bool

        public init(
            enabledPasses: Set<String>? = nil,
            disabledPasses: Set<String> = [],
            maxIterations: Int = 10,
            collectStatistics: Bool = true,
            verifyAfterEachPass: Bool = false
        ) {
            self.enabledPasses = enabledPasses
            self.disabledPasses = disabledPasses
            self.maxIterations = maxIterations
            self.collectStatistics = collectStatistics
            self.verifyAfterEachPass = verifyAfterEachPass
        }

        public static let `default` = Config()

        public static let debug = Config(
            collectStatistics: true,
            verifyAfterEachPass: true
        )

        public static let minimal = Config(
            enabledPasses: ["algebraic-simplifier", "dead-code-elimination"]
        )
    }

    // MARK: - Statistics

    public struct Statistics: Sendable {
        public var passesRun: Int = 0
        public var totalIterations: Int = 0
        public var passStats: [String: [String: Int]] = [:]
        public var timePerPass: [String: Double] = [:]
        public var totalTimeMs: Double = 0
    }

    // MARK: - Initialization

    public init(config: Config = .default) {
        self.config = config
        registerAllPasses()
    }

    // MARK: - Pass Registration

    /// Registers all built-in passes in the correct order.
    private func registerAllPasses() {
        // ═══════════════════════════════════════════════════════════════
        // PHASE 1: SIMPLIFICATION (reduce complexity)
        // ═══════════════════════════════════════════════════════════════
        register(name: "constant-folding", phase: .simplification) {
            ConstantFoldingPass()
        }
        register(name: "algebraic-simplifier", phase: .simplification) {
            AlgebraicSimplifierPass()
        }
        register(name: "dead-code-elimination", phase: .simplification) {
            DeadCodeEliminationPass()
        }
        register(name: "common-subexpr-elim", phase: .simplification) {
            CommonSubexpressionEliminationPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 2: CANONICALIZATION (normalize representation)
        // ═══════════════════════════════════════════════════════════════
        register(name: "reshape-canonicalizer", phase: .canonicalization) {
            ReshapeCanonicalizer()
        }
        register(name: "transpose-canonicalizer", phase: .canonicalization) {
            TransposeCanonicalizer()
        }
        register(name: "broadcast-canonicalizer", phase: .canonicalization) {
            BroadcastCanonicalizer()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 3: PATTERN FUSION (largest patterns first!)
        // ═══════════════════════════════════════════════════════════════
        register(name: "transformer-block-fusion", phase: .patternFusion) {
            TransformerBlockFusionPass()
        }
        register(name: "attention-fusion", phase: .patternFusion) {
            AttentionFusionPass()
        }
        register(name: "ffn-fusion", phase: .patternFusion) {
            FFNFusionPass()
        }
        register(name: "norm-fusion", phase: .patternFusion) {
            NormFusionPass()
        }
        register(name: "batch-norm-fusion", phase: .patternFusion) {
            BatchNormFusionPass()
        }
        register(name: "gelu-fusion", phase: .patternFusion) {
            GELUFusionPass()
        }
        register(name: "softmax-fusion", phase: .patternFusion) {
            SoftmaxFusionPass()
        }
        register(name: "matmul-bias-act-fusion", phase: .patternFusion) {
            MatMulBiasActFusionPass()
        }
        register(name: "conv-bias-act-fusion", phase: .patternFusion) {
            ConvBiasActFusionPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 4: GENERIC FUSION (catch remaining opportunities)
        // ═══════════════════════════════════════════════════════════════
        register(name: "producer-consumer-fusion", phase: .genericFusion) {
            ProducerConsumerFusionPass()
        }
        register(name: "reduce-fusion", phase: .genericFusion) {
            ReduceFusionPass()
        }
        register(name: "sibling-fusion", phase: .genericFusion) {
            SiblingFusionPassWrapper()
        }
        register(name: "elementwise-chain-fusion", phase: .genericFusion) {
            ElementwiseChainFusionPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 5: CROSS-LAYER OPTIMIZATION
        // ═══════════════════════════════════════════════════════════════
        register(name: "cross-layer-fusion", phase: .crossLayer) {
            CrossLayerFusionPassWrapper()
        }
        register(name: "residual-chain-fusion", phase: .crossLayer) {
            ResidualChainFusionPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 6: LAYOUT OPTIMIZATION
        // ═══════════════════════════════════════════════════════════════
        register(name: "layout-assignment", phase: .layout) {
            LayoutAssignmentPassWrapper()
        }
        register(name: "transpose-folding", phase: .layout) {
            TransposeFoldingPass()
        }
        register(name: "copy-elimination", phase: .layout) {
            CopyEliminationPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 7: SCHEDULING
        // ═══════════════════════════════════════════════════════════════
        register(name: "memory-aware-scheduler", phase: .scheduling) {
            MemoryAwareSchedulerPass()
        }

        // ═══════════════════════════════════════════════════════════════
        // PHASE 8: FINAL CLEANUP
        // ═══════════════════════════════════════════════════════════════
        // Must run before final-dce so newly inserted transposes survive,
        // and after every pattern/fusion pass that wants to match on the
        // un-canonicalized dot_general form.
        register(name: "dot-general-layout-canonicalize", phase: .cleanup) {
            DotGeneralLayoutCanonicalize()
        }
        register(name: "final-dce", phase: .cleanup) {
            DeadCodeEliminationPass()
        }
    }

    /// Registers a pass.
    public func register(name: String, phase: PassPhase, factory: @escaping @Sendable () -> any OptimizationPass) {
        registeredPasses.append(PassRegistration(name: name, phase: phase, factory: factory))
    }

    // MARK: - Running Passes

    /// Runs all enabled passes on a function.
    public func runAllPasses(module: HLOFunction, analysis: AnalysisResults) -> OptimizedModule {
        let startTime = DispatchTime.now()
        statistics = Statistics()

        var currentFunction = module
        var currentAnalysis = analysis
        // Defer pattern re-detection across Phases 1–2 (simplification &
        // canonicalization) until a pattern-fusion pass actually runs, so
        // earlier phases don't waste compile time re-scanning patterns on every
        // edit while Phase 3 always sees fresh indices matching currentFunction.
        var patternsDirty = false

        // Run passes in order
        // Set METALHLO_DEBUG_PASSES=1 to print one line per pass:
        //   `[*] pass-name ops: N -> M`  (asterisk = pass reported a change)
        // Used for diagnosing why O3 doesn't seem to do anything: empty marker
        // means the pattern detectors didn't match the input IR.
        let debugPasses = ProcessInfo.processInfo.environment["METALHLO_DEBUG_PASSES"] == "1"

        for registration in registeredPasses {
            guard isPassEnabled(registration.name) else { continue }

            // Recompute patterns lazily right before any pattern-fusion pass if
            // an earlier phase mutated the op list.
            if patternsDirty && registration.phase == .patternFusion {
                currentAnalysis = recomputeAnalysis(
                    currentFunction,
                    previous: currentAnalysis,
                    invalidated: [.patterns]
                )
                patternsDirty = false
            }

            let passStartTime = DispatchTime.now()

            // Get or create pass instance
            let pass = passInstances[registration.name] ?? registration.factory()
            passInstances[registration.name] = pass

            let opsBefore = currentFunction.operations.count
            // Run the pass
            let result = pass.run(on: currentFunction, analysis: currentAnalysis)
            if debugPasses {
                let opsAfter = result.changed ? result.function.operations.count : opsBefore
                let mark = result.changed ? "*" : " "
                FileHandle.standardError.write(Data(
                    "[\(mark)] \(registration.name) ops: \(opsBefore) -> \(opsAfter)\n".utf8))
            }

            // Update statistics
            statistics.passesRun += 1
            if config.collectStatistics {
                statistics.passStats[registration.name] = result.stats
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - passStartTime.uptimeNanoseconds) / 1_000_000
                statistics.timePerPass[registration.name] = elapsed
            }

            // Update function and analysis if changed
            if result.changed {
                currentFunction = result.function

                // Recompute invalidated analysis (deferring `.patterns` until
                // entering `.patternFusion` if we are in an earlier phase).
                var toRecompute = pass.invalidates
                if toRecompute.contains(.patterns) && registration.phase != .patternFusion {
                    toRecompute.remove(.patterns)
                    patternsDirty = true
                }
                if !toRecompute.isEmpty {
                    currentAnalysis = recomputeAnalysis(
                        currentFunction,
                        previous: currentAnalysis,
                        invalidated: toRecompute
                    )
                }
            }
        }

        statistics.totalTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000

        // Build optimized module
        return buildOptimizedModule(from: currentFunction, analysis: currentAnalysis)
    }

    /// Runs a specific phase of passes.
    public func runPhase(_ phase: PassPhase, on function: HLOFunction, analysis: AnalysisResults) -> (HLOFunction, AnalysisResults) {
        var currentFunction = function
        var currentAnalysis = analysis

        for registration in registeredPasses where registration.phase == phase {
            guard isPassEnabled(registration.name) else { continue }

            let pass = passInstances[registration.name] ?? registration.factory()
            passInstances[registration.name] = pass

            let result = pass.run(on: currentFunction, analysis: currentAnalysis)

            if result.changed {
                currentFunction = result.function
                if !pass.invalidates.isEmpty {
                    currentAnalysis = recomputeAnalysis(
                        currentFunction,
                        previous: currentAnalysis,
                        invalidated: pass.invalidates
                    )
                }
            }
        }

        return (currentFunction, currentAnalysis)
    }

    /// Runs passes to convergence (for simplification phase).
    public func runToConvergence(on function: HLOFunction, analysis: AnalysisResults, passes: [String]) -> (HLOFunction, AnalysisResults) {
        var currentFunction = function
        var currentAnalysis = analysis
        var iteration = 0

        while iteration < config.maxIterations {
            var anyChanged = false
            iteration += 1

            for passName in passes {
                guard isPassEnabled(passName) else { continue }
                guard let registration = registeredPasses.first(where: { $0.name == passName }) else { continue }

                let pass = passInstances[passName] ?? registration.factory()
                passInstances[passName] = pass

                let result = pass.run(on: currentFunction, analysis: currentAnalysis)

                if result.changed {
                    anyChanged = true
                    currentFunction = result.function
                    if !pass.invalidates.isEmpty {
                        currentAnalysis = recomputeAnalysis(
                            currentFunction,
                            previous: currentAnalysis,
                            invalidated: pass.invalidates
                        )
                    }
                }
            }

            if !anyChanged {
                break
            }
        }

        statistics.totalIterations += iteration
        return (currentFunction, currentAnalysis)
    }

    // MARK: - Helpers

    /// Checks if a pass is enabled.
    private func isPassEnabled(_ name: String) -> Bool {
        if config.disabledPasses.contains(name) {
            return false
        }
        if let enabled = config.enabledPasses {
            return enabled.contains(name)
        }
        return true
    }

    /// Recomputes invalidated analysis results.
    private func recomputeAnalysis(_ function: HLOFunction, previous: AnalysisResults, invalidated: Set<AnalysisType>) -> AnalysisResults {
        let analyzer = Analyzer()

        var shapes = previous.shapes
        var dependencies = previous.dependencies
        var users = previous.users
        var lifetimes = previous.lifetimes
        var patterns = previous.patterns
        var elementTypes = previous.elementTypes

        if invalidated.contains(.shapes) {
            shapes = analyzer.inferShapes(function)
            elementTypes = analyzer.inferElementTypes(function)
        }

        if invalidated.contains(.dependencies) {
            let result = analyzer.analyzeDependencies(function)
            dependencies = result.dependencies
            users = result.users
        }

        if invalidated.contains(.lifetimes) {
            lifetimes = analyzer.analyzeLifetimes(function, dependencies: dependencies, users: users)
        }

        if invalidated.contains(.patterns) {
            patterns = analyzer.detectPatterns(function, shapes: shapes)
        }

        return AnalysisResults(
            shapes: shapes,
            dependencies: dependencies,
            users: users,
            lifetimes: lifetimes,
            patterns: patterns,
            elementTypes: elementTypes
        )
    }

    /// Builds an OptimizedModule from the final function and analysis.
    private func buildOptimizedModule(from function: HLOFunction, analysis: AnalysisResults) -> OptimizedModule {
        let fusedOps = function.operations.map { FusedOp(from: $0) }
        let inputs = function.inputs.map { TensorParam(from: $0) }

        var tensors: [TensorID: TensorInfo] = [:]
        for input in function.inputs {
            tensors[input.name] = TensorInfo(id: input.name, type: input.type)
        }
        for op in function.operations {
            tensors[op.result] = TensorInfo(id: op.result, type: op.resultType)
        }

        // Extract constants from the function
        var constants: [TensorID: ConstantValue] = [:]
        for op in function.operations {
            if case .constant = op.kind,
               let constantValue = op.attributes.constantValue {
                constants[op.result] = constantValue
            }
        }

        return OptimizedModule(
            operations: fusedOps,
            inputs: inputs,
            outputs: function.returnValues,
            tensors: tensors,
            layouts: [:],
            schedule: function.operations.map { $0.result },
            analysis: analysis,
            constants: constants
        )
    }
}

// MARK: - Wrapper Passes

/// Wrapper for constant folding (uses AlgebraicSimplifier).
final class ConstantFoldingPass: OptimizationPass, @unchecked Sendable {
    let name = "constant-folding"
    let invalidates: Set<AnalysisType> = [.shapes, .dependencies, .lifetimes, .patterns]

    private let simplifier = AlgebraicSimplifier(maxIterations: 1)

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let (result, changed) = simplifier.simplifyWithChanged(function)
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for algebraic simplifier.
final class AlgebraicSimplifierPass: OptimizationPass, @unchecked Sendable {
    let name = "algebraic-simplifier"
    let invalidates: Set<AnalysisType> = [.shapes, .dependencies, .lifetimes, .patterns]

    private let simplifier = AlgebraicSimplifier(maxIterations: 10)

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let (result, changed) = simplifier.simplifyWithChanged(function)
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for producer-consumer fusion.
final class ProducerConsumerFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "producer-consumer-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    // emitCustomCalls enabled since FusedOp.init(from:) maps custom_call to FusedOpType
    // and CodeGenerator can generate proper kernels for all fused operation types.
    private let fusion = ProducerConsumerFusion(maxFusionSize: 50, emitCustomCalls: true)

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let result = fusion.fuse(function)
        let changed = result.operations.count != function.operations.count
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for reduce fusion (opt-in: METALHLO_FUSE_REDUCE=1).
final class ReduceFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "reduce-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]
    private let fusion = ReduceFusion()

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let result = fusion.fuse(function)
        let changed = result.operations.count != function.operations.count
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for sibling fusion.
final class SiblingFusionPassWrapper: OptimizationPass, @unchecked Sendable {
    let name = "sibling-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    // emitCustomCalls: false — "sibling_fusion" custom_call has no registered kernel handler
    // in CustomCallHandlers.swift. When emitCustomCalls was true the pass emitted
    // custom_call(target: "sibling_fusion") nodes that the code generator could not lower,
    // causing a silent fallback to a copy kernel and producing wrong results.
    // MPSGraph stitches co-scheduled elementwise siblings automatically; custom_call
    // emission is only correct when a real multi-output fused Metal kernel exists.
    private let fusion = SiblingFusion(maxSiblings: 8, emitCustomCalls: false)

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let result = fusion.fuse(function)
        let changed = result.operations.count != function.operations.count
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for cross-layer fusion.
final class CrossLayerFusionPassWrapper: OptimizationPass, @unchecked Sendable {
    let name = "cross-layer-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    private let fusion = CrossLayerFusionPass()

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let result = fusion.run(on: function)
        let changed = result.operations.count != function.operations.count
        return PassResult(function: result, changed: changed)
    }
}

/// Wrapper for layout assignment.
final class LayoutAssignmentPassWrapper: OptimizationPass, @unchecked Sendable {
    let name = "layout-assignment"
    let invalidates: Set<AnalysisType> = [.shapes]

    // insertTransposes: false — When set to true, LayoutAssignment inserts explicit
    // transpose ops to convert matmul inputs from row-major to column-major. However,
    // TransposeFoldingPass (registered immediately after) is the pass responsible for
    // folding those transposes back into matmul attributes (lhsTranspose / rhsTranspose).
    // Because LayoutAssignment ran *before* TransposeFolding in the old configuration,
    // any transpose it inserted was seen by TransposeFolding's single-use check and
    // folded correctly in theory — but in practice, with insertTransposes: true, the
    // pass was inserting [1,0] transposes for 2-D matmul inputs *regardless* of whether
    // the consuming dot already had compatible contracting dimensions, producing extra
    // work for every matmul. With insertTransposes: false the pass performs layout
    // analysis (populating the LayoutPlan) without mutating the IR; TransposeFolding
    // then cleans up any transposes that were already present in the input IR.
    private let layoutAssignment = LayoutAssignment(insertTransposes: false)

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let result = layoutAssignment.optimize(function)
        let changed = result.operations.count != function.operations.count
        return PassResult(function: result, changed: changed)
    }
}

// MARK: - Pattern Fusion Passes

/// Transformer block fusion pass.
final class TransformerBlockFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "transformer-block-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        // Look for transformer block patterns from analysis
        let transformerPatterns = analysis.patterns.filter { $0.type == .transformerBlock }
        if transformerPatterns.isEmpty {
            return .unchanged(function)
        }
        // For now, pass through - actual fusion would create fused ops
        return .unchanged(function)
    }
}

/// Attention fusion pass.
///
/// Detects Q @ K^T -> softmax -> @ V patterns and replaces them with
/// a fused_scaled_dot_product_attention custom_call.
final class AttentionFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "attention-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let attentionPatterns = analysis.patterns.filter { $0.type == .attention || $0.type == .multiHeadAttention }
        if attentionPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var changed = false

        for pattern in attentionPatterns {
            // Pattern has [qk_matmul_idx, softmax_idx, root_idx]
            guard pattern.operationIndices.count >= 3 else { continue }

            let qkMatmulIdx = pattern.operationIndices[0]
            let softmaxIdx = pattern.operationIndices[1]
            let rootIdx = pattern.rootIndex  // final matmul (attention @ V)

            guard qkMatmulIdx < function.operations.count,
                  softmaxIdx < function.operations.count,
                  rootIdx < function.operations.count else { continue }

            // Only fuse a PURE-FORWARD attention. Like gelu-fusion, replacing
            // the forward attention output with a fused custom_call is
            // autodiff-unaware: in a jointly traced forward+backward (training)
            // graph the Q·Kᵀ and softmax outputs are reused by the backward, so
            // rewriting the forward leaves the gradient inconsistent — and since
            // they must stay for the backward, fusion saves nothing there.
            // Detect that case (an intermediate consumed outside the pattern)
            // and skip; pure-forward (inference) attention still fuses.
            let patternSet: Set<Int> = [qkMatmulIdx, softmaxIdx, rootIdx]
            let intermediatesAreShared = [qkMatmulIdx, softmaxIdx].contains { idx in
                let result = function.operations[idx].result
                return function.returnValues.contains(result)
                    || function.operations.enumerated().contains { (i, other) in
                        !patternSet.contains(i) && other.operands.contains(result)
                    }
            }
            if intermediatesAreShared { continue }

            let qkMatmul = function.operations[qkMatmulIdx]
            let rootOp = function.operations[rootIdx]

            // Get Q and K from the first matmul
            guard qkMatmul.operands.count >= 2 else { continue }
            let q = qkMatmul.operands[0]
            let k = qkMatmul.operands[1]

            // Get V from the root matmul (second operand)
            guard rootOp.operands.count >= 2 else { continue }
            let v = rootOp.operands[1]

            // Compute scale from head dimension if available
            let scale: Float
            if let headDim = pattern.metadata.headDim {
                scale = 1.0 / Float(headDim).squareRoot()
            } else {
                scale = 1.0
            }

            // Build backend config JSON. is_causal MUST be carried so the
            // lowering applies the causal mask; num_heads/head_dim are needed by
            // the Metal codegen path's per-head stride (defaults to 1 head and
            // mis-strides multi-head attention otherwise).
            var configDict: [String: Any] = [
                "scale": scale,
                "is_causal": pattern.metadata.causalMask ?? false,
                "has_mask": false,
            ]
            if let h = pattern.metadata.numHeads { configDict["num_heads"] = h }
            if let d = pattern.metadata.headDim { configDict["head_dim"] = d }
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"

            // Create custom_call attributes
            var attrs = HLOAttributes()
            attrs.callTargetName = FusedScaledDotProductAttentionHandler.targetName
            attrs.backendConfig = backendConfig

            // Create the fused operation
            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: [q, k, v],
                resultType: rootOp.resultType,
                attributes: attrs
            )

            // Replace the root op; leave the (now single-use) Q·Kᵀ/softmax ops
            // for final-dce to collect. Do NOT delete them here — the old
            // "no external use" removal could orphan a kept op.
            newOperations[rootIdx] = fusedOp
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: newOperations,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: ["operationsFused": attentionPatterns.count]
        )
    }
}

/// FFN fusion pass.
///
/// Detects Feed-Forward Network patterns (up_proj → activation → down_proj)
/// and replaces them with a fused_ffn custom_call.
final class FFNFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "ffn-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let ffnPatterns = analysis.patterns.filter { $0.type == .ffn || $0.type == .gatedFFN }
        if ffnPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var opsToRemove = Set<Int>()
        var changed = false

        // Build op index map for looking up defining operations
        var opByResult: [TensorID: (op: HLOOperation, index: Int)] = [:]
        for (index, op) in function.operations.enumerated() {
            opByResult[op.result] = (op, index)
        }

        for pattern in ffnPatterns {
            // FFN pattern has: [upMatmulIdx, activationIdx, downMatmulIdx (root)]
            guard pattern.operationIndices.count >= 3 else { continue }

            let upMatmulIdx = pattern.operationIndices[0]
            let activationIdx = pattern.operationIndices[1]
            let rootIdx = pattern.rootIndex  // down projection matmul

            guard upMatmulIdx < function.operations.count,
                  activationIdx < function.operations.count,
                  rootIdx < function.operations.count else { continue }

            let upMatmul = function.operations[upMatmulIdx]
            let activationOp = function.operations[activationIdx]
            let downMatmul = function.operations[rootIdx]

            // Extract operands
            guard upMatmul.operands.count >= 2,
                  downMatmul.operands.count >= 2 else { continue }

            let input = upMatmul.operands[0]      // Input to FFN
            let upWeight = upMatmul.operands[1]   // Up projection weight
            let downWeight = downMatmul.operands[1]  // Down projection weight

            // Determine activation type from the activation operation
            let activationType: String
            switch activationOp.kind {
            case .tanh:
                activationType = "tanh"
            case .logistic:
                activationType = "sigmoid"
            case .customCall:
                if let targetName = activationOp.attributes.callTargetName {
                    if targetName.contains("gelu") {
                        activationType = "gelu"
                    } else if targetName.contains("silu") {
                        activationType = "silu"
                    } else if targetName.contains("relu") {
                        activationType = "relu"
                    } else {
                        activationType = "gelu"  // Default
                    }
                } else {
                    activationType = "gelu"
                }
            default:
                activationType = "gelu"  // Default activation
            }

            // Get hidden dimension from metadata if available
            let hiddenDim = pattern.metadata.hiddenDim ?? 0

            // Build backend config JSON
            let configDict: [String: Any] = [
                "activation": activationType,
                "hidden_dim": hiddenDim,
                "is_gated": pattern.type == .gatedFFN
            ]
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"

            // Create custom_call attributes
            var attrs = HLOAttributes()
            attrs.callTargetName = "fused_ffn"
            attrs.backendConfig = backendConfig

            // Create the fused operation
            // Operands: [input, up_weight, down_weight]
            let fusedOp = HLOOperation(
                result: downMatmul.result,
                kind: .customCall,
                operands: [input, upWeight, downWeight],
                resultType: downMatmul.resultType,
                attributes: attrs
            )

            // Replace the root operation with the fused one
            newOperations[rootIdx] = fusedOp

            // Mark intermediate operations for removal, but only if their results
            // aren't used by operations outside the pattern
            let patternIndexSet: Set<Int> = [upMatmulIdx, activationIdx, rootIdx]
            for idx in [upMatmulIdx, activationIdx] {
                let result = function.operations[idx].result
                let hasExternalUse = function.operations.enumerated().contains { (i, otherOp) in
                    !patternIndexSet.contains(i) && otherOp.operands.contains(result)
                }
                let isReturnValue = function.returnValues.contains(result)
                if !hasExternalUse && !isReturnValue {
                    opsToRemove.insert(idx)
                }
            }
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        // Filter out removed operations
        let filteredOps = newOperations.enumerated()
            .filter { !opsToRemove.contains($0.offset) }
            .map { $0.element }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: filteredOps,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsRemoved": opsToRemove.count,
                "operationsFused": ffnPatterns.count
            ]
        )
    }
}

/// Norm fusion pass.
///
/// Detects layer normalization and RMS normalization patterns and replaces
/// them with fused custom_call operations.
final class NormFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "norm-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        // Default ON at O2+. Set METALHLO_FUSE_LAYERNORM=0 to opt out for debugging.
        guard ProcessInfo.processInfo.environment["METALHLO_FUSE_LAYERNORM"] != "0" else {
            return .unchanged(function)
        }
        let normPatterns = analysis.patterns.filter { $0.type == .layerNorm || $0.type == .rmsNorm }
        if normPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var opsToRemove = Set<Int>()
        var changed = false

        // Build op index map
        var opByResult: [TensorID: (op: HLOOperation, index: Int)] = [:]
        for (index, op) in function.operations.enumerated() {
            opByResult[op.result] = (op, index)
        }

        for pattern in normPatterns {
            guard !pattern.operationIndices.isEmpty else { continue }

            // Find the root by SSA name (robust) — pattern.rootIndex goes stale
            // when the function is re-indexed between detection and this pass.
            guard let rootName = pattern.metadata.outputTensor,
                  let (rootOp, rootIdx) = opByResult[rootName] else { continue }

            // Determine the target name based on pattern type
            let targetName: String
            if pattern.type == .layerNorm {
                targetName = FusedLayerNormHandler.targetName
            } else {
                targetName = FusedRMSNormHandler.targetName
            }

            // Operands come from the detector's explicit metadata (input,
            // gamma, beta) — the old heuristic ("last multiply/add operand")
            // picked the wrong tensor for JAX's gamma-folded layernorm. Require
            // all three; without them the fused kernel can't be built.
            guard let input = pattern.metadata.inputTensor,
                  let gamma = pattern.metadata.gammaTensor,
                  let beta = pattern.metadata.betaTensor else { continue }
            let operands: [TensorID] = [input, gamma, beta]

            if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LAYERNORM"] == "1" {
                FileHandle.standardError.write("[ln-fuse] rootIdx=\(rootIdx) rootKind=\(rootOp.kind) rootResult=\(rootOp.result) rootShape=\(rootOp.resultType.shape) input=\(input) gamma=\(gamma) beta=\(beta) eps=\(pattern.metadata.epsilon ?? 1e-5)\n".data(using: .utf8)!)
            }

            // Get epsilon from metadata or use default
            let eps = pattern.metadata.epsilon ?? 1e-5

            // Build backend config
            let configDict: [String: Any] = [
                "eps": eps,
                "axes": [-1]  // Default to last axis
            ]
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"

            // Create custom_call attributes
            var attrs = HLOAttributes()
            attrs.callTargetName = targetName
            attrs.backendConfig = backendConfig

            // Create the fused operation
            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: operands,
                resultType: rootOp.resultType,
                attributes: attrs
            )

            // Replace the root op with the fused custom_call (root found by
            // SSA name above). We do NOT remove the layernorm's intermediate
            // ops here: pattern.operationIndices holds DETECTION-time indices
            // that go stale once the function is re-indexed (subscripting them
            // crashed on the inference program). final-dce removes whichever
            // forward ops became dead; ops still live into the backward stay.
            newOperations[rootIdx] = fusedOp
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        // Filter out removed operations
        let filteredOps = newOperations.enumerated()
            .filter { !opsToRemove.contains($0.offset) }
            .map { $0.element }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: filteredOps,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsRemoved": opsToRemove.count,
                "operationsFused": normPatterns.count
            ]
        )
    }
}

/// Batch normalization fusion pass.
///
/// Replaces the JAX-emitted BN training apply chain
///   subtract → broadcast(reshape(mean)) → multiply → broadcast(rsqrt*gamma) → add(beta_bc)
/// with a single `fused_batch_norm` custom_call carrying
///   [input, gamma, beta, mean, variance]
/// plus `eps` in the backend config. The handler emits one `graph.normalize`
/// MPSGraph op — one fused kernel pass over the large N×H×W×C tensor instead
/// of ~17 elementwise ops that each round-trip through GPU memory.
///
/// The upstream reduce → divide → maximum chain that produces the 1D mean
/// and variance tensors is intentionally NOT collapsed by this pass: those
/// values are also consumed by the running-stats update that JAX emits
/// alongside the apply chain. Leaving them in place means the existing dead
/// op elimination won't remove them and downstream consumers still see the
/// same SSA names.
final class BatchNormFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "batch-norm-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        // Opt-out escape hatch. This fusion is correct and ~7% faster on
        // ResNet18 (the all-zero ResNet output that looked like a BN bug was
        // actually the reshape-of-input view regression, fixed in
        // CodeGenerator.tryGenerateReshapeView). Set METALHLO_FUSE_BATCHNORM=0
        // to fall back to the unfused primitive chain for debugging.
        if ProcessInfo.processInfo.environment["METALHLO_FUSE_BATCHNORM"] == "0" {
            return .unchanged(function)
        }
        let bnPatterns = analysis.patterns.filter { $0.type == .batchNorm }
        if bnPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var opsToRemove = Set<Int>()
        var changed = false

        for pattern in bnPatterns {
            let rootIdx = pattern.rootIndex
            guard rootIdx < function.operations.count else { continue }
            let rootOp = function.operations[rootIdx]

            // The detector encoded the five operand TensorIDs in
            // metadata.activation (see Analyzer.detectBatchNormPatterns).
            // Parse them back out — there's no other field on PatternMetadata
            // that fits, and adding one would touch too much surface for a
            // detector-pass handshake that's used in exactly one place.
            guard let encoded = pattern.metadata.activation,
                  encoded.hasPrefix("bn:") else { continue }
            let parts = String(encoded.dropFirst(3)).split(separator: ";")
            var fields: [String: String] = [:]
            for part in parts {
                let kv = part.split(separator: "=", maxSplits: 1)
                if kv.count == 2 { fields[String(kv[0])] = String(kv[1]) }
            }
            guard let input = fields["input"],
                  let gamma = fields["gamma"],
                  let beta = fields["beta"],
                  let mean = fields["mean"],
                  let variance = fields["variance"] else { continue }

            let eps = pattern.metadata.epsilon ?? 1e-5

            let configDict: [String: Any] = [
                "eps": eps,
            ]
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{\"eps\": \(eps)}"

            var attrs = HLOAttributes()
            attrs.callTargetName = FusedBatchNormHandler.targetName
            attrs.backendConfig = backendConfig

            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: [input, gamma, beta, mean, variance],
                resultType: rootOp.resultType,
                attributes: attrs
            )

            newOperations[rootIdx] = fusedOp

            // Don't remove intermediate apply-chain ops. JAX's autodiff often
            // reuses values from the BN forward (centered = X - mean, rsqrt,
            // etc.) in the backward graph, and the existing-uses scan can
            // miss subtle aliasing where one chain feeds into another via
            // skip connections. Leaving the chain in place is safe — the
            // big win is that the fused root op replaces the *consumer*
            // multiply/add on the N×H×W×C tensor; whether the (already-fast)
            // small-tensor intermediates also get reduced is secondary, and
            // any truly-dead ops here get cleaned up by the later DCE pass.
            //
            // The dead-op pruning below is left intentionally disabled until
            // we verify which intermediates are safe to remove per BN
            // configuration (with vs without grad, with vs without
            // running-stats updates).
            // for idx in pattern.operationIndices where idx != rootIdx { ... }
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let filteredOps = newOperations.enumerated()
            .filter { !opsToRemove.contains($0.offset) }
            .map { $0.element }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: filteredOps,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsRemoved": opsToRemove.count,
                "operationsFused": bnPatterns.count,
            ]
        )
    }
}

/// GELU fusion pass.
///
/// Detects GELU activation patterns (x * 0.5 * (1 + tanh(...))) and replaces
/// them with a fused_gelu custom_call.
final class GELUFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "gelu-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let geluPatterns = analysis.patterns.filter { $0.type == .gelu }
        if geluPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var changed = false

        for pattern in geluPatterns {
            guard !pattern.operationIndices.isEmpty else { continue }

            let rootIdx = pattern.rootIndex
            guard rootIdx < function.operations.count else { continue }

            let rootOp = function.operations[rootIdx]

            // The GELU input `x` is recorded by the detector (createGELUPattern).
            // The old "first matched op's operand[0]" heuristic is unreliable —
            // the lowest-indexed matched op may be a constant/broadcast or an
            // intermediate this pass removes, orphaning the operand → a
            // mid-encode missingInput crash at -O3.
            guard let input = pattern.metadata.inputTensor else { continue }

            // Only fuse a PURE-FORWARD gelu. Replacing the forward gelu output
            // with a fusedGelu custom_call is autodiff-unaware: in a jointly
            // traced forward+backward (training) graph the gelu's intermediates
            // (x², x³, tanh, 1+tanh, …) are reused by the backward, so rewriting
            // the forward leaves the gradient inconsistent (wrong by ~0.1) — and
            // since those intermediates must stay for the backward, fusion saves
            // nothing anyway. Detect that case by a multi-use intermediate (a
            // non-root matched op consumed outside the pattern) and skip.
            let patternSet = Set(pattern.operationIndices)
            let intermediatesAreShared = pattern.operationIndices.contains { idx in
                guard idx != rootIdx, idx < function.operations.count else { return false }
                let result = function.operations[idx].result
                return function.operations.enumerated().contains { (i, other) in
                    !patternSet.contains(i) && other.operands.contains(result)
                }
            }
            if intermediatesAreShared { continue }

            // Determine if approximate GELU
            let isApproximate = pattern.metadata.activation?.contains("approximate") ?? true

            // Build backend config
            let configDict: [String: Any] = ["approximate": isApproximate]
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"

            // Create custom_call attributes
            var attrs = HLOAttributes()
            attrs.callTargetName = FusedGeluHandler.targetName
            attrs.backendConfig = backendConfig

            // Create the fused operation
            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: [input],
                resultType: rootOp.resultType,
                attributes: attrs
            )

            // Replace the root op with fusedGelu(x). Do NOT try to delete the
            // matched intermediates here: a sound removal must check that EVERY
            // user of an intermediate is itself being removed, which is a
            // fixpoint computation. The old "no use outside the pattern"
            // heuristic was wrong — an intermediate %A used only by a KEPT
            // multi-use op %B (kept because the backward pass also reads it)
            // would be removed, orphaning %B into a mid-encode missingInput
            // crash. Rewriting just the root makes the now-dead forward
            // intermediates collectable by the final-dce pass that runs after
            // this, while the ones the backward still needs are preserved.
            newOperations[rootIdx] = fusedOp
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: newOperations,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsFused": geluPatterns.count
            ]
        )
    }
}

/// Softmax fusion pass.
///
/// Detects standalone numerically-stable softmax patterns
/// (`divide(exp(subtract(x, max_bc)), sum_bc)`) and replaces them with a
/// `fused_softmax` custom_call. Attention-fusion runs first and absorbs
/// softmaxes inside attention blocks; this pass picks up the rest.
final class SoftmaxFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "softmax-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        guard ProcessInfo.processInfo.environment["METALHLO_FUSE_SOFTMAX"] != "0" else {
            return .unchanged(function)
        }
        let softmaxPatterns = analysis.patterns.filter { $0.type == .softmax }
        if softmaxPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var changed = false

        for pattern in softmaxPatterns {
            let rootIdx = pattern.rootIndex
            guard rootIdx < function.operations.count else { continue }
            let rootOp = function.operations[rootIdx]
            guard rootOp.kind == .divide else { continue }
            guard rootOp.resultType.elementType == .float32
                || rootOp.resultType.elementType == .float16
                || rootOp.resultType.elementType == .bfloat16 else { continue }

            // The softmax input is the first operand of the subtract — find
            // the subtract op in the pattern and pull its operand[0].
            var inputSource: TensorID? = nil
            for idx in pattern.operationIndices {
                guard idx < function.operations.count else { continue }
                let op = function.operations[idx]
                if op.kind == .subtract, op.operands.count == 2 {
                    inputSource = op.operands[0]
                    break
                }
            }
            guard let input = inputSource else { continue }

            let axis = pattern.metadata.axis ?? -1
            var attrs = HLOAttributes()
            attrs.callTargetName = FusedSoftmaxHandler.targetName
            attrs.backendConfig = "{\"axis\": \(axis)}"

            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: [input],
                resultType: rootOp.resultType,
                attributes: attrs
            )

            // Replace only the root divide; final-dce cleans up dead
            // intermediates safely without risking stale index deletion.
            newOperations[rootIdx] = fusedOp
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: newOperations,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsFused": softmaxPatterns.count
            ]
        )
    }
}

/// Conv + Bias + Activation fusion pass.
///
/// Detects `convolution → add(broadcast(bias)) → optional activation` chains
/// and emits a single `fused_conv_bias_act` custom_call. Inherits the
/// original convolution's dim numbers / strides / padding / dilation
/// attributes so the handler / kernel can rebuild the descriptor.
final class ConvBiasActFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "conv-bias-act-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let convPatterns = analysis.patterns.filter { $0.type == .convBiasActivation }
        if convPatterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var opsToRemove = Set<Int>()
        var changed = false

        for pattern in convPatterns {
            let rootIdx = pattern.rootIndex
            guard rootIdx < function.operations.count else { continue }
            let rootOp = function.operations[rootIdx]

            // Locate the constituent ops by scanning the pattern's index set.
            var convOp: HLOOperation? = nil
            var biasBroadcastOp: HLOOperation? = nil
            for idx in pattern.operationIndices {
                guard idx < function.operations.count else { continue }
                let op = function.operations[idx]
                if op.kind == .convolution { convOp = op }
                if op.kind == .broadcastInDim, biasBroadcastOp == nil {
                    biasBroadcastOp = op
                }
            }
            guard let conv = convOp else { continue }

            // Operands: input, weights, [bias]. We feed the unbroadcast bias —
            // MPSGraph's addition broadcasts per-channel along NHWC's C dim
            // automatically when shapes match the convention.
            var operands: [TensorID] = [conv.operands[0], conv.operands[1]]
            if let bbc = biasBroadcastOp, !bbc.operands.isEmpty {
                operands.append(bbc.operands[0])
            }

            let activation = pattern.metadata.activation ?? "none"

            // Inherit conv attributes (dim numbers / strides / padding /
            // dilation) so the handler / codegen can rebuild the descriptor.
            var attrs = conv.attributes
            attrs.callTargetName = FusedConvBiasActHandler.targetName
            attrs.backendConfig = "{\"activation\": \"\(activation)\", \"has_bias\": \(biasBroadcastOp != nil)}"

            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: operands,
                resultType: rootOp.resultType,
                attributes: attrs
            )

            newOperations[rootIdx] = fusedOp

            // Remove the conv, broadcast, add, and (if present) activation ops
            // — all of which are subsumed by the fused custom call.
            let patternIndexSet = Set(pattern.operationIndices)
            for idx in pattern.operationIndices where idx != rootIdx {
                let result = function.operations[idx].result
                let hasExternalUse = function.operations.enumerated().contains { (i, otherOp) in
                    !patternIndexSet.contains(i) && otherOp.operands.contains(result)
                }
                let isReturnValue = function.returnValues.contains(result)
                if !hasExternalUse && !isReturnValue {
                    opsToRemove.insert(idx)
                }
            }
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let filteredOps = newOperations.enumerated()
            .filter { !opsToRemove.contains($0.offset) }
            .map { $0.element }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: filteredOps,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsRemoved": opsToRemove.count,
                "operationsFused": convPatterns.count
            ]
        )
    }
}

/// MatMul + Bias + Activation fusion pass.
///
/// Detects patterns of matmul followed by bias add and optional activation,
/// and replaces them with a single fused custom_call.
final class MatMulBiasActFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "matmul-bias-act-fusion"
    let invalidates: Set<AnalysisType> = [.lifetimes, .patterns]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        guard ProcessInfo.processInfo.environment["METALHLO_FUSE_MATMUL_EPILOGUE"] != "0" else {
            return .unchanged(function)
        }
        let patterns = analysis.patterns.filter { $0.type == .matmulBiasActivation }
        if patterns.isEmpty {
            return .unchanged(function)
        }

        var newOperations = function.operations
        var changed = false

        // Build op index map by result SSA name
        var opByResult: [TensorID: (op: HLOOperation, index: Int)] = [:]
        for (index, op) in function.operations.enumerated() {
            opByResult[op.result] = (op, index)
        }

        for pattern in patterns {
            guard !pattern.operationIndices.isEmpty else { continue }

            let rootIdx: Int
            let rootOp: HLOOperation
            if let rootName = pattern.metadata.outputTensor, let found = opByResult[rootName] {
                rootIdx = found.index
                rootOp = found.op
            } else if pattern.rootIndex < function.operations.count {
                rootIdx = pattern.rootIndex
                rootOp = function.operations[rootIdx]
            } else {
                continue
            }

            // Find the matmul operation in the pattern
            var matmulOp: HLOOperation?
            for idx in pattern.operationIndices where idx < function.operations.count {
                let op = function.operations[idx]
                if op.kind == .dot || op.kind == .dotGeneral {
                    matmulOp = op
                    break
                }
            }

            guard let matmul = matmulOp, matmul.operands.count >= 2 else { continue }

            let x = matmul.operands[0]  // input [M, K]
            let w = matmul.operands[1]  // weight [K, N]

            // Use the unwrapped 1D bias tensor from pattern metadata (falls back
            // to inspecting the add op if metadata.inputTensor wasn't populated).
            var bias: TensorID? = pattern.metadata.inputTensor
            if bias == nil {
                for idx in pattern.operationIndices where idx < function.operations.count {
                    let op = function.operations[idx]
                    if op.kind == .add && op.operands.count >= 2 {
                        if let defOp = opByResult[op.operands[0]], defOp.op.kind == .dot || defOp.op.kind == .dotGeneral {
                            bias = op.operands[1]
                        } else if let defOp = opByResult[op.operands[1]], defOp.op.kind == .dot || defOp.op.kind == .dotGeneral {
                            bias = op.operands[0]
                        }
                        break
                    }
                }
            }

            guard let biasId = bias else { continue }

            let activation = pattern.metadata.activation ?? "none"

            let configDict: [String: Any] = [
                "activation": activation,
                "trans_a": matmul.attributes.lhsTranspose ?? false,
                "trans_b": matmul.attributes.rhsTranspose ?? false
            ]
            let backendConfig = (try? JSONSerialization.data(withJSONObject: configDict))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"

            var attrs = HLOAttributes()
            attrs.callTargetName = FusedMatMulBiasActivationHandler.targetName
            attrs.backendConfig = backendConfig

            let fusedOp = HLOOperation(
                result: rootOp.result,
                kind: .customCall,
                operands: [x, w, biasId],
                resultType: rootOp.resultType,
                attributes: attrs
            )

            // Replace only the root op; final-dce cleanly removes dead intermediates.
            newOperations[rootIdx] = fusedOp
            changed = true
        }

        if !changed {
            return .unchanged(function)
        }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: newOperations,
            returnValues: function.returnValues
        )

        return PassResult(
            function: newFunction,
            changed: true,
            stats: [
                "operationsFused": patterns.count
            ]
        )
    }
}

/// Elementwise chain fusion pass.
///
/// NOTE: This pass is intentionally a no-op in the current pipeline.
///
/// `ProducerConsumerFusion` (registered earlier in the genericFusion phase) already
/// groups elementwise producer→consumer chains into fused regions. Running a second
/// elementwise-chain pass after it would either find nothing new (redundant work) or,
/// if it also emits custom_calls, create nodes without registered kernel handlers.
/// This stub is kept as a named registration point for future specialised elementwise
/// tiling strategies (e.g. vectorised f16 chains on M3+).
final class ElementwiseChainFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "elementwise-chain-fusion"
    let invalidates: Set<AnalysisType> = []  // no-op — nothing changes

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        return .unchanged(function)
    }
}

/// Residual chain fusion pass.
///
/// NOTE: This pass is intentionally a no-op in the current pipeline.
///
/// The pass correctly detects `residualAdd` patterns from the analysis results but
/// the fusion logic was never implemented — both branches returned `.unchanged`.
/// Emitting custom_calls here would produce nodes without registered handlers
/// (same root cause as the SiblingFusion regression). The residual add pattern
/// (x + f(x)) is handled correctly by MPSGraph's native addition kernel; there is
/// no correctness or performance penalty from leaving it unfused at this level.
/// A future implementation should emit `fused_residual_add` only after a matching
/// Metal kernel is registered in CustomCallHandlers.swift.
final class ResidualChainFusionPass: OptimizationPass, @unchecked Sendable {
    let name = "residual-chain-fusion"
    let invalidates: Set<AnalysisType> = []  // no-op — nothing changes

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        return .unchanged(function)
    }
}

/// Transpose folding pass.
///
/// Folds `transpose(A) @ B` → `dot(A, B, lhsTranspose: true)` and
/// `A @ transpose(B)` → `dot(A, B, rhsTranspose: true)`. Delegates to
/// `TransposeMatmulFoldingPass` in Canonicalizers.swift, which is the canonical
/// fold logic shared with the eager-execution optimizer pipeline. The Metal
/// code generator honours `lhsTranspose`/`rhsTranspose` (see `swapLastTwoDimPositions`
/// in CodeGenerator.swift::generateMatMulSource), and MPSGraphCompiler.compileDot
/// re-applies an explicit transpose for the MPSGraph backend.
final class TransposeFoldingPass: OptimizationPass, @unchecked Sendable {
    let name = "transpose-folding"
    let invalidates: Set<AnalysisType> = [.shapes, .lifetimes, .dependencies]

    private let inner = TransposeMatmulFoldingPass()

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        return inner.run(on: function, analysis: analysis)
    }
}

/// Memory-aware scheduler pass.
///
/// Reorders operations to reduce peak live-tensor memory without changing semantics.
///
/// **Algorithm** (greedy list scheduling):
/// 1. Build a use-def graph to find which operations are ready (all operands defined).
/// 2. At each step, from the set of *ready* operations pick the one whose inputs have
///    the highest total byte size — scheduling it earliest frees those tensors sooner.
/// 3. Repeat until all operations are scheduled.
///
/// This is a lightweight O(n²) pass that is effective for the typical HLO graphs
/// produced by MetalHLO (few hundred nodes). It does not move operations across
/// control-flow boundaries.
final class MemoryAwareSchedulerPass: OptimizationPass, @unchecked Sendable {
    let name = "memory-aware-scheduler"
    let invalidates: Set<AnalysisType> = [.lifetimes]

    func run(on function: HLOFunction, analysis: AnalysisResults) -> PassResult {
        let ops = function.operations
        guard ops.count > 1 else { return .unchanged(function) }

        // Build a set of values defined by function inputs.
        var defined = Set<TensorID>(function.inputs.map { $0.name })

        // Map from result → index in original array for deduplication.
        var resultToOriginalIndex: [TensorID: Int] = [:]
        for (i, op) in ops.enumerated() {
            resultToOriginalIndex[op.result] = i
        }

        var scheduled: [HLOOperation] = []
        scheduled.reserveCapacity(ops.count)
        var remaining = ops  // mutable working copy

        while !remaining.isEmpty {
            // Collect indices of ready operations (all operands already defined).
            var readyIndices: [Int] = []
            for (i, op) in remaining.enumerated() {
                if op.operands.allSatisfy({ defined.contains($0) }) {
                    readyIndices.append(i)
                }
            }

            // Should always have at least one ready op in a valid, acyclic IR.
            // Fall back to the first remaining op to avoid an infinite loop on
            // malformed IR (e.g. cycles introduced by a buggy earlier pass).
            guard !readyIndices.isEmpty else {
                let fallback = remaining.removeFirst()
                defined.insert(fallback.result)
                scheduled.append(fallback)
                continue
            }

            // Among ready ops, pick the one with the largest total operand byte size.
            // Scheduling high-fan-in ops early frees their large inputs sooner.
            let bestIdx = readyIndices.max(by: { a, b in
                inputBytes(remaining[a], analysis: analysis) <
                inputBytes(remaining[b], analysis: analysis)
            })!

            let chosen = remaining.remove(at: bestIdx)
            defined.insert(chosen.result)
            scheduled.append(chosen)
        }

        // If the order is unchanged, avoid rebuilding the function.
        let orderChanged = zip(ops, scheduled).contains { $0.result != $1.result }
        guard orderChanged else { return .unchanged(function) }

        let newFunction = HLOFunction(
            name: function.name,
            inputs: function.inputs,
            outputTypes: function.outputTypes,
            operations: scheduled,
            returnValues: function.returnValues
        )
        return PassResult(
            function: newFunction,
            changed: true,
            stats: ["ops_reordered": scheduled.count]
        )
    }

    /// Returns the total byte size of all input tensors for an operation.
    private func inputBytes(_ op: HLOOperation, analysis: AnalysisResults) -> Int {
        return op.operands.reduce(0) { acc, operand in
            guard let shape = analysis.shapes[operand] else { return acc }
            let elementType = analysis.elementTypes[operand] ?? .float32
            let elementCount = shape.reduce(1, *)
            return acc + elementCount * elementType.byteSize
        }
    }
}
