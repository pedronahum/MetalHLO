// MPSGraphCompiler.swift
// MetalHLOCore
//
// Compiles HLOModule to MPSGraph.

import Metal
@preconcurrency import MetalPerformanceShadersGraph

/// Compiles an HLOModule to an executable MPSGraph.
///
/// `MPSGraphCompiler` translates HLO operations to their MPSGraph equivalents
/// and produces a compiled graph ready for execution.
public final class MPSGraphCompiler {

    // MARK: - Properties

    private let device: MTLDevice
    private let graph: MPSGraph
    private var valueMap: [String: MPSGraphTensor] = [:]
    private var typeMap: [String: TensorType] = [:]
    private var scalarConstantMap: [String: Double] = [:]  // Track scalar constants for ops like pad
    private var tupleOutputCounts: [String: Int] = [:]  // Track multi-output operations (while, if)
    private var currentModule: HLOModule?  // Module reference for function call resolution
    private var constantOperations: [String: HLOOperation] = [:]  // Track constant ops for reshape fusion

    // MARK: - Initialization

    /// Creates a new compiler for the given Metal device.
    ///
    /// - Parameter device: The Metal device to compile for.
    public init(device: MTLDevice) {
        self.device = device
        self.graph = MPSGraph()
    }

    // MARK: - Compilation

    /// Compiles an HLOModule to a CompiledGraph.
    ///
    /// - Parameter module: The HLO module to compile.
    /// - Throws: `CompilationError` if compilation fails.
    /// - Returns: A compiled graph ready for execution.
    public func compile(module: HLOModule) throws -> CompiledGraph {
        currentModule = module
        let function = module.function

        // Detect host-SVD shortcut: a `jnp.linalg.svd` function lowers to one
        // `@lapack_sgesdd_ffi` custom_call (routed to native `.svd` ops by the
        // parser) wrapped in an info-check that is a no-op when info == 0. MPSGraph
        // has no SVD kernel, so the whole function is executed host-side via
        // Accelerate LAPACK. When detected we build a trivial valid graph (to
        // satisfy the executable field) and let MetalExecutor bypass it entirely.
        if let svdShortcut = Self.detectHostSvdShortcut(function: function) {
            return try buildHostSvdGraph(function: function, shortcut: svdShortcut)
        }

        // Detect host-QR shortcut: a `jnp.linalg.qr` function lowers to a
        // `@lapack_sgeqrf_ffi` + `@lapack_sorgqr_ffi` pair (routed to native `.qr`
        // ops by the parser) plus a slice/select wrapper that forms R. MPSGraph has
        // no QR kernel, so the whole function — Q and R — is computed host-side via
        // Accelerate LAPACK against the shared unified-memory input buffer.
        if let qrShortcut = Self.detectHostQrShortcut(function: function) {
            return try buildHostLinalgGraph(function: function, hostQrShortcut: qrShortcut)
        }

        // Detect host-eigh shortcut: a `jnp.linalg.eigh` function lowers to one
        // `@lapack_ssyevd_ffi` custom_call (routed to native `.eigh` ops by the
        // parser) wrapped in an info-check that is a no-op when info == 0. MPSGraph
        // has no symmetric-eigendecomposition kernel, so the whole function — w and
        // v — is computed host-side via Accelerate LAPACK against the shared
        // unified-memory input buffer.
        if let eighShortcut = Self.detectHostEighShortcut(function: function) {
            return try buildHostLinalgGraph(function: function, hostEighShortcut: eighShortcut)
        }

        // Detect Flash Attention shortcut: if the function is a single SDPA op with
        // direct function inputs, we can bypass MPSGraph at execution time and run
        // FlashAttentionTiledKernel directly against the input MTLBuffers.
        let flashShortcut = Self.detectFlashAttentionShortcut(function: function)

        // Detect elementwise shortcut: single-op functions (softmax, gelu, tanh, sigmoid, exp)
        // that map a direct function input to the function output bypass MPSGraph entirely.
        let elementwiseShortcut = Self.detectElementwiseShortcut(function: function)

        // Detect embedded attention split: multi-op functions containing exactly one SDPA op
        // are split into pre/post MPSGraph sub-graphs with the Metal Flash Attention kernel
        // executing the attention stage.
        let embeddedAttentionSplit = EmbeddedAttentionSplitter.detectSplit(
            function: function,
            device: device
        )

        // Create placeholders for inputs
        var inputTensors: [MPSGraphTensor] = []
        for input in function.inputs {
            let placeholder = graph.placeholder(
                shape: input.type.mpsShape,
                dataType: input.type.elementType.mpsDataType,
                name: input.name
            )
            valueMap[input.name] = placeholder
            typeMap[input.name] = input.type
            inputTensors.append(placeholder)
        }

        // Pass 1: Pre-compile all constants so they're available regardless of
        // definition order. JAX/StableHLO may emit constants after their first use
        // when multiple functions are involved.
        var precompiledConstants = 0
        for operation in function.operations where operation.kind == .constant {
            let resultTensor = try compileOperation(operation)
            valueMap[operation.result] = resultTensor
            typeMap[operation.result] = operation.resultType
            constantOperations[operation.result] = operation
            precompiledConstants += 1
            mpsOpLog(operation, resultTensor)
        }
        fputs("[MetalHLO] Pre-compiled \(precompiledConstants) constants, \(function.operations.count) total ops in '\(function.name)'\n", stderr)

        // Pass 2: Compile remaining operations in order
        for operation in function.operations where operation.kind != .constant {
            let resultTensor = try compileOperation(operation)
            valueMap[operation.result] = resultTensor
            typeMap[operation.result] = operation.resultType
            mpsOpLog(operation, resultTensor)
        }
        mpsOpLogFlush()

        // Get output tensors
        var outputTensors: [MPSGraphTensor] = []
        for returnValue in function.returnValues {
            guard let tensor = valueMap[returnValue] else {
                throw CompilationError.undefinedValue(returnValue)
            }
            outputTensors.append(tensor)
        }

        // Compile the graph
        let mpsDevice = MPSGraphDevice(mtlDevice: device)
        var feeds: [MPSGraphTensor: MPSGraphShapedType] = [:]
        for (tensor, input) in zip(inputTensors, function.inputs) {
            feeds[tensor] = MPSGraphShapedType(
                shape: input.type.mpsShape,
                dataType: input.type.elementType.mpsDataType
            )
        }

        let executable = graph.compile(
            with: mpsDevice,
            feeds: feeds,
            targetTensors: outputTensors,
            targetOperations: nil,
            compilationDescriptor: nil
        )

        let inTypes = function.inputs.map { $0.type }
        return CompiledGraph(
            executable: executable,
            graph: graph,
            inputTensors: inputTensors,
            outputTensors: outputTensors,
            inputTypes: inTypes,
            outputTypes: function.outputTypes,
            device: device,
            cachedInputNSShapes: inTypes.map { $0.shape.map { NSNumber(value: $0) } },
            cachedInputMPSDataTypes: inTypes.map { $0.elementType.mpsDataType },
            flashAttentionShortcut: flashShortcut,
            elementwiseShortcut: elementwiseShortcut,
            embeddedAttentionSplit: embeddedAttentionSplit
        )
    }

    /// Detects whether the function is a `jnp.linalg.svd` decomposition that can
    /// be executed host-side via Accelerate LAPACK.
    ///
    /// Conditions:
    /// - The body contains `.svd` ops (parser-routed from `@lapack_sgesdd_ffi`).
    /// - All `.svd` ops read the same single direct function input (matrix A).
    /// - Every function return value traces back (through the info-check select /
    ///   broadcast wrapper) to one of the `.svd` results, so the program output is
    ///   exactly (some ordering of) U / S / Vh.
    private static func detectHostSvdShortcut(function: HLOFunction) -> HostSvdShortcut? {
        let svdOps = function.operations.filter { $0.kind == .svd }
        guard !svdOps.isEmpty else { return nil }

        // All SVD components must read the same input operand.
        guard let inputName = svdOps.first?.operands.first,
              svdOps.allSatisfy({ $0.operands.first == inputName })
        else { return nil }

        // That operand must be a direct function input.
        let inputNames = function.inputs.map { $0.name }
        guard let inputIndex = inputNames.firstIndex(of: inputName) else { return nil }

        // Input matrix shape (M×N) and full_matrices flag.
        let inShape = function.inputs[inputIndex].type.shape
        guard inShape.count == 2 else { return nil }
        let rows = inShape[0]
        let cols = inShape[1]
        let full = svdOps.first?.attributes.fullMatrices ?? true

        // Map each .svd result name → its component (0=U, 1=S, 2=Vh).
        var svdResultComponent: [String: Int] = [:]
        for op in svdOps {
            svdResultComponent[op.result] = op.attributes.tupleIndex ?? 0
        }

        // Build a producer index for tracing return values back to a .svd result.
        var producer: [String: HLOOperation] = [:]
        for op in function.operations { producer[op.result] = op }

        // Trace a value back through the info-check wrapper (select / broadcast /
        // convert / reshape — all identity on the value path here) to the SVD
        // component it ultimately carries.
        func componentFor(_ name: String, depth: Int = 0) -> Int? {
            if depth > 64 { return nil }
            if let comp = svdResultComponent[name] { return comp }
            guard let op = producer[name] else { return nil }
            switch op.kind {
            case .select:
                // select(pred, on_true, on_false): the real value is on_true;
                // on_false is the NaN fill used only when info != 0.
                guard op.operands.count >= 2 else { return nil }
                return componentFor(op.operands[1], depth: depth + 1)
            case .broadcastInDim, .convert, .reshape, .transpose:
                guard let first = op.operands.first else { return nil }
                return componentFor(first, depth: depth + 1)
            default:
                return nil
            }
        }

        var outputComponents: [Int] = []
        for ret in function.returnValues {
            guard let comp = componentFor(ret) else { return nil }
            outputComponents.append(comp)
        }
        // Must produce exactly the three components (in some order); reject
        // anything that mixes SVD with other unrelated outputs.
        guard !outputComponents.isEmpty else { return nil }

        return HostSvdShortcut(
            inputIndex: inputIndex,
            rows: rows,
            cols: cols,
            fullMatrices: full,
            outputComponents: outputComponents
        )
    }

    /// Builds a CompiledGraph for a host-executed SVD.
    private func buildHostSvdGraph(
        function: HLOFunction,
        shortcut: HostSvdShortcut
    ) throws -> CompiledGraph {
        return try buildHostLinalgGraph(
            function: function,
            inputIndex: shortcut.inputIndex,
            hostSvdShortcut: shortcut
        )
    }

    /// Builds a CompiledGraph for a host-executed linear-algebra decomposition
    /// (SVD or QR). The MPSGraph itself is a trivial identity (the input matrix
    /// passed straight to a single output) purely to satisfy the non-optional
    /// `executable` field; MetalExecutor bypasses it via the host shortcut before
    /// the graph is ever run.
    private func buildHostLinalgGraph(
        function: HLOFunction,
        inputIndex: Int? = nil,
        hostSvdShortcut: HostSvdShortcut? = nil,
        hostQrShortcut: HostQrShortcut? = nil,
        hostEighShortcut: HostEighShortcut? = nil
    ) throws -> CompiledGraph {
        let matrixIndex = inputIndex ?? hostQrShortcut?.inputIndex
            ?? hostEighShortcut?.inputIndex ?? 0
        var inputTensors: [MPSGraphTensor] = []
        for input in function.inputs {
            let placeholder = graph.placeholder(
                shape: input.type.mpsShape,
                dataType: input.type.elementType.mpsDataType,
                name: input.name
            )
            inputTensors.append(placeholder)
        }
        // A trivial target so MPSGraph has something to compile.
        let dummyOutput = graph.identity(with: inputTensors[matrixIndex], name: "linalg_dummy")

        let mpsDevice = MPSGraphDevice(mtlDevice: device)
        var feeds: [MPSGraphTensor: MPSGraphShapedType] = [:]
        for (tensor, input) in zip(inputTensors, function.inputs) {
            feeds[tensor] = MPSGraphShapedType(
                shape: input.type.mpsShape,
                dataType: input.type.elementType.mpsDataType
            )
        }
        let executable = graph.compile(
            with: mpsDevice,
            feeds: feeds,
            targetTensors: [dummyOutput],
            targetOperations: nil,
            compilationDescriptor: nil
        )

        let inTypes = function.inputs.map { $0.type }
        var compiled = CompiledGraph(
            executable: executable,
            graph: graph,
            inputTensors: inputTensors,
            outputTensors: [dummyOutput],
            inputTypes: inTypes,
            outputTypes: function.outputTypes,
            device: device,
            cachedInputNSShapes: inTypes.map { $0.shape.map { NSNumber(value: $0) } },
            cachedInputMPSDataTypes: inTypes.map { $0.elementType.mpsDataType },
            flashAttentionShortcut: nil,
            elementwiseShortcut: nil,
            embeddedAttentionSplit: nil
        )
        compiled.hostSvdShortcut = hostSvdShortcut
        compiled.hostQrShortcut = hostQrShortcut
        compiled.hostEighShortcut = hostEighShortcut
        return compiled
    }

    /// Detects whether the function is a `jnp.linalg.qr` decomposition that can be
    /// executed host-side via Accelerate LAPACK.
    ///
    /// Conditions (mirroring the SVD detector):
    /// - The body contains `.qr` ops (parser-routed from `@lapack_sgeqrf_ffi` /
    ///   `@lapack_sorgqr_ffi`).
    /// - All `.qr` ops read the same single direct function input (matrix A).
    /// - Every function return value traces back — through the R-forming
    ///   slice/select/pad/broadcast/iota-free wrapper — to one of the `.qr`
    ///   results, so the program output is exactly (Q, R) in some order.
    private static func detectHostQrShortcut(function: HLOFunction) -> HostQrShortcut? {
        let qrOps = function.operations.filter { $0.kind == .qr }
        guard !qrOps.isEmpty else { return nil }

        // All QR components must read the same input operand.
        guard let inputName = qrOps.first?.operands.first,
              qrOps.allSatisfy({ $0.operands.first == inputName })
        else { return nil }

        // That operand must be a direct function input.
        let inputNames = function.inputs.map { $0.name }
        guard let inputIndex = inputNames.firstIndex(of: inputName) else { return nil }

        // Input matrix shape (M×N).
        let inShape = function.inputs[inputIndex].type.shape
        guard inShape.count == 2 else { return nil }
        let rows = inShape[0]
        let cols = inShape[1]

        // The Q `.qr` op (component 0) carries Q's result shape, whose column
        // count distinguishes reduced (min(M,N)) from complete (M).
        guard let qOp = qrOps.first(where: { ($0.attributes.tupleIndex ?? 1) == 0 }),
              qOp.resultType.shape.count == 2
        else { return nil }
        let qCols = qOp.resultType.shape[1]

        // Map each `.qr` result name → its component (0 = Q, 1 = factored matrix).
        var qrResultComponent: [String: Int] = [:]
        for op in qrOps { qrResultComponent[op.result] = op.attributes.tupleIndex ?? 1 }

        // Producer index for tracing return values back to a `.qr` result.
        var producer: [String: HLOOperation] = [:]
        for op in function.operations { producer[op.result] = op }

        // Trace a value back through the R-forming wrapper. The R path is
        // select(GE-mask, 0, factored) over an optional slice of the factored
        // matrix; the Q path is the raw `.qr` Q result. select/slice/pad/
        // broadcast/convert/reshape/transpose are identity on the value path here.
        func componentFor(_ name: String, depth: Int = 0) -> Int? {
            if depth > 64 { return nil }
            if let comp = qrResultComponent[name] { return comp }
            guard let op = producer[name] else { return nil }
            switch op.kind {
            case .select:
                // select(pred, on_true=0-fill, on_false=factored): the real value
                // is on_false (operand index 2).
                guard op.operands.count >= 3 else { return nil }
                return componentFor(op.operands[2], depth: depth + 1)
            case .slice, .pad, .broadcastInDim, .convert, .reshape, .transpose:
                guard let first = op.operands.first else { return nil }
                return componentFor(first, depth: depth + 1)
            default:
                return nil
            }
        }

        var outputComponents: [Int] = []
        for ret in function.returnValues {
            guard let comp = componentFor(ret) else { return nil }
            outputComponents.append(comp)
        }
        guard !outputComponents.isEmpty else { return nil }

        return HostQrShortcut(
            inputIndex: inputIndex,
            rows: rows,
            cols: cols,
            qColumns: qCols,
            outputComponents: outputComponents
        )
    }

    /// Detects whether the function is a `jnp.linalg.eigh` decomposition that can
    /// be executed host-side via Accelerate LAPACK.
    ///
    /// Conditions (mirroring the SVD detector):
    /// - The body contains `.eigh` ops (parser-routed from `@lapack_ssyevd_ffi`).
    /// - All `.eigh` ops read the same single direct function input (matrix A,
    ///   already symmetrized by the `(A + Aᵀ)/2` lowering preamble — but we read
    ///   the raw function input and symmetrize again host-side for robustness).
    /// - Every function return value traces back — through the info-check
    ///   select/broadcast wrapper — to one of the `.eigh` results, so the program
    ///   output is exactly (w, v) in some order.
    private static func detectHostEighShortcut(function: HLOFunction) -> HostEighShortcut? {
        let eighOps = function.operations.filter { $0.kind == .eigh }
        guard !eighOps.isEmpty else { return nil }

        // All eigh components must read the same operand.
        guard let eighInput = eighOps.first?.operands.first,
              eighOps.allSatisfy({ $0.operands.first == eighInput })
        else { return nil }

        // Producer index for tracing values back to a function input.
        var producer: [String: HLOOperation] = [:]
        for op in function.operations { producer[op.result] = op }
        let inputNames = function.inputs.map { $0.name }

        // The eigh operand is the symmetrized matrix `(A + Aᵀ)/2`, not the raw
        // function input. Trace it back through that symmetrize preamble
        // (transpose / add / divide / broadcast / multiply / convert) to the
        // underlying function input A; the host executor re-symmetrizes A itself,
        // so we only need the input index and shape.
        func traceToInput(_ name: String, depth: Int = 0) -> Int? {
            if depth > 64 { return nil }
            if let idx = inputNames.firstIndex(of: name) { return idx }
            guard let op = producer[name] else { return nil }
            switch op.kind {
            case .transpose, .add, .divide, .multiply, .broadcastInDim, .convert, .subtract:
                for operand in op.operands {
                    if let idx = traceToInput(operand, depth: depth + 1) { return idx }
                }
                return nil
            default:
                return nil
            }
        }
        guard let inputIndex = traceToInput(eighInput) else { return nil }

        // Input matrix shape (N×N).
        let inShape = function.inputs[inputIndex].type.shape
        guard inShape.count == 2, inShape[0] == inShape[1] else { return nil }
        let n = inShape[0]

        // UPLO triangle the routine reads (decoded from the backend_config `uplo`
        // byte onto `.lower`). The lowering symmetrizes A first, so the values are
        // independent of this; we honor it anyway when reading the triangle.
        let lower = eighOps.first?.attributes.lower ?? true

        // Map each `.eigh` result name → its component (0 = w, 1 = v).
        var eighResultComponent: [String: Int] = [:]
        for op in eighOps { eighResultComponent[op.result] = op.attributes.tupleIndex ?? 0 }

        // Trace a value back through the info-check wrapper (select / broadcast /
        // convert / reshape / transpose — all identity on the value path here) to
        // the eigh component it ultimately carries.
        func componentFor(_ name: String, depth: Int = 0) -> Int? {
            if depth > 64 { return nil }
            if let comp = eighResultComponent[name] { return comp }
            guard let op = producer[name] else { return nil }
            switch op.kind {
            case .select:
                // select(pred, on_true=value, on_false=NaN-fill): the real value is
                // on_true (operand index 1).
                guard op.operands.count >= 2 else { return nil }
                return componentFor(op.operands[1], depth: depth + 1)
            case .broadcastInDim, .convert, .reshape, .transpose:
                guard let first = op.operands.first else { return nil }
                return componentFor(first, depth: depth + 1)
            default:
                return nil
            }
        }

        var outputComponents: [Int] = []
        for ret in function.returnValues {
            guard let comp = componentFor(ret) else { return nil }
            outputComponents.append(comp)
        }
        guard !outputComponents.isEmpty else { return nil }

        return HostEighShortcut(
            inputIndex: inputIndex,
            n: n,
            lower: lower,
            outputComponents: outputComponents
        )
    }

    /// Detects whether the function qualifies for direct Flash Attention Metal kernel execution.
    ///
    /// Conditions:
    /// - Exactly one operation in the function body
    /// - That operation is `custom_call @fused_scaled_dot_product_attention`
    /// - All Q, K, V operands are direct function inputs (not computed intermediate values)
    /// - The result feeds the function return
    private static func detectFlashAttentionShortcut(function: HLOFunction) -> FlashAttentionShortcut? {
        guard function.operations.count == 1,
              let op = function.operations.first,
              op.kind == .customCall,
              op.attributes.callTargetName == "fused_scaled_dot_product_attention",
              op.operands.count >= 3
        else { return nil }

        // Check that Q, K, V operands are all direct function inputs
        let inputNames = function.inputs.map { $0.name }
        let inputIndices = op.operands.prefix(3).compactMap { operand in
            inputNames.firstIndex(of: operand)
        }
        guard inputIndices.count == 3 else { return nil }

        // Check the result is returned
        guard function.returnValues.contains(op.result) else { return nil }

        // Extract shape from result type: [batch, heads, seqQ, headDim]
        let shape = op.resultType.shape
        guard shape.count == 4 else { return nil }
        let batchSize = shape[0]
        let numHeads  = shape[1]
        let seqLenQ   = shape[2]
        let headDim   = shape[3]

        // Extract seqLenKV from K input type
        let kInputIndex = inputIndices[1]
        let kShape = function.inputs[kInputIndex].type.shape
        guard kShape.count == 4 else { return nil }
        let seqLenKV = kShape[2]

        // Parse scale and isCausal from backend config JSON
        var scale: Float = 1.0 / sqrt(Float(headDim))
        var isCausal = false
        if let configStr = op.attributes.backendConfig,
           let data = configStr.data(using: .utf8),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let s = json["scale"] as? Double { scale = Float(s) }
            if let c = json["is_causal"] as? Bool { isCausal = c }
        }

        let isFloat16 = (op.resultType.elementType == .float16)

        return FlashAttentionShortcut(
            qIndex:    inputIndices[0],
            kIndex:    inputIndices[1],
            vIndex:    inputIndices[2],
            batchSize: batchSize,
            numHeads:  numHeads,
            seqLenQ:   seqLenQ,
            seqLenKV:  seqLenKV,
            headDim:   headDim,
            scale:     scale,
            isCausal:  isCausal,
            isFloat16: isFloat16
        )
    }

    /// Detects whether the function qualifies for direct elementwise Metal kernel execution.
    ///
    /// Conditions:
    /// - Exactly one operation in the function body
    /// - Single input operand that is a direct function input
    /// - Result feeds the function return
    /// - Op kind is one of: tanh, logistic (sigmoid), exponential, or customCall
    ///   with target "fused_gelu" or "fused_softmax"
    private static func detectElementwiseShortcut(function: HLOFunction) -> ElementwiseShortcut? {
        guard function.operations.count == 1,
              let op = function.operations.first,
              op.operands.count >= 1,
              function.returnValues.contains(op.result)
        else { return nil }

        // Input must be a direct function input (not an intermediate value)
        let inputNames = function.inputs.map { $0.name }
        guard let inputIndex = inputNames.firstIndex(of: op.operands[0]) else { return nil }

        let shape = op.resultType.shape
        let totalElements = shape.reduce(1, *)
        let isFloat16 = (op.resultType.elementType == .float16)

        let kernelOp: ElementwiseKernelOp
        switch op.kind {
        case .tanh:
            kernelOp = .tanh
        case .logistic:
            kernelOp = .sigmoid
        case .exponential:
            kernelOp = .exp
        case .customCall:
            guard let target = op.attributes.callTargetName else { return nil }
            switch target {
            case "fused_gelu":
                kernelOp = .gelu
            case "fused_softmax":
                // Softmax operates on the last dimension; batchSize = product of all other dims
                let rank = shape.count
                let seqLen = rank > 0 ? shape[rank - 1] : 1
                let batchSize = totalElements / max(seqLen, 1)
                kernelOp = .softmax(batchSize: batchSize, seqLen: seqLen)
            default:
                return nil
            }
        default:
            return nil
        }

        return ElementwiseShortcut(
            op: kernelOp,
            inputIndex: inputIndex,
            totalElements: totalElements,
            shape: shape,
            isFloat16: isFloat16
        )
    }

    // MARK: - Operation Compilation

    private func compileOperation(_ op: HLOOperation) throws -> MPSGraphTensor {
        switch op.kind {
        // Binary arithmetic
        case .add:
            return try compileBinaryOp(op) { graph.addition($0, $1, name: op.result) }
        case .subtract:
            return try compileBinaryOp(op) { graph.subtraction($0, $1, name: op.result) }
        case .multiply:
            return try compileBinaryOp(op) { graph.multiplication($0, $1, name: op.result) }
        case .divide:
            return try compileBinaryOp(op) { graph.division($0, $1, name: op.result) }
        case .remainder:
            return try compileBinaryOp(op) { graph.modulo($0, $1, name: op.result) }
        case .maximum:
            return try compileBinaryOp(op) { graph.maximum($0, $1, name: op.result) }
        case .minimum:
            return try compileBinaryOp(op) { graph.minimum($0, $1, name: op.result) }
        case .power:
            return try compileBinaryOp(op) { graph.power($0, $1, name: op.result) }

        // Unary operations
        case .negate:
            return try compileUnaryOp(op) { graph.negative(with: $0, name: op.result) }
        case .abs:
            return try compileUnaryOp(op) { graph.absolute(with: $0, name: op.result) }
        case .exponential:
            return try compileUnaryOp(op) { graph.exponent(with: $0, name: op.result) }
        case .log:
            return try compileUnaryOp(op) { graph.logarithm(with: $0, name: op.result) }
        case .sqrt:
            return try compileUnaryOp(op) { graph.squareRoot(with: $0, name: op.result) }
        case .rsqrt:
            return try compileUnaryOp(op) { graph.reverseSquareRoot(with: $0, name: op.result) }
        case .sine:
            return try compileUnaryOp(op) { graph.sin(with: $0, name: op.result) }
        case .cosine:
            return try compileUnaryOp(op) { graph.cos(with: $0, name: op.result) }
        case .tanh:
            return try compileUnaryOp(op) { graph.tanh(with: $0, name: op.result) }
        case .floor:
            return try compileUnaryOp(op) { graph.floor(with: $0, name: op.result) }
        case .ceil:
            return try compileUnaryOp(op) { graph.ceil(with: $0, name: op.result) }
        case .sign:
            return try compileUnaryOp(op) { graph.sign(with: $0, name: op.result) }
        case .not:
            return try compileUnaryOp(op) { graph.not(with: $0, name: op.result) }
        case .tan:
            return try compileUnaryOp(op) { graph.tan(with: $0, name: op.result) }
        case .atan2:
            return try compileBinaryOp(op) { graph.atan2(withPrimaryTensor: $0, secondaryTensor: $1, name: op.result) }
        case .logistic:
            return try compileUnaryOp(op) { graph.sigmoid(with: $0, name: op.result) }
        case .isFinite:
            return try compileUnaryOp(op) { graph.isFinite(with: $0, name: op.result) }

        // Additional math operations
        case .expm1:
            return try compileExpm1(op)
        case .log1p:
            return try compileLog1p(op)
        case .cbrt:
            return try compileCbrt(op)
        case .roundNearestAfz:
            return try compileUnaryOp(op) { graph.round(with: $0, name: op.result) }
        case .roundNearestEven:
            return try compileUnaryOp(op) { graph.rint(with: $0, name: op.result) }
        case .popcnt:
            return try compilePopcnt(op)

        // Shift operations
        case .shiftLeft:
            return try compileShiftLeft(op)
        case .shiftRightArithmetic:
            return try compileBinaryOp(op) { graph.bitwiseRightShift($0, $1, name: op.result) }
        case .shiftRightLogical:
            return try compileShiftRightLogical(op)

        // Complex number operations
        case .complex:
            return try compileComplex(op)
        case .real:
            return try compileReal(op)
        case .imag:
            return try compileImag(op)

        // Type conversion
        case .convert:
            return try compileConvert(op)
        case .bitcastConvert:
            return try compileBitcastConvert(op)
        case .reducePrecision:
            return try compileReducePrecision(op)

        // Matrix operations
        case .dot:
            return try compileDot(op)
        case .dotGeneral:
            return try compileDotGeneral(op)
        case .transpose:
            return try compileTranspose(op)
        case .reshape:
            return try compileReshape(op)
        case .broadcastInDim:
            return try compileBroadcast(op)
        case .reverse:
            return try compileReverse(op)
        case .dynamicBroadcastInDim:
            return try compileDynamicBroadcast(op)
        case .dynamicReshape:
            return try compileDynamicReshape(op)

        // Convolution
        case .convolution:
            return try compileConvolution(op)

        // Reductions
        case .reduce:
            return try compileReduce(op)
        case .reduceArg:
            return try compileReduceArg(op)
        case .reduceWindow:
            return try compileReduceWindow(op)
        case .selectAndScatter:
            return try compileSelectAndScatter(op)

        // Linear algebra
        case .triangularSolve:
            return try compileTriangularSolve(op)
        case .cholesky:
            return try compileCholesky(op)
        case .allReduce:
            // Single-replica all_reduce is the identity and is alias-eliminated
            // in the parser before any backend sees it; multi-device reduction
            // is handled by the distributed runtime. Reaching the MPSGraph
            // compiler means neither happened — fail loudly rather than drop the
            // collective and compute a wrong (un-reduced) result.
            throw CompilationError.unsupportedOperation(
                "all_reduce reached MPSGraph compile — single-replica should be alias-eliminated; "
                + "multi-device all_reduce is not yet supported on this backend")
        case .svd:
            // SVD runs host-side via the hostSvdShortcut path; the whole function
            // is detected and bypassed before the graph is built, so reaching the
            // MPSGraph compiler here means the surrounding info-check wrapper did
            // not match the expected shape. Fail loudly rather than emit wrong math.
            throw CompilationError.unsupportedOperation(
                "svd reached MPSGraph compile — expected host-SVD shortcut to handle the whole function")
        case .qr:
            // QR runs host-side via the hostQrShortcut path; the whole function is
            // detected and bypassed before the graph is built, so reaching the
            // MPSGraph compiler here means the surrounding R-forming wrapper did not
            // match the expected shape. Fail loudly rather than emit wrong math.
            throw CompilationError.unsupportedOperation(
                "qr reached MPSGraph compile — expected host-QR shortcut to handle the whole function")
        case .eigh:
            // eigh runs host-side via the hostEighShortcut path; the whole function
            // is detected and bypassed before the graph is built, so reaching the
            // MPSGraph compiler here means the surrounding info-check wrapper did not
            // match the expected shape. Fail loudly rather than emit wrong math.
            throw CompilationError.unsupportedOperation(
                "eigh reached MPSGraph compile — expected host-eigh shortcut to handle the whole function")

        // Normalization
        case .batchNormInference:
            return try compileBatchNormInference(op)
        case .batchNormTraining:
            return try compileBatchNormTraining(op)
        case .batchNormGrad:
            return try compileBatchNormGrad(op)

        // FFT
        case .fft:
            return try compileFFT(op)

        // Sort
        case .sort:
            return try compileSort(op)

        case .sortResult:
            return try compileSortResult(op)

        // Top-k over the last axis (jax.lax.top_k), split into a values op and
        // an indices op by the parser.
        case .topKValues:
            return try compileTopK(op, emitIndices: false)
        case .topKIndices:
            return try compileTopK(op, emitIndices: true)

        // Comparison
        case .compare:
            return try compileCompare(op)
        case .select:
            return try compileSelect(op)
        case .clamp:
            return try compileClamp(op)

        // Indexing
        case .slice:
            return try compileSlice(op)
        case .dynamicSlice:
            return try compileDynamicSlice(op)
        case .dynamicUpdateSlice:
            return try compileDynamicUpdateSlice(op)
        case .pad:
            return try compilePad(op)
        case .dynamicPad:
            return try compileDynamicPad(op)
        case .concatenate:
            return try compileConcatenate(op)
        case .gather:
            return try compileGather(op)
        case .dynamicGather:
            return try compileDynamicGather(op)
        case .scatter:
            return try compileScatter(op)

        // Constants
        case .constant:
            return try compileConstant(op)

        // RNG
        case .rng:
            return try compileRNG(op)
        case .rngBitGenerator:
            return try compileRngBitGenerator(op)

        // Bitwise - need special handling for boolean (int1) types
        case .and:
            return try compileLogicalAnd(op)
        case .or:
            return try compileLogicalOr(op)
        case .xor:
            return try compileLogicalXor(op)

        // Iota
        case .iota:
            return try compileIota(op)
        case .dynamicIota:
            return try compileDynamicIota(op)

        // Map
        case .map:
            return try compileMap(op)

        // Control flow
        case .whileOp:
            return try compileWhile(op)
        case .ifOp:
            return try compileIf(op)
        case .caseOp:
            // stablehlo.case is expanded into inlined branches + an index-select
            // chain in the parser, so it never reaches the MPSGraph backend.
            throw CompilationError.unsupportedOperation("case (should be expanded by the parser)")

        case .clz:
            return try compileCLZ(op)

        // Quantization
        case .uniformQuantize:
            return try compileQuantize(op)
        case .uniformDequantize:
            return try compileDequantize(op)

        // Tuple operations (eliminated during parsing — should never reach here)
        case .tuple, .getTupleElement:
            throw CompilationError.unsupportedOperation("tuple operations should be eliminated during parsing")

        case .optimizationBarrier:
            let passIdx = op.attributes.axis ?? 0
            guard passIdx >= 0 && passIdx < op.operands.count else {
                throw CompilationError.wrongOperandCount(expected: passIdx + 1, got: op.operands.count)
            }
            return try getOperand(op.operands[passIdx])

        // Custom calls (fused operations from Magma)
        case .customCall:
            return try compileCustomCall(op)

        // Function calls — inline the called function
        case .call:
            return try compileCall(op)
        }
    }

    // MARK: - Custom Call Compilation

    private func compileCustomCall(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Extract target name from attributes
        guard let target = op.attributes.callTargetName else {
            throw CompilationError.missingAttribute("call_target_name", operation: "custom_call")
        }

        // Get the handler for this target
        guard let handler = CustomCallRegistry.shared.handler(for: target) else {
            throw CompilationError.unsupportedOperation("custom_call:\(target)")
        }

        // Resolve input operands
        var inputs: [MPSGraphTensor] = []
        for operandName in op.operands {
            let tensor = try getOperand(operandName)
            inputs.append(tensor)
        }

        // Parse backend config
        let backendConfig = op.attributes.backendConfig ?? ""
        let config = BackendConfigParser.parse(backendConfig)

        // Emit the custom call
        do {
            let outputs = try handler.emit(operation: op, graph: graph, inputs: inputs, config: config)
            guard let output = outputs.first else {
                throw CompilationError.invalidAttribute("no_outputs", operation: "custom_call:\(target)")
            }
            return output
        } catch let error as CustomCallError {
            throw CompilationError.invalidAttribute(error.description, operation: "custom_call:\(target)")
        }
    }

    // MARK: - Function Call Compilation

    /// Counter for unique call inlining prefixes to avoid name collisions.
    private var callInlineCounter = 0

    /// Compiles a func.call by inlining the target function.
    /// Maps call operands to the target function's arguments, compiles the body,
    /// and maps the results back. Supports multi-result calls.
    /// Uses unique prefixed names to prevent collisions when the same function
    /// is inlined multiple times.
    private func compileCall(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard let targetName = op.attributes.functionCallTarget else {
            throw CompilationError.missingAttribute("functionCallTarget", operation: "call")
        }
        guard let module = currentModule else {
            throw CompilationError.unsupportedOperation("call without module context")
        }
        guard let function = module.getFunction(named: targetName) else {
            throw CompilationError.unsupportedOperation("call to unknown function '\(targetName)'")
        }

        // Create a unique prefix for this call site to avoid name collisions
        // when the same function is inlined multiple times.
        let prefix = "_call\(callInlineCounter)_"
        callInlineCounter += 1

        // Map call operands to function arguments (prefixed)
        for (i, arg) in function.inputs.enumerated() {
            if i < op.operands.count {
                let callerTensor = try getOperand(op.operands[i])
                valueMap[prefix + arg.name] = callerTensor
                typeMap[prefix + arg.name] = arg.type
            }
        }

        // Pre-compile constants in the function body so they're available
        // regardless of definition order. Also register for reshape fusion.
        for bodyOp in function.operations where bodyOp.kind == .constant {
            constantOperations[prefix + bodyOp.result] = bodyOp
            let remappedConstOp = HLOOperation(
                result: prefix + bodyOp.result,
                kind: bodyOp.kind,
                operands: [],
                resultType: bodyOp.resultType,
                attributes: bodyOp.attributes,
                resultCount: bodyOp.resultCount
            )
            let constResult = try compileOperation(remappedConstOp)
            valueMap[prefix + bodyOp.result] = constResult
            typeMap[prefix + bodyOp.result] = bodyOp.resultType
        }

        // Compile remaining (non-constant) operations in the function body
        for bodyOp in function.operations where bodyOp.kind != .constant {
            // Remap operands to use prefixed names
            let remappedOperands = bodyOp.operands.map { operand -> String in
                // Check if this operand refers to a value defined in this inlined function
                if valueMap[prefix + operand] != nil {
                    return prefix + operand
                }
                // Otherwise it's a reference to the caller's scope
                return operand
            }
            let remappedOp = HLOOperation(
                result: prefix + bodyOp.result,
                kind: bodyOp.kind,
                operands: remappedOperands,
                resultType: bodyOp.resultType,
                attributes: bodyOp.attributes,
                resultCount: bodyOp.resultCount
            )

            // For while/if ops, their region operations reference outer scope values
            // by unprefixed names. Temporarily alias prefixed values so regions can find them.
            var savedValues: [String: MPSGraphTensor?] = [:]
            var savedTypes: [String: TensorType?] = [:]
            if bodyOp.kind == .whileOp || bodyOp.kind == .ifOp {
                for (key, tensor) in valueMap where key.hasPrefix(prefix) {
                    let unprefixed = String(key.dropFirst(prefix.count))
                    savedValues[unprefixed] = valueMap[unprefixed]
                    valueMap[unprefixed] = tensor
                }
                for (key, type) in typeMap where key.hasPrefix(prefix) {
                    let unprefixed = String(key.dropFirst(prefix.count))
                    savedTypes[unprefixed] = typeMap[unprefixed]
                    typeMap[unprefixed] = type
                }
            }

            let result = try compileOperation(remappedOp)

            // Restore original values after while/if compilation
            if !savedValues.isEmpty {
                for (key, original) in savedValues {
                    if let orig = original {
                        valueMap[key] = orig
                    } else {
                        valueMap.removeValue(forKey: key)
                    }
                }
                for (key, original) in savedTypes {
                    if let orig = original {
                        typeMap[key] = orig
                    } else {
                        typeMap.removeValue(forKey: key)
                    }
                }
            }
            valueMap[prefix + bodyOp.result] = result
            typeMap[prefix + bodyOp.result] = bodyOp.resultType

            if bodyOp.resultCount > 1 {
                tupleOutputCounts[prefix + bodyOp.result] = bodyOp.resultCount
            }
        }

        // Map function return values to call results
        var results: [MPSGraphTensor] = []
        var resultTypes: [TensorType?] = []
        for returnVal in function.returnValues {
            if let tensor = valueMap[prefix + returnVal] {
                results.append(tensor)
                resultTypes.append(typeMap[prefix + returnVal])
            }
        }

        // Store multi-result outputs with indexed names
        if op.resultCount > 1 {
            for (index, tensor) in results.enumerated() {
                let indexedName = "\(op.result).\(index)"
                valueMap[indexedName] = tensor
                if let type = resultTypes[index] { typeMap[indexedName] = type }
            }
            tupleOutputCounts[op.result] = results.count
        }

        return results.first ?? {
            graph.constant(0.0, shape: [1], dataType: .float32)
        }()
    }

    // MARK: - Helper Methods

    private func getOperand(_ name: String) throws -> MPSGraphTensor {
        guard let tensor = valueMap[name] else {
            fputs("[MetalHLO] Undefined value '\(name)' — valueMap has \(valueMap.count) entries\n", stderr)
            // Check if a similar name exists (debug aid)
            let similar = valueMap.keys.filter { $0.contains(name.replacingOccurrences(of: "%", with: "")) || name.contains($0.replacingOccurrences(of: "%", with: "")) }
            if !similar.isEmpty {
                fputs("[MetalHLO]   Similar keys: \(similar.prefix(5))\n", stderr)
            }
            throw CompilationError.undefinedValue(name)
        }
        return tensor
    }

    private func compileBinaryOp(
        _ op: HLOOperation,
        using operation: (MPSGraphTensor, MPSGraphTensor) -> MPSGraphTensor
    ) throws -> MPSGraphTensor {
        guard op.operands.count == 2 else {
            throw CompilationError.wrongOperandCount(expected: 2, got: op.operands.count)
        }
        let lhs = try getOperand(op.operands[0])
        let rhs = try getOperand(op.operands[1])
        return operation(lhs, rhs)
    }

    private func compileUnaryOp(
        _ op: HLOOperation,
        using operation: (MPSGraphTensor) -> MPSGraphTensor
    ) throws -> MPSGraphTensor {
        guard op.operands.count == 1 else {
            throw CompilationError.wrongOperandCount(expected: 1, got: op.operands.count)
        }
        let input = try getOperand(op.operands[0])
        return operation(input)
    }

    // MARK: - Logical/Bitwise Operations
    // MPSGraph's bitwiseAND/OR/XOR don't support boolean (int1) tensors.
    // For booleans, we use logical operations instead.

    private func compileLogicalAnd(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count == 2 else {
            throw CompilationError.wrongOperandCount(expected: 2, got: op.operands.count)
        }
        let lhs = try getOperand(op.operands[0])
        let rhs = try getOperand(op.operands[1])

        // Check if operands are boolean (int1) type
        if op.resultType.elementType == .int1 {
            // For booleans: AND is equivalent to multiplication (0*0=0, 0*1=0, 1*0=0, 1*1=1)
            // Cast to int32, multiply, then cast back to bool
            let lhsInt = graph.cast(lhs, to: .int32, name: nil)
            let rhsInt = graph.cast(rhs, to: .int32, name: nil)
            let result = graph.multiplication(lhsInt, rhsInt, name: nil)
            return graph.cast(result, to: .bool, name: op.result)
        } else {
            // For integers, use bitwise AND
            return graph.bitwiseAND(lhs, rhs, name: op.result)
        }
    }

    private func compileLogicalOr(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count == 2 else {
            throw CompilationError.wrongOperandCount(expected: 2, got: op.operands.count)
        }
        let lhs = try getOperand(op.operands[0])
        let rhs = try getOperand(op.operands[1])

        // Check if operands are boolean (int1) type
        if op.resultType.elementType == .int1 {
            // For booleans: OR can be computed as max(a, b) or (a + b) > 0
            // Using max is simpler and avoids overflow concerns
            let lhsInt = graph.cast(lhs, to: .int32, name: nil)
            let rhsInt = graph.cast(rhs, to: .int32, name: nil)
            let result = graph.maximum(lhsInt, rhsInt, name: nil)
            return graph.cast(result, to: .bool, name: op.result)
        } else {
            // For integers, use bitwise OR
            return graph.bitwiseOR(lhs, rhs, name: op.result)
        }
    }

    private func compileLogicalXor(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count == 2 else {
            throw CompilationError.wrongOperandCount(expected: 2, got: op.operands.count)
        }
        let lhs = try getOperand(op.operands[0])
        let rhs = try getOperand(op.operands[1])

        // Check if operands are boolean (int1) type
        if op.resultType.elementType == .int1 {
            // For booleans: XOR is equivalent to notEqual
            // Cast to int32, compute (a - b) != 0, which gives XOR behavior
            let lhsInt = graph.cast(lhs, to: .int32, name: nil)
            let rhsInt = graph.cast(rhs, to: .int32, name: nil)
            let result = graph.notEqual(lhsInt, rhsInt, name: nil)
            return graph.cast(result, to: .bool, name: op.result)
        } else {
            // For integers, use bitwise XOR
            return graph.bitwiseXOR(lhs, rhs, name: op.result)
        }
    }

    private func compileConvert(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        return graph.cast(input, to: op.resultType.elementType.mpsDataType, name: op.result)
    }

    private func compileDot(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Check if operands are floating point - MPSGraph matmul only supports float/complex
        guard let lhsType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let supportedTypes: Set<MetalHLOCore.ElementType> = [.float16, .float32, .float64, .bfloat16]
        if !supportedTypes.contains(lhsType.elementType) {
            throw CompilationError.unsupportedOperation(
                "dot with \(lhsType.elementType) operands is not supported by MPSGraph. " +
                "Only floating-point types (float16, float32, float64, bfloat16) are supported."
            )
        }

        var lhs = try getOperand(op.operands[0])
        var rhs = try getOperand(op.operands[1])

        // Apply folded transpositions from the optimizer
        // This avoids expensive separate transpose operations by letting matmul handle them
        if op.attributes.lhsTranspose == true {
            // For 2D matrices, transpose swaps [M, K] -> [K, M]
            lhs = graph.transpose(lhs, permutation: [1, 0].map { NSNumber(value: $0) }, name: nil)
        }
        if op.attributes.rhsTranspose == true {
            // For 2D matrices, transpose swaps [K, N] -> [N, K]
            rhs = graph.transpose(rhs, permutation: [1, 0].map { NSNumber(value: $0) }, name: nil)
        }

        return graph.matrixMultiplicationMaybeTF32(primary: lhs, secondary: rhs, name: op.result)
    }


    private func compileDotGeneral(_ op: HLOOperation) throws -> MPSGraphTensor {
        let product = try compileDotGeneralProduct(op)
        // MPSGraph's matmul returns its operands' type; the op may declare a
        // wider one (bf16 x bf16 -> f32 accumulation).
        let want = op.resultType.elementType.mpsDataType
        return product.dataType == want ? product : graph.cast(product, to: want, name: op.result)
    }

    private func compileDotGeneralProduct(_ op: HLOOperation) throws -> MPSGraphTensor {
        var lhs = try getOperand(op.operands[0])
        var rhs = try getOperand(op.operands[1])
        // A wider declared float result (bf16 x bf16 -> f32) accumulates in it:
        // multiply in the result type.
        let resultType = op.resultType.elementType.mpsDataType
        if resultType == .float32 {
            if lhs.dataType == .bFloat16 || lhs.dataType == .float16 { lhs = graph.cast(lhs, to: .float32, name: nil) }
            if rhs.dataType == .bFloat16 || rhs.dataType == .float16 { rhs = graph.cast(rhs, to: .float32, name: nil) }
        }

        // Check if operands are floating point - MPSGraph matmul only supports float/complex
        // Use typeMap if available, otherwise infer from MPSGraphTensor dataType
        let lhsType = typeMap[op.operands[0]]
        let rhsType = typeMap[op.operands[1]]

        let supportedTypes: Set<MetalHLOCore.ElementType> = [.float16, .float32, .float64, .bfloat16]
        if let lt = lhsType, let rt = rhsType {
            if !supportedTypes.contains(lt.elementType) || !supportedTypes.contains(rt.elementType) {
                throw CompilationError.unsupportedOperation(
                    "dot_general with \(lt.elementType) operands is not supported by MPSGraph. " +
                    "Only floating-point types (float16, float32, float64, bfloat16) are supported."
                )
            }
        }

        guard let dimNumbers = op.attributes.dotDimensionNumbers else {
            // No dimension numbers provided, fall back to simple matmul
            return graph.matrixMultiplicationMaybeTF32(primary: lhs, secondary: rhs, name: op.result)
        }

        // Get shapes from type map (or infer from MPSGraphTensor shape)
        guard let lhsType = typeMap[op.operands[0]] ?? {
            if let shape = lhs.shape?.map({ $0.intValue }) {
                return TensorType(shape: shape, elementType: lhs.dataType == .int32 ? .int32 : .float32)
            }
            return nil
        }(),
              let rhsType = typeMap[op.operands[1]] ?? {
            if let shape = rhs.shape?.map({ $0.intValue }) {
                return TensorType(shape: shape, elementType: rhs.dataType == .int32 ? .int32 : .float32)
            }
            return nil
        }() else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let lhsRank = lhsType.shape.count
        let rhsRank = rhsType.shape.count

        let lhsBatching = dimNumbers.lhsBatchingDimensions
        let rhsBatching = dimNumbers.rhsBatchingDimensions
        let lhsContracting = dimNumbers.lhsContractingDimensions
        let rhsContracting = dimNumbers.rhsContractingDimensions

        // Compute remaining dimensions (non-batching, non-contracting)
        let lhsRemaining = (0..<lhsRank).filter { !lhsBatching.contains($0) && !lhsContracting.contains($0) }
        let rhsRemaining = (0..<rhsRank).filter { !rhsBatching.contains($0) && !rhsContracting.contains($0) }

        // Handle batched outer product: no contracting dims means broadcast multiply, not matmul.
        // e.g. einsum("bi,bj->bij", lhs, rhs) = lhs[:,:,None] * rhs[:,None,:]
        if lhsContracting.isEmpty && rhsContracting.isEmpty {
            // Transpose both to [batch..., remaining...]
            let lhsPerm = lhsBatching + lhsRemaining
            let rhsPerm = rhsBatching + rhsRemaining

            var lhsT = lhs
            if lhsPerm != Array(0..<lhsRank) {
                lhsT = graph.transpose(lhs, permutation: lhsPerm.map { NSNumber(value: $0) }, name: nil)
            }
            var rhsT = rhs
            if rhsPerm != Array(0..<rhsRank) {
                rhsT = graph.transpose(rhs, permutation: rhsPerm.map { NSNumber(value: $0) }, name: nil)
            }

            // Build broadcast shapes:
            // LHS: [batch..., lhsRemaining..., 1, 1, ...] (ones for each rhsRemaining dim)
            // RHS: [batch..., 1, 1, ..., rhsRemaining...] (ones for each lhsRemaining dim)
            let batchDims = lhsBatching.map { lhsType.shape[$0] }
            let lhsRemainingDims = lhsRemaining.map { lhsType.shape[$0] }
            let rhsRemainingDims = rhsRemaining.map { rhsType.shape[$0] }

            let lhsBroadcastShape = batchDims + lhsRemainingDims + rhsRemainingDims.map { _ in 1 }
            let rhsBroadcastShape = batchDims + lhsRemainingDims.map { _ in 1 } + rhsRemainingDims

            let lhsExpanded = graph.reshape(lhsT, shape: lhsBroadcastShape.map { NSNumber(value: $0) }, name: nil)
            let rhsExpanded = graph.reshape(rhsT, shape: rhsBroadcastShape.map { NSNumber(value: $0) }, name: nil)

            let product = graph.multiplication(lhsExpanded, rhsExpanded, name: nil)
            return graph.reshape(product, shape: op.resultType.mpsShape, name: op.result)
        }

        // Build permutation for LHS: [batching, remaining, contracting]
        let lhsPermutation = lhsBatching + lhsRemaining + lhsContracting
        // Build permutation for RHS: [batching, contracting, remaining]
        let rhsPermutation = rhsBatching + rhsContracting + rhsRemaining

        // Transpose LHS and RHS to standard form
        var lhsTransposed = lhs
        if lhsPermutation != Array(0..<lhsRank) {
            lhsTransposed = graph.transpose(
                lhs,
                permutation: lhsPermutation.map { NSNumber(value: $0) },
                name: nil
            )
        }

        var rhsTransposed = rhs
        if rhsPermutation != Array(0..<rhsRank) {
            rhsTransposed = graph.transpose(
                rhs,
                permutation: rhsPermutation.map { NSNumber(value: $0) },
                name: nil
            )
        }

        // After transpose:
        // LHS shape: [batch..., M..., K...]
        // RHS shape: [batch..., K..., N...]
        // We need to collapse M and K dims for matmul

        let batchCount = lhsBatching.count
        let lhsRemainingCount = lhsRemaining.count
        let rhsRemainingCount = rhsRemaining.count
        let contractingCount = lhsContracting.count

        // Compute sizes for reshape
        let lhsTransposedShape = lhsPermutation.map { lhsType.shape[$0] }
        let rhsTransposedShape = rhsPermutation.map { rhsType.shape[$0] }

        let batchSize = lhsTransposedShape.prefix(batchCount).reduce(1, *)
        let mSize = lhsTransposedShape.dropFirst(batchCount).prefix(lhsRemainingCount).reduce(1, *)
        let kSize = lhsTransposedShape.suffix(contractingCount).reduce(1, *)
        let nSize = rhsTransposedShape.suffix(rhsRemainingCount).reduce(1, *)

        // Reshape to 3D for batched matmul: [batch, M, K] and [batch, K, N]
        let lhsReshaped: MPSGraphTensor
        let rhsReshaped: MPSGraphTensor

        if batchCount > 0 {
            lhsReshaped = graph.reshape(
                lhsTransposed,
                shape: [NSNumber(value: batchSize), NSNumber(value: mSize), NSNumber(value: kSize)],
                name: nil
            )
            rhsReshaped = graph.reshape(
                rhsTransposed,
                shape: [NSNumber(value: batchSize), NSNumber(value: kSize), NSNumber(value: nSize)],
                name: nil
            )
        } else {
            // No batching, use 2D matmul
            lhsReshaped = graph.reshape(
                lhsTransposed,
                shape: [NSNumber(value: mSize), NSNumber(value: kSize)],
                name: nil
            )
            rhsReshaped = graph.reshape(
                rhsTransposed,
                shape: [NSNumber(value: kSize), NSNumber(value: nSize)],
                name: nil
            )
        }

        // Perform matmul (optionally with fp32→fp16 downcast under METALHLO_MATMUL_TF32=1)
        let matmulResult = graph.matrixMultiplicationMaybeTF32(
            primary: lhsReshaped,
            secondary: rhsReshaped,
            name: nil
        )

        // Reshape to output shape
        return graph.reshape(matmulResult, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileTranspose(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let permutation = op.attributes.dimensions ?? Array((0..<op.resultType.rank).reversed())
        return graph.transpose(
            input,
            permutation: permutation.map { NSNumber(value: $0) },
            name: op.result
        )
    }

    private func compileReshape(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Workaround for MPSGraph internal reshape optimization bug:
        // MPSGraph's IR optimizer incorrectly fuses integer tensors during graph.compile(),
        // confusing integer constants (e.g., shape [9,2]) with integer indices (e.g., [2])
        // and creating invalid reshape operations.
        //
        // Strategy: for integer constant reshapes, recreate the constant with the target
        // shape directly (no reshape node for MPSGraph to misoptimize). Also store the
        // constant as float32 in the graph to prevent the optimizer from confusing it
        // with integer index tensors, and cast back to int32 when it's consumed.
        if let constantOp = constantOperations[op.operands[0]],
           constantOp.resultType.elementType.isInteger {
            // Create a float32 constant with the target shape, then cast to int32.
            // This hides the integer tensor from MPSGraph's reshape optimizer.
            let floatType = TensorType(
                shape: op.resultType.shape,
                elementType: .float32
            )
            let floatOp = HLOOperation(
                result: "\(op.result)_f32",
                kind: .constant,
                operands: [],
                resultType: floatType,
                attributes: constantOp.attributes,
                resultCount: 1
            )
            let floatTensor = try compileConstant(floatOp)
            let result = graph.cast(
                floatTensor,
                to: op.resultType.elementType.mpsDataType,
                name: op.result
            )
            // Propagate: downstream reshapes of this result can also be fused
            constantOperations[op.result] = constantOp
            return result
        }

        let input = try getOperand(op.operands[0])
        return graph.reshape(input, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileBroadcast(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let outputShape = op.resultType.shape
        let dims = op.attributes.dimensions ?? []

        // broadcast_in_dim semantics: dims[i] tells us which output dimension
        // input dimension i maps to. We need to reshape to insert size-1 dims
        // at positions not covered by dims, then broadcast.

        if dims.isEmpty {
            // Simple broadcast without dimension mapping
            return graph.broadcast(input, shape: op.resultType.mpsShape, name: op.result)
        }

        // Get input shape from type map
        guard let inputType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }
        let inputShape = inputType.shape

        // Create intermediate shape with 1s everywhere except where dims specifies
        var intermediateShape = [Int](repeating: 1, count: outputShape.count)

        for (inputDim, outputDim) in dims.enumerated() {
            if inputDim < inputShape.count {
                intermediateShape[outputDim] = inputShape[inputDim]
            }
        }

        // Reshape input to intermediate shape
        let intermediateShapeNS = intermediateShape.map { NSNumber(value: $0) }
        let reshaped = graph.reshape(input, shape: intermediateShapeNS, name: nil)

        // Broadcast to final shape
        return graph.broadcast(reshaped, shape: op.resultType.mpsShape, name: op.result)
    }

    /// Compiles the argmax/argmin index half of a multi-input reduce that the
    /// parser split off into a `.reduceArg` op. reductionKind (.max / .min)
    /// selects argmax vs argmin; the index is taken along the (single) reduce
    /// axis and cast to the result int type, then reshaped to drop that axis.
    private func compileReduceArg(_ op: HLOOperation) throws -> MPSGraphTensor {
        let values = try getOperand(op.operands[0])
        let axes = op.attributes.dimensions ?? [0]
        let axis = axes.first ?? 0
        let kind = op.attributes.reductionKind ?? .max

        let argIndex: MPSGraphTensor
        switch kind {
        case .min:
            argIndex = graph.reductionArgMinimum(with: values, axis: axis, name: nil)
        default:
            argIndex = graph.reductionArgMaximum(with: values, axis: axis, name: nil)
        }

        // reductionArgMaximum/Minimum keep the reduced axis as size 1; StableHLO
        // drops it. Cast to the result int type and reshape to the result shape.
        let casted = graph.cast(argIndex, to: op.resultType.elementType.mpsDataType, name: "\(op.result)_cast")
        return graph.reshape(casted, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileReduce(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Multi-input reduce: argmax/argmin pattern with 4 operands
        // (input_values, input_indices, init_value, init_index)
        // Returns 2 results: (max/min value, argmax/argmin index)
        if op.operands.count >= 4 && op.resultCount >= 2 {
            let values = try getOperand(op.operands[0])
            let axes = op.attributes.dimensions ?? []
            let axesNS = axes.map { NSNumber(value: $0) }

            let kind = op.attributes.reductionKind ?? .max

            // Compute max/min value
            let reducedValue: MPSGraphTensor
            let argReducedIndex: MPSGraphTensor
            switch kind {
            case .max:
                reducedValue = graph.reductionMaximum(with: values, axes: axesNS, name: nil)
                argReducedIndex = graph.reductionArgMaximum(with: values, axis: axes.first ?? 0, name: nil)
            case .min:
                reducedValue = graph.reductionMinimum(with: values, axes: axesNS, name: nil)
                argReducedIndex = graph.reductionArgMinimum(with: values, axis: axes.first ?? 0, name: nil)
            default:
                throw CompilationError.unsupportedOperation("multi-input reduce with kind \(kind)")
            }

            // Reshape both outputs
            let reshapedValue = graph.reshape(reducedValue, shape: op.resultType.mpsShape, name: "\(op.result)_val")
            let reshapedIndex = graph.reshape(
                graph.cast(argReducedIndex, to: .int32, name: "\(op.result)_idx_cast"),
                shape: op.resultType.mpsShape,
                name: "\(op.result)_idx"
            )

            // Store both results with indexed names
            valueMap["\(op.result).0"] = reshapedValue
            valueMap["\(op.result).1"] = reshapedIndex
            tupleOutputCounts[op.result] = 2

            return reshapedValue
        }

        let input = try getOperand(op.operands[0])
        let axes = op.attributes.dimensions ?? []
        let axesNS = axes.map { NSNumber(value: $0) }

        // MPSGraph reduction operations keep reduced dimensions with size 1 (like keepdims=True),
        // but StableHLO semantics expect reduced dimensions to be completely removed.
        // We perform the reduction first, then reshape to the expected output shape.
        let reduced: MPSGraphTensor
        switch op.attributes.reductionKind {
        case .sum:
            reduced = graph.reductionSum(with: input, axes: axesNS, name: nil)
        case .max:
            reduced = graph.reductionMaximum(with: input, axes: axesNS, name: nil)
        case .min:
            reduced = graph.reductionMinimum(with: input, axes: axesNS, name: nil)
        case .mean:
            reduced = graph.mean(of: input, axes: axesNS, name: nil)
        case .product:
            reduced = graph.reductionProduct(with: input, axes: axesNS, name: nil)
        case .and:
            // Bitwise AND reduction: all non-zero → 1, any zero → 0
            // Equivalent to checking if minimum > 0 for boolean inputs
            reduced = graph.reductionMinimum(with: input, axes: axesNS, name: nil)
        case .or:
            // Bitwise OR reduction: any non-zero → 1, all zero → 0
            // Equivalent to checking if maximum > 0 for boolean inputs
            reduced = graph.reductionMaximum(with: input, axes: axesNS, name: nil)
        case .logAddExp:
            // logAddExp is only produced for reduce_window (cumlogsumexp), never
            // a plain reduce; MPSGraph has no log-add-exp reduction primitive.
            throw CompilationError.unsupportedOperation("reduce logAddExp not supported on MPSGraph")
        case .none:
            throw CompilationError.missingAttribute("reductionKind", operation: "reduce")
        }

        // Reshape to expected output shape (removes the reduced dimensions)
        var result = graph.reshape(reduced, shape: op.resultType.mpsShape, name: nil)

        // StableHLO reduce semantics fold the user-supplied initial value
        // (op.operands[1]) into every reduced slice.
        if op.operands.count >= 2, let kind = op.attributes.reductionKind, kind != .mean {
            let initVal = try getOperand(op.operands[1])
            switch kind {
            case .sum:
                result = graph.addition(result, initVal, name: nil)
            case .max, .or:
                result = graph.maximum(result, initVal, name: nil)
            case .min, .and:
                result = graph.minimum(result, initVal, name: nil)
            case .product:
                result = graph.multiplication(result, initVal, name: nil)
            case .mean, .logAddExp:
                break
            }
            result = graph.reshape(result, shape: op.resultType.mpsShape, name: op.result)
        } else {
            result = graph.reshape(result, shape: op.resultType.mpsShape, name: op.result)
        }

        return result
    }

    private func compileCompare(_ op: HLOOperation) throws -> MPSGraphTensor {
        let lhs = try getOperand(op.operands[0])
        let rhs = try getOperand(op.operands[1])

        switch op.attributes.comparisonDirection {
        case .eq:
            return graph.equal(lhs, rhs, name: op.result)
        case .ne:
            return graph.notEqual(lhs, rhs, name: op.result)
        case .lt:
            return graph.lessThan(lhs, rhs, name: op.result)
        case .le:
            return graph.lessThanOrEqualTo(lhs, rhs, name: op.result)
        case .gt:
            return graph.greaterThan(lhs, rhs, name: op.result)
        case .ge:
            return graph.greaterThanOrEqualTo(lhs, rhs, name: op.result)
        case .none:
            throw CompilationError.missingAttribute("comparisonDirection", operation: "compare")
        }
    }

    private func compileSelect(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count == 3 else {
            throw CompilationError.wrongOperandCount(expected: 3, got: op.operands.count)
        }
        let predicate = try getOperand(op.operands[0])
        let trueValue = try getOperand(op.operands[1])
        let falseValue = try getOperand(op.operands[2])

        // StableHLO allows a scalar predicate (rank 0) to be implicitly
        // broadcast to the value-tensor shape. MPSGraph's `select` doesn't
        // broadcast a scalar predicate — it ends up reading only the first
        // byte and producing garbage for all positions past index 0
        // (manifests as NaN downstream when one of the value branches is NaN,
        // which is how `jnp.var`'s safe-divide-by-N wrapper triggers this).
        // If the predicate is lower-rank than the values, broadcast it.
        let predRank = predicate.shape?.count ?? 0
        let valueShape = trueValue.shape ?? falseValue.shape
        let valueRank = valueShape?.count ?? 0
        let broadcastedPredicate: MPSGraphTensor
        if predRank < valueRank, let target = valueShape {
            broadcastedPredicate = graph.broadcast(predicate, shape: target, name: nil)
        } else {
            broadcastedPredicate = predicate
        }
        return graph.select(
            predicate: broadcastedPredicate,
            trueTensor: trueValue,
            falseTensor: falseValue,
            name: op.result
        )
    }

    private func compileClamp(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count == 3 else {
            throw CompilationError.wrongOperandCount(expected: 3, got: op.operands.count)
        }
        let minValue = try getOperand(op.operands[0])
        let operand = try getOperand(op.operands[1])
        let maxValue = try getOperand(op.operands[2])
        return graph.clamp(operand, min: minValue, max: maxValue, name: op.result)
    }

    private func compileSlice(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let starts = op.attributes.sliceStarts ?? []
        let ends = op.attributes.sliceLimits ?? []
        let strides = op.attributes.sliceStrides ?? Array(repeating: 1, count: starts.count)

        return graph.sliceTensor(
            input,
            starts: starts.map { NSNumber(value: $0) },
            ends: ends.map { NSNumber(value: $0) },
            strides: strides.map { NSNumber(value: $0) },
            name: op.result
        )
    }

    private func compilePad(_ op: HLOOperation) throws -> MPSGraphTensor {
        var input = try getOperand(op.operands[0])
        let padValueOperand = op.operands[1]

        // Look up the padding value from tracked scalar constants
        let padValue = scalarConstantMap[padValueOperand] ?? 0.0

        let low = op.attributes.padLow ?? []
        let high = op.attributes.padHigh ?? []
        let interior = op.attributes.padInterior ?? []

        // StableHLO pad has three components per dimension: low, high, and
        // interior. interior[d] = N inserts N zeros between every adjacent
        // pair of elements along dim d. MPSGraph's padTensor only handles
        // the edge-padding (low/high) component, so we materialize the
        // interior padding first by interleaving zeros, then edge-pad.
        // This path is hit by conv / avg_pool gradients, which emit
        // pad with interior > 0 to undo the stride.
        if !interior.isEmpty && interior.contains(where: { $0 > 0 }) {
            // Use applyBaseDilation for the 4D NHWC case (the common one
            // for conv/pool grads — interior on the spatial dims).
            if interior.count == 4 && interior[0] == 0 && interior[3] == 0 {
                let dY = interior[1] + 1  // dilation factor = interior + 1
                let dX = interior[2] + 1
                if dY > 1 || dX > 1 {
                    input = try applyBaseDilation(
                        input,
                        dilationY: dY,
                        dilationX: dX,
                        name: "\(op.result)_interior",
                    )
                }
            } else {
                throw CompilationError.unsupportedOperation(
                    "stablehlo.pad with interior padding on non-spatial dims "
                    + "(or non-4D layout) is not yet supported. interior=\(interior)"
                )
            }
        }

        // Create padding mode - constant padding
        var leftPadding: [NSNumber] = []
        var rightPadding: [NSNumber] = []

        for i in 0..<low.count {
            leftPadding.append(NSNumber(value: low[i]))
            rightPadding.append(NSNumber(value: high[i]))
        }

        return graph.padTensor(
            input,
            with: .constant,
            leftPadding: leftPadding,
            rightPadding: rightPadding,
            constantValue: padValue,
            name: op.result
        )
    }

    private func compileConcatenate(_ op: HLOOperation) throws -> MPSGraphTensor {
        let tensors = try op.operands.map { try getOperand($0) }
        let axis = op.attributes.axis ?? 0
        return graph.concatTensors(tensors, dimension: axis, name: op.result)
    }

    private func compileGather(_ op: HLOOperation) throws -> MPSGraphTensor {
        let operand = try getOperand(op.operands[0])
        let indices = try getOperand(op.operands[1])

        guard let dimNumbers = op.attributes.gatherDimensionNumbers else {
            throw CompilationError.missingAttribute("gatherDimensionNumbers", operation: "gather")
        }

        // Cast indices to int32 if needed
        let int32Indices: MPSGraphTensor
        if indices.dataType != .int32 {
            int32Indices = graph.cast(indices, to: .int32, name: "\(op.result)_indices_cast")
        } else {
            int32Indices = indices
        }

        // Use the batching-aware gather compilation
        return try compileGatherWithBatching(
            op,
            operand: operand,
            startIndices: int32Indices,
            dimNumbers: dimNumbers,
            sliceSizes: dimNumbers.sliceSizes
        )
    }

    // MARK: - Gather Batching Implementation

    /// Compile a gather operation with full batching dimension support.
    ///
    /// Handles arbitrary batching dimension positions by transposing inputs
    /// to move batch dims to leading positions (as required by MPS), then
    /// transposing the output to match the expected StableHLO layout.
    private func compileGatherWithBatching(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        startIndices: MPSGraphTensor,
        dimNumbers: GatherDimensionNumbers,
        sliceSizes: [Int]
    ) throws -> MPSGraphTensor {

        let operandBatchDims = dimNumbers.operandBatchingDims
        let indicesBatchDims = dimNumbers.startIndicesBatchingDims

        // FAST PATH: No batching dimensions
        if operandBatchDims.isEmpty {
            return try compileGatherNoBatching(
                op,
                operand: operand,
                startIndices: startIndices,
                dimNumbers: dimNumbers,
                sliceSizes: sliceSizes
            )
        }

        guard let operandShape = operand.shape?.map({ $0.intValue }),
              let indicesShape = startIndices.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_shape")
        }

        let operandRank = operandShape.count
        let indicesRank = indicesShape.count
        let numBatchDims = operandBatchDims.count

        // FAST PATH: Batch dims already at leading positions
        if PermutationUtils.areDimsContiguousAtFront(operandBatchDims, rank: operandRank) &&
           PermutationUtils.areDimsContiguousAtFront(indicesBatchDims, rank: indicesRank) {
            return try compileGatherWithLeadingBatchDims(
                op,
                operand: operand,
                startIndices: startIndices,
                dimNumbers: dimNumbers,
                sliceSizes: sliceSizes,
                numBatchDims: numBatchDims
            )
        }

        // GENERAL PATH: Transpose -> Gather -> Transpose
        return try compileGatherWithTranspose(
            op,
            operand: operand,
            startIndices: startIndices,
            dimNumbers: dimNumbers,
            sliceSizes: sliceSizes,
            operandShape: operandShape,
            indicesShape: indicesShape
        )
    }

    private func compileGatherWithTranspose(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        startIndices: MPSGraphTensor,
        dimNumbers: GatherDimensionNumbers,
        sliceSizes: [Int],
        operandShape: [Int],
        indicesShape: [Int]
    ) throws -> MPSGraphTensor {

        let operandBatchDims = dimNumbers.operandBatchingDims
        let indicesBatchDims = dimNumbers.startIndicesBatchingDims
        let numBatchDims = operandBatchDims.count

        let operandRank = operandShape.count
        let indicesRank = indicesShape.count

        // STEP 1: Transpose operand to move batch dims to front
        let operandPerm = PermutationUtils.buildPermutationMovingToFront(
            dims: operandBatchDims,
            rank: operandRank
        )

        let transposedOperand: MPSGraphTensor
        if PermutationUtils.isIdentity(operandPerm) {
            transposedOperand = operand
        } else {
            transposedOperand = graph.transpose(
                operand,
                permutation: operandPerm.map { NSNumber(value: $0) },
                name: "\(op.result)_operand_to_batch_front"
            )
        }

        // STEP 2: Transpose indices to move batch dims to front
        let indicesPerm = PermutationUtils.buildPermutationMovingToFront(
            dims: indicesBatchDims,
            rank: indicesRank
        )

        let transposedIndices: MPSGraphTensor
        if PermutationUtils.isIdentity(indicesPerm) {
            transposedIndices = startIndices
        } else {
            transposedIndices = graph.transpose(
                startIndices,
                permutation: indicesPerm.map { NSNumber(value: $0) },
                name: "\(op.result)_indices_to_batch_front"
            )
        }

        // Adjust slice sizes to match transposed operand
        let adjustedSliceSizes = PermutationUtils.applyPermutation(operandPerm, to: sliceSizes)

        // STEP 3: Adjust dimension numbers for transposed tensors
        let adjustedDimNumbers = adjustGatherDimNumbers(
            original: dimNumbers,
            operandPerm: operandPerm,
            indicesPerm: indicesPerm,
            numBatchDims: numBatchDims,
            adjustedSliceSizes: adjustedSliceSizes
        )

        // STEP 4: Execute gather with batch dims at front
        let gathered = try compileGatherWithLeadingBatchDims(
            op,
            operand: transposedOperand,
            startIndices: transposedIndices,
            dimNumbers: adjustedDimNumbers,
            sliceSizes: adjustedSliceSizes,
            numBatchDims: numBatchDims
        )

        // STEP 5: Transpose output to expected layout
        guard let gatheredShape = gathered.shape?.map({ $0.intValue }) else {
            return gathered  // If shape unknown, return as-is
        }

        let outputPerm = computeGatherOutputPermutation(
            originalDimNumbers: dimNumbers,
            numBatchDims: numBatchDims,
            gatheredRank: gatheredShape.count
        )

        if PermutationUtils.isIdentity(outputPerm) {
            return gathered
        }

        return graph.transpose(
            gathered,
            permutation: outputPerm.map { NSNumber(value: $0) },
            name: "\(op.result)_output_reorder"
        )
    }

    /// Adjust GatherDimensionNumbers after transposing inputs.
    private func adjustGatherDimNumbers(
        original: GatherDimensionNumbers,
        operandPerm: [Int],
        indicesPerm: [Int],
        numBatchDims: Int,
        adjustedSliceSizes: [Int]
    ) -> GatherDimensionNumbers {

        // Inverse permutations map old positions -> new positions
        let operandInverse = PermutationUtils.invertPermutation(operandPerm)
        let indicesInverse = PermutationUtils.invertPermutation(indicesPerm)

        // Safe index access helper
        func safeOperandIndex(_ idx: Int) -> Int {
            guard idx >= 0 && idx < operandInverse.count else { return idx }
            return operandInverse[idx]
        }
        func safeIndicesIndex(_ idx: Int) -> Int {
            guard idx >= 0 && idx < indicesInverse.count else { return idx }
            return indicesInverse[idx]
        }

        // collapsed_slice_dims: operand dimensions to collapse
        let adjustedCollapsedSliceDims = original.collapsedSliceDims.map { safeOperandIndex($0) }.sorted()

        // start_index_map: maps index vector elements to operand dimensions
        let adjustedStartIndexMap = original.startIndexMap.map { safeOperandIndex($0) }

        // index_vector_dim: which dimension of indices contains the index vector
        let adjustedIndexVectorDim = safeIndicesIndex(original.indexVectorDim)

        // After transposition, batch dims are now [0, 1, ..., numBatchDims-1]
        let adjustedOperandBatchDims = Array(0..<numBatchDims)
        let adjustedIndicesBatchDims = Array(0..<numBatchDims)

        // offset_dims are OUTPUT dimensions, not operand dimensions.
        // They specify which dimensions of the output correspond to the slice.
        // After transpose, we keep them as-is since the output layout adjustment
        // happens in computeGatherOutputPermutation.
        let adjustedOffsetDims = original.offsetDims

        return GatherDimensionNumbers(
            offsetDims: adjustedOffsetDims,
            collapsedSliceDims: adjustedCollapsedSliceDims,
            startIndexMap: adjustedStartIndexMap,
            indexVectorDim: adjustedIndexVectorDim,
            sliceSizes: adjustedSliceSizes,
            operandBatchingDims: adjustedOperandBatchDims,
            startIndicesBatchingDims: adjustedIndicesBatchDims
        )
    }

    /// Compute the permutation needed to restore expected output layout.
    private func computeGatherOutputPermutation(
        originalDimNumbers: GatherDimensionNumbers,
        numBatchDims: Int,
        gatheredRank: Int
    ) -> [Int] {

        let offsetDims = originalDimNumbers.offsetDims

        // MPS output: [batch_0, batch_1, ..., offset_0, offset_1, ...]
        // Expected: dimensions with offset_dims at their specified positions,
        //           batch dims filling the rest

        var mpsToExpected = [Int](repeating: -1, count: gatheredRank)

        var batchSourceIdx = 0
        var offsetSourceIdx = numBatchDims

        for outputIdx in 0..<gatheredRank {
            if offsetDims.contains(outputIdx) {
                if offsetSourceIdx < gatheredRank {
                    mpsToExpected[outputIdx] = offsetSourceIdx
                    offsetSourceIdx += 1
                }
            } else {
                if batchSourceIdx < numBatchDims {
                    mpsToExpected[outputIdx] = batchSourceIdx
                    batchSourceIdx += 1
                }
            }
        }

        // Validate that mpsToExpected is a valid permutation before inverting
        let usedIndices = Set(mpsToExpected.filter { $0 >= 0 })
        if usedIndices.count != gatheredRank || mpsToExpected.contains(-1) {
            // Invalid permutation - return identity to avoid crash
            return Array(0..<gatheredRank)
        }

        return PermutationUtils.invertPermutation(mpsToExpected)
    }

    /// Compile gather when batch dims are already at leading positions.
    private func compileGatherWithLeadingBatchDims(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        startIndices: MPSGraphTensor,
        dimNumbers: GatherDimensionNumbers,
        sliceSizes: [Int],
        numBatchDims: Int
    ) throws -> MPSGraphTensor {

        guard let indicesShape = startIndices.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_indices")
        }

        let indicesRank = indicesShape.count
        let indexVectorDim = dimNumbers.indexVectorDim

        // Handle index_vector_dim: MPS expects it at the last position.
        // In StableHLO, index_vector_dim == indicesRank means an implicit trailing
        // size-1 index vector dimension (each element is a 1-D coordinate).
        let processedIndices: MPSGraphTensor
        if indexVectorDim == indicesRank {
            processedIndices = graph.expandDims(
                startIndices,
                axis: -1,
                name: "\(op.result)_expand_ivd"
            )
        } else if indexVectorDim >= 0 && indexVectorDim < indicesRank - 1 {
            var perm = Array(0..<indicesRank)
            perm.remove(at: indexVectorDim)
            perm.append(indexVectorDim)

            processedIndices = graph.transpose(
                startIndices,
                permutation: perm.map { NSNumber(value: $0) },
                name: "\(op.result)_move_ivd_to_last"
            )
        } else {
            processedIndices = startIndices
        }

        return graph.gatherND(
            withUpdatesTensor: operand,
            indicesTensor: processedIndices,
            batchDimensions: numBatchDims,
            name: op.result
        )
    }

    /// Compile gather with no batching dimensions.
    /// True when StableHLO gather semantics coincide with MPS gatherND: the
    /// indexed dims are the leading operand dims in order, each collapsed with
    /// slice size 1, every other dim is taken whole, and the offset dims trail
    /// the batch dims in the result.
    private func gatherIsPlainGatherND(
        _ dimNumbers: GatherDimensionNumbers,
        operandShape: [Int],
        numBatchDims: Int
    ) -> Bool {
        let k = dimNumbers.startIndexMap.count
        let rank = operandShape.count
        guard k <= rank, dimNumbers.sliceSizes.count == rank,
              dimNumbers.startIndexMap == Array(0..<k),
              dimNumbers.collapsedSliceDims == Array(0..<k) else { return false }
        for d in 0..<rank where dimNumbers.sliceSizes[d] != (d < k ? 1 : operandShape[d]) {
            return false
        }
        return dimNumbers.offsetDims == Array(numBatchDims..<(numBatchDims + rank - k))
    }

    /// StableHLO gather by its definition: every result element reads
    /// operand[clamp(start(batch)) + window offset]. Builds that full coordinate
    /// for each element (clamped start broadcast against a constant grid of
    /// window offsets), gathers it with one gatherND over all operand dims,
    /// drops the collapsed dims and moves the offset dims to `offset_dims`.
    private func compileGatherBySlices(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        operandShape: [Int],
        startIndices: MPSGraphTensor,
        indicesShape: [Int],
        dimNumbers: GatherDimensionNumbers
    ) throws -> MPSGraphTensor {
        let rank = operandShape.count
        let sizes = dimNumbers.sliceSizes
        let indexVectorDim = dimNumbers.indexVectorDim
        let nsShape: ([Int]) -> [NSNumber] = { $0.map { NSNumber(value: $0) } }

        // Start indices as [batch..., K].
        var batchShape = indicesShape
        let idx: MPSGraphTensor
        if indexVectorDim >= indicesShape.count {
            idx = graph.reshape(startIndices, shape: nsShape(indicesShape + [1]), name: "\(op.result)_idx")
        } else {
            batchShape.remove(at: indexVectorDim)
            var perm = Array(0..<indicesShape.count)
            perm.remove(at: indexVectorDim)
            perm.append(indexVectorDim)
            idx = perm == Array(0..<indicesShape.count) ? startIndices
                : graph.transpose(startIndices, permutation: nsShape(perm), name: "\(op.result)_idx")
        }
        let nB = batchShape.count

        // One clamped start column per operand dim: [batch..., 1] each, then [batch..., R].
        let zero = graph.constant(0, dataType: .int32)
        var columns: [MPSGraphTensor] = []
        for d in 0..<rank {
            if let k = dimNumbers.startIndexMap.firstIndex(of: d) {
                let column = graph.sliceTensor(idx, dimension: nB, start: k, length: 1, name: "\(op.result)_start\(d)")
                let high = graph.constant(Double(max(operandShape[d] - sizes[d], 0)), dataType: .int32)
                columns.append(graph.clamp(column, min: zero, max: high, name: "\(op.result)_clamp\(d)"))
            } else {
                columns.append(graph.constant(0, shape: nsShape(batchShape + [1]), dataType: .int32))
            }
        }
        var start = columns.count == 1 ? columns[0]
            : graph.concatTensors(columns, dimension: nB, name: "\(op.result)_starts")
        start = graph.reshape(start, shape: nsShape(batchShape + Array(repeating: 1, count: rank) + [rank]),
                              name: "\(op.result)_starts_b")

        // Window offsets: [sizes..., R], entry [w..., d] = w_d.
        let windowCount = sizes.reduce(1, *)
        var offsets = [Int32](repeating: 0, count: windowCount * rank)
        for linear in 0..<windowCount {
            var rest = linear
            for d in stride(from: rank - 1, through: 0, by: -1) {
                offsets[linear * rank + d] = Int32(rest % sizes[d])
                rest /= sizes[d]
            }
        }
        let window = graph.constant(
            offsets.withUnsafeBufferPointer { Data(buffer: $0) },
            shape: nsShape(sizes + [rank]), dataType: .int32)

        let coordinates = graph.addition(start, window, name: "\(op.result)_coords")  // [batch..., sizes..., R]
        let gathered = graph.gatherND(withUpdatesTensor: operand, indicesTensor: coordinates,
                                      batchDimensions: 0, name: "\(op.result)_gathered")  // [batch..., sizes...]

        let kept = (0..<rank).filter { !dimNumbers.collapsedSliceDims.contains($0) }.map { sizes[$0] }
        var result = graph.reshape(gathered, shape: nsShape(batchShape + kept), name: "\(op.result)_kept")

        let outRank = nB + kept.count
        var perm: [Int] = []
        var nextBatch = 0
        var nextOffset = nB
        for p in 0..<outRank {
            if dimNumbers.offsetDims.contains(p) { perm.append(nextOffset); nextOffset += 1 }
            else { perm.append(nextBatch); nextBatch += 1 }
        }
        if perm != Array(0..<outRank) {
            result = graph.transpose(result, permutation: nsShape(perm), name: op.result)
        }
        return result
    }

    private func compileGatherNoBatching(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        startIndices: MPSGraphTensor,
        dimNumbers: GatherDimensionNumbers,
        sliceSizes: [Int]
    ) throws -> MPSGraphTensor {

        guard let indicesShape = staticShape(op.operands[1], startIndices) else {
            throw CompilationError.undefinedValue("\(op.result)_indices")
        }

        let indicesRank = indicesShape.count
        let indexVectorDim = dimNumbers.indexVectorDim
        let indexVectorSize = dimNumbers.startIndexMap.count

        // gatherND alone takes whole trailing slices at leading-dim indices; any
        // other gather (windowed slices, unordered or uncollapsed indexed dims,
        // offset dims not trailing) goes through the general lowering.
        if let operandShape = staticShape(op.operands[0], operand),
           !gatherIsPlainGatherND(
               dimNumbers, operandShape: operandShape,
               numBatchDims: indexVectorDim < indicesRank ? indicesRank - 1 : indicesRank) {
            return try compileGatherBySlices(
                op, operand: operand, operandShape: operandShape,
                startIndices: startIndices, indicesShape: indicesShape, dimNumbers: dimNumbers)
        }

        // Build indices tensor for gatherND
        var reshapedIndices: MPSGraphTensor

        if indexVectorDim == indicesRank {
            // Index vector is implicit (past last dimension)
            var newShape = indicesShape.map { NSNumber(value: $0) }
            newShape.append(NSNumber(value: indexVectorSize > 0 ? indexVectorSize : 1))
            reshapedIndices = graph.reshape(
                startIndices,
                shape: newShape,
                name: "\(op.result)_indices_reshape"
            )
        } else if indexVectorDim == indicesRank - 1 {
            reshapedIndices = startIndices
        } else {
            var perm = Array(0..<indicesRank)
            perm.remove(at: indexVectorDim)
            perm.append(indexVectorDim)

            reshapedIndices = graph.transpose(
                startIndices,
                permutation: perm.map { NSNumber(value: $0) },
                name: "\(op.result)_indices_transpose"
            )
        }

        // StableHLO clamps start indices into range; gatherND does not.
        if let operandShape = operand.shape?.map({ $0.intValue }), indexVectorSize > 0 {
            let upper = (0..<indexVectorSize).map { Int32(max(operandShape[$0] - 1, 0)) }
            let upperTensor = graph.constant(upper.withUnsafeBufferPointer { Data(buffer: $0) },
                                             shape: [NSNumber(value: indexVectorSize)], dataType: .int32)
            reshapedIndices = graph.clamp(graph.cast(reshapedIndices, to: .int32, name: nil),
                                          min: graph.constant(0, dataType: .int32), max: upperTensor, name: nil)
        }

        return graph.gatherND(
            withUpdatesTensor: operand,
            indicesTensor: reshapedIndices,
            batchDimensions: 0,
            name: op.result
        )
    }

    private func compileScatter(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Scatter updates values into an operand at specified indices
        // Supports common computation patterns via MPS scatter modes:
        // - .set: replace value (default)
        // - .add: add update to existing value
        // - .max: take maximum of existing and update
        // - .min: take minimum of existing and update
        // - .mul: multiply existing by update

        let operand = try getOperand(op.operands[0])
        let indices = try getOperand(op.operands[1])
        let updates = try getOperand(op.operands[2])

        guard let dimNumbers = op.attributes.scatterDimensionNumbers else {
            throw CompilationError.missingAttribute("scatterDimensionNumbers", operation: "scatter")
        }

        // Determine scatter mode from computation kind
        let scatterMode: MPSGraphScatterMode
        switch op.attributes.scatterComputationKind {
        case .add:
            scatterMode = .add
        case .max:
            scatterMode = .max
        case .min:
            scatterMode = .min
        case .mul:
            scatterMode = .mul
        case .set, .none:
            scatterMode = .set
        }

        // Cast indices to int32 if needed
        let int32Indices: MPSGraphTensor
        if indices.dataType != .int32 {
            int32Indices = graph.cast(indices, to: .int32, name: "\(op.result)_indices_cast")
        } else {
            int32Indices = indices
        }

        // Use the batching-aware scatter compilation
        return try compileScatterWithBatching(
            op,
            operand: operand,
            scatterIndices: int32Indices,
            updates: updates,
            dimNumbers: dimNumbers,
            scatterMode: scatterMode
        )
    }

    // MARK: - Scatter Batching Implementation

    /// Compile a scatter operation with full batching dimension support.
    private func compileScatterWithBatching(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        scatterIndices: MPSGraphTensor,
        updates: MPSGraphTensor,
        dimNumbers: ScatterDimensionNumbers,
        scatterMode: MPSGraphScatterMode
    ) throws -> MPSGraphTensor {

        let inputBatchDims = dimNumbers.inputBatchingDims
        let indicesBatchDims = dimNumbers.scatterIndicesBatchingDims

        // No batching dimensions: StableHLO scatter by its definition.
        if inputBatchDims.isEmpty {
            return try compileScatterByCoordinates(
                op,
                operand: operand,
                scatterIndices: scatterIndices,
                updates: updates,
                dimNumbers: dimNumbers,
                scatterMode: scatterMode
            )
        }
        if inputBatchDims.isEmpty {
            return try compileScatterNoBatching(
                op,
                operand: operand,
                scatterIndices: scatterIndices,
                updates: updates,
                dimNumbers: dimNumbers,
                scatterMode: scatterMode
            )
        }

        guard let operandShape = operand.shape?.map({ $0.intValue }),
              let indicesShape = scatterIndices.shape?.map({ $0.intValue }),
              let updatesShape = updates.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_shape")
        }

        let operandRank = operandShape.count
        let indicesRank = indicesShape.count
        let numBatchDims = inputBatchDims.count

        // FAST PATH: Batch dims already at leading positions
        if PermutationUtils.areDimsContiguousAtFront(inputBatchDims, rank: operandRank) &&
           PermutationUtils.areDimsContiguousAtFront(indicesBatchDims, rank: indicesRank) {
            return try compileScatterWithLeadingBatchDims(
                op,
                operand: operand,
                scatterIndices: scatterIndices,
                updates: updates,
                dimNumbers: dimNumbers,
                scatterMode: scatterMode,
                numBatchDims: numBatchDims
            )
        }

        // GENERAL PATH: Transpose -> Scatter -> Transpose
        return try compileScatterWithTranspose(
            op,
            operand: operand,
            scatterIndices: scatterIndices,
            updates: updates,
            dimNumbers: dimNumbers,
            scatterMode: scatterMode,
            operandShape: operandShape,
            indicesShape: indicesShape,
            updatesShape: updatesShape
        )
    }

    private func compileScatterWithTranspose(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        scatterIndices: MPSGraphTensor,
        updates: MPSGraphTensor,
        dimNumbers: ScatterDimensionNumbers,
        scatterMode: MPSGraphScatterMode,
        operandShape: [Int],
        indicesShape: [Int],
        updatesShape: [Int]
    ) throws -> MPSGraphTensor {

        let inputBatchDims = dimNumbers.inputBatchingDims
        let indicesBatchDims = dimNumbers.scatterIndicesBatchingDims
        let numBatchDims = inputBatchDims.count

        let operandRank = operandShape.count
        let indicesRank = indicesShape.count
        let updatesRank = updatesShape.count

        // STEP 1: Transpose operand to move batch dims to front
        let operandPerm = PermutationUtils.buildPermutationMovingToFront(
            dims: inputBatchDims,
            rank: operandRank
        )

        let transposedOperand: MPSGraphTensor
        if PermutationUtils.isIdentity(operandPerm) {
            transposedOperand = operand
        } else {
            transposedOperand = graph.transpose(
                operand,
                permutation: operandPerm.map { NSNumber(value: $0) },
                name: "\(op.result)_operand_to_batch_front"
            )
        }

        // STEP 2: Transpose indices to move batch dims to front
        let indicesPerm = PermutationUtils.buildPermutationMovingToFront(
            dims: indicesBatchDims,
            rank: indicesRank
        )

        let transposedIndices: MPSGraphTensor
        if PermutationUtils.isIdentity(indicesPerm) {
            transposedIndices = scatterIndices
        } else {
            transposedIndices = graph.transpose(
                scatterIndices,
                permutation: indicesPerm.map { NSNumber(value: $0) },
                name: "\(op.result)_indices_to_batch_front"
            )
        }

        // STEP 3: Transpose updates to match
        let updatesPerm = computeUpdatesPermutation(
            dimNumbers: dimNumbers,
            updatesRank: updatesRank
        )

        let transposedUpdates: MPSGraphTensor
        if PermutationUtils.isIdentity(updatesPerm) {
            transposedUpdates = updates
        } else {
            transposedUpdates = graph.transpose(
                updates,
                permutation: updatesPerm.map { NSNumber(value: $0) },
                name: "\(op.result)_updates_to_batch_front"
            )
        }

        // STEP 4: Adjust dimension numbers
        let adjustedDimNumbers = adjustScatterDimNumbers(
            original: dimNumbers,
            operandPerm: operandPerm,
            indicesPerm: indicesPerm,
            updatesPerm: updatesPerm,
            numBatchDims: numBatchDims
        )

        // STEP 5: Execute scatter with batch dims at front
        let scattered = try compileScatterWithLeadingBatchDims(
            op,
            operand: transposedOperand,
            scatterIndices: transposedIndices,
            updates: transposedUpdates,
            dimNumbers: adjustedDimNumbers,
            scatterMode: scatterMode,
            numBatchDims: numBatchDims
        )

        // STEP 6: Transpose output to expected layout
        // Output has same shape as operand, so use inverse of operand permutation
        let outputPerm = PermutationUtils.invertPermutation(operandPerm)

        if PermutationUtils.isIdentity(outputPerm) {
            return scattered
        }

        return graph.transpose(
            scattered,
            permutation: outputPerm.map { NSNumber(value: $0) },
            name: "\(op.result)_output_reorder"
        )
    }

    private func adjustScatterDimNumbers(
        original: ScatterDimensionNumbers,
        operandPerm: [Int],
        indicesPerm: [Int],
        updatesPerm: [Int],
        numBatchDims: Int
    ) -> ScatterDimensionNumbers {

        let operandInverse = PermutationUtils.invertPermutation(operandPerm)
        let indicesInverse = PermutationUtils.invertPermutation(indicesPerm)
        let updatesInverse = PermutationUtils.invertPermutation(updatesPerm)

        // update_window_dims: dimensions in updates that are window dimensions
        let adjustedUpdateWindowDims = original.updateWindowDims.map { updatesInverse[$0] }.sorted()

        // inserted_window_dims: operand dimensions where size-1 windows are inserted
        let adjustedInsertedWindowDims = original.insertedWindowDims.map { operandInverse[$0] }.sorted()

        // scatter_dims_to_operand_dims: maps index elements to operand dimensions
        let adjustedScatterDimsToOperandDims = original.scatterDimsToOperandDims.map { operandInverse[$0] }

        // index_vector_dim: dimension of indices containing the index vector
        let adjustedIndexVectorDim = indicesInverse[original.indexVectorDim]

        // Batch dims are now at front
        let adjustedInputBatchDims = Array(0..<numBatchDims)
        let adjustedIndicesBatchDims = Array(0..<numBatchDims)

        return ScatterDimensionNumbers(
            updateWindowDims: adjustedUpdateWindowDims,
            insertedWindowDims: adjustedInsertedWindowDims,
            scatterDimsToOperandDims: adjustedScatterDimsToOperandDims,
            indexVectorDim: adjustedIndexVectorDim,
            inputBatchingDims: adjustedInputBatchDims,
            scatterIndicesBatchingDims: adjustedIndicesBatchDims
        )
    }

    private func computeUpdatesPermutation(
        dimNumbers: ScatterDimensionNumbers,
        updatesRank: Int
    ) -> [Int] {
        // Updates tensor structure:
        // - Batch dims (from indices, excluding index_vector_dim)
        // - Window dims (at positions specified by update_window_dims)

        let updateWindowDims = dimNumbers.updateWindowDims

        // Find which dims in updates are batch dims (non-window dims)
        var updateBatchDims: [Int] = []
        for i in 0..<updatesRank {
            if !updateWindowDims.contains(i) {
                updateBatchDims.append(i)
            }
        }

        // Move batch dims to front, keep window dims in relative order after
        return PermutationUtils.buildPermutationMovingToFront(
            dims: updateBatchDims,
            rank: updatesRank
        )
    }

    /// Compile scatter when batch dims are already at leading positions.
    private func compileScatterWithLeadingBatchDims(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        scatterIndices: MPSGraphTensor,
        updates: MPSGraphTensor,
        dimNumbers: ScatterDimensionNumbers,
        scatterMode: MPSGraphScatterMode,
        numBatchDims: Int
    ) throws -> MPSGraphTensor {

        guard let indicesShape = scatterIndices.shape?.map({ $0.intValue }),
              let updatesShapeNS = updates.shape,
              let operandShapeNS = operand.shape else {
            throw CompilationError.undefinedValue("\(op.result)_indices")
        }

        let updatesShape = updatesShapeNS.map { $0.intValue }
        let operandShape = operandShapeNS.map { $0.intValue }
        let indicesRank = indicesShape.count
        let indexVectorDim = dimNumbers.indexVectorDim

        // Handle index_vector_dim: move to last position
        let processedIndices: MPSGraphTensor
        if indexVectorDim != indicesRank - 1 && indicesRank > 1 {
            var perm = Array(0..<indicesRank)
            perm.remove(at: indexVectorDim)
            perm.append(indexVectorDim)

            processedIndices = graph.transpose(
                scatterIndices,
                permutation: perm.map { NSNumber(value: $0) },
                name: "\(op.result)_move_ivd_to_last"
            )
        } else {
            processedIndices = scatterIndices
        }

        // For batched scatter with window dimensions, we need to use scatterAlongAxis.
        // MPS scatterAlongAxis requires: data, updates, indices all have the same rank.
        //
        // Operand:  [B, D1, D2, ...] (e.g., [2, 3, 4])
        // Updates:  [B, W1, W2, ...] (e.g., [2, 4]) - may have fewer dims
        // Indices:  [B, K] -> processed to [B, 1] where 1 is scatter count per batch
        //
        // We scatter along axis = numBatchDims (the first non-batch dimension).
        // scatterAlongAxis semantics: output[..., indices[..., k], ...] = updates[..., k, ...]
        //
        // To make this work:
        // 1. Reshape updates to match operand rank by inserting size-1 dim at scatter axis
        // 2. Reshape indices to match operand rank by broadcasting

        let scatterAxis = numBatchDims

        // Determine the number of scatter updates per batch (typically 1)
        // This is the size along the scatter dimension in the conceptual output
        guard let processedIndicesShape = processedIndices.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_processed_indices")
        }

        // Scatter count: how many scatter operations per batch
        // After moving index_vector_dim to last, indices shape is [B, S1, S2, ..., indexVectorSize]
        // The scatter dims are the middle dimensions (between batch dims and index vector)
        // For [B, 1] with index_vector_dim=1, after processing it's still [B, 1], scatter count = 1
        // For [B, 3, 2] with index_vector_dim=2, scatter count = 3
        var scatterCount = 1
        if processedIndicesShape.count > numBatchDims + 1 {
            // Scatter dims are between batch dims and the last dim (index vector)
            for i in numBatchDims..<(processedIndicesShape.count - 1) {
                scatterCount *= processedIndicesShape[i]
            }
        }

        // Build target shape for updates: insert scatter dimension
        // Updates [B, W1, W2] -> [B, scatterCount, W1, W2] for scatter along axis numBatchDims
        var targetUpdatesShape: [NSNumber] = []
        for i in 0..<numBatchDims {
            targetUpdatesShape.append(NSNumber(value: updatesShape[i]))
        }
        targetUpdatesShape.append(NSNumber(value: scatterCount))
        for i in numBatchDims..<updatesShape.count {
            targetUpdatesShape.append(NSNumber(value: updatesShape[i]))
        }

        let reshapedUpdates = graph.reshape(
            updates,
            shape: targetUpdatesShape,
            name: "\(op.result)_updates_reshape"
        )

        // Build indices shape to match: [B, scatterCount, trailing dims...]
        // Indices are [B, 1] -> need [B, scatterCount, 1, 1, ...] to broadcast with operand
        var targetIndicesShape: [NSNumber] = []
        for i in 0..<numBatchDims {
            targetIndicesShape.append(NSNumber(value: processedIndicesShape[i]))
        }
        targetIndicesShape.append(NSNumber(value: scatterCount))
        // Add trailing dimensions to match operand rank
        for _ in (numBatchDims + 1)..<operandShape.count {
            targetIndicesShape.append(NSNumber(value: 1))
        }

        // Reshape and broadcast indices
        let reshapedIndices = graph.reshape(
            processedIndices,
            shape: targetIndicesShape,
            name: "\(op.result)_indices_reshape"
        )

        // Broadcast indices to match reshapedUpdates shape
        let broadcastIndices = graph.broadcast(
            reshapedIndices,
            shape: reshapedUpdates.shape ?? targetUpdatesShape,
            name: "\(op.result)_indices_broadcast"
        )

        return graph.scatterAlongAxis(
            scatterAxis,
            data: operand,
            updates: reshapedUpdates,
            indices: broadcastIndices,
            mode: scatterMode,
            name: op.result
        )
    }

    /// Compile scatter with no batching dimensions.
    /// The static shape of `tensor` (the value named `name`): the graph's own
    /// when known, else the declared type — loop-carried tensors inside an
    /// MPSGraph while body can have no static shape.
    private func staticShape(_ name: String, _ tensor: MPSGraphTensor) -> [Int]? {
        if let shape = tensor.shape?.map({ $0.intValue }), !shape.contains(where: { $0 < 0 }) { return shape }
        return typeMap[name]?.shape
    }

    /// StableHLO scatter (no batching dims) by its definition: every update
    /// element lands at operand[start(scatter index) + window offset], combined
    /// by `scatterMode`. Builds that full coordinate for each update element
    /// (start columns broadcast against a constant grid of window offsets),
    /// sends out-of-bounds elements — which StableHLO skips — to a padding row
    /// appended to dim 0, applies one scatterND over all operand dims and
    /// slices the padding off.
    private func compileScatterByCoordinates(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        scatterIndices: MPSGraphTensor,
        updates: MPSGraphTensor,
        dimNumbers: ScatterDimensionNumbers,
        scatterMode: MPSGraphScatterMode
    ) throws -> MPSGraphTensor {
        guard let operandShape = staticShape(op.operands[0], operand),
              let indicesShape = staticShape(op.operands[1], scatterIndices),
              let updatesShape = staticShape(op.operands[2], updates),
              !operandShape.isEmpty else {
            throw CompilationError.undefinedValue("\(op.result)_shape")
        }
        let ns: ([Int]) -> [NSNumber] = { $0.map { NSNumber(value: $0) } }
        let rank = operandShape.count
        let windowDims = dimNumbers.updateWindowDims
        let scatterDims = (0..<updatesShape.count).filter { !windowDims.contains($0) }
        let scatterShape = scatterDims.map { updatesShape[$0] }
        let windowShape = windowDims.map { updatesShape[$0] }
        let windowOperandDims = (0..<rank).filter { !dimNumbers.insertedWindowDims.contains($0) }
        guard windowOperandDims.count == windowDims.count else {
            throw CompilationError.unsupportedOperation(
                "scatter: \(windowDims.count) update window dims for \(windowOperandDims.count) operand window dims")
        }

        // Updates as [scatter..., window...].
        var updatesPerm = scatterDims + windowDims
        let orderedUpdates = updatesPerm == Array(0..<updatesShape.count) ? updates
            : graph.transpose(updates, permutation: ns(updatesPerm), name: "\(op.result)_upd")
        updatesPerm.removeAll()

        // Indices as [scatter..., K].
        var idx = graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32")
        let ivd = dimNumbers.indexVectorDim
        if ivd >= indicesShape.count {
            idx = graph.reshape(idx, shape: ns(indicesShape + [1]), name: "\(op.result)_idx")
        } else if ivd != indicesShape.count - 1 {
            var perm = Array(0..<indicesShape.count)
            perm.remove(at: ivd)
            perm.append(ivd)
            idx = graph.transpose(idx, permutation: ns(perm), name: "\(op.result)_idx")
        }
        let nS = scatterShape.count

        // Start coordinate per operand dim: [scatter..., R], then [scatter..., 1 x window, R].
        var columns: [MPSGraphTensor] = []
        for d in 0..<rank {
            if let k = dimNumbers.scatterDimsToOperandDims.firstIndex(of: d) {
                columns.append(graph.sliceTensor(idx, dimension: nS, start: k, length: 1, name: nil))
            } else {
                columns.append(graph.constant(0, shape: ns(scatterShape + [1]), dataType: .int32))
            }
        }
        var start = columns.count == 1 ? columns[0] : graph.concatTensors(columns, dimension: nS, name: nil)
        start = graph.reshape(start, shape: ns(scatterShape + Array(repeating: 1, count: windowShape.count) + [rank]),
                              name: "\(op.result)_start")

        // Window offsets [window..., R]: window dim i moves operand dim windowOperandDims[i].
        let windowCount = windowShape.reduce(1, *)
        var offsets = [Int32](repeating: 0, count: windowCount * rank)
        for linear in 0..<windowCount {
            var rest = linear
            for i in stride(from: windowShape.count - 1, through: 0, by: -1) {
                offsets[linear * rank + windowOperandDims[i]] = Int32(rest % windowShape[i])
                rest /= windowShape[i]
            }
        }
        let window = graph.constant(offsets.withUnsafeBufferPointer { Data(buffer: $0) },
                                    shape: ns(windowShape + [rank]), dataType: .int32)
        var coords = graph.addition(start, window, name: "\(op.result)_coords")  // [scatter..., window..., R]

        // Out-of-bounds elements go to the padding row operand[dim0 = size0, 0, ...].
        let bounds = graph.constant(operandShape.map { Int32($0) }.withUnsafeBufferPointer { Data(buffer: $0) },
                                    shape: [NSNumber(value: rank)], dataType: .int32)
        let zero = graph.constant(0, dataType: .int32)
        let outside = graph.logicalOR(graph.lessThan(coords, zero, name: nil),
                                      graph.greaterThanOrEqualTo(coords, bounds, name: nil), name: nil)
        let anyOutside = graph.greaterThan(
            graph.reductionMaximum(with: graph.cast(outside, to: .int32, name: nil), axis: -1, name: nil),
            zero, name: nil)  // [..., 1]
        var paddingRow = [Int32](repeating: 0, count: rank)
        paddingRow[0] = Int32(operandShape[0])
        let paddingCoord = graph.constant(paddingRow.withUnsafeBufferPointer { Data(buffer: $0) },
                                          shape: [NSNumber(value: rank)], dataType: .int32)
        coords = graph.select(predicate: anyOutside, trueTensor: paddingCoord, falseTensor: coords, name: nil)

        var rightPadding = [Int](repeating: 0, count: rank)
        rightPadding[0] = 1
        let padded = graph.padTensor(operand, with: .constant,
                                     leftPadding: ns(Array(repeating: 0, count: rank)),
                                     rightPadding: ns(rightPadding), constantValue: 0, name: nil)
        let scattered = graph.scatterNDWithData(padded, updates: orderedUpdates, indices: coords,
                                        batchDimensions: 0, mode: scatterMode, name: nil)
        return graph.sliceTensor(scattered, dimension: 0, start: 0, length: operandShape[0], name: op.result)
    }

    private func compileScatterNoBatching(
        _ op: HLOOperation,
        operand: MPSGraphTensor,
        scatterIndices: MPSGraphTensor,
        updates: MPSGraphTensor,
        dimNumbers: ScatterDimensionNumbers,
        scatterMode: MPSGraphScatterMode
    ) throws -> MPSGraphTensor {

        guard let indicesShape = scatterIndices.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_indices")
        }

        guard let updatesShape = updates.shape else {
            throw CompilationError.undefinedValue("\(op.result)_updates")
        }

        guard let operandShape = operand.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_operand")
        }

        let operandRank = operandShape.count
        let updatesRank = updatesShape.count
        let updateWindowDims = dimNumbers.updateWindowDims
        let insertedWindowDims = dimNumbers.insertedWindowDims

        // Full replacement: 0-element indices with update covering all dims → just return updates
        let indexElements = indicesShape.reduce(1, *)
        if indexElements == 0 && updateWindowDims.count == updatesRank && insertedWindowDims.isEmpty {
            return updates
        }

        // FAST PATH: Window scatter — covers all patterns where update_window_dims
        // covers all update dimensions (dynamic_update_slice semantics).
        //
        // Pattern A: insertedWindowDims has 1 dim (single-axis scatter)
        //   e.g., at[i].set(val), at[:, i].set(val)
        // Pattern B: insertedWindowDims is empty (pure dynamic_update_slice)
        //   e.g., at[i:i+k].set(val) where updates shape is a sub-window
        // Pattern C: insertedWindowDims has 2+ dims (multi-axis scatter)
        //   e.g., at[i, :, j].set(val)
        //
        // For single-index single-axis: coordinate mask + select
        // For multi-index single-axis: scatterAlongAxis
        // For dynamic_update_slice: use compileDynamicUpdateSlice path
        if updateWindowDims.count == updatesRank &&
           insertedWindowDims.isEmpty &&
           scatterMode == .set {
            // Pattern B: pure dynamic_update_slice — updates has same rank as operand,
            // placed at the index position along scatter axis. Use scatterAlongAxis directly.
            let scatterAxis = dimNumbers.scatterDimsToOperandDims.first ?? 0
            let scatterCount = updatesShape[scatterAxis].intValue

            let castIndices = graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32")
            // Reshape indices to operand rank with scatterCount at scatter axis
            var idxReshape = [NSNumber](repeating: 1, count: operandRank)
            idxReshape[scatterAxis] = NSNumber(value: scatterCount)

            // Build range indices: if index is i and updates has K slices,
            // indices should be [i, i+1, i+2, ..., i+K-1]
            let baseIdx = graph.reshape(castIndices, shape: [1], name: "\(op.result)_base")
            let offsets = graph.coordinate(alongAxis: 0, withShape: [NSNumber(value: scatterCount)], name: "\(op.result)_offsets")
            let offsetsInt = graph.cast(offsets, to: .int32, name: "\(op.result)_offsets_i32")
            let rangeIdx = graph.addition(graph.broadcast(baseIdx, shape: [NSNumber(value: scatterCount)], name: "\(op.result)_base_bcast"),
                                          offsetsInt, name: "\(op.result)_range")

            let reshapedIdx = graph.reshape(rangeIdx, shape: idxReshape, name: "\(op.result)_idx_reshape")
            var idxShape = updates.shape!.map { $0 }
            idxShape[scatterAxis] = NSNumber(value: scatterCount)
            let broadcastIdx = graph.broadcast(reshapedIdx, shape: idxShape, name: "\(op.result)_idx_bcast")

            return graph.scatterAlongAxis(
                scatterAxis,
                data: operand,
                updates: updates,
                indices: broadcastIdx,
                mode: scatterMode,
                name: op.result
            )
        }

        if updateWindowDims.count == updatesRank &&
           insertedWindowDims.count == 1 &&
           scatterMode == .set {
            // Pattern A: single-axis window scatter
            let scatterAxis = insertedWindowDims[0]
            let numIndices = indicesShape.isEmpty ? 1 : indicesShape[0]

            // Expand updates: insert scatter axis dim
            var expandedShape = [NSNumber]()
            var windowIdx = 0
            for dim in 0..<operandRank {
                if dim == scatterAxis {
                    expandedShape.append(NSNumber(value: numIndices))
                } else {
                    expandedShape.append(updatesShape[windowIdx])
                    windowIdx += 1
                }
            }
            let expandedUpdates = graph.reshape(updates, shape: expandedShape, name: "\(op.result)_expand")

            if numIndices == 1 {
                // Single index: iota mask + select
                let dimSize = operandShape[scatterAxis]
                var iotaData = (0..<dimSize).map { Int32($0) }
                let iotaShape: [NSNumber] = {
                    var s = [NSNumber](repeating: 1, count: operandRank)
                    s[scatterAxis] = NSNumber(value: dimSize)
                    return s
                }()
                let iotaConst = graph.constant(
                    Data(bytes: &iotaData, count: dimSize * MemoryLayout<Int32>.stride),
                    shape: iotaShape,
                    dataType: .int32
                )
                let coordsInt = graph.broadcast(iotaConst, shape: operand.shape!.map { $0 }, name: "\(op.result)_iota")
                let indexBroadcast = graph.broadcast(
                    graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32"),
                    shape: operand.shape!,
                    name: "\(op.result)_idx_bcast"
                )
                let mask = graph.equal(coordsInt, indexBroadcast, name: "\(op.result)_mask")
                let updatesBroadcast = graph.broadcast(expandedUpdates, shape: operand.shape!, name: "\(op.result)_upd_bcast")
                return graph.select(predicate: mask, trueTensor: updatesBroadcast, falseTensor: operand, name: op.result)
            } else {
                // Multiple indices: scatterAlongAxis
                var idxShape = operandShape.map { NSNumber(value: $0) }
                idxShape[scatterAxis] = NSNumber(value: numIndices)

                // Handle index_vector_dim for multi-index: indices may be (N, 1) shaped
                let flatIndices: MPSGraphTensor
                if indicesShape.count > 1 {
                    flatIndices = graph.reshape(
                        graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32"),
                        shape: [NSNumber(value: numIndices)],
                        name: "\(op.result)_idx_flat"
                    )
                } else {
                    flatIndices = graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32")
                }

                var idxReshape = [NSNumber](repeating: 1, count: operandRank)
                idxReshape[scatterAxis] = NSNumber(value: numIndices)
                let reshapedIdx = graph.reshape(flatIndices, shape: idxReshape, name: "\(op.result)_idx_reshape")
                let broadcastIdx = graph.broadcast(reshapedIdx, shape: idxShape, name: "\(op.result)_idx_bcast")

                return graph.scatterAlongAxis(
                    scatterAxis,
                    data: operand,
                    updates: expandedUpdates,
                    indices: broadcastIdx,
                    mode: scatterMode,
                    name: op.result
                )
            }
        }

        // Pattern C: multi-axis window scatter (2+ inserted dims)
        // e.g., at[i, :, j].set(val) → iwd=[0,2], sdtod=[0,2], uwd=[0]
        //
        // Reduces to dynamic_update_slice semantics: the update window has size 1
        // at each inserted dim, and the scatter indices provide the start position.
        // Uses flatten + scatterAlongAxis (same approach as compileDynamicUpdateSlice)
        // to avoid iota/mask/select which produces wrong results in large graphs.
        if updateWindowDims.count == updatesRank &&
           insertedWindowDims.count >= 2 &&
           insertedWindowDims.count == dimNumbers.scatterDimsToOperandDims.count &&
           scatterMode == .set {

            let sdtod = dimNumbers.scatterDimsToOperandDims

            // Build expanded update shape: size 1 at inserted dims, original at window dims
            var expandedShape = [Int]()
            var windowIdx = 0
            for dim in 0..<operandRank {
                if insertedWindowDims.contains(dim) {
                    expandedShape.append(1)
                } else {
                    expandedShape.append(updatesShape[windowIdx].intValue)
                    windowIdx += 1
                }
            }
            let updateElements = expandedShape.reduce(1, *)

            // Compute operand strides (row-major)
            var operandStrides = [Int](repeating: 1, count: operandRank)
            for i in stride(from: operandRank - 2, through: 0, by: -1) {
                operandStrides[i] = operandStrides[i + 1] * operandShape[i + 1]
            }

            // Static offsets: for each update element, its flat offset assuming start=[0,...,0]
            // Only window dims contribute (inserted dims have size 1, always coord 0).
            var staticOffsets = [Int32](repeating: 0, count: updateElements)
            for flatIdx in 0..<updateElements {
                var remaining = flatIdx
                var offset: Int32 = 0
                for d in 0..<operandRank {
                    var expandedStride = 1
                    for dd in (d + 1)..<operandRank { expandedStride *= expandedShape[dd] }
                    let coord = remaining / expandedStride
                    remaining %= expandedStride
                    offset += Int32(coord * operandStrides[d])
                }
                staticOffsets[flatIdx] = offset
            }

            let staticData = staticOffsets.withUnsafeBufferPointer { Data(buffer: $0) }
            let staticTensor = graph.constant(staticData, shape: [NSNumber(value: updateElements)], dataType: .int32)

            // Dynamic base offset: sum of index_k * operandStride[sdtod[k]]
            // Each scatter index component tells the start position along its operand dim.
            let castIndices = graph.cast(scatterIndices, to: .int32, name: "\(op.result)_idx_i32")

            // Handle index_vector_dim: ensure indices are 1D [numComponents]
            let indexVectorDim = dimNumbers.indexVectorDim
            let flatIndicesVec: MPSGraphTensor
            if indicesShape.count > 1 {
                if indexVectorDim != 0 {
                    var perm = Array(0..<indicesShape.count)
                    perm.remove(at: indexVectorDim)
                    perm.insert(indexVectorDim, at: 0)
                    let transposed = graph.transpose(castIndices, permutation: perm.map { NSNumber(value: $0) }, name: "\(op.result)_idx_perm")
                    flatIndicesVec = graph.reshape(transposed, shape: [NSNumber(value: sdtod.count)], name: "\(op.result)_idx_flat")
                } else {
                    flatIndicesVec = graph.reshape(castIndices, shape: [NSNumber(value: sdtod.count)], name: "\(op.result)_idx_flat")
                }
            } else {
                flatIndicesVec = castIndices
            }

            let zeroScalar = graph.constant(0, dataType: .int32)
            var dynamicBase = zeroScalar
            for k in 0..<sdtod.count {
                let operandDim = sdtod[k]
                let idxVal = graph.sliceTensor(flatIndicesVec, dimension: 0, start: k, length: 1, name: "\(op.result)_ival_\(k)")
                let strideTensor = graph.constant(Double(operandStrides[operandDim]), dataType: .int32)
                let term = graph.multiplication(idxVal, strideTensor, name: "\(op.result)_term_\(k)")
                dynamicBase = graph.addition(dynamicBase, term, name: "\(op.result)_base_\(k)")
            }

            // Final flat indices = staticOffsets + dynamicBase (broadcast scalar)
            let finalIndices = graph.addition(staticTensor, dynamicBase, name: "\(op.result)_indices")

            // Flatten operand, scatter updates, reshape back
            let totalElements = operandShape.reduce(1, *)
            let flatOperand = graph.reshape(operand, shape: [NSNumber(value: totalElements)], name: "\(op.result)_flat_op")
            let flatUpdates = graph.reshape(updates, shape: [NSNumber(value: updateElements)], name: "\(op.result)_flat_upd")

            let flatResult = graph.scatterAlongAxis(
                0,
                data: flatOperand,
                updates: flatUpdates,
                indices: finalIndices,
                mode: .set,
                name: "\(op.result)_scatter"
            )

            return graph.reshape(flatResult, shape: operand.shape!, name: op.result)
        }

        // GENERAL FALLBACK: for other scatter patterns, use scatterAlongAxis
        let indicesRank = indicesShape.count
        let indexVectorDim = dimNumbers.indexVectorDim

        // Handle index_vector_dim
        let processedIndices: MPSGraphTensor
        if indexVectorDim != indicesRank - 1 && indicesRank > 1 {
            var perm = Array(0..<indicesRank)
            perm.remove(at: indexVectorDim)
            perm.append(indexVectorDim)
            processedIndices = graph.transpose(scatterIndices, permutation: perm.map { NSNumber(value: $0) }, name: "\(op.result)_move_ivd")
        } else {
            processedIndices = scatterIndices
        }

        let scatterAxis2 = dimNumbers.scatterDimsToOperandDims.first ?? 0
        let processedIndicesShape = processedIndices.shape?.map { $0.intValue } ?? indicesShape

        // For scatterAlongAxis: updates and indices must match operand rank.
        // The scatter dim of updates has scatterCount elements; other dims match operand.
        let scatterCount = processedIndicesShape.isEmpty ? 1 : processedIndicesShape[0]
        var updatesTargetShape = operandShape.map { NSNumber(value: $0) }
        updatesTargetShape[scatterAxis2] = NSNumber(value: scatterCount)

        // Only reshape if total element count matches
        let updatesTotal = updatesShape.map { $0.intValue }.reduce(1, *)
        let targetTotal = updatesTargetShape.map { $0.intValue }.reduce(1, *)
        let reshapedUpdates: MPSGraphTensor
        if updatesTotal == targetTotal {
            reshapedUpdates = graph.reshape(updates, shape: updatesTargetShape, name: "\(op.result)_updates_reshape")
        } else {
            reshapedUpdates = updates
        }

        var idxReshape = [NSNumber](repeating: 1, count: operandRank)
        idxReshape[scatterAxis2] = NSNumber(value: scatterCount)
        let flatIndices: MPSGraphTensor
        if processedIndicesShape.count > 1 {
            flatIndices = graph.reshape(graph.cast(processedIndices, to: .int32, name: "\(op.result)_idx_i32"),
                                        shape: [NSNumber(value: scatterCount)], name: "\(op.result)_idx_flat")
        } else {
            flatIndices = graph.cast(processedIndices, to: .int32, name: "\(op.result)_idx_i32")
        }
        let reshapedIndices = graph.reshape(flatIndices, shape: idxReshape, name: "\(op.result)_indices_reshape")
        let broadcastIndices = graph.broadcast(reshapedIndices, shape: reshapedUpdates.shape ?? updatesTargetShape, name: "\(op.result)_indices_broadcast")

        return graph.scatterAlongAxis(
            scatterAxis2,
            data: operand,
            updates: reshapedUpdates,
            indices: broadcastIndices,
            mode: scatterMode,
            name: op.result
        )
    }

    private func compileConstant(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard let constantValue = op.attributes.constantValue else {
            throw CompilationError.missingAttribute("constantValue", operation: "constant")
        }

        switch constantValue {
        case .scalar(let value):
            // Track scalar constants for use in ops like pad
            scalarConstantMap[op.result] = value
            return graph.constant(
                value,
                shape: op.resultType.mpsShape,
                dataType: op.resultType.elementType.mpsDataType
            )

        case .splat(let value, _):
            // Track splat constants as scalars too (they're uniform values)
            scalarConstantMap[op.result] = value
            return graph.constant(
                value,
                shape: op.resultType.mpsShape,
                dataType: op.resultType.elementType.mpsDataType
            )

        case .dense(let values, _):
            // Validate element count matches declared shape
            let declaredElements = op.resultType.shape.reduce(1, *)
            if values.count != declaredElements && declaredElements > 0 {
                print("[MetalHLO] Warning: constant \(op.result) has \(values.count) values "
                    + "but declared shape \(op.resultType.shape) requires \(declaredElements) elements")
            }
            // Create data from values with correct element type
            let data: Data
            switch op.resultType.elementType {
            case .float32:
                var floats = values.map { Float($0) }
                data = Data(bytes: &floats, count: floats.count * MemoryLayout<Float>.stride)
            case .float16:
                var floats = values.map { Float16($0) }
                data = Data(bytes: &floats, count: floats.count * MemoryLayout<Float16>.stride)
            case .float64:
                // f64 runs as f32 on Metal (mpsDataType maps it to .float32), so
                // the constant's bytes must be f32 too.
                var floats = values.map { Float($0) }
                data = Data(bytes: &floats, count: floats.count * MemoryLayout<Float>.stride)
            case .bfloat16:
                // bf16 = upper 16 bits of fp32 (round-to-nearest-even).
                var bf16Bytes = [UInt16]()
                bf16Bytes.reserveCapacity(values.count)
                for v in values {
                    let f = Float(v)
                    if f.isNaN {
                        bf16Bytes.append(0x7FC0)
                        continue
                    }
                    let bits = f.bitPattern
                    let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
                    bf16Bytes.append(UInt16(truncatingIfNeeded: rounded >> 16))
                }
                data = Data(bytes: &bf16Bytes, count: bf16Bytes.count * MemoryLayout<UInt16>.stride)
            case .int8:
                var ints = values.map { Int8($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<Int8>.stride)
            case .int16:
                var ints = values.map { Int16($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<Int16>.stride)
            case .int32:
                var ints = values.map { Int32($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<Int32>.stride)
            case .int64:
                var ints = values.map { Int64($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<Int64>.stride)
            case .uint8:
                var ints = values.map { UInt8($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<UInt8>.stride)
            case .float8E4M3FN:
                data = Data(values.map { NarrowFloat.encodeF8E4M3FN(Float($0)) })
            case .float4E2M1FN:
                data = Data(values.map { NarrowFloat.encodeF4E2M1FN(Float($0)) })
            case .uint16:
                var ints = values.map { UInt16($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<UInt16>.stride)
            case .uint32:
                var ints = values.map { UInt32($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<UInt32>.stride)
            case .uint64:
                var ints = values.map { UInt64($0) }
                data = Data(bytes: &ints, count: ints.count * MemoryLayout<UInt64>.stride)
            case .int1:
                // Boolean type - treat as UInt8 with 0/1 values
                var bools = values.map { UInt8($0 != 0 ? 1 : 0) }
                data = Data(bytes: &bools, count: bools.count * MemoryLayout<UInt8>.stride)
            }

            return graph.constant(
                data,
                shape: op.resultType.mpsShape,
                dataType: op.resultType.elementType.mpsDataType
            )

        case .hexBytes(let hexStr):
            return compileHexBytesConstant(hexStr: hexStr, resultType: op.resultType, name: op.result)
        }
    }

    /// Decodes a hex-bytes constant into an MPSGraphTensor.
    ///
    /// For `.int64` / `.uint64`, Apple's `MPSGraph.constant(_:shape:dataType:)`
    /// internally narrows constant payloads through IEEE-754 `double`, corrupting
    /// any integer with > 53 significant bits (e.g. SplitMix64 / n-gram hash
    /// multipliers). Reconstructing each 64-bit element from exact 32-bit halves
    /// `(cast(hi32, .int64) << 32) | cast(lo32, .int64)` preserves all 64 bits.
    private func compileHexBytesConstant(
        hexStr: String,
        resultType: TensorType,
        name: String
    ) -> MPSGraphTensor {
        let hex = hexStr.hasPrefix("0x") ? String(hexStr.dropFirst(2)) : hexStr
        var bytes = [UInt8]()
        bytes.reserveCapacity(hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let nextIndex = hex.index(index, offsetBy: 2, limitedBy: hex.endIndex) ?? hex.endIndex
            if let byte = UInt8(hex[index..<nextIndex], radix: 16) {
                bytes.append(byte)
            }
            index = nextIndex
        }
        let targetShape = resultType.mpsShape
        let rankedShape: [NSNumber] = targetShape.isEmpty ? [1] : targetShape
        let mpsType = resultType.elementType.mpsDataType

        if (resultType.elementType == .int64 || resultType.elementType == .uint64) && bytes.count >= 8 && bytes.count % 8 == 0 {
            let count = bytes.count / 8
            var hiArr = [Int32](repeating: 0, count: count)
            var loArr = [UInt32](repeating: 0, count: count)
            bytes.withUnsafeBytes { raw in
                for i in 0..<count {
                    let v = raw.loadUnaligned(fromByteOffset: i * 8, as: UInt64.self)
                    hiArr[i] = Int32(bitPattern: UInt32(truncatingIfNeeded: v >> 32))
                    loArr[i] = UInt32(truncatingIfNeeded: v & 0xFFFF_FFFF)
                }
            }
            let hiData = hiArr.withUnsafeBufferPointer { Data(buffer: $0) }
            let loData = loArr.withUnsafeBufferPointer { Data(buffer: $0) }
            let hiT = graph.cast(graph.constant(hiData, shape: rankedShape, dataType: .int32), to: mpsType, name: nil)
            let loT = graph.cast(graph.constant(loData, shape: rankedShape, dataType: .uInt32), to: mpsType, name: nil)
            let sh32 = graph.constant(32.0, shape: [1], dataType: mpsType)
            let combined = graph.bitwiseOR(graph.bitwiseLeftShift(hiT, sh32, name: nil), loT, name: targetShape.isEmpty ? nil : name)
            return targetShape.isEmpty ? graph.reshape(combined, shape: [], name: name) : combined
        }

        let data = Data(bytes)
        if targetShape.isEmpty {
            let ranked = graph.constant(data, shape: [1], dataType: mpsType)
            return graph.reshape(ranked, shape: [], name: name)
        }
        return graph.constant(data, shape: targetShape, dataType: mpsType)
    }

    private func compileRNG(_ op: HLOOperation) throws -> MPSGraphTensor {
        let distribution = op.attributes.rngDistribution ?? .uniform

        switch distribution {
        case .uniform:
            return graph.randomUniformTensor(
                withShape: op.resultType.mpsShape,
                name: op.result
            )
        case .normal:
            return graph.randomTensor(
                withShape: op.resultType.mpsShape,
                descriptor: MPSGraphRandomOpDescriptor(distribution: .normal, dataType: op.resultType.elementType.mpsDataType)!,
                name: op.result
            )
        }
    }

    private func compileIota(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Iota creates a tensor filled with incrementing values along a dimension
        // Uses the iotaDimension attribute (or axis for backward compatibility), defaulting to 0
        let dim = op.attributes.iotaDimension ?? op.attributes.axis ?? 0
        let shape = op.resultType.mpsShape
        let targetType = op.resultType.elementType.mpsDataType

        // Create coordinate tensor for the specified dimension
        // coordinate() returns Int32 by default, so we need to cast to the target type
        let coords = graph.coordinate(
            alongAxis: dim,
            withShape: shape,
            name: nil
        )

        // Cast to the expected output type
        return graph.cast(coords, to: targetType, name: op.result)
    }

    private func compileReverse(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let axes = op.attributes.dimensions ?? []
        return graph.reverse(input, axes: axes.map { NSNumber(value: $0) }, name: op.result)
    }

    /// XLA's filter-grad form of `stablehlo.convolution` — when matched,
    /// dispatch to MPSGraph's dedicated `convolution2DWeightsGradient` API
    /// instead of the generic `convolution2D` with permuted dim numbers and
    /// surrounding transposes. The dedicated grad API is MPSGraph's
    /// preferred entry point for this exact shape, and skipping the
    /// permutation + transpose triple saves significant per-op overhead
    /// on conv-heavy backprop (e.g. ResNet18). Returns nil when the op
    /// isn't a recognized filter-grad layout.
    private func tryDispatchFilterGrad(
        op: HLOOperation,
        input: MPSGraphTensor,
        weights: MPSGraphTensor,
        dimNumbers: ConvolutionDimensionNumbers,
        strides: [Int],
        lhsDilation: [Int],
        rhsDilation: [Int],
        featureGroups: Int,
        padTop: Int, padBottom: Int,
        padLeft: Int, padRight: Int
    ) throws -> MPSGraphTensor? {
        // Exact dim_number signature of XLA filter-grad-as-conv:
        //   X (operand[0]) is physically NHWC
        //   dY (operand[1]) is physically NHWC
        //   result is physically HWIO
        let isFilterGrad =
            dimNumbers.inputBatchDimension == 3 &&
            dimNumbers.inputFeatureDimension == 0 &&
            dimNumbers.inputSpatialDimensions == [1, 2] &&
            dimNumbers.kernelInputFeatureDimension == 0 &&
            dimNumbers.kernelOutputFeatureDimension == 3 &&
            dimNumbers.kernelSpatialDimensions == [1, 2] &&
            dimNumbers.outputSpatialDimensions == [0, 1] &&
            dimNumbers.outputBatchDimension == 2 &&
            dimNumbers.outputFeatureDimension == 3
        guard isFilterGrad else { return nil }

        // The grad API takes the forward conv's descriptor. In the
        // filter-grad form:
        //   - `strides` of the grad op corresponds to forward lhsDilation
        //     (typically [1,1])
        //   - `rhsDilation` of the grad op encodes the forward STRIDE
        //     (`rhsDilation = forward_stride`, the dY-as-kernel dilation
        //     when the forward conv strided over X). So strideY/X for
        //     `convolution2DWeightsGradient`'s forward descriptor =
        //     rhsDilation.
        // We bail on unsupported asymmetries (feature groups, lhs dilation
        // on the grad op itself, non-unit grad strides).
        guard featureGroups == 1,
              lhsDilation == [1, 1] || lhsDilation.isEmpty,
              strides.allSatisfy({ $0 == 1 }) else {
            return nil
        }
        let fwdStrideY = rhsDilation.count > 0 ? rhsDilation[0] : 1
        let fwdStrideX = rhsDilation.count > 1 ? rhsDilation[1] : fwdStrideY

        let outShape = op.resultType.shape  // [Hk, Wk, Ci, Co]
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: fwdStrideX,
            strideInY: fwdStrideY,
            dilationRateInX: 1,
            dilationRateInY: 1,
            groups: 1,
            paddingLeft: padLeft,
            paddingRight: padRight,
            paddingTop: padTop,
            paddingBottom: padBottom,
            paddingStyle: .explicit,
            dataLayout: .NHWC,
            weightsLayout: .HWIO
        )!
        return graph.convolution2DWeightsGradient(
            weights,                                    // incoming grad (dY)
            source: input,                              // forward activation (X)
            outputShape: outShape.map { NSNumber(value: $0) },
            forwardConvolutionDescriptor: descriptor,
            name: op.result
        )
    }

    /// XLA's data-grad (input-grad) form of `stablehlo.convolution` — when
    /// matched, dispatch to MPSGraph's `convolution2DDataGradient`. Same
    /// motivation as the filter-grad helper above.
    ///
    /// Note: operand[1] of the stablehlo data-grad is physically HWIO but
    /// **spatially reversed** (XLA pre-emits `reverse(W)` so the conv math
    /// equals dX). `convolution2DDataGradient` expects the un-reversed
    /// forward W and does the spatial flip internally, so we apply
    /// `graph.reverse` along the spatial axes.
    private func tryDispatchDataGrad(
        op: HLOOperation,
        input: MPSGraphTensor,
        weights: MPSGraphTensor,
        dimNumbers: ConvolutionDimensionNumbers,
        strides: [Int],
        lhsDilation: [Int],
        rhsDilation: [Int],
        featureGroups: Int,
        padTop: Int, padBottom: Int,
        padLeft: Int, padRight: Int
    ) throws -> MPSGraphTensor? {
        let isDataGrad =
            dimNumbers.inputBatchDimension == 0 &&
            dimNumbers.inputFeatureDimension == 3 &&
            dimNumbers.inputSpatialDimensions == [1, 2] &&
            dimNumbers.kernelInputFeatureDimension == 3 &&
            dimNumbers.kernelOutputFeatureDimension == 2 &&
            dimNumbers.kernelSpatialDimensions == [0, 1] &&
            dimNumbers.outputBatchDimension == 0 &&
            dimNumbers.outputFeatureDimension == 3 &&
            dimNumbers.outputSpatialDimensions == [1, 2]
        guard isDataGrad else { return nil }
        // For data-grad: `lhsDilation` of the grad op encodes the forward
        // STRIDE (dY zero-interleaved before the conv). `rhsDilation`
        // would encode kernel dilation, which we don't see in practice
        // for ResNet-style backprop. Bail on grouped or non-trivial
        // rhsDilation or non-unit grad strides.
        guard featureGroups == 1,
              rhsDilation == [1, 1] || rhsDilation.isEmpty,
              strides.allSatisfy({ $0 == 1 }) else {
            return nil
        }
        let fwdStrideY = lhsDilation.count > 0 ? lhsDilation[0] : 1
        let fwdStrideX = lhsDilation.count > 1 ? lhsDilation[1] : fwdStrideY

        // Recover the kernel size to compute forward padding.
        guard let weightsShape = weights.shape, weightsShape.count == 4 else { return nil }
        let kH = weightsShape[0].intValue
        let kW = weightsShape[1].intValue
        // For stride-1 forward, fwd_pad = K - 1 - grad_pad. For stride-S
        // forward, the relationship is more complex (the grad's padding
        // already accounts for the stride). Bail if we can't recover a
        // valid forward padding and fall through to the generic path,
        // which handles dilation explicitly.
        let fwdPadTop = kH - 1 - padTop
        let fwdPadBottom = kH - 1 - padBottom
        let fwdPadLeft = kW - 1 - padLeft
        let fwdPadRight = kW - 1 - padRight
        guard fwdPadTop >= 0, fwdPadBottom >= 0, fwdPadLeft >= 0, fwdPadRight >= 0 else {
            return nil
        }
        let outShape = op.resultType.shape  // dX shape, NHWC
        let weightsForward = graph.reverse(
            weights,
            axes: [NSNumber(value: 0), NSNumber(value: 1)],
            name: nil
        )
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: fwdStrideX,
            strideInY: fwdStrideY,
            dilationRateInX: 1,
            dilationRateInY: 1,
            groups: 1,
            paddingLeft: fwdPadLeft,
            paddingRight: fwdPadRight,
            paddingTop: fwdPadTop,
            paddingBottom: fwdPadBottom,
            paddingStyle: .explicit,
            dataLayout: .NHWC,
            weightsLayout: .HWIO
        )!
        return graph.convolution2DDataGradient(
            input,                                          // incoming grad (dY)
            weights: weightsForward,                        // forward W in HWIO
            outputShape: outShape.map { NSNumber(value: $0) },
            forwardConvolutionDescriptor: descriptor,
            name: op.result
        )
    }

    private func compileConvolution(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Check input type - convolution requires floating-point types
        guard let inputType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let supportedTypes: Set<MetalHLOCore.ElementType> = [.float16, .float32, .float64, .bfloat16]
        if !supportedTypes.contains(inputType.elementType) {
            throw CompilationError.unsupportedOperation(
                "convolution with \(inputType.elementType) operands is not supported by MPSGraph. " +
                "Only floating-point types (float16, float32, float64, bfloat16) are supported."
            )
        }

        let input = try getOperand(op.operands[0])
        let weights = try getOperand(op.operands[1])

        // Get convolution parameters
        let strides = op.attributes.windowStrides ?? [1, 1]
        let lhsDilation = op.attributes.lhsDilation ?? [1, 1]
        let rhsDilation = op.attributes.rhsDilation ?? [1, 1]
        let featureGroups = op.attributes.featureGroupCount ?? 1

        // Get padding (default to 0)
        let padding = op.attributes.convPadding ?? []
        let padTop = padding.count > 0 ? padding[0][0] : 0
        let padBottom = padding.count > 0 ? padding[0][1] : 0
        let padLeft = padding.count > 1 ? padding[1][0] : 0
        let padRight = padding.count > 1 ? padding[1][1] : 0

        // Determine data layout from dimension numbers
        let dimNumbers = op.attributes.convolutionDimensionNumbers

        // For stride-1 forward backprop, dispatch directly to MPSGraph's
        // dedicated conv-grad APIs. Skips a transposeIn + permuted
        // convolution2D + transposeOut triple that the generic path
        // would otherwise emit, which is meaningful on conv-heavy
        // backprop (e.g. ResNet18 has 17 conv-grad pairs).
        if let dN = dimNumbers {
            if let result = try tryDispatchFilterGrad(
                op: op, input: input, weights: weights, dimNumbers: dN,
                strides: strides, lhsDilation: lhsDilation, rhsDilation: rhsDilation,
                featureGroups: featureGroups,
                padTop: padTop, padBottom: padBottom,
                padLeft: padLeft, padRight: padRight) {
                return result
            }
            if let result = try tryDispatchDataGrad(
                op: op, input: input, weights: weights, dimNumbers: dN,
                strides: strides, lhsDilation: lhsDilation, rhsDilation: rhsDilation,
                featureGroups: featureGroups,
                padTop: padTop, padBottom: padBottom,
                padLeft: padLeft, padRight: padRight) {
                return result
            }
        }

        let (dataLayout, weightsLayout, needsTranspose) = determineConvLayoutsFromDimNumbers(dimNumbers)

        // Transpose input if needed (for non-standard layouts)
        var processedInput = input
        var processedWeights = weights
        if needsTranspose, let dimNumbers = dimNumbers {
            (processedInput, processedWeights) = try transposeConvInputs(
                input: input,
                weights: weights,
                dimNumbers: dimNumbers,
                targetDataLayout: dataLayout,
                targetWeightsLayout: weightsLayout,
                name: op.result
            )
        }

        // Apply lhsDilation by interleaving zeros between input elements
        // along the spatial axes. XLA emits `lhsDilation > 1` to express
        // data-grad of strided forward convolutions (transposed conv) — the
        // input dY is conceptually "stretched" by inserting zeros between
        // samples before the regular conv runs. MPSGraph's
        // Convolution2DOpDescriptor has no input-dilation field, so we
        // materialize the dilated tensor explicitly.
        let lhsDilY = lhsDilation.count > 0 ? lhsDilation[0] : 1
        let lhsDilX = lhsDilation.count > 1 ? lhsDilation[1] : 1
        if lhsDilY > 1 || lhsDilX > 1 {
            processedInput = try applyBaseDilation(
                processedInput,
                dilationY: lhsDilY,
                dilationX: lhsDilX,
                name: "\(op.result)_lhs_dil"
            )
        }

        // Create convolution descriptor
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: strides.count > 1 ? strides[1] : strides[0],
            strideInY: strides[0],
            dilationRateInX: rhsDilation.count > 1 ? rhsDilation[1] : rhsDilation[0],
            dilationRateInY: rhsDilation[0],
            groups: featureGroups,
            paddingLeft: padLeft,
            paddingRight: padRight,
            paddingTop: padTop,
            paddingBottom: padBottom,
            paddingStyle: .explicit,
            dataLayout: dataLayout,
            weightsLayout: weightsLayout
        )!

        let convResult = graph.convolution2D(processedInput, weights: processedWeights, descriptor: descriptor, name: needsTranspose ? nil : op.result)

        // Transpose output back if needed
        if needsTranspose, let dimNumbers = dimNumbers {
            return try transposeConvOutput(
                output: convResult,
                dimNumbers: dimNumbers,
                sourceDataLayout: dataLayout,
                name: op.result
            )
        }

        return convResult
    }

    /// Determine MPS layouts from StableHLO dimension numbers.
    /// Returns (dataLayout, weightsLayout, needsTranspose)
    private func determineConvLayoutsFromDimNumbers(_ dimNumbers: ConvolutionDimensionNumbers?) -> (MPSGraphTensorNamedDataLayout, MPSGraphTensorNamedDataLayout, Bool) {
        guard let dimNumbers = dimNumbers else {
            // Default to NHWC/HWIO
            return (.NHWC, .HWIO, false)
        }

        // Check for NHWC: batch=0, spatial=[1,2], feature=3
        let isNHWC = dimNumbers.inputBatchDimension == 0 &&
                     dimNumbers.inputSpatialDimensions == [1, 2] &&
                     dimNumbers.inputFeatureDimension == 3

        // Check for NCHW: batch=0, feature=1, spatial=[2,3]
        let isNCHW = dimNumbers.inputBatchDimension == 0 &&
                     dimNumbers.inputFeatureDimension == 1 &&
                     dimNumbers.inputSpatialDimensions == [2, 3]

        // Check for HWIO: spatial=[0,1], input=2, output=3
        let isHWIO = dimNumbers.kernelSpatialDimensions == [0, 1] &&
                     dimNumbers.kernelInputFeatureDimension == 2 &&
                     dimNumbers.kernelOutputFeatureDimension == 3

        // Check for OIHW: output=0, input=1, spatial=[2,3]
        let isOIHW = dimNumbers.kernelOutputFeatureDimension == 0 &&
                     dimNumbers.kernelInputFeatureDimension == 1 &&
                     dimNumbers.kernelSpatialDimensions == [2, 3]

        if isNHWC && isHWIO {
            return (.NHWC, .HWIO, false)
        } else if isNCHW && isOIHW {
            return (.NCHW, .OIHW, false)
        } else if isNCHW && isHWIO {
            // NCHW input but HWIO weights - need to transpose weights
            return (.NCHW, .HWIO, true)
        } else if isNHWC && isOIHW {
            // NHWC input but OIHW weights - need to transpose weights
            return (.NHWC, .OIHW, true)
        }

        // For non-standard layouts, default to NHWC and transpose
        return (.NHWC, .HWIO, true)
    }

    /// Transpose convolution inputs to match target layout.
    private func transposeConvInputs(
        input: MPSGraphTensor,
        weights: MPSGraphTensor,
        dimNumbers: ConvolutionDimensionNumbers,
        targetDataLayout: MPSGraphTensorNamedDataLayout,
        targetWeightsLayout: MPSGraphTensorNamedDataLayout,
        name: String
    ) throws -> (MPSGraphTensor, MPSGraphTensor) {
        var processedInput = input
        var processedWeights = weights

        // Transpose input to target layout
        let targetInputOrder: [Int]
        switch targetDataLayout {
        case .NHWC:
            targetInputOrder = [0, 1, 2, 3]  // [N, H, W, C]
        case .NCHW:
            targetInputOrder = [0, 1, 2, 3]  // [N, C, H, W]
        default:
            targetInputOrder = [0, 1, 2, 3]
        }

        // Build permutation from current layout to target
        let currentInputOrder = [
            dimNumbers.inputBatchDimension,
            dimNumbers.inputSpatialDimensions[0],
            dimNumbers.inputSpatialDimensions.count > 1 ? dimNumbers.inputSpatialDimensions[1] : dimNumbers.inputSpatialDimensions[0],
            dimNumbers.inputFeatureDimension
        ]

        if targetDataLayout == .NHWC && currentInputOrder != [0, 1, 2, 3] {
            // Need to transpose input to NHWC
            let perm = buildPermutationToNHWC(from: dimNumbers)
            if !PermutationUtils.isIdentity(perm) {
                processedInput = graph.transpose(
                    input,
                    permutation: perm.map { NSNumber(value: $0) },
                    name: "\(name)_input_to_nhwc"
                )
            }
        }

        // Transpose weights if needed
        let targetKernelOrder: [Int]
        switch targetWeightsLayout {
        case .HWIO:
            targetKernelOrder = [0, 1, 2, 3]  // [H, W, I, O]
        case .OIHW:
            targetKernelOrder = [0, 1, 2, 3]  // [O, I, H, W]
        default:
            targetKernelOrder = [0, 1, 2, 3]
        }

        if targetWeightsLayout == .HWIO {
            let perm = buildKernelPermutationToHWIO(from: dimNumbers)
            if !PermutationUtils.isIdentity(perm) {
                processedWeights = graph.transpose(
                    weights,
                    permutation: perm.map { NSNumber(value: $0) },
                    name: "\(name)_weights_to_hwio"
                )
            }
        } else if targetWeightsLayout == .OIHW {
            let perm = buildKernelPermutationToOIHW(from: dimNumbers)
            if !PermutationUtils.isIdentity(perm) {
                processedWeights = graph.transpose(
                    weights,
                    permutation: perm.map { NSNumber(value: $0) },
                    name: "\(name)_weights_to_oihw"
                )
            }
        }

        return (processedInput, processedWeights)
    }

    /// Transpose convolution output back to expected layout.
    private func transposeConvOutput(
        output: MPSGraphTensor,
        dimNumbers: ConvolutionDimensionNumbers,
        sourceDataLayout: MPSGraphTensorNamedDataLayout,
        name: String
    ) throws -> MPSGraphTensor {
        // Build inverse permutation: from MPS output layout back to expected output layout
        let expectedOutputOrder = [
            dimNumbers.outputBatchDimension,
            dimNumbers.outputSpatialDimensions[0],
            dimNumbers.outputSpatialDimensions.count > 1 ? dimNumbers.outputSpatialDimensions[1] : dimNumbers.outputSpatialDimensions[0],
            dimNumbers.outputFeatureDimension
        ]

        let mpsOutputOrder: [Int]
        switch sourceDataLayout {
        case .NHWC:
            mpsOutputOrder = [0, 1, 2, 3]  // MPS outputs [N, H, W, C]
        case .NCHW:
            mpsOutputOrder = [0, 1, 2, 3]  // MPS outputs [N, C, H, W]
        default:
            mpsOutputOrder = [0, 1, 2, 3]
        }

        // If MPS output matches expected output, no transpose needed
        if sourceDataLayout == .NHWC && expectedOutputOrder == [0, 1, 2, 3] {
            return graph.identity(with: output, name: name)
        }

        // Build permutation from MPS output to expected output
        let perm = buildPermutationFromNHWC(to: dimNumbers)
        if PermutationUtils.isIdentity(perm) {
            return graph.identity(with: output, name: name)
        }

        return graph.transpose(
            output,
            permutation: perm.map { NSNumber(value: $0) },
            name: name
        )
    }

    /// Build permutation to convert input from current layout to NHWC.
    private func buildPermutationToNHWC(from dimNumbers: ConvolutionDimensionNumbers) -> [Int] {
        // Current positions of [B, H, W, C]
        let batchPos = dimNumbers.inputBatchDimension
        let heightPos = dimNumbers.inputSpatialDimensions[0]
        let widthPos = dimNumbers.inputSpatialDimensions.count > 1 ? dimNumbers.inputSpatialDimensions[1] : heightPos
        let channelPos = dimNumbers.inputFeatureDimension

        // Build inverse: where does each position go?
        var perm = [Int](repeating: 0, count: 4)
        perm[0] = batchPos
        perm[1] = heightPos
        perm[2] = widthPos
        perm[3] = channelPos

        return perm
    }

    /// Build permutation to convert kernel from current layout to HWIO.
    private func buildKernelPermutationToHWIO(from dimNumbers: ConvolutionDimensionNumbers) -> [Int] {
        let heightPos = dimNumbers.kernelSpatialDimensions[0]
        let widthPos = dimNumbers.kernelSpatialDimensions.count > 1 ? dimNumbers.kernelSpatialDimensions[1] : heightPos
        let inputPos = dimNumbers.kernelInputFeatureDimension
        let outputPos = dimNumbers.kernelOutputFeatureDimension

        var perm = [Int](repeating: 0, count: 4)
        perm[0] = heightPos
        perm[1] = widthPos
        perm[2] = inputPos
        perm[3] = outputPos

        return perm
    }

    /// Build permutation to convert kernel from current layout to OIHW.
    private func buildKernelPermutationToOIHW(from dimNumbers: ConvolutionDimensionNumbers) -> [Int] {
        let heightPos = dimNumbers.kernelSpatialDimensions[0]
        let widthPos = dimNumbers.kernelSpatialDimensions.count > 1 ? dimNumbers.kernelSpatialDimensions[1] : heightPos
        let inputPos = dimNumbers.kernelInputFeatureDimension
        let outputPos = dimNumbers.kernelOutputFeatureDimension

        var perm = [Int](repeating: 0, count: 4)
        perm[0] = outputPos
        perm[1] = inputPos
        perm[2] = heightPos
        perm[3] = widthPos

        return perm
    }

    /// Build permutation to convert output from NHWC to expected layout.
    private func buildPermutationFromNHWC(to dimNumbers: ConvolutionDimensionNumbers) -> [Int] {
        // MPS outputs NHWC: positions [0, 1, 2, 3] = [B, H, W, C].
        // We want a forward permutation `perm` such that
        //   output[i] = mps_output[perm[i]]
        // which matches the convention used by graph.transpose. For each
        // expected-layout slot i, perm[i] is the MPS position of that
        // semantic dim — perm[batchTarget] = 0 for the batch dim, etc.
        // Previously this function applied an extra invertPermutation,
        // which made conv-grad with kernel-grad dim_numbers
        // ([f,0,1,b]x[i,0,1,o]->[0,1,b,f]) produce shape (W,B,H,F)
        // instead of (H,W,B,F), tripping MPSGraph downstream.
        let batchTarget = dimNumbers.outputBatchDimension
        let heightTarget = dimNumbers.outputSpatialDimensions[0]
        let widthTarget = dimNumbers.outputSpatialDimensions.count > 1 ? dimNumbers.outputSpatialDimensions[1] : heightTarget
        let channelTarget = dimNumbers.outputFeatureDimension

        var perm = [Int](repeating: 0, count: 4)
        perm[batchTarget] = 0
        perm[heightTarget] = 1
        perm[widthTarget] = 2
        perm[channelTarget] = 3
        return perm
    }

    private func compileReduceWindow(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])

        // Get window parameters - assume NHWC layout. Per the StableHLO spec,
        // window_strides defaults to all ones when omitted, NOT to
        // window_dimensions — the avg_pool gradient (a pad + reduce_window
        // with stride-1) emits exactly that case, and defaulting strides to
        // [1,2,2,1] makes the output shape (and the value passed downstream)
        // wrong. Same for the dilations.
        let windowDims = op.attributes.windowDimensions ?? [1, 2, 2, 1]
        let strides = op.attributes.windowStrides
            ?? Array(repeating: 1, count: windowDims.count)
        let padding = op.attributes.convPadding ?? []
        let windowDilations = op.attributes.windowDilations
            ?? Array(repeating: 1, count: windowDims.count)
        let baseDilations = op.attributes.baseDilations
            ?? Array(repeating: 1, count: windowDims.count)

        // Extract spatial dimensions (assuming NHWC: indices 1 and 2)
        let kernelHeight = windowDims.count > 1 ? windowDims[1] : windowDims[0]
        let kernelWidth = windowDims.count > 2 ? windowDims[2] : kernelHeight
        let strideY = strides.count > 1 ? strides[1] : strides[0]
        let strideX = strides.count > 2 ? strides[2] : strideY

        // Extract window dilations for spatial dimensions
        let dilationY = windowDilations.count > 1 ? windowDilations[1] : 1
        let dilationX = windowDilations.count > 2 ? windowDilations[2] : dilationY

        let padTop = padding.count > 1 ? padding[1][0] : 0
        let padBottom = padding.count > 1 ? padding[1][1] : 0
        let padLeft = padding.count > 2 ? padding[2][0] : 0
        let padRight = padding.count > 2 ? padding[2][1] : 0

        // Handle base dilations by interleaving the input with zeros
        var processedInput = input
        let baseDilationY = baseDilations.count > 1 ? baseDilations[1] : 1
        let baseDilationX = baseDilations.count > 2 ? baseDilations[2] : 1

        if baseDilationY > 1 || baseDilationX > 1 {
            // Base dilation: insert zeros between input elements
            // For dilation d, input [H, W] becomes [(H-1)*d + 1, (W-1)*d + 1]
            processedInput = try applyBaseDilation(
                processedInput,
                dilationY: baseDilationY,
                dilationX: baseDilationX,
                name: op.result
            )
        }

        // Create pooling descriptor with window dilations
        let descriptor = MPSGraphPooling2DOpDescriptor(
            kernelWidth: kernelWidth,
            kernelHeight: kernelHeight,
            strideInX: strideX,
            strideInY: strideY,
            dilationRateInX: dilationX,
            dilationRateInY: dilationY,
            paddingLeft: padLeft,
            paddingRight: padRight,
            paddingTop: padTop,
            paddingBottom: padBottom,
            paddingStyle: .explicit,
            dataLayout: .NHWC
        )!

        // Choose pooling type based on reduction kind
        let reductionKind = op.attributes.reductionKind ?? .max
        switch reductionKind {
        case .max:
            return graph.maxPooling2D(withSourceTensor: processedInput, descriptor: descriptor, name: op.result)
        case .sum:
            // For the stride-1, dilation-1, no-padding case (the form JAX
            // emits for avg_pool backward), express sum-reduceWindow as
            // explicit slice + addition rather than MPSGraph's avgPooling2D
            // path. The avgPooling2D + multiply path is process-non-
            // deterministic for small spatial dims (cnn_step1 cross-process
            // drift traces here); slice+add lowers to elementwise adds with
            // no reduction kernel and is deterministic by construction.
            //
            // The output is the same elementwise sum:
            //   out[n, ho, wo, c] = Σ_{kh, kw} in[n, ho+kh, wo+kw, c]
            // computed as Kh*Kw slices of the input added together.
            let outShapeArr = op.resultType.shape
            let inShapeNS = processedInput.shape ?? []
            let inShapeArr = inShapeNS.map { $0.intValue }
            let isStride1 = strides.allSatisfy { $0 == 1 }
            let isDil1 = windowDilations.allSatisfy { $0 == 1 }
                && baseDilations.allSatisfy { $0 == 1 }
            let noPad = padTop == 0 && padBottom == 0 && padLeft == 0 && padRight == 0
            let canSliceAdd = inShapeArr.count == 4 && outShapeArr.count == 4
                && isStride1 && isDil1 && noPad
                && kernelHeight * kernelWidth <= 25  // bound op count
            if canSliceAdd {
                var acc: MPSGraphTensor? = nil
                let stridesNS = Array(repeating: NSNumber(value: 1), count: 4)
                for kh in 0..<kernelHeight {
                    for kw in 0..<kernelWidth {
                        let starts: [NSNumber] = [
                            NSNumber(value: 0),
                            NSNumber(value: kh),
                            NSNumber(value: kw),
                            NSNumber(value: 0),
                        ]
                        let ends: [NSNumber] = [
                            NSNumber(value: outShapeArr[0]),
                            NSNumber(value: kh + outShapeArr[1]),
                            NSNumber(value: kw + outShapeArr[2]),
                            NSNumber(value: outShapeArr[3]),
                        ]
                        let slice = graph.sliceTensor(
                            processedInput,
                            starts: starts,
                            ends: ends,
                            strides: stridesNS,
                            name: nil
                        )
                        if let prev = acc {
                            acc = graph.addition(prev, slice, name: nil)
                        } else {
                            acc = slice
                        }
                    }
                }
                return acc!
            }
            // Average pooling approximation - need to multiply by window size for sum
            let avgPooled = graph.avgPooling2D(withSourceTensor: processedInput, descriptor: descriptor, name: nil)
            let windowSize = Float(kernelHeight * kernelWidth)
            let scale = graph.constant(Double(windowSize), dataType: avgPooled.dataType)
            return graph.multiplication(avgPooled, scale, name: op.result)
        case .mean:
            return graph.avgPooling2D(withSourceTensor: processedInput, descriptor: descriptor, name: op.result)
        case .min:
            // MPSGraph doesn't have min pooling directly, use negative max pooling trick
            let negInput = graph.negative(with: processedInput, name: nil)
            let maxPooled = graph.maxPooling2D(withSourceTensor: negInput, descriptor: descriptor, name: nil)
            return graph.negative(with: maxPooled, name: op.result)
        case .product:
            // Product pooling: use log-sum-exp trick: prod = exp(sum(log(x)))
            let logInput = graph.logarithm(with: processedInput, name: nil)
            let avgPooled = graph.avgPooling2D(withSourceTensor: logInput, descriptor: descriptor, name: nil)
            let windowSize = Float(kernelHeight * kernelWidth)
            let scale = graph.constant(Double(windowSize), dataType: avgPooled.dataType)
            let sumPooled = graph.multiplication(avgPooled, scale, name: nil)
            return graph.exponent(with: sumPooled, name: op.result)
        case .and:
            // AND reduction via min pooling (boolean inputs: min of all = AND)
            return graph.maxPooling2D(withSourceTensor: processedInput, descriptor: descriptor, name: op.result)
        case .or:
            // OR reduction via max pooling (boolean inputs: max of any = OR)
            return graph.maxPooling2D(withSourceTensor: processedInput, descriptor: descriptor, name: op.result)
        case .logAddExp:
            // logAddExp windows (cumlogsumexp) are handled by the fast
            // CodeGenerator path; MPSGraph has no log-add-exp pooling primitive.
            throw CompilationError.unsupportedOperation("reduce_window logAddExp not supported on MPSGraph")
        }
    }

    /// Apply base dilation to input by interleaving zeros.
    /// For dilation d, each element is separated by (d-1) zeros.
    /// Input [N, H, W, C] becomes [N, (H-1)*dY + 1, (W-1)*dX + 1, C]
    private func applyBaseDilation(
        _ input: MPSGraphTensor,
        dilationY: Int,
        dilationX: Int,
        name: String
    ) throws -> MPSGraphTensor {
        guard let inputShape = input.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(name)_base_dilation")
        }

        guard inputShape.count == 4 else {
            // Only support 4D NHWC tensors for now
            return input
        }

        let batchSize = inputShape[0]
        let height = inputShape[1]
        let width = inputShape[2]
        let channels = inputShape[3]

        // Calculate dilated dimensions
        let dilatedHeight = (height - 1) * dilationY + 1
        let dilatedWidth = (width - 1) * dilationX + 1

        // Insert zeros between elements along H, then W, using a
        // reshape → pad → reshape → slice trick. Each axis is O(input)
        // memory and only 4 MPSGraph ops, vs the previous scatter-based
        // implementation which materialized a full zero tensor and
        // performed a scatterAlongAxis. The pad path is what MPSGraph
        // would fuse anyway, and it's measurably faster end-to-end.
        //
        // Per-axis (e.g. for height, dilation D):
        //   [N, H, W, C]
        //   -> reshape: [N, H, 1, W, C]
        //   -> pad axis 2 by (D-1) right with 0: [N, H, D, W, C]
        //   -> reshape: [N, H*D, W, C]
        //   -> slice: [N, (H-1)*D + 1, W, C]
        var out = input
        if dilationY > 1 {
            // Reshape [N, H, W, C] -> [N, H, 1, W, C]
            out = graph.reshape(
                out,
                shape: [
                    NSNumber(value: batchSize),
                    NSNumber(value: height),
                    NSNumber(value: 1),
                    NSNumber(value: width),
                    NSNumber(value: channels),
                ],
                name: "\(name)_h_unsqueeze"
            )
            // Pad axis 2: 0 left, dilationY-1 right -> [N, H, dY, W, C]
            out = graph.padTensor(
                out,
                with: .constant,
                leftPadding: [0, 0, 0, 0, 0].map { NSNumber(value: $0) },
                rightPadding: [0, 0, dilationY - 1, 0, 0].map { NSNumber(value: $0) },
                constantValue: 0.0,
                name: "\(name)_h_pad"
            )
            // Reshape -> [N, H*dY, W, C]
            out = graph.reshape(
                out,
                shape: [
                    NSNumber(value: batchSize),
                    NSNumber(value: height * dilationY),
                    NSNumber(value: width),
                    NSNumber(value: channels),
                ],
                name: "\(name)_h_squeeze"
            )
            // Slice off the trailing dilationY-1 rows of zeros
            // -> [N, (H-1)*dY + 1, W, C]
            out = graph.sliceTensor(
                out,
                starts: [0, 0, 0, 0].map { NSNumber(value: $0) },
                ends: [
                    NSNumber(value: batchSize),
                    NSNumber(value: dilatedHeight),
                    NSNumber(value: width),
                    NSNumber(value: channels),
                ],
                strides: [1, 1, 1, 1].map { NSNumber(value: $0) },
                name: "\(name)_h_trim"
            )
        }
        if dilationX > 1 {
            // Same dance on the width axis.
            out = graph.reshape(
                out,
                shape: [
                    NSNumber(value: batchSize),
                    NSNumber(value: dilatedHeight),
                    NSNumber(value: width),
                    NSNumber(value: 1),
                    NSNumber(value: channels),
                ],
                name: "\(name)_w_unsqueeze"
            )
            out = graph.padTensor(
                out,
                with: .constant,
                leftPadding: [0, 0, 0, 0, 0].map { NSNumber(value: $0) },
                rightPadding: [0, 0, 0, dilationX - 1, 0].map { NSNumber(value: $0) },
                constantValue: 0.0,
                name: "\(name)_w_pad"
            )
            out = graph.reshape(
                out,
                shape: [
                    NSNumber(value: batchSize),
                    NSNumber(value: dilatedHeight),
                    NSNumber(value: width * dilationX),
                    NSNumber(value: channels),
                ],
                name: "\(name)_w_squeeze"
            )
            out = graph.sliceTensor(
                out,
                starts: [0, 0, 0, 0].map { NSNumber(value: $0) },
                ends: [
                    NSNumber(value: batchSize),
                    NSNumber(value: dilatedHeight),
                    NSNumber(value: dilatedWidth),
                    NSNumber(value: channels),
                ],
                strides: [1, 1, 1, 1].map { NSNumber(value: $0) },
                name: "\(name)_w_trim"
            )
        }
        return out
    }

    /// Scatter input values into zero tensor at dilated positions.
    private func scatterBaseDilated(
        _ input: MPSGraphTensor,
        zeros: MPSGraphTensor,
        dilationY: Int,
        dilationX: Int,
        name: String
    ) throws -> MPSGraphTensor {
        guard let inputShape = input.shape?.map({ $0.intValue }) else {
            return input
        }

        let height = inputShape[1]
        let width = inputShape[2]

        // Reshape input to flatten spatial dims: [N, H*W, C]
        let flatInput = graph.reshape(
            input,
            shape: [
                NSNumber(value: inputShape[0]),
                NSNumber(value: height * width),
                NSNumber(value: inputShape[3])
            ],
            name: "\(name)_flat_input"
        )

        // Build 2D indices into the flattened dilated spatial dimensions
        // For each (h, w) pair, target index is h*dilationY * dilatedWidth + w*dilationX

        guard let zerosShape = zeros.shape?.map({ $0.intValue }) else {
            return input
        }
        let dilatedWidth = zerosShape[2]

        // Create flat index tensor [H*W]
        var flatIndices: [Int32] = []
        for h in 0..<height {
            for w in 0..<width {
                let targetIdx = Int32(h * dilationY * dilatedWidth + w * dilationX)
                flatIndices.append(targetIdx)
            }
        }

        let indicesTensor = graph.constant(
            Data(bytes: flatIndices, count: flatIndices.count * 4),
            shape: [NSNumber(value: height * width)],
            dataType: .int32
        )

        // Reshape zeros to [N, dilatedH * dilatedW, C]
        let flatZeros = graph.reshape(
            zeros,
            shape: [
                NSNumber(value: zerosShape[0]),
                NSNumber(value: zerosShape[1] * zerosShape[2]),
                NSNumber(value: zerosShape[3])
            ],
            name: "\(name)_flat_zeros"
        )

        // Scatter along axis 1
        let scattered = graph.scatterAlongAxis(
            1,
            data: flatZeros,
            updates: flatInput,
            indices: graph.broadcast(
                indicesTensor,
                shape: flatInput.shape ?? [
                    NSNumber(value: inputShape[0]),
                    NSNumber(value: height * width),
                    NSNumber(value: inputShape[3])
                ],
                name: "\(name)_broadcast_indices"
            ),
            mode: .set,
            name: "\(name)_scatter"
        )

        // Reshape back to [N, dilatedH, dilatedW, C]
        return graph.reshape(
            scattered,
            shape: zeros.shape ?? [
                NSNumber(value: zerosShape[0]),
                NSNumber(value: zerosShape[1]),
                NSNumber(value: zerosShape[2]),
                NSNumber(value: zerosShape[3])
            ],
            name: "\(name)_dilated"
        )
    }

    private func compileBatchNormInference(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count >= 5 else {
            throw CompilationError.wrongOperandCount(expected: 5, got: op.operands.count)
        }

        let input = try getOperand(op.operands[0])
        let scale = try getOperand(op.operands[1])
        let offset = try getOperand(op.operands[2])
        let mean = try getOperand(op.operands[3])
        let variance = try getOperand(op.operands[4])

        let epsilon = op.attributes.epsilon ?? 1e-5

        return graph.normalize(
            input,
            mean: mean,
            variance: variance,
            gamma: scale,
            beta: offset,
            epsilon: epsilon,
            name: op.result
        )
    }

    private func compileBatchNormTraining(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard op.operands.count >= 3 else {
            throw CompilationError.wrongOperandCount(expected: 3, got: op.operands.count)
        }

        let input = try getOperand(op.operands[0])
        let scale = try getOperand(op.operands[1])
        let offset = try getOperand(op.operands[2])

        let epsilon = op.attributes.epsilon ?? 1e-5
        let featureIndex = op.attributes.featureIndex ?? -1  // Default to last axis

        // Compute mean and variance
        // For batch norm, we reduce over all axes except the feature axis
        guard let inputType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let rank = inputType.shape.count
        let actualFeatureIndex = featureIndex < 0 ? rank + featureIndex : featureIndex
        var reductionAxes: [NSNumber] = []
        for i in 0..<rank {
            if i != actualFeatureIndex {
                reductionAxes.append(NSNumber(value: i))
            }
        }

        let mean = graph.mean(of: input, axes: reductionAxes, name: nil)
        let variance = graph.variance(of: input, mean: mean, axes: reductionAxes, name: nil)

        // Normalize
        return graph.normalize(
            input,
            mean: mean,
            variance: variance,
            gamma: scale,
            beta: offset,
            epsilon: epsilon,
            name: op.result
        )
    }

    private func compileBatchNormGrad(_ op: HLOOperation) throws -> MPSGraphTensor {
        // batch_norm_grad computes gradients for batch normalization
        // This is a simplified implementation
        guard op.operands.count >= 5 else {
            throw CompilationError.wrongOperandCount(expected: 5, got: op.operands.count)
        }

        let input = try getOperand(op.operands[0])
        let scale = try getOperand(op.operands[1])
        let mean = try getOperand(op.operands[2])
        let variance = try getOperand(op.operands[3])
        let gradOutput = try getOperand(op.operands[4])

        let epsilon = op.attributes.epsilon ?? 1e-5
        let featureIndex = op.attributes.featureIndex ?? -1

        guard let inputType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let rank = inputType.shape.count
        let actualFeatureIndex = featureIndex < 0 ? rank + featureIndex : featureIndex
        var reductionAxes: [NSNumber] = []
        for i in 0..<rank {
            if i != actualFeatureIndex {
                reductionAxes.append(NSNumber(value: i))
            }
        }

        // Compute gradient using normalizationGradient
        // Returns the gradient with respect to the input
        let gradInput = graph.normalizationGradient(
            withIncomingGradientTensor: gradOutput,
            sourceTensor: input,
            mean: mean,
            varianceTensor: variance,
            gammaTensor: scale,
            gammaGradientTensor: nil,
            betaGradientTensor: nil,
            reductionAxes: reductionAxes,
            epsilon: epsilon,
            name: op.result
        )

        return gradInput
    }

    private func compileFFT(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Check input type - FFT requires floating-point types
        guard let inputType = typeMap[op.operands[0]] else {
            throw CompilationError.undefinedValue(op.operands[0])
        }

        let supportedTypes: Set<MetalHLOCore.ElementType> = [.float16, .float32, .float64, .bfloat16]
        if !supportedTypes.contains(inputType.elementType) {
            throw CompilationError.unsupportedOperation(
                "fft with \(inputType.elementType) operands is not supported. " +
                "Only floating-point types (float16, float32, float64, bfloat16) are supported."
            )
        }

        let input = try getOperand(op.operands[0])

        let fftType = op.attributes.fftType ?? .fft
        let fftLength = op.attributes.fftLength ?? []

        // Create FFT descriptor
        let descriptor = MPSGraphFFTDescriptor()
        descriptor.inverse = (fftType == .ifft || fftType == .irfft)
        descriptor.scalingMode = .none

        // Create axes tensor from fft_length indices
        // By default, FFT over the last n dimensions where n = fftLength.count

        let rank = inputType.shape.count
        let numAxes = fftLength.isEmpty ? 1 : fftLength.count
        var axes: [Int32] = []
        for i in 0..<numAxes {
            axes.append(Int32(rank - numAxes + i))
        }

        var axesData = axes
        let axesTensor = graph.constant(
            Data(bytes: &axesData, count: axesData.count * MemoryLayout<Int32>.stride),
            shape: [NSNumber(value: axes.count)],
            dataType: .int32
        )

        return graph.fastFourierTransform(
            input,
            axesTensor: axesTensor,
            descriptor: descriptor,
            name: op.result
        )
    }

    /// Compiles one half of a top_k (values or indices) over the last axis.
    /// jax.lax.top_k keeps the k largest elements in descending order; ties
    /// break toward the smaller original index. argSort with a descending order
    /// gives the permutation; slicing its first k entries yields the indices,
    /// and gathering the input along that permutation yields the values.
    private func compileTopK(_ op: HLOOperation, emitIndices: Bool) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let rank = op.resultType.shape.count
        let axis = rank - 1  // top_k always operates on the last axis
        let k = op.attributes.topK ?? op.resultType.shape.last ?? 0

        // Descending sort permutation along the last axis.
        let sortedIndices = graph.argSort(input, axis: axis, descending: true, name: nil)

        if emitIndices {
            // Slice the first k indices, cast to the result int type.
            let topIndices = graph.sliceTensor(
                sortedIndices, dimension: axis, start: 0, length: k, name: nil)
            return graph.cast(topIndices, to: op.resultType.elementType.mpsDataType, name: op.result)
        } else {
            // Gather input into sorted order, then take the first k.
            let sortedValues = graph.gatherAlongAxis(
                axis, updates: input, indices: sortedIndices, name: nil)
            return graph.sliceTensor(
                sortedValues, dimension: axis, start: 0, length: k, name: op.result)
        }
    }

    private func compileSort(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let axis = op.attributes.axis ?? -1
        let descending = op.attributes.sortDescending ?? false

        // Get indices that would sort the tensor
        let indices = graph.argSort(input, axis: axis, descending: descending, name: nil)

        // Gather values in sorted order
        return graph.gatherAlongAxis(
            axis,
            updates: input,
            indices: indices,
            name: op.result
        )
    }

    private func compileQuantize(_ op: HLOOperation) throws -> MPSGraphTensor {
        // uniform_quantize: quantize float to int
        // Simplified implementation using scale and zero point
        let input = try getOperand(op.operands[0])
        let scale = try getOperand(op.operands[1])

        // Quantize: output = round(input / scale)
        let scaled = graph.division(input, scale, name: nil)
        let rounded = graph.round(with: scaled, name: nil)

        // Cast to output type
        return graph.cast(rounded, to: op.resultType.elementType.mpsDataType, name: op.result)
    }

    private func compileDequantize(_ op: HLOOperation) throws -> MPSGraphTensor {
        // uniform_dequantize: dequantize int to float
        let input = try getOperand(op.operands[0])
        let scale = try getOperand(op.operands[1])

        // First cast to float
        let floatInput = graph.cast(input, to: op.resultType.elementType.mpsDataType, name: nil)

        // Dequantize: output = float(input) * scale
        return graph.multiplication(floatInput, scale, name: op.result)
    }

    // MARK: - Additional Math Operations

    private func compileExpm1(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Numerically stable expm1(x): 6-term Horner Taylor for |x| < 0.25, exp(x) - 1 otherwise.
        let input = try getOperand(op.operands[0])
        let dt = input.dataType
        let x = dt == .float32 ? input : graph.cast(input, to: .float32, name: nil)
        let expX = graph.exponent(with: x, name: nil)
        let one = graph.constant(1.0, dataType: .float32)
        let direct = graph.subtraction(expX, one, name: nil)
        // Horner: x * (1 + x * (1/2 + x * (1/6 + x * (1/24 + x * (1/120 + x / 720)))))
        var p = graph.constant(1.0 / 720.0, dataType: .float32)
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] {
            p = graph.addition(graph.constant(c, dataType: .float32), graph.multiplication(x, p, name: nil), name: nil)
        }
        let taylor = graph.multiplication(x, p, name: nil)
        let small = graph.lessThan(graph.absolute(with: x, name: nil), graph.constant(0.25, dataType: .float32), name: nil)
        let res = graph.select(predicate: small, trueTensor: taylor, falseTensor: direct, name: dt == .float32 ? op.result : nil)
        return dt == .float32 ? res : graph.cast(res, to: dt, name: op.result)
    }

    private func compileLog1p(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Numerically stable log1p(x): 8-term Horner Taylor for |x| < 0.15, log(1 + x) otherwise.
        let input = try getOperand(op.operands[0])
        let dt = input.dataType
        let x = dt == .float32 ? input : graph.cast(input, to: .float32, name: nil)
        let one = graph.constant(1.0, dataType: .float32)
        let direct = graph.logarithm(with: graph.addition(one, x, name: nil), name: nil)
        var p = graph.constant(-1.0 / 8.0, dataType: .float32)
        for c in [1.0 / 7.0, -1.0 / 6.0, 1.0 / 5.0, -1.0 / 4.0, 1.0 / 3.0, -0.5, 1.0] {
            p = graph.addition(graph.constant(c, dataType: .float32), graph.multiplication(x, p, name: nil), name: nil)
        }
        let taylor = graph.multiplication(x, p, name: nil)
        let small = graph.lessThan(graph.absolute(with: x, name: nil), graph.constant(0.15, dataType: .float32), name: nil)
        let res = graph.select(predicate: small, trueTensor: taylor, falseTensor: direct, name: dt == .float32 ? op.result : nil)
        return dt == .float32 ? res : graph.cast(res, to: dt, name: op.result)
    }

    private func compileCbrt(_ op: HLOOperation) throws -> MPSGraphTensor {
        // cbrt(x) = sign(x) * |x|^(1/3)
        let input = try getOperand(op.operands[0])
        let absX = graph.absolute(with: input, name: nil)
        let signX = graph.sign(with: input, name: nil)
        let oneThird = graph.constant(1.0/3.0, dataType: input.dataType)
        let absCbrt = graph.power(absX, oneThird, name: nil)
        return graph.multiplication(signX, absCbrt, name: op.result)
    }

    private func compilePopcnt(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Population count - count set bits using parallel bit counting algorithm
        // This implements the classic SWAR (SIMD Within A Register) algorithm for 32-bit integers
        let input = try getOperand(op.operands[0])

        // Cast to UInt32 for bit manipulation
        var x = graph.cast(input, to: .uInt32, name: nil)

        // Magic constants for parallel bit counting
        let c1 = graph.constant(Double(0x55555555), dataType: .uInt32)  // 0101...
        let c2 = graph.constant(Double(0x33333333), dataType: .uInt32)  // 0011...
        let c3 = graph.constant(Double(0x0F0F0F0F), dataType: .uInt32)  // 00001111...
        let c4 = graph.constant(Double(0x01010101), dataType: .uInt32)  // 00000001...
        let shift24 = graph.constant(Double(24), dataType: .uInt32)
        let one = graph.constant(Double(1), dataType: .uInt32)
        let two = graph.constant(Double(2), dataType: .uInt32)
        let four = graph.constant(Double(4), dataType: .uInt32)

        // Step 1: x = x - ((x >> 1) & 0x55555555)
        let xShift1 = graph.bitwiseRightShift(x, one, name: nil)
        let masked1 = graph.bitwiseAND(xShift1, c1, name: nil)
        x = graph.subtraction(x, masked1, name: nil)

        // Step 2: x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        let xAnd2 = graph.bitwiseAND(x, c2, name: nil)
        let xShift2 = graph.bitwiseRightShift(x, two, name: nil)
        let masked2 = graph.bitwiseAND(xShift2, c2, name: nil)
        x = graph.addition(xAnd2, masked2, name: nil)

        // Step 3: x = (x + (x >> 4)) & 0x0F0F0F0F
        let xShift4 = graph.bitwiseRightShift(x, four, name: nil)
        let xSum4 = graph.addition(x, xShift4, name: nil)
        x = graph.bitwiseAND(xSum4, c3, name: nil)

        // Step 4: x = (x * 0x01010101) >> 24
        let xMul = graph.multiplication(x, c4, name: nil)
        x = graph.bitwiseRightShift(xMul, shift24, name: nil)

        // Cast back to output type
        return graph.cast(x, to: op.resultType.elementType.mpsDataType, name: op.result)
    }

    private func compileCLZ(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Count leading zeros using bit-smearing + popcount:
        //   1. Smear the highest set bit down to fill all lower bits
        //   2. CLZ = bitWidth - popcount(smeared)
        let input = try getOperand(op.operands[0])
        let bitWidth = op.resultType.elementType.byteSize * 8

        // Work in UInt32 for ≤32-bit types, UInt64 for 64-bit
        let workType: MPSDataType = bitWidth <= 32 ? .uInt32 : .uInt64
        var x = graph.cast(input, to: workType, name: nil)

        // Mask to input bit width for sub-32-bit types (prevent sign-extension artifacts)
        if bitWidth < 32 {
            let mask = graph.constant(Double((1 << bitWidth) - 1), dataType: workType)
            x = graph.bitwiseAND(x, mask, name: nil)
        }

        // Bit-smear: propagate highest set bit to fill all lower positions
        // x |= x >> 1; x |= x >> 2; x |= x >> 4; ...
        var shift = 1
        while shift < bitWidth {
            let shiftConst = graph.constant(Double(shift), dataType: workType)
            let shifted = graph.bitwiseRightShift(x, shiftConst, name: nil)
            x = graph.bitwiseOR(x, shifted, name: nil)
            shift *= 2
        }

        // Popcount of smeared value using SWAR algorithm
        let c1 = graph.constant(bitWidth <= 32 ? Double(0x55555555) : Double(UInt64(0x5555555555555555)), dataType: workType)
        let c2 = graph.constant(bitWidth <= 32 ? Double(0x33333333) : Double(UInt64(0x3333333333333333)), dataType: workType)
        let c3 = graph.constant(bitWidth <= 32 ? Double(0x0F0F0F0F) : Double(UInt64(0x0F0F0F0F0F0F0F0F)), dataType: workType)
        let c4 = graph.constant(bitWidth <= 32 ? Double(0x01010101) : Double(UInt64(0x0101010101010101)), dataType: workType)
        let finalShift = graph.constant(Double(bitWidth <= 32 ? 24 : 56), dataType: workType)
        let one = graph.constant(Double(1), dataType: workType)
        let two = graph.constant(Double(2), dataType: workType)
        let four = graph.constant(Double(4), dataType: workType)

        // Step 1: x = x - ((x >> 1) & 0x5555...)
        let xShift1 = graph.bitwiseRightShift(x, one, name: nil)
        let masked1 = graph.bitwiseAND(xShift1, c1, name: nil)
        x = graph.subtraction(x, masked1, name: nil)

        // Step 2: x = (x & 0x3333...) + ((x >> 2) & 0x3333...)
        let xAnd2 = graph.bitwiseAND(x, c2, name: nil)
        let xShift2 = graph.bitwiseRightShift(x, two, name: nil)
        let masked2 = graph.bitwiseAND(xShift2, c2, name: nil)
        x = graph.addition(xAnd2, masked2, name: nil)

        // Step 3: x = (x + (x >> 4)) & 0x0F0F...
        let xShift4 = graph.bitwiseRightShift(x, four, name: nil)
        let xSum4 = graph.addition(x, xShift4, name: nil)
        x = graph.bitwiseAND(xSum4, c3, name: nil)

        // Step 4: x = (x * 0x0101...) >> (bitWidth - 8)
        let xMul = graph.multiplication(x, c4, name: nil)
        let popcount = graph.bitwiseRightShift(xMul, finalShift, name: nil)

        // CLZ = bitWidth - popcount
        let bitWidthConst = graph.constant(Double(bitWidth), dataType: workType)
        let result = graph.subtraction(bitWidthConst, popcount, name: nil)

        return graph.cast(result, to: op.resultType.elementType.mpsDataType, name: op.result)
    }

    /// The unsigned type of the same width, for shifting signed bits logically.
    private func unsignedCounterpart(_ type: MPSDataType) -> MPSDataType {
        switch type {
        case .int8: return .uInt8
        case .int16: return .uInt16
        case .int32: return .uInt32
        case .int64: return .uInt64
        default: return type
        }
    }

    private func bitWidth(_ type: MPSDataType) -> Int {
        switch type {
        case .int8, .uInt8: return 8
        case .int16, .uInt16: return 16
        case .int64, .uInt64: return 64
        default: return 32
        }
    }

    /// StableHLO shift counts are unsigned: a count >= the bit width (or a
    /// negative one, read as unsigned) shifts every bit out. Selects `zero`
    /// for those lanes.
    private func zeroingOversizedShifts(
        _ shifted: MPSGraphTensor, count: MPSGraphTensor, type: MPSDataType, name: String
    ) -> MPSGraphTensor {
        let unsignedCount = graph.reinterpretCast(count, to: unsignedCounterpart(type), name: nil)
        let width = graph.constant(Double(bitWidth(type)), dataType: unsignedCounterpart(type))
        let oversized = graph.greaterThanOrEqualTo(unsignedCount, width, name: nil)
        return graph.select(predicate: oversized, trueTensor: graph.constant(0, dataType: type),
                            falseTensor: shifted, name: name)
    }

    private func compileShiftLeft(_ op: HLOOperation) throws -> MPSGraphTensor {
        let input = try getOperand(op.operands[0])
        let count = try getOperand(op.operands[1])
        let shifted = graph.bitwiseLeftShift(input, count, name: nil)
        return zeroingOversizedShifts(shifted, count: count, type: input.dataType, name: op.result)
    }

    private func compileShiftRightLogical(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Logical right shift (zero-filling). MPSGraph's bitwiseRightShift is
        // arithmetic on signed types, so shift the bits as the unsigned type of
        // the same width.
        let input = try getOperand(op.operands[0])
        let count = try getOperand(op.operands[1])
        let type = input.dataType
        let unsigned = unsignedCounterpart(type)
        var shifted = graph.bitwiseRightShift(
            graph.reinterpretCast(input, to: unsigned, name: nil),
            graph.reinterpretCast(count, to: unsigned, name: nil), name: nil)
        if unsigned != type { shifted = graph.reinterpretCast(shifted, to: type, name: nil) }
        return zeroingOversizedShifts(shifted, count: count, type: type, name: op.result)
    }

    // MARK: - Complex Number Operations

    private func compileComplex(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Create complex from real and imaginary parts
        // MPSGraph has limited complex support - this is a simplified implementation
        let real = try getOperand(op.operands[0])
        let imag = try getOperand(op.operands[1])

        // Stack real and imag as last dimension [... , 2] representing complex
        let realExpanded = graph.expandDims(real, axis: -1, name: nil)
        let imagExpanded = graph.expandDims(imag, axis: -1, name: nil)
        return graph.concatTensors([realExpanded, imagExpanded], dimension: -1, name: op.result)
    }

    private func compileReal(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Extract real part from complex tensor
        let input = try getOperand(op.operands[0])
        // Assume complex is stored as [..., 2] where index 0 is real
        return graph.sliceTensor(input, dimension: -1, start: 0, length: 1, name: op.result)
    }

    private func compileImag(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Extract imaginary part from complex tensor
        let input = try getOperand(op.operands[0])
        // Assume complex is stored as [..., 2] where index 1 is imaginary
        return graph.sliceTensor(input, dimension: -1, start: 1, length: 1, name: op.result)
    }

    // MARK: - Type Conversion Operations

    private func compileBitcastConvert(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Bitcast - reinterpret bits as different type
        // Reinterpret the bits (graph.cast would convert the values). Between
        // types of different widths StableHLO moves the size difference into
        // the last dimension; reshape to the declared result shape.
        let input = try getOperand(op.operands[0])
        let target = op.resultType.elementType.mpsDataType
        if input.dataType == target { return graph.identity(with: input, name: op.result) }
        let reinterpreted = graph.reinterpretCast(input, to: target, name: nil)
        return graph.reshape(reinterpreted, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileReducePrecision(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Rounds each fp32 element to the dynamic range and precision of a target
        // float format (exponentBits exponent bits, mantissaBits mantissa bits)
        // using round-to-nearest-even, matching XLA / jax.lax.reduce_precision.
        //
        // We operate on the IEEE-754 bit pattern via reinterpretCast (a true
        // bit reinterpretation, unlike `cast` which converts numerically):
        //   - Mantissa: RNE-round the 23-bit fp32 mantissa to mantissaBits bits.
        //   - Exponent: clamp the range — overflow -> +/-inf, underflow below the
        //     target's smallest normal -> +/-0 (target subnormals are not
        //     produced, matching XLA). NaN/inf pass through unchanged.
        // The graph is branchless: all cases are expressed with `select`.
        let input = try getOperand(op.operands[0])

        let mantissaBits = op.attributes.mantissaBits ?? 23
        let exponentBits = op.attributes.exponentBits ?? 8

        // fp32 layout constants.
        let srcMantissaBits = 23
        let srcExponentBits = 8
        let srcExponentBias = 127
        let bitsToRound = max(0, srcMantissaBits - mantissaBits)
        let reduceExponent = exponentBits < srcExponentBits

        // Fast path: exact fp32 -> nothing to do.
        if bitsToRound == 0 && !reduceExponent {
            return graph.identity(with: input, name: op.result)
        }

        func u32(_ v: UInt32) -> MPSGraphTensor {
            graph.constant(Double(v), dataType: .uInt32)
        }

        // reinterpretCast requires rank >= 1, so promote rank-0 scalars to [1]
        // for the bit surgery and restore the original rank at the end.
        let isScalar = op.resultType.shape.isEmpty
        let work = isScalar ? graph.reshape(input, shape: [1], name: nil) : input

        // Reinterpret the float bits as uint32 and split sign / magnitude.
        let bits = graph.reinterpretCast(work, to: .uInt32, name: nil)
        let sign = graph.bitwiseAND(bits, u32(0x8000_0000), name: nil)
        let origAbs = graph.bitwiseAND(bits, u32(0x7FFF_FFFF), name: nil)

        // NaN / infinity: exponent all ones (absBits >= 0x7F800000) -> passthrough.
        let infBits = u32(0x7F80_0000)
        let isNanOrInf = graph.greaterThanOrEqualTo(origAbs, infBits, name: nil)

        var absBits = origAbs
        if bitsToRound > 0 {
            // RNE: absBits = (absBits + ((1<<(bitsToRound-1)) - 1) + keptLSB) & ~mask
            let mask = u32((UInt32(1) << UInt32(bitsToRound)) - 1)
            let shifted = graph.bitwiseRightShift(absBits, u32(UInt32(bitsToRound)), name: nil)
            let keptLSB = graph.bitwiseAND(shifted, u32(1), name: nil)
            let bias = u32((UInt32(1) << UInt32(bitsToRound - 1)) - 1)
            var rounded = graph.addition(absBits, bias, name: nil)
            rounded = graph.addition(rounded, keptLSB, name: nil)
            let invMask = u32(~((UInt32(1) << UInt32(bitsToRound)) - 1))
            absBits = graph.bitwiseAND(rounded, invMask, name: nil)
        }

        // Recombine sign + magnitude as the default (mantissa-narrowed) result.
        var resultBits = graph.bitwiseOR(sign, absBits, name: nil)

        if reduceExponent {
            // Target exponent range mapped into fp32 biased-exponent encoding.
            let targetBias = (1 << (exponentBits - 1)) - 1
            let maxExp = UInt32(((1 << exponentBits) - 2) - targetBias + srcExponentBias)
            let minExp = UInt32((1 - targetBias) + srcExponentBias)

            // exp = absBits >> 23
            let exp = graph.bitwiseRightShift(absBits, u32(23), name: nil)
            // Rounding can carry into the exponent: overflow if exp > maxExp OR
            // the rounded magnitude itself reached the inf encoding.
            let overflowExp = graph.greaterThan(exp, u32(maxExp), name: nil)
            let overflowCarry = graph.greaterThanOrEqualTo(absBits, infBits, name: nil)
            let overflow = graph.logicalOR(overflowExp, overflowCarry, name: nil)
            let underflow = graph.lessThan(exp, u32(minExp), name: nil)

            let signedInf = graph.bitwiseOR(sign, infBits, name: nil)
            // Underflow flushes to signed zero (== sign bits alone).
            resultBits = graph.select(predicate: underflow, trueTensor: sign, falseTensor: resultBits, name: nil)
            resultBits = graph.select(predicate: overflow, trueTensor: signedInf, falseTensor: resultBits, name: nil)
        }

        // Restore NaN/inf inputs unchanged, then reinterpret back to the float type.
        let finalBits = graph.select(predicate: isNanOrInf, trueTensor: bits, falseTensor: resultBits, name: nil)
        let floatResult = graph.reinterpretCast(finalBits, to: work.dataType, name: nil)
        // Drop the synthetic leading dim for rank-0 inputs.
        if isScalar {
            return graph.reshape(floatResult, shape: [], name: op.result)
        }
        return graph.identity(with: floatResult, name: op.result)
    }

    // MARK: - Dynamic Shape Operations

    private func compileDynamicBroadcast(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic broadcast with runtime shape
        let input = try getOperand(op.operands[0])
        // Output shape comes from second operand (a tensor containing the shape)
        // For now, use the result type's shape
        return graph.broadcast(input, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileDynamicReshape(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic reshape with runtime shape
        let input = try getOperand(op.operands[0])
        // Shape tensor is second operand, but we use result type for static compilation
        return graph.reshape(input, shape: op.resultType.mpsShape, name: op.result)
    }

    private func compileDynamicSlice(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic slice: %result = dynamic_slice %input, %start0, %start1, ..., sizes = [s0, s1, ...]
        // Start indices are tensor operands op.operands[1], [2], ...
        let input = try getOperand(op.operands[0])
        let sliceSizes = op.attributes.dynamicSliceSizes ?? []

        guard !sliceSizes.isEmpty else {
            throw CompilationError.missingAttribute("dynamicSliceSizes", operation: "dynamic_slice")
        }

        let rank = sliceSizes.count

        // Collect start index tensors from operands[1:]
        var startIndices: [MPSGraphTensor] = []
        for i in 1..<op.operands.count {
            let idx = try getOperand(op.operands[i])
            startIndices.append(graph.cast(idx, to: .int32, name: "\(op.result)_start_\(i - 1)"))
        }

        // If all start indices are compile-time constants at 0, use static slicing
        // (fast path for the common case)
        let allZero = startIndices.isEmpty || op.operands.dropFirst().allSatisfy { name in
            scalarConstantMap[name] == 0.0
        }

        if allZero || startIndices.isEmpty {
            let starts = Array(repeating: NSNumber(value: 0), count: rank)
            let ends = sliceSizes.map { NSNumber(value: $0) }
            let strides = Array(repeating: NSNumber(value: 1), count: rank)
            return graph.sliceTensor(input, starts: starts, ends: ends, strides: strides, name: op.result)
        }

        // Dynamic start indices: flatten input, compute flat offset, gather, reshape
        guard let inputShape = input.shape?.map({ $0.intValue }) else {
            throw CompilationError.undefinedValue("\(op.result)_input_shape")
        }

        let totalElements = inputShape.reduce(1, *)
        let sliceElements = sliceSizes.reduce(1, *)

        // Compute input strides (row-major)
        var inputStrides = [Int](repeating: 1, count: rank)
        for i in stride(from: rank - 2, through: 0, by: -1) {
            inputStrides[i] = inputStrides[i + 1] * inputShape[i + 1]
        }

        // Static offsets: for each element in the slice, its offset relative to start position
        var staticOffsets = [Int32](repeating: 0, count: sliceElements)
        for flatIdx in 0..<sliceElements {
            var remaining = flatIdx
            var offset: Int32 = 0
            for d in 0..<rank {
                var sliceStride = 1
                for dd in (d + 1)..<rank { sliceStride *= sliceSizes[dd] }
                let coord = remaining / sliceStride
                remaining %= sliceStride
                offset += Int32(coord * inputStrides[d])
            }
            staticOffsets[flatIdx] = offset
        }
        let staticTensor = graph.constant(
            staticOffsets.withUnsafeBufferPointer { Data(buffer: $0) },
            shape: [NSNumber(value: sliceElements)],
            dataType: .int32
        )

        // Dynamic base: sum of clamped(start_i, 0, inputShape[i] - sliceSizes[i]) * stride_i
        let zeroScalar = graph.constant(0, dataType: .int32)
        var dynamicBase = zeroScalar
        for d in 0..<min(rank, startIndices.count) {
            let maxStart = max(0, inputShape[d] - sliceSizes[d])
            let clamped = graph.clamp(
                startIndices[d],
                min: zeroScalar,
                max: graph.constant(Double(maxStart), dataType: .int32),
                name: "\(op.result)_clamp_\(d)"
            )
            let startVal = graph.reshape(clamped, shape: [1], name: "\(op.result)_sv_\(d)")
            let strideTensor = graph.constant(Double(inputStrides[d]), dataType: .int32)
            let term = graph.multiplication(startVal, strideTensor, name: "\(op.result)_term_\(d)")
            dynamicBase = graph.addition(dynamicBase, term, name: "\(op.result)_base_\(d)")
        }

        // Final indices = staticOffsets + dynamicBase
        let finalIndices = graph.addition(staticTensor, dynamicBase, name: "\(op.result)_indices")

        // Flatten input, gather, reshape
        let flatInput = graph.reshape(input, shape: [NSNumber(value: totalElements)], name: "\(op.result)_flat")
        let gathered = graph.gatherAlongAxis(
            0,
            updates: flatInput,
            indices: finalIndices,
            name: "\(op.result)_gather"
        )

        return graph.reshape(gathered, shape: sliceSizes.map { NSNumber(value: $0) }, name: op.result)
    }

    private func compileDynamicUpdateSlice(_ op: HLOOperation) throws -> MPSGraphTensor {
        let operand = try getOperand(op.operands[0])
        let update = try getOperand(op.operands[1])

        guard let operandShape = operand.shape, let updateShape = update.shape else {
            throw CompilationError.unsupportedOperation("dynamic_update_slice requires known shapes")
        }

        let rank = operandShape.count

        // Collect start index tensors from operands[2:]
        var startIndices: [MPSGraphTensor] = []
        for i in 2..<op.operands.count {
            startIndices.append(try getOperand(op.operands[i]))
        }

        // If shapes are identical, the update replaces the entire operand
        if operandShape == updateShape {
            return graph.identity(with: update, name: op.result)
        }

        let totalElements = operandShape.reduce(1) { $0 * $1.intValue }
        let updateElements = updateShape.reduce(1) { $0 * $1.intValue }

        // Compute operand strides (row-major)
        var operandStrides = [Int](repeating: 1, count: rank)
        for i in stride(from: rank - 2, through: 0, by: -1) {
            operandStrides[i] = operandStrides[i + 1] * operandShape[i + 1].intValue
        }

        // Static offsets: for each flat update element, compute its offset relative to
        // the start position in the flattened operand
        var staticOffsets = [Int32](repeating: 0, count: updateElements)
        for flatIdx in 0..<updateElements {
            var remaining = flatIdx
            var offset: Int32 = 0
            for d in 0..<rank {
                var updateStride = 1
                for dd in (d + 1)..<rank { updateStride *= updateShape[dd].intValue }
                let coord = remaining / updateStride
                remaining %= updateStride
                offset += Int32(coord * operandStrides[d])
            }
            staticOffsets[flatIdx] = offset
        }

        let staticData = staticOffsets.withUnsafeBufferPointer { Data(buffer: $0) }
        let staticTensor = graph.constant(staticData, shape: [NSNumber(value: updateElements)], dataType: .int32)

        // Dynamic base offset: sum of clamped_start[i] * operand_stride[i]
        let zeroScalar = graph.constant(0, dataType: .int32)
        var dynamicBase = zeroScalar
        for i in 0..<rank {
            let maxStart = operandShape[i].intValue - updateShape[i].intValue
            if maxStart <= 0 { continue }  // no offset needed on this axis
            let castIdx = graph.cast(startIndices[i], to: .int32, name: nil)
            let clampedIdx = graph.clamp(
                castIdx,
                min: zeroScalar,
                max: graph.constant(Double(maxStart), dataType: .int32),
                name: nil
            )
            let strideTensor = graph.constant(Double(operandStrides[i]), dataType: .int32)
            let term = graph.multiplication(clampedIdx, strideTensor, name: nil)
            dynamicBase = graph.addition(dynamicBase, term, name: nil)
        }

        // Final flat indices = staticOffsets + dynamicBase (broadcast scalar)
        let flatIndices = graph.addition(staticTensor, dynamicBase, name: nil)

        // Flatten, scatter, reshape back
        let flatOperand = graph.reshape(operand, shape: [NSNumber(value: totalElements)], name: nil)
        let flatUpdate = graph.reshape(update, shape: [NSNumber(value: updateElements)], name: nil)

        let flatResult = graph.scatterAlongAxis(
            0,
            data: flatOperand,
            updates: flatUpdate,
            indices: flatIndices,
            mode: .set,
            name: nil
        )

        return graph.reshape(flatResult, shape: operandShape, name: op.result)
    }

    private func compileDynamicPad(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic padding with runtime padding amounts
        let input = try getOperand(op.operands[0])
        _ = try getOperand(op.operands[1])  // padValue - would be used in full implementation

        // Padding amounts from remaining operands - use zeros as default
        let rank = op.resultType.shape.count
        let leftPadding = Array(repeating: NSNumber(value: 0), count: rank)
        let rightPadding = Array(repeating: NSNumber(value: 0), count: rank)

        return graph.padTensor(
            input,
            with: .constant,
            leftPadding: leftPadding,
            rightPadding: rightPadding,
            constantValue: 0.0,
            name: op.result
        )
    }

    private func compileDynamicGather(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic gather with runtime slice sizes
        let operand = try getOperand(op.operands[0])
        let indices = try getOperand(op.operands[1])

        // Use regular gather logic
        let int32Indices: MPSGraphTensor
        if indices.dataType != .int32 {
            int32Indices = graph.cast(indices, to: .int32, name: nil)
        } else {
            int32Indices = indices
        }

        let indicesShape = int32Indices.shape ?? []
        var newIndicesShape = indicesShape.map { $0 as NSNumber }
        newIndicesShape.append(1)

        let reshapedIndices = graph.reshape(int32Indices, shape: newIndicesShape, name: nil)

        return graph.gatherND(
            withUpdatesTensor: operand,
            indicesTensor: reshapedIndices,
            batchDimensions: 0,
            name: op.result
        )
    }

    private func compileDynamicIota(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Dynamic iota with runtime shape
        let axis = op.attributes.axis ?? 0
        // Shape comes from operand, but we use result type for static compilation
        return graph.coordinate(
            alongAxis: axis,
            withShape: op.resultType.mpsShape,
            name: op.result
        )
    }

    // MARK: - Linear Algebra Operations

    private func compileTriangularSolve(_ op: HLOOperation) throws -> MPSGraphTensor {
        var a = try getOperand(op.operands[0])  // triangular matrix [..., N, N]
        let b = try getOperand(op.operands[1])  // right-hand side [..., N, M]

        let leftSide = op.attributes.leftSide ?? true
        var lower = op.attributes.lower ?? true
        let unitDiag = op.attributes.unitDiagonal ?? false
        let transpose = op.attributes.transposeA ?? .noTranspose

        guard leftSide else {
            throw CompilationError.unsupportedOperation(
                "triangular_solve with left_side=false not yet implemented"
            )
        }
        guard let aShape = a.shape, aShape.count >= 2 else {
            throw CompilationError.unsupportedOperation("triangular_solve requires a matrix A of rank >= 2")
        }
        // Leading dims are batch dims; the matrix is the last two axes. Every
        // slice, concat and matmul below works over those two axes and
        // broadcasts across the batch.
        let rowAxis = aShape.count - 2
        let colAxis = aShape.count - 1

        // Solve op(A)·X = B. For trans = T (or C; real inputs make adjoint == T),
        // op(A) = Aᵀ. Since the transpose of a lower-triangular matrix is upper
        // (and vice versa), materialize Aᵀ and flip the `lower` flag, then run the
        // same forward/backward substitution. The unit-diagonal property is
        // preserved by the transpose.
        if transpose != .noTranspose {
            a = graph.transposeTensor(a, dimension: rowAxis, withDimension: colAxis, name: nil)
            lower.toggle()
        }
        let n = aShape[rowAxis].intValue

        // Build X row-by-row via forward (lower) or backward (upper) substitution.
        // For lower triangular: X[i,:] = (B[i,:] - A[i,0:i] @ X[0:i,:]) / A[i,i]
        // For upper triangular: X[i,:] = (B[i,:] - A[i,i+1:N] @ X[i+1:N,:]) / A[i,i]
        var xRows: [MPSGraphTensor?] = Array(repeating: nil, count: n)
        let indices = lower ? Array(0..<n) : Array((0..<n).reversed())

        for i in indices {
            // B[..., i, :] — shape [..., 1, M]
            let bi = graph.sliceTensor(b, dimension: rowAxis, start: i, length: 1, name: nil)
            let aRowI = graph.sliceTensor(a, dimension: rowAxis, start: i, length: 1, name: nil)  // [..., 1, N]

            // Compute correction = A[i, prev_range] @ X[prev_range, :]
            var corrected = bi
            let prevIndices = lower ? Array(0..<i) : Array((i+1)..<n)

            if !prevIndices.isEmpty {
                // Stack previously solved rows into a submatrix [..., K, M]
                let xPrev = graph.concatTensors(prevIndices.map { xRows[$0]! }, dimension: rowAxis, name: nil)

                // A[..., i, prev_range] — shape [..., 1, K]
                let aRow = lower
                    ? graph.sliceTensor(aRowI, dimension: colAxis, start: 0, length: i, name: nil)
                    : graph.sliceTensor(aRowI, dimension: colAxis, start: i + 1, length: n - i - 1, name: nil)

                // correction = A[i, prev_range] @ X[prev_range, :] — [..., 1, M]
                let correction = graph.matrixMultiplication(primary: aRow, secondary: xPrev, name: nil)
                corrected = graph.subtraction(bi, correction, name: nil)
            }

            if !unitDiag {
                // Divide by diagonal element A[..., i, i]
                let aii = graph.sliceTensor(aRowI, dimension: colAxis, start: i, length: 1, name: nil)
                corrected = graph.division(corrected, aii, name: nil)
            }

            xRows[i] = corrected  // [..., 1, M]
        }

        // Concatenate all rows → [..., N, M]
        return graph.concatTensors(xRows.map { $0! }, dimension: rowAxis, name: op.result)
    }

    /// One result of a multi-operand sort (the parser splits `%r:N = sort(...)`
    /// into N of these): operands are the K keys followed by this result's
    /// payload. Same semantics as the fast path's kernel_sort_result — a stable
    /// lexicographic order over the keys, NaN largest, ties kept in input
    /// order — computed as each element's rank (how many elements sort before
    /// it) and a scatter of the payload to that rank. The rank compares every
    /// pair along the axis, so axes longer than `pairwiseRankLimit` fall back
    /// to argSort on the first key.
    private func compileSortResult(_ op: HLOOperation) throws -> MPSGraphTensor {
        let operands = try op.operands.map { try getOperand($0) }
        guard operands.count >= 2, let payloadShape = operands.last?.shape?.map({ $0.intValue }) else {
            throw CompilationError.wrongOperandCount(expected: 2, got: operands.count)
        }
        let keys = Array(operands.dropLast())
        let payload = operands.last!
        let rank = payloadShape.count
        let axis = { let a = op.attributes.axis ?? (rank - 1); return a < 0 ? a + rank : a }()
        let descending = op.attributes.sortDescending ?? false
        let length = payloadShape[axis]
        let pairwiseRankLimit = 4096

        if length > pairwiseRankLimit {
            let order = graph.argSort(keys[0], axis: axis, descending: descending, name: nil)
            return graph.gatherAlongAxis(axis, updates: payload, indices: order, name: op.result)
        }

        // Pairwise grid [..., L (i, at axis), L (j, at axis + 1), ...].
        var gridShape = payloadShape
        gridShape.insert(length, at: axis + 1)
        let gridNS = gridShape.map { NSNumber(value: $0) }
        let i = graph.coordinate(alongAxis: axis, withShape: gridNS, name: nil)
        let j = graph.coordinate(alongAxis: axis + 1, withShape: gridNS, name: nil)

        // before(j, i): j sorts ahead of i. Built from the last key outward:
        // before = before_k0 || (equal_k0 && (before_k1 || (equal_k1 && ... (j < i))))
        var before = graph.lessThan(j, i, name: nil)
        for key in keys.reversed() {
            let ki = graph.expandDims(key, axis: axis + 1, name: nil)  // element i
            let kj = graph.expandDims(key, axis: axis, name: nil)      // element j
            let iNaN = graph.notEqual(ki, ki, name: nil)
            let jNaN = graph.notEqual(kj, kj, name: nil)
            // Total order with NaN largest.
            let jLess = graph.logicalOR(graph.logicalAND(graph.not(with: jNaN, name: nil), iNaN, name: nil),
                                        graph.lessThan(kj, ki, name: nil), name: nil)
            let jGreater = graph.logicalOR(graph.logicalAND(jNaN, graph.not(with: iNaN, name: nil), name: nil),
                                           graph.greaterThan(kj, ki, name: nil), name: nil)
            let equal = graph.not(with: graph.logicalOR(jLess, jGreater, name: nil), name: nil)
            before = graph.logicalOR(descending ? jGreater : jLess,
                                     graph.logicalAND(equal, before, name: nil), name: nil)
        }
        let position = graph.squeeze(
            graph.reductionSum(with: graph.cast(before, to: .int32, name: nil), axis: axis + 1, name: nil),
            axis: axis + 1, name: nil)
        let zeros = graph.constant(0, shape: payloadShape.map { NSNumber(value: $0) }, dataType: payload.dataType)
        return graph.scatterAlongAxis(axis, data: zeros, updates: payload, indices: position, mode: .set, name: op.result)
    }

    private func compileCholesky(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Cholesky decomposition of a symmetric positive-definite matrix
        // A = L·Lᵀ (lower) or A = Uᵀ·U (upper). MPSGraph has no native Cholesky
        // kernel, but the Cholesky–Banachiewicz recurrence is a sequence of
        // element-wise reductions that map cleanly onto MPSGraph ops, so we build
        // the factor column-by-column without bridging out to MPSMatrix.
        //
        // For the lower factor L:
        //   L[j,j] = sqrt(A[j,j] - Σ_{k<j} L[j,k]²)
        //   L[i,j] = (A[i,j] - Σ_{k<j} L[i,k]·L[j,k]) / L[j,j]   (i > j)
        // The upper factor is just Lᵀ, so we compute L and transpose when needed.
        // Leading dims are batch dims; the matrix is the last two axes.
        let a = try getOperand(op.operands[0])  // SPD matrix [..., N, N]
        let lower = op.attributes.lower ?? true

        guard let aShape = a.shape, aShape.count >= 2 else {
            throw CompilationError.unsupportedOperation("cholesky requires a matrix of rank >= 2")
        }
        let rowAxis = aShape.count - 2
        let colAxis = aShape.count - 1
        let n = aShape[rowAxis].intValue
        guard aShape[colAxis].intValue == n else {
            throw CompilationError.unsupportedOperation("cholesky requires a square matrix")
        }
        let dataType = a.dataType
        var columnShape = aShape
        columnShape[colAxis] = 1  // [..., N, 1]

        // Columns of L are accumulated as [..., N, 1] tensors. cols[j] holds
        // column j; entries above the diagonal (row < j) are zero.
        var cols: [MPSGraphTensor] = []
        let rowIdx = graph.cast(
            graph.coordinate(alongAxis: rowAxis, withShape: columnShape, name: nil), to: dataType, name: nil)
        let zero = graph.constant(0.0, dataType: dataType)
        // Whether any pivot of a matrix is NaN (not positive definite) — [..., 1, 1].
        var failed: MPSGraphTensor? = nil

        for j in 0..<n {
            // A[..., :, j] — full column of the input, shape [..., N, 1].
            // running = A[:, j] - Σ_{k<j} L[:, k] * L[j, k]
            // (L[j,k] is the j-th row entry of already-computed column k.)
            var running = graph.sliceTensor(a, dimension: colAxis, start: j, length: 1, name: nil)
            for k in 0..<j {
                let colK = cols[k]                                                                  // [..., N, 1]
                let ljk = graph.sliceTensor(colK, dimension: rowAxis, start: j, length: 1, name: nil)  // [..., 1, 1]
                running = graph.subtraction(running, graph.multiplication(colK, ljk, name: nil), name: nil)
            }

            // Diagonal pivot L[j,j] = sqrt(running[j]); entries i >= j are
            // running[i] / pivot (the diagonal itself is pivot); rows i < j are 0.
            let pivotRaw = graph.sliceTensor(running, dimension: rowAxis, start: j, length: 1, name: nil)
            let pivot = graph.squareRoot(with: pivotRaw, name: nil)
            let pivotNaN = graph.notEqual(pivot, pivot, name: nil)
            failed = failed.map { graph.logicalOR($0, pivotNaN, name: nil) } ?? pivotNaN
            let divided = graph.division(running, pivot, name: nil)
            let keepMask = graph.greaterThanOrEqualTo(
                rowIdx, graph.constant(Double(j), dataType: dataType), name: nil)
            cols.append(graph.select(predicate: keepMask, trueTensor: divided, falseTensor: zero, name: nil))
        }

        // Assemble L = [col0 | col1 | ... ] → [..., N, N].
        var lowerL = graph.concatTensors(cols, dimension: colAxis, name: nil)
        // XLA's convention for a matrix that is not positive definite: its
        // whole lower triangle (diagonal included) is NaN, the rest stays 0.
        if let failed {
            let shape = aShape
            let r = graph.coordinate(alongAxis: rowAxis, withShape: shape, name: nil)
            let c = graph.coordinate(alongAxis: colAxis, withShape: shape, name: nil)
            let lowerMask = graph.greaterThanOrEqualTo(r, c, name: nil)
            let nan = graph.constant(Double.nan, dataType: dataType)
            lowerL = graph.select(predicate: graph.logicalAND(failed, lowerMask, name: nil),
                                  trueTensor: nan, falseTensor: lowerL, name: nil)
        }
        if lower {
            return graph.identity(with: lowerL, name: op.result)
        }
        // Upper factor requested: return Lᵀ.
        return graph.transposeTensor(lowerL, dimension: rowAxis, withDimension: colAxis, name: op.result)
    }

    private func compileSelectAndScatter(_ op: HLOOperation) throws -> MPSGraphTensor {
        // Select and scatter - used for pooling gradients
        // This selects values based on a window function and scatters updates
        let operand = try getOperand(op.operands[0])
        let source = try getOperand(op.operands[1])
        _ = try getOperand(op.operands[2])  // initValue - not used in simplified impl

        guard let dimNumbers = op.attributes.selectAndScatterDimensionNumbers else {
            throw CompilationError.missingAttribute("selectAndScatterDimensionNumbers", operation: "select_and_scatter")
        }

        // For max pooling gradient, use maxPooling2DGradient
        // This is a simplified implementation for the common case
        let windowDims = dimNumbers.windowDimensions
        let strides = dimNumbers.windowStrides

        // Assume NHWC format
        let kernelHeight = windowDims.count > 1 ? windowDims[1] : windowDims[0]
        let kernelWidth = windowDims.count > 2 ? windowDims[2] : kernelHeight
        let strideY = strides.count > 1 ? strides[1] : strides[0]
        let strideX = strides.count > 2 ? strides[2] : strideY

        let descriptor = MPSGraphPooling2DOpDescriptor(
            kernelWidth: kernelWidth,
            kernelHeight: kernelHeight,
            strideInX: strideX,
            strideInY: strideY,
            dilationRateInX: 1,
            dilationRateInY: 1,
            paddingLeft: 0,
            paddingRight: 0,
            paddingTop: 0,
            paddingBottom: 0,
            paddingStyle: .explicit,
            dataLayout: .NHWC
        )!

        return graph.maxPooling2DGradient(
            withGradientTensor: source,
            sourceTensor: operand,
            descriptor: descriptor,
            name: op.result
        )
    }

    // MARK: - RNG Operations

    private func compileRngBitGenerator(_ op: HLOOperation) throws -> MPSGraphTensor {
        // RNG bit generator with deterministic PRNG
        // MPSGraph's random doesn't support seeded PRNG directly
        // Return random tensor matching output type
        let algorithm = op.attributes.rngAlgorithm ?? .defaultAlgorithm

        // For now, use MPSGraph's random - proper implementation needs custom PRNG
        _ = algorithm  // Would use this to select algorithm

        return graph.randomUniformTensor(
            withShape: op.resultType.mpsShape,
            name: op.result
        )
    }

    // MARK: - Map Operation

    private func compileMap(_ op: HLOOperation) throws -> MPSGraphTensor {
        // stablehlo.map applies a scalar computation element-wise across one or
        // more equally-shaped tensors. Each region argument is a rank-0 scalar
        // bound to the corresponding input element. Because every op inside the
        // region body is itself element-wise (add/mul/select/exp/...), we can
        // inline the region directly over the full-rank input tensors: binding
        // each scalar argument to its whole input tensor evaluates the body
        // pointwise and yields the mapped result with no per-element loop.
        guard let region = op.attributes.mapComputation else {
            throw CompilationError.missingAttribute("mapComputation", operation: "map")
        }

        // Bind region arguments to the operand tensors (argument i ↔ operand i).
        guard region.arguments.count == op.operands.count else {
            throw CompilationError.unsupportedOperation(
                "map region argument count (\(region.arguments.count)) does not " +
                "match operand count (\(op.operands.count))"
            )
        }

        var localValueMap: [String: MPSGraphTensor] = [:]
        for (arg, operandName) in zip(region.arguments, op.operands) {
            localValueMap[arg.name] = try getOperand(operandName)
            self.regionValueTypes[arg.name] = arg.type
        }

        // Compile the body operations in order, threading results through the
        // local value map. compileRegionOperation handles the element-wise op
        // vocabulary (arithmetic, compare, select, unary math, convert, ...).
        var lastResult: MPSGraphTensor? = nil
        for bodyOp in region.operations {
            let result = try compileRegionOperation(bodyOp, localValueMap: &localValueMap)
            localValueMap[bodyOp.result] = result
            lastResult = result
        }

        // The mapped output is the region's return value.
        if let returnName = region.returnValues.first {
            if let returned = localValueMap[returnName] {
                // Tag with the op's result name and ensure the declared shape.
                return graph.reshape(returned, shape: op.resultType.mpsShape, name: op.result)
            }
            // A region that returns one of its arguments directly (identity map).
            if let arg = localValueMap[returnName] {
                return graph.reshape(arg, shape: op.resultType.mpsShape, name: op.result)
            }
        }

        guard let result = lastResult else {
            throw CompilationError.unsupportedOperation("map region produced no result")
        }
        return graph.reshape(result, shape: op.resultType.mpsShape, name: op.result)
    }

    // MARK: - Control Flow Compilation

    private func compileWhile(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard let whileRegions = op.attributes.whileRegions else {
            throw CompilationError.missingAttribute("whileRegions", operation: "while")
        }

        // Get initial values from operands
        var initialInputs: [MPSGraphTensor] = []
        for operandName in op.operands {
            let tensor = try getOperand(operandName)
            initialInputs.append(tensor)
        }

        guard !initialInputs.isEmpty else {
            throw CompilationError.wrongOperandCount(expected: 1, got: 0)
        }

        // Capture regions for use in closures
        let condRegion = whileRegions.condition
        let bodyRegion = whileRegions.body

        // Compile while loop using MPSGraph native control flow
        let results = graph.while(
            initialInputs: initialInputs,
            before: { (inputTensors: [MPSGraphTensor], resultTensors: NSMutableArray) -> MPSGraphTensor in
                // Compile condition region
                // Map region arguments to input tensors
                var localValueMap: [String: MPSGraphTensor] = [:]
                for (arg, tensor) in zip(condRegion.arguments, inputTensors) {
                    localValueMap[arg.name] = tensor
                    self.regionValueTypes[arg.name] = arg.type
                }

                // Add input tensors to resultTensors - these get passed to the after block
                for tensor in inputTensors {
                    resultTensors.add(tensor)
                }

                // Compile operations in condition region
                var lastResult: MPSGraphTensor? = nil
                for operation in condRegion.operations {
                    let result = try? self.compileRegionOperation(
                        operation,
                        localValueMap: &localValueMap
                    )
                    if let result = result {
                        localValueMap[operation.result] = result
                        lastResult = result
                        if operation.resultCount > 1 {
                            for idx in 0..<operation.resultCount {
                                let indexedName = "\(operation.result).\(idx)"
                                if let indexedTensor = self.valueMap[indexedName] {
                                    localValueMap[indexedName] = indexedTensor
                                }
                            }
                        }
                    }
                }

                // Get return value (should be i1 predicate)
                var predicate: MPSGraphTensor
                if let returnVal = condRegion.returnValues.first,
                   let pred = localValueMap[returnVal] {
                    predicate = pred
                } else if let last = lastResult {
                    predicate = last
                } else {
                    // Fallback: create false to exit loop
                    predicate = self.graph.constant(0.0, dataType: .bool)
                }

                return predicate
            },
            after: { (inputTensors: [MPSGraphTensor]) -> [MPSGraphTensor] in
                // Compile body region
                var localValueMap: [String: MPSGraphTensor] = [:]
                for (arg, tensor) in zip(bodyRegion.arguments, inputTensors) {
                    localValueMap[arg.name] = tensor
                    self.regionValueTypes[arg.name] = arg.type
                }

                // Compile operations in body region
                for operation in bodyRegion.operations {
                    let result: MPSGraphTensor?
                    do {
                        result = try self.compileRegionOperation(
                            operation,
                            localValueMap: &localValueMap
                        )
                    } catch {
                        fputs("[while body] Failed to compile \(operation.kind.rawValue) \(operation.result): \(error)\n", stderr)
                        result = nil
                    }
                    if let result = result {
                        localValueMap[operation.result] = result
                        // Handle multi-result operations (call, while) within body
                        if operation.resultCount > 1 {
                            for idx in 0..<operation.resultCount {
                                let indexedName = "\(operation.result).\(idx)"
                                if let indexedTensor = self.valueMap[indexedName] {
                                    localValueMap[indexedName] = indexedTensor
                                }
                            }
                        }
                    }
                }

                // Get return values
                var outputs: [MPSGraphTensor] = []
                for returnVal in bodyRegion.returnValues {
                    if let tensor = localValueMap[returnVal] {
                        outputs.append(tensor)
                    } else if let tensor = self.valueMap[returnVal] {
                        outputs.append(tensor)
                    }
                }

                // If no explicit returns, return input tensors unchanged
                if outputs.isEmpty {
                    return inputTensors
                }

                return outputs
            },
            name: op.result
        )

        // Handle multiple outputs from while loops
        // Store all results in valueMap with indexed names for later extraction
        // via get-tuple-element operations
        for (index, tensor) in results.enumerated() {
            let indexedName = "\(op.result).\(index)"
            valueMap[indexedName] = tensor
            // Shape-dependent consumers (broadcast_in_dim, dot, ...) read typeMap.
            if index < bodyRegion.arguments.count {
                typeMap[indexedName] = bodyRegion.arguments[index].type
            } else if index < op.operands.count, let operandType = typeMap[op.operands[index]] {
                typeMap[indexedName] = operandType
            }
        }

        // Also store the count of outputs for tuple handling
        tupleOutputCounts[op.result] = results.count

        // Return first result (primary output)
        // Other outputs can be accessed via get-tuple-element or indexed names
        return results.first ?? initialInputs.first!
    }

    private func compileIf(_ op: HLOOperation) throws -> MPSGraphTensor {
        guard let ifRegions = op.attributes.ifRegions else {
            throw CompilationError.missingAttribute("ifRegions", operation: "if")
        }

        guard !op.operands.isEmpty else {
            throw CompilationError.wrongOperandCount(expected: 1, got: 0)
        }

        // First operand is the predicate
        let predicate = try getOperand(op.operands[0])

        // Compile if using MPSGraph native control flow
        let results = graph.if(
            predicate,
            then: { [self] () -> [MPSGraphTensor] in
                // Compile then branch
                var localValueMap: [String: MPSGraphTensor] = self.valueMap

                // Compile operations in then region
                for operation in ifRegions.thenBranch.operations {
                    self.regionValueTypes[operation.result] = operation.resultType
                    do {
                        let result = try self.compileRegionOperation(
                            operation,
                            localValueMap: &localValueMap
                        )
                        localValueMap[operation.result] = result
                    } catch {
                        fputs("[if then] Failed to compile \(operation.kind.rawValue) \(operation.result): \(error)\n", stderr)
                    }
                }

                // Get return values
                var outputs: [MPSGraphTensor] = []
                for returnVal in ifRegions.thenBranch.returnValues {
                    if let tensor = localValueMap[returnVal] {
                        outputs.append(tensor)
                    }
                }

                return outputs
            },
            else: { [self] () -> [MPSGraphTensor] in
                // Compile else branch (or return default)
                guard let elseBranch = ifRegions.elseBranch else {
                    // No else branch - return zeros matching result type
                    let zeros = self.graph.constant(
                        0.0,
                        shape: op.resultType.mpsShape,
                        dataType: op.resultType.elementType.mpsDataType
                    )
                    return [zeros]
                }

                var localValueMap: [String: MPSGraphTensor] = self.valueMap

                // Compile operations in else region
                for operation in elseBranch.operations {
                    self.regionValueTypes[operation.result] = operation.resultType
                    do {
                        let result = try self.compileRegionOperation(
                            operation,
                            localValueMap: &localValueMap
                        )
                        localValueMap[operation.result] = result
                    } catch {
                        fputs("[if else] Failed to compile \(operation.kind.rawValue) \(operation.result): \(error)\n", stderr)
                    }
                }

                // Get return values
                var outputs: [MPSGraphTensor] = []
                for returnVal in elseBranch.returnValues {
                    if let tensor = localValueMap[returnVal] {
                        outputs.append(tensor)
                    }
                }

                return outputs
            },
            name: op.result
        )

        return results.first ?? graph.constant(0.0, shape: op.resultType.mpsShape, dataType: op.resultType.elementType.mpsDataType)
    }

    /// Compiles an operation within a control flow region using a local value map.
    /// Compiles one op of a region body (while/if/...) with the same lowerings
    /// as a function body: the region's values — block arguments and earlier
    /// region results — are overlaid on `valueMap`/`typeMap` for the call and
    /// restored afterwards. An op the full lowering rejects falls back to the
    /// region-only subset in `compileRegionOperationSubset`.
    private func compileRegionOperation(
        _ op: HLOOperation,
        localValueMap: inout [String: MPSGraphTensor]
    ) throws -> MPSGraphTensor {
        var shadowedValues: [String: MPSGraphTensor?] = [:]
        var shadowedTypes: [String: TensorType?] = [:]
        for (name, tensor) in localValueMap {
            shadowedValues[name] = valueMap[name]
            valueMap[name] = tensor
            if let type = regionValueTypes[name] ?? Self.tensorType(of: tensor) {
                shadowedTypes[name] = typeMap[name]
                typeMap[name] = type
            }
        }
        defer {
            for (name, old) in shadowedValues {
                if let old { valueMap[name] = old } else { valueMap.removeValue(forKey: name) }
            }
            for (name, old) in shadowedTypes {
                if let old { typeMap[name] = old } else { typeMap.removeValue(forKey: name) }
            }
        }
        let result: MPSGraphTensor
        do {
            result = try compileOperation(op)
        } catch {
            result = try compileRegionOperationSubset(op, localValueMap: &localValueMap)
        }
        regionValueTypes[op.result] = op.resultType
        return result
    }

    /// Result types of ops compiled inside regions, for later ops in the same
    /// region (their tensors are not in `typeMap` outside the overlay).
    private var regionValueTypes: [String: TensorType] = [:]

    /// The TensorType of a graph tensor with a static shape and a dtype this
    /// compiler emits.
    private static func tensorType(of tensor: MPSGraphTensor) -> TensorType? {
        guard let shape = tensor.shape?.map({ $0.intValue }), !shape.contains(where: { $0 < 0 }) else { return nil }
        let elementType: ElementType
        switch tensor.dataType {
        case .float32: elementType = .float32
        case .float16: elementType = .float16
        case .bFloat16: elementType = .bfloat16
        case .int8: elementType = .int8
        case .int16: elementType = .int16
        case .int32: elementType = .int32
        case .int64: elementType = .int64
        case .uInt8: elementType = .uint8
        case .uInt16: elementType = .uint16
        case .uInt32: elementType = .uint32
        case .uInt64: elementType = .uint64
        case .bool: elementType = .int1
        default: return nil
        }
        return TensorType(shape: shape, elementType: elementType)
    }

    /// The region-only op subset used before regions shared the function-body
    /// lowerings; kept as the fallback for ops the full path rejects there.
    private func compileRegionOperationSubset(
        _ op: HLOOperation,
        localValueMap: inout [String: MPSGraphTensor]
    ) throws -> MPSGraphTensor {
        // Helper to get operand from local or global map
        func getLocalOperand(_ name: String) throws -> MPSGraphTensor {
            if let tensor = localValueMap[name] {
                return tensor
            }
            if let tensor = valueMap[name] {
                return tensor
            }
            throw CompilationError.undefinedValue(name)
        }

        // Compile based on operation kind
        switch op.kind {
        case .add:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.addition(lhs, rhs, name: op.result)

        case .subtract:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.subtraction(lhs, rhs, name: op.result)

        case .multiply:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.multiplication(lhs, rhs, name: op.result)

        case .divide:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.division(lhs, rhs, name: op.result)

        case .maximum:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.maximum(lhs, rhs, name: op.result)

        case .minimum:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            return graph.minimum(lhs, rhs, name: op.result)

        case .negate:
            let input = try getLocalOperand(op.operands[0])
            return graph.negative(with: input, name: op.result)

        case .abs:
            let input = try getLocalOperand(op.operands[0])
            return graph.absolute(with: input, name: op.result)

        case .sqrt:
            let input = try getLocalOperand(op.operands[0])
            return graph.squareRoot(with: input, name: op.result)

        case .compare:
            let lhs = try getLocalOperand(op.operands[0])
            let rhs = try getLocalOperand(op.operands[1])
            let direction = op.attributes.comparisonDirection ?? .lt
            switch direction {
            case .lt:
                return graph.lessThan(lhs, rhs, name: op.result)
            case .le:
                return graph.lessThanOrEqualTo(lhs, rhs, name: op.result)
            case .gt:
                return graph.greaterThan(lhs, rhs, name: op.result)
            case .ge:
                return graph.greaterThanOrEqualTo(lhs, rhs, name: op.result)
            case .eq:
                return graph.equal(lhs, rhs, name: op.result)
            case .ne:
                return graph.notEqual(lhs, rhs, name: op.result)
            }

        case .select:
            let condition = try getLocalOperand(op.operands[0])
            let trueVal = try getLocalOperand(op.operands[1])
            let falseVal = try getLocalOperand(op.operands[2])
            return graph.select(predicate: condition, trueTensor: trueVal, falseTensor: falseVal, name: op.result)

        case .convert:
            let input = try getLocalOperand(op.operands[0])
            return graph.cast(input, to: op.resultType.elementType.mpsDataType, name: op.result)

        case .broadcastInDim:
            let input = try getLocalOperand(op.operands[0])
            return graph.broadcast(input, shape: op.resultType.mpsShape, name: op.result)

        case .reshape:
            let input = try getLocalOperand(op.operands[0])
            let targetShape = op.resultType.mpsShape
            if let inputShape = input.shape {
                let inputElements = inputShape.reduce(1) { $0 * $1.intValue }
                let targetElements = targetShape.reduce(1) { $0 * $1.intValue }
                if inputElements != targetElements {
                    print("[MetalHLO] Warning: region reshape mismatch for \(op.result): "
                        + "input \(inputShape.map { $0.intValue }) -> target \(targetShape.map { $0.intValue })")
                    // Try to correct using declared type
                    if let declaredType = typeMap[op.operands[0]] {
                        let declaredElements = declaredType.shape.reduce(1, *)
                        if declaredElements == targetElements {
                            let corrected = graph.reshape(input, shape: declaredType.mpsShape, name: "\(op.result)_fixshape")
                            return graph.reshape(corrected, shape: targetShape, name: op.result)
                        }
                    }
                }
            }
            return graph.reshape(input, shape: targetShape, name: op.result)

        case .constant:
            guard let constantValue = op.attributes.constantValue else {
                throw CompilationError.missingAttribute("constantValue", operation: "constant")
            }
            switch constantValue {
            case .scalar(let value), .splat(let value, _):
                return graph.constant(value, shape: op.resultType.mpsShape, dataType: op.resultType.elementType.mpsDataType)
            case .dense(let values, _):
                var floats = values.map { Float($0) }
                let data = Data(bytes: &floats, count: floats.count * MemoryLayout<Float>.stride)
                return graph.constant(data, shape: op.resultType.mpsShape, dataType: op.resultType.elementType.mpsDataType)
            case .hexBytes(let hexStr):
                return compileHexBytesConstant(hexStr: hexStr, resultType: op.resultType, name: op.result)
            }

        default:
            // For unsupported operations in regions (call, scatter, gather, etc.),
            // temporarily promote local values and types to the global maps so
            // compileOperation can resolve them via getOperand()/typeMap.
            var savedValues: [String: MPSGraphTensor?] = [:]
            var savedTypes: [String: TensorType?] = [:]
            for operand in op.operands {
                if let tensor = localValueMap[operand] {
                    savedValues[operand] = valueMap[operand]
                    valueMap[operand] = tensor
                }
                if let ty = regionValueTypes[operand] {
                    savedTypes[operand] = typeMap[operand]
                    typeMap[operand] = ty
                }
            }
            let result = try compileOperation(op)
            // Restore original valueMap and typeMap entries
            for (key, original) in savedValues {
                if let orig = original {
                    valueMap[key] = orig
                } else {
                    valueMap.removeValue(forKey: key)
                }
            }
            for (key, original) in savedTypes {
                if let orig = original {
                    typeMap[key] = orig
                } else {
                    typeMap.removeValue(forKey: key)
                }
            }
            return result
        }
    }

    // MARK: - MPS-op build logging
    //
    // When METALHLO_DEBUG_MPS_OPS is set, emit one line per compiled
    // operation showing the HLO op kind, result SSA, input SSAs, the
    // resulting MPSGraphTensor's ObjectIdentifier, its inferred MPS-side
    // shape and dtype, and the MPS-op kind we ended up with. The trace
    // is deterministic across runs given identical IR, so two traces can
    // be diffed to find the first divergent MPS-op build between a
    // working and a failing program. Set METALHLO_DEBUG_MPS_OPS_FILE to
    // route output to a file instead of stderr.

    private static let mpsOpLogEnabled =
        ProcessInfo.processInfo.environment["METALHLO_DEBUG_MPS_OPS"] != nil

    private static let mpsOpLogPath: String? =
        ProcessInfo.processInfo.environment["METALHLO_DEBUG_MPS_OPS_FILE"]

    /// Lazily-opened log file handle (nil ⇒ write to stderr).
    private static let mpsOpLogHandle: FileHandle? = {
        guard let path = mpsOpLogPath else { return nil }
        FileManager.default.createFile(atPath: path, contents: nil)
        return FileHandle(forWritingAtPath: path)
    }()

    private func mpsOpLog(
        _ op: HLOOperation,
        _ tensor: MPSGraphTensor,
        _ extra: String? = nil
    ) {
        guard Self.mpsOpLogEnabled else { return }
        let shape = tensor.shape?.map { $0.intValue.description }.joined(separator: "x")
            ?? "<unknown>"
        let mpsKind = String(describing: type(of: tensor.operation))
        let inputs = op.operands.joined(separator: ", ")
        let extraStr = extra.map { " " + $0 } ?? ""
        let line = "[mpsop] \(op.kind) \(op.result) [\(inputs)]"
            + " -> \(mpsKind):\(shape):\(tensor.dataType.rawValue)\(extraStr)\n"
        if let h = Self.mpsOpLogHandle {
            h.write(line.data(using: .utf8)!)
        } else {
            FileHandle.standardError.write(line.data(using: .utf8)!)
        }
    }

    private func mpsOpLogFlush() {
        guard Self.mpsOpLogEnabled else { return }
        if let h = Self.mpsOpLogHandle {
            try? h.synchronize()
        }
    }
}

// MARK: - Compilation Errors

/// Errors that can occur during compilation.
public enum CompilationError: Error, Sendable, CustomStringConvertible {
    case undefinedValue(String)
    case unsupportedOperation(String)
    case wrongOperandCount(expected: Int, got: Int)
    case missingAttribute(String, operation: String)
    case invalidAttribute(String, operation: String)

    public var description: String {
        switch self {
        case .undefinedValue(let name):
            return "Undefined value: \(name)"
        case .unsupportedOperation(let op):
            return "Unsupported operation: \(op)"
        case .wrongOperandCount(let expected, let got):
            return "Wrong operand count: expected \(expected), got \(got)"
        case .missingAttribute(let attr, let op):
            return "Missing attribute '\(attr)' for operation '\(op)'"
        case .invalidAttribute(let attr, let op):
            return "Invalid attribute '\(attr)' for operation '\(op)'"
        }
    }
}

// MARK: - ElementwiseShortcut

/// Identifies which Metal kernel to dispatch for a single-op elementwise function.
public enum ElementwiseKernelOp: Sendable {
    case softmax(batchSize: Int, seqLen: Int)
    case gelu
    case relu
    case exp
    case sigmoid
    case tanh

    /// Name used to look up the kernel in `MetalKernelRegistry`.
    public var kernelName: String {
        switch self {
        case .softmax:  return "softmax"
        case .gelu:     return "gelu"
        case .relu:     return "relu"
        case .exp:      return "exp_activation"
        case .sigmoid:  return "sigmoid"
        case .tanh:     return "tanh_activation"
        }
    }
}

/// Metadata for bypassing MPSGraph and executing a single elementwise op directly.
///
/// Detected when the compiled function contains exactly one operation that maps a direct
/// function input to the function output and has a corresponding Metal kernel. Eliminates
/// MPSGraph graph dispatch overhead for cheap ops like GELU (6 MPSGraph nodes), softmax,
/// sigmoid, exp, and tanh.
public struct ElementwiseShortcut: Sendable {
    /// Which elementwise kernel to dispatch.
    public let op: ElementwiseKernelOp
    /// Index into the executor's input array for the single input.
    public let inputIndex: Int
    /// Total element count of the input/output tensor.
    public let totalElements: Int
    /// Shape of the input/output tensor.
    public let shape: [Int]
    /// True if the data type is float16.
    public let isFloat16: Bool
}

// MARK: - FlashAttentionShortcut

/// Metadata for bypassing MPSGraph and executing Flash Attention directly as a Metal kernel.
///
/// Detected when the compiled function is a single `fused_scaled_dot_product_attention`
/// custom_call whose Q, K, V operands are all direct function inputs. In this case
/// `MetalExecutor` can skip MPSGraph entirely and dispatch `FlashAttentionTiledKernel`
/// against the input MTLBuffers, eliminating MPSGraph dispatch overhead.
public struct FlashAttentionShortcut: Sendable {
    /// Index into the executor's input array for Q.
    public let qIndex: Int
    /// Index into the executor's input array for K.
    public let kIndex: Int
    /// Index into the executor's input array for V.
    public let vIndex: Int
    /// Attention shape parameters.
    public let batchSize: Int
    public let numHeads: Int
    public let seqLenQ: Int
    public let seqLenKV: Int
    public let headDim: Int
    public let scale: Float
    public let isCausal: Bool
    public let isFloat16: Bool
}

// MARK: - CompiledGraph

/// A compiled MPSGraph ready for execution.
public struct CompiledGraph: @unchecked Sendable {
    /// The compiled executable.
    public let executable: MPSGraphExecutable

    /// The underlying graph.
    public let graph: MPSGraph

    /// Input placeholders.
    public let inputTensors: [MPSGraphTensor]

    /// Output tensors.
    public let outputTensors: [MPSGraphTensor]

    /// Input types.
    public let inputTypes: [TensorType]

    /// Output types.
    public let outputTypes: [TensorType]

    /// The Metal device.
    public let device: MTLDevice

    /// Pre-boxed NSNumber input shapes and MPSDataTypes so MetalExecutor.execute
    /// avoids per-call ObjC NSNumber allocations and dictionary lookups.
    public let cachedInputNSShapes: [[NSNumber]]
    public let cachedInputMPSDataTypes: [MPSDataType]

    /// If non-nil, the function is a single attention op with direct function inputs.
    /// MetalExecutor will bypass MPSGraph and run FlashAttentionTiledKernel directly.
    public let flashAttentionShortcut: FlashAttentionShortcut?

    /// If non-nil, the function is a single elementwise op with a direct function input.
    /// MetalExecutor will bypass MPSGraph and dispatch the Metal kernel directly.
    public let elementwiseShortcut: ElementwiseShortcut?

    /// If non-nil, the function contains an embedded SDPA op and execution is split into
    /// pre-graph → Flash Attention kernel → post-graph stages.
    public let embeddedAttentionSplit: EmbeddedAttentionSplit?

    /// If non-nil, the function is a `jnp.linalg.svd` decomposition executed
    /// host-side via Accelerate LAPACK. MetalExecutor bypasses MPSGraph entirely.
    public var hostSvdShortcut: HostSvdShortcut? = nil

    /// If non-nil, the function is a `jnp.linalg.qr` decomposition executed
    /// host-side via Accelerate LAPACK. MetalExecutor bypasses MPSGraph entirely.
    public var hostQrShortcut: HostQrShortcut? = nil

    /// If non-nil, the function is a `jnp.linalg.eigh` decomposition executed
    /// host-side via Accelerate LAPACK. MetalExecutor bypasses MPSGraph entirely.
    public var hostEighShortcut: HostEighShortcut? = nil
}

// MARK: - HostSvdShortcut

/// Metadata for executing a `jnp.linalg.svd` function host-side via Accelerate
/// LAPACK (`sgesdd`), bypassing MPSGraph (which has no SVD kernel).
///
/// JAX lowers `jnp.linalg.svd(A)` to a single `@lapack_sgesdd_ffi(A)` custom_call
/// (routed to native `.svd` ops by the parser) wrapped in an info-check select
/// chain that is a no-op for the well-conditioned inputs LAPACK succeeds on. The
/// whole function reduces to: read A, run SVD, return U / S / Vh.
public struct HostSvdShortcut: Sendable {
    /// Index into the executor's input array for the matrix A.
    public let inputIndex: Int
    /// Number of rows of A (row-major).
    public let rows: Int
    /// Number of columns of A (row-major).
    public let cols: Int
    /// `full_matrices`: U is M×M and Vh is N×N when true; thin (M×min, min×N) when false.
    public let fullMatrices: Bool
    /// Output ordering: for each function return value, which SVD component
    /// (0 = U, 1 = S, 2 = Vh) it carries. Lets the executor emit outputs in the
    /// exact order the program returns them.
    public let outputComponents: [Int]
}

// MARK: - HostQrShortcut

/// Metadata for executing a `jnp.linalg.qr` function host-side via Accelerate
/// LAPACK (`sgeqrf` + `sorgqr`), bypassing MPSGraph (which has no QR kernel).
///
/// JAX lowers `jnp.linalg.qr(A)` to a `@lapack_sgeqrf_ffi` factorization plus a
/// `@lapack_sorgqr_ffi` call to materialize Q (both routed to native `.qr` ops by
/// the parser), wrapped in a slice/select chain that zeroes the lower triangle to
/// form R. The whole function reduces to: read A, run QR, return Q / R.
public struct HostQrShortcut: Sendable {
    /// Index into the executor's input array for the matrix A.
    public let inputIndex: Int
    /// Number of rows of A (row-major).
    public let rows: Int
    /// Number of columns of A (row-major).
    public let cols: Int
    /// Q's column count: `min(M,N)` for reduced mode, `M` for complete mode.
    /// Derived from the materialized-Q result shape; selects how many Householder
    /// reflectors `sorgqr` accumulates and the shapes of Q (M×qColumns) and
    /// R (qColumns×N).
    public let qColumns: Int
    /// Output ordering: for each function return value, which QR component
    /// (0 = Q, 1 = R) it carries. Lets the executor emit outputs in the exact
    /// order the program returns them.
    public let outputComponents: [Int]
}

// MARK: - HostEighShortcut

/// Metadata for executing a `jnp.linalg.eigh` function host-side via Accelerate
/// LAPACK (`ssyevd`), bypassing MPSGraph (which has no symmetric-eigendecomposition
/// kernel).
///
/// JAX lowers `jnp.linalg.eigh(A)` to a single `@lapack_ssyevd_ffi(A)` custom_call
/// (routed to native `.eigh` ops by the parser) wrapped in an info-check select
/// chain that is a no-op for the well-conditioned symmetric inputs LAPACK succeeds
/// on. The whole function reduces to: read A, run the eigendecomposition, return
/// w (eigenvalues, ascending) and v (eigenvectors, one per column).
public struct HostEighShortcut: Sendable {
    /// Index into the executor's input array for the matrix A.
    public let inputIndex: Int
    /// Order of the square matrix A (N×N).
    public let n: Int
    /// UPLO triangle the routine reads: `true` = lower, `false` = upper. The
    /// lowering symmetrizes A first so the values are independent of this; it is
    /// honored when forming the symmetric work matrix host-side.
    public let lower: Bool
    /// Output ordering: for each function return value, which eigh component
    /// (0 = w, 1 = v) it carries. Lets the executor emit outputs in the exact
    /// order the program returns them.
    public let outputComponents: [Int]
}

// MARK: - TF32-aware matmul extension

extension MPSGraph {
    /// TF32-aware matmul. When the env var `METALHLO_MATMUL_TF32=1` is set and
    /// both inputs are fp32, downcasts to fp16 for the matmul and casts the
    /// result back to fp32 — matching JAX's `jax_default_matmul_precision='tf32'`
    /// behavior. Apple Silicon's `simdgroup_matrix` coprocessors run fp16 matmul
    /// at ~3x fp32 throughput; the precision loss is acceptable for inference
    /// workloads. Off by default to preserve strict StableHLO semantics.
    func matrixMultiplicationMaybeTF32(
        primary: MPSGraphTensor,
        secondary: MPSGraphTensor,
        name: String?
    ) -> MPSGraphTensor {
        let useTF32 = ProcessInfo.processInfo.environment["METALHLO_MATMUL_TF32"] == "1"
        let downcast = useTF32 && primary.dataType == .float32 && secondary.dataType == .float32
        guard downcast else {
            return self.matrixMultiplication(primary: primary, secondary: secondary, name: name)
        }
        let p16 = self.cast(primary, to: .float16, name: nil)
        let s16 = self.cast(secondary, to: .float16, name: nil)
        let r16 = self.matrixMultiplication(primary: p16, secondary: s16, name: nil)
        return self.cast(r16, to: .float32, name: name)
    }
}
