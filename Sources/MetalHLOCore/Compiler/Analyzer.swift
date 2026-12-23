// Analyzer.swift
// MetalHLOCore
//
// Analysis passes for computing shapes, dependencies, lifetimes, and detecting patterns.

import Foundation

// MARK: - Analyzer

/// Analyzer computes information about an HLO function without modifying it.
public final class Analyzer: @unchecked Sendable {

    public init() {}

    /// Runs all analysis passes on a function.
    public func analyze(_ function: HLOFunction) -> AnalysisResults {
        // Run all analysis passes
        let shapes = inferShapes(function)
        let elementTypes = inferElementTypes(function)
        let (dependencies, users) = analyzeDependencies(function)
        let lifetimes = analyzeLifetimes(function, dependencies: dependencies, users: users)
        let patterns = detectPatterns(function, shapes: shapes)

        return AnalysisResults(
            shapes: shapes,
            dependencies: dependencies,
            users: users,
            lifetimes: lifetimes,
            patterns: patterns,
            elementTypes: elementTypes
        )
    }

    // MARK: - Shape Inference

    /// Infers shapes for all tensors in the function.
    public func inferShapes(_ function: HLOFunction) -> [TensorID: [Int]] {
        var shapes: [TensorID: [Int]] = [:]

        // Input shapes
        for input in function.inputs {
            shapes[input.name] = input.type.shape
        }

        // Infer output shapes for each operation
        for op in function.operations {
            let inputShapes = op.operands.compactMap { shapes[$0] }
            let outputShape = inferOutputShape(op, inputShapes: inputShapes)
            shapes[op.result] = outputShape
        }

        return shapes
    }

    /// Infers the output shape for an operation.
    private func inferOutputShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        // If result type has shape, use it
        if !op.resultType.shape.isEmpty {
            return op.resultType.shape
        }

        // Otherwise infer from operation type and inputs
        switch op.kind {
        case .add, .subtract, .multiply, .divide, .maximum, .minimum,
             .and, .or, .xor, .power:
            // Binary elementwise - broadcast semantics
            if inputShapes.count >= 2 {
                return broadcastShapes(inputShapes[0], inputShapes[1])
            }
            return inputShapes.first ?? []

        case .negate, .abs, .exponential, .log, .sqrt, .rsqrt,
             .sine, .cosine, .tanh, .logistic, .floor, .ceil,
             .sign, .not, .bitcastConvert, .convert:
            // Unary elementwise - same shape as input
            return inputShapes.first ?? []

        case .dot, .dotGeneral:
            // Matrix multiply - need to handle batching
            return inferDotShape(op, inputShapes: inputShapes)

        case .convolution:
            return inferConvolutionShape(op, inputShapes: inputShapes)

        case .reduce, .reduceWindow:
            return inferReductionShape(op, inputShapes: inputShapes)

        case .broadcastInDim:
            return op.resultType.shape

        case .reshape, .dynamicReshape:
            return op.resultType.shape

        case .transpose:
            return inferTransposeShape(op, inputShapes: inputShapes)

        case .slice, .dynamicSlice:
            return inferSliceShape(op, inputShapes: inputShapes)

        case .concatenate:
            return inferConcatenateShape(op, inputShapes: inputShapes)

        case .gather, .dynamicGather:
            return op.resultType.shape

        case .scatter:
            return inputShapes.first ?? []

        case .pad:
            return inferPadShape(op, inputShapes: inputShapes)

        case .select:
            // Output shape is same as true/false branches
            return inputShapes.count > 1 ? inputShapes[1] : []

        case .iota:
            return op.resultType.shape

        case .constant:
            return op.resultType.shape

        default:
            // Default: use result type or first input
            return op.resultType.shape.isEmpty ? (inputShapes.first ?? []) : op.resultType.shape
        }
    }

    /// Broadcasts two shapes together.
    private func broadcastShapes(_ a: [Int], _ b: [Int]) -> [Int] {
        let maxRank = max(a.count, b.count)
        var result: [Int] = []

        let paddedA = Array(repeating: 1, count: maxRank - a.count) + a
        let paddedB = Array(repeating: 1, count: maxRank - b.count) + b

        for i in 0..<maxRank {
            let dimA = paddedA[i]
            let dimB = paddedB[i]

            if dimA == dimB {
                result.append(dimA)
            } else if dimA == 1 {
                result.append(dimB)
            } else if dimB == 1 {
                result.append(dimA)
            } else {
                // Incompatible - use max (error in practice)
                result.append(max(dimA, dimB))
            }
        }

        return result
    }

    /// Infers shape for dot operations.
    private func inferDotShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard inputShapes.count >= 2 else { return [] }

        let lhs = inputShapes[0]
        let rhs = inputShapes[1]

        // Simple 2D case: [M, K] @ [K, N] -> [M, N]
        if lhs.count == 2 && rhs.count == 2 {
            return [lhs[0], rhs[1]]
        }

        // Batched case
        if let contracting = op.attributes.dotDimensionNumbers?.lhsContractingDimensions,
           let batchDims = op.attributes.dotDimensionNumbers?.lhsBatchingDimensions {
            var resultShape: [Int] = []

            // Add batch dimensions
            for dim in batchDims {
                if dim < lhs.count {
                    resultShape.append(lhs[dim])
                }
            }

            // Add non-contracting dimensions from lhs
            for (i, size) in lhs.enumerated() {
                if !contracting.contains(i) && !batchDims.contains(i) {
                    resultShape.append(size)
                }
            }

            // Add non-contracting dimensions from rhs
            let rhsContracting = op.attributes.dotDimensionNumbers?.rhsContractingDimensions ?? []
            let rhsBatch = op.attributes.dotDimensionNumbers?.rhsBatchingDimensions ?? []
            for (i, size) in rhs.enumerated() {
                if !rhsContracting.contains(i) && !rhsBatch.contains(i) {
                    resultShape.append(size)
                }
            }

            return resultShape
        }

        // Fallback
        return op.resultType.shape
    }

    /// Infers shape for convolution operations.
    private func inferConvolutionShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        // Use result type if available
        if !op.resultType.shape.isEmpty {
            return op.resultType.shape
        }
        return inputShapes.first ?? []
    }

    /// Infers shape for reduction operations.
    private func inferReductionShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard let inputShape = inputShapes.first,
              let dimensions = op.attributes.dimensions else {
            return op.resultType.shape
        }

        let dimSet = Set(dimensions)
        var resultShape: [Int] = []

        for (i, size) in inputShape.enumerated() {
            if !dimSet.contains(i) {
                resultShape.append(size)
            }
        }

        // Full reduction produces a rank-0 scalar `[]` in StableHLO, never `[1]`.
        return resultShape
    }

    /// Infers shape for transpose operations.
    private func inferTransposeShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard let inputShape = inputShapes.first,
              let permutation = op.attributes.dimensions else {
            return op.resultType.shape
        }

        return permutation.map { inputShape[$0] }
    }

    /// Infers shape for slice operations.
    private func inferSliceShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard let starts = op.attributes.sliceStarts,
              let limits = op.attributes.sliceLimits else {
            return op.resultType.shape
        }

        let strides = op.attributes.sliceStrides ?? Array(repeating: 1, count: starts.count)

        return zip(zip(starts, limits), strides).map { (range, stride) in
            let (start, limit) = range
            return (limit - start + stride - 1) / stride
        }
    }

    /// Infers shape for concatenate operations.
    private func inferConcatenateShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard let firstShape = inputShapes.first,
              let dimension = op.attributes.axis else {
            return op.resultType.shape
        }

        var resultShape = firstShape
        let concatSize = inputShapes.reduce(0) { $0 + ($1.count > dimension ? $1[dimension] : 0) }
        if dimension < resultShape.count {
            resultShape[dimension] = concatSize
        }

        return resultShape
    }

    /// Infers shape for pad operations.
    private func inferPadShape(_ op: HLOOperation, inputShapes: [[Int]]) -> [Int] {
        guard let inputShape = inputShapes.first,
              let lowPad = op.attributes.padLow,
              let highPad = op.attributes.padHigh else {
            return op.resultType.shape
        }

        let interiorPad = op.attributes.padInterior ?? Array(repeating: 0, count: inputShape.count)

        return zip(zip(inputShape, zip(lowPad, highPad)), interiorPad).map { (sizes, interior) in
            let (inputSize, (low, high)) = sizes
            return inputSize + low + high + (inputSize - 1) * interior
        }
    }

    // MARK: - Element Type Inference

    /// Infers element types for all tensors.
    public func inferElementTypes(_ function: HLOFunction) -> [TensorID: ElementType] {
        var types: [TensorID: ElementType] = [:]

        for input in function.inputs {
            types[input.name] = input.type.elementType
        }

        for op in function.operations {
            types[op.result] = op.resultType.elementType
        }

        return types
    }

    // MARK: - Dependency Analysis

    /// Analyzes dependencies between operations.
    public func analyzeDependencies(_ function: HLOFunction) -> (dependencies: [OpID: Set<OpID>], users: [OpID: Set<OpID>]) {
        var dependencies: [OpID: Set<OpID>] = [:]
        var users: [OpID: Set<OpID>] = [:]
        var producers: [TensorID: OpID] = [:]

        // Initialize
        for op in function.operations {
            dependencies[op.result] = []
            users[op.result] = []
            producers[op.result] = op.result
        }

        // Build dependency graph
        for op in function.operations {
            for operand in op.operands {
                if let producer = producers[operand] {
                    dependencies[op.result]?.insert(producer)
                    users[producer]?.insert(op.result)
                }
            }
        }

        return (dependencies, users)
    }

    // MARK: - Lifetime Analysis

    /// Analyzes tensor lifetimes.
    public func analyzeLifetimes(_ function: HLOFunction, dependencies: [OpID: Set<OpID>], users: [OpID: Set<OpID>]) -> [TensorID: Lifetime] {
        var lifetimes: [TensorID: Lifetime] = [:]

        // Build operation index map
        var opIndex: [OpID: Int] = [:]
        for (index, op) in function.operations.enumerated() {
            opIndex[op.result] = index
        }

        // Input lifetimes
        for input in function.inputs {
            let lastUse = findLastUse(input.name, in: function, opIndex: opIndex)
            lifetimes[input.name] = Lifetime(defined: -1, lastUsed: lastUse)
        }

        // Operation output lifetimes
        for (index, op) in function.operations.enumerated() {
            let lastUse: Int
            if function.returnValues.contains(op.result) {
                lastUse = function.operations.count
            } else {
                lastUse = findLastUse(op.result, in: function, opIndex: opIndex)
            }
            lifetimes[op.result] = Lifetime(defined: index, lastUsed: lastUse)
        }

        return lifetimes
    }

    /// Finds the last use of a tensor.
    private func findLastUse(_ tensorID: TensorID, in function: HLOFunction, opIndex: [OpID: Int]) -> Int {
        var lastUse = -1

        for op in function.operations {
            if op.operands.contains(tensorID) {
                if let index = opIndex[op.result] {
                    lastUse = max(lastUse, index)
                }
            }
        }

        if function.returnValues.contains(tensorID) {
            lastUse = function.operations.count
        }

        return lastUse
    }

    // MARK: - Pattern Detection

    /// Detects high-level patterns in the computation graph.
    public func detectPatterns(_ function: HLOFunction, shapes: [TensorID: [Int]]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []

        // Build maps for efficient lookup
        let definingOps = buildDefiningOpsMap(function)

        // Detect patterns from most specific to least specific. Attention runs
        // before softmax so attention-style softmaxes are absorbed into the
        // larger pattern; the standalone softmax detector then catches any
        // softmax not already inside an attention block.
        patterns.append(contentsOf: detectAttentionPatterns(function, definingOps: definingOps, shapes: shapes))
        patterns.append(contentsOf: detectNormPatterns(function, definingOps: definingOps, shapes: shapes))
        patterns.append(contentsOf: detectBatchNormPatterns(function, definingOps: definingOps, shapes: shapes))
        patterns.append(contentsOf: detectActivationPatterns(function, definingOps: definingOps))
        patterns.append(contentsOf: detectFFNPatterns(function, definingOps: definingOps, shapes: shapes))
        patterns.append(contentsOf: detectMatMulBiasActPatterns(function, definingOps: definingOps))
        patterns.append(contentsOf: detectConvBiasActPatterns(function, definingOps: definingOps, existing: patterns))
        patterns.append(contentsOf: detectSoftmaxPatterns(function, definingOps: definingOps, shapes: shapes, existing: patterns))

        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_PATTERNS"] == "1", !patterns.isEmpty {
            var counts: [String: Int] = [:]
            for p in patterns { counts["\(p.type)", default: 0] += 1 }
            FileHandle.standardError.write("[patterns] fn=\(function.name) ops=\(function.operations.count) \(counts.sorted { $0.key < $1.key })\n".data(using: .utf8)!)
        }

        return patterns
    }

    /// Detects `convolution → add(broadcast(bias)) → optional activation`
    /// chains. Returns each match as a single pattern with the activation
    /// kind in metadata (or "none"). Skips conv ops already covered by a
    /// higher-priority pattern.
    private func detectConvBiasActPatterns(
        _ function: HLOFunction,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        existing: [DetectedPattern]
    ) -> [DetectedPattern] {
        var claimed = Set<Int>()
        for p in existing {
            for idx in p.operationIndices { claimed.insert(idx) }
        }

        // Use map for use-count once (used to confirm the conv result has only
        // the bias-add as its consumer — fusion would be unsafe otherwise).
        var useCount: [TensorID: Int] = [:]
        for op in function.operations {
            for operand in op.operands {
                useCount[operand, default: 0] += 1
            }
        }
        for retVal in function.returnValues {
            useCount[retVal, default: 0] += 1
        }

        // Helper: check if `tid` is a constant 0.0 (peeling broadcast_in_dim / reshape).
        func isZeroScalarOrSplat(_ tid: TensorID) -> Bool {
            var cur = tid
            for _ in 0..<3 {
                guard let def = definingOps[cur] else { return false }
                if def.op.kind == .constant, let cv = def.op.attributes.constantValue {
                    switch cv {
                    case .scalar(let v), .splat(let v, _): return v == 0.0
                    case .dense(let vs, _): return !vs.isEmpty && vs.allSatisfy { $0 == 0.0 }
                    default: return false
                    }
                }
                if (def.op.kind == .broadcastInDim || def.op.kind == .reshape),
                   let first = def.op.operands.first {
                    cur = first
                } else {
                    return false
                }
            }
            return false
        }

        func shapeOf(_ tid: TensorID) -> [Int]? {
            if let d = definingOps[tid] { return d.op.resultType.shape }
            return function.inputs.first(where: { $0.name == tid })?.type.shape
        }

        var patterns: [DetectedPattern] = []

        for (convIdx, convOp) in function.operations.enumerated() {
            guard convOp.kind == .convolution else { continue }
            if claimed.contains(convIdx) { continue }

            // Look for an `add` whose first operand is the conv result and
            // whose second operand is `broadcast_in_dim(bias)`. (Some IRs use
            // (broadcast, conv) ordering — handle both.)
            guard useCount[convOp.result, default: 0] == 1 else { continue }
            guard let consumerIdx = function.operations.firstIndex(where: { $0.operands.contains(convOp.result) }),
                  consumerIdx > convIdx else { continue }
            let addOp = function.operations[consumerIdx]
            guard addOp.kind == .add, addOp.operands.count == 2 else { continue }

            // Pick the operand that's NOT the conv result.
            let biasOperand: TensorID
            if addOp.operands[0] == convOp.result { biasOperand = addOp.operands[1] }
            else if addOp.operands[1] == convOp.result { biasOperand = addOp.operands[0] }
            else { continue }

            // Bias must come from a broadcast_in_dim of a 1-D per-output-channel tensor.
            guard let biasDef = definingOps[biasOperand],
                  biasDef.op.kind == .broadcastInDim,
                  biasDef.op.operands.count == 1 else { continue }
            let outFeatureDim = convOp.attributes.convolutionDimensionNumbers?.outputFeatureDimension
                ?? (convOp.resultType.shape.count - 1)
            guard biasDef.op.attributes.dimensions == [outFeatureDim] else { continue }
            let bias1D = biasDef.op.operands[0]
            guard let biasShape = shapeOf(bias1D),
                  outFeatureDim >= 0 && outFeatureDim < convOp.resultType.shape.count,
                  biasShape == [convOp.resultType.shape[outFeatureDim]] else { continue }

            var matchedIndices = [convIdx, biasDef.index, consumerIdx]
            var rootIdx = consumerIdx
            var activation: String = "none"

            // Optional activation immediately after add — relu / silu / sigmoid / tanh / customCall.
            let addUses = useCount[addOp.result, default: 0]
            if addUses == 1,
               let activeIdx = function.operations.firstIndex(where: { $0.operands.contains(addOp.result) }),
               activeIdx > consumerIdx {
                let activeOp = function.operations[activeIdx]
                let act: String?
                switch activeOp.kind {
                case .maximum:
                    // ReLU: maximum(x, 0) or maximum(0, x) where 0 may be constant or broadcast(constant 0).
                    if activeOp.operands.count == 2 {
                        let other = activeOp.operands[0] == addOp.result ? activeOp.operands[1] : activeOp.operands[0]
                        act = isZeroScalarOrSplat(other) ? "relu" : nil
                    } else { act = nil }
                case .logistic: act = "sigmoid"
                case .tanh: act = "tanh"
                case .customCall:
                    if let target = activeOp.attributes.callTargetName {
                        if target.contains("gelu") { act = "gelu" }
                        else if target.contains("silu") { act = "silu" }
                        else if target.contains("relu") { act = "relu" }
                        else { act = nil }
                    } else { act = nil }
                default: act = nil
                }
                if let act {
                    activation = act
                    matchedIndices.append(activeIdx)
                    rootIdx = activeIdx
                }
            } else if addUses == 2 {
                // Check for SiLU: multiply(add, logistic(add))
                let addConsumers = function.operations.enumerated().filter {
                    $0.offset > consumerIdx && $0.element.operands.contains(addOp.result)
                }
                if addConsumers.count == 2,
                   let sigEntry = addConsumers.first(where: { $0.element.kind == .logistic }),
                   let mulEntry = addConsumers.first(where: { $0.element.kind == .multiply }),
                   useCount[sigEntry.element.result, default: 0] == 1,
                   mulEntry.element.operands.contains(sigEntry.element.result) {
                    activation = "silu"
                    matchedIndices.append(sigEntry.offset)
                    matchedIndices.append(mulEntry.offset)
                    rootIdx = mulEntry.offset
                }
            }

            var meta = PatternMetadata(activation: activation)
            meta.inputTensor = bias1D
            meta.outputTensor = function.operations[rootIdx].result

            patterns.append(DetectedPattern(
                type: .convBiasActivation,
                operationIndices: matchedIndices.sorted(),
                rootIndex: rootIdx,
                metadata: meta
            ))
            for idx in matchedIndices { claimed.insert(idx) }
        }

        return patterns
    }

    /// Detects standalone numerically-stable softmax patterns:
    ///
    ///     max     = reduce_max(x, axis)
    ///     max_bc  = broadcast_in_dim(max)        // optional
    ///     shifted = subtract(x, max_or_max_bc)
    ///     e       = exp(shifted)
    ///     sum     = reduce_sum(e, axis)
    ///     sum_bc  = broadcast_in_dim(sum)        // optional
    ///     out     = divide(e, sum_or_sum_bc)
    ///
    /// Skips matches whose root divide is already part of a previously-detected
    /// pattern (e.g. inside an attention block) so we don't double-fuse.
    private func detectSoftmaxPatterns(
        _ function: HLOFunction,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        shapes: [TensorID: [Int]],
        existing: [DetectedPattern]
    ) -> [DetectedPattern] {
        // Indices already covered by a higher-priority pattern.
        var claimed = Set<Int>()
        for p in existing {
            for idx in p.operationIndices {
                claimed.insert(idx)
            }
        }

        var patterns: [DetectedPattern] = []

        for (rootIdx, op) in function.operations.enumerated() {
            guard op.kind == .divide, op.operands.count == 2 else { continue }
            if claimed.contains(rootIdx) { continue }

            // Numerator: exp.
            guard let expDef = definingOps[op.operands[0]],
                  expDef.op.kind == .exponential else { continue }

            // Denominator: reduce_sum, optionally wrapped in broadcast_in_dim.
            var sumDef: (op: HLOOperation, index: Int)? = nil
            var sumBroadcastDef: (op: HLOOperation, index: Int)? = nil
            if let denomDef = definingOps[op.operands[1]] {
                if denomDef.op.kind == .reduce {
                    sumDef = denomDef
                } else if denomDef.op.kind == .broadcastInDim,
                          let inner = definingOps[denomDef.op.operands[0]],
                          inner.op.kind == .reduce {
                    sumBroadcastDef = denomDef
                    sumDef = inner
                }
            }
            guard let sum = sumDef,
                  (sum.op.attributes.reductionKind ?? .sum) == .sum,
                  sum.op.operands.first == expDef.op.result else { continue }

            // exp's input: subtract(x, max_or_max_bc).
            guard let subDef = definingOps[expDef.op.operands[0]],
                  subDef.op.kind == .subtract,
                  subDef.op.operands.count == 2 else { continue }

            // Subtract's second operand: reduce_max, optionally wrapped in
            // broadcast_in_dim.
            var maxDef: (op: HLOOperation, index: Int)? = nil
            var maxBroadcastDef: (op: HLOOperation, index: Int)? = nil
            if let shifterDef = definingOps[subDef.op.operands[1]] {
                if shifterDef.op.kind == .reduce {
                    maxDef = shifterDef
                } else if shifterDef.op.kind == .broadcastInDim,
                          let inner = definingOps[shifterDef.op.operands[0]],
                          inner.op.kind == .reduce {
                    maxBroadcastDef = shifterDef
                    maxDef = inner
                }
            }
            guard let mx = maxDef,
                  (mx.op.attributes.reductionKind ?? .max) == .max,
                  mx.op.operands.first == subDef.op.operands[0] else { continue }

            // Both reduces should agree on a single reduction axis and use standard
            // identity init values (-inf for max, 0.0 for sum).
            let maxDims = mx.op.attributes.dimensions ?? []
            let sumDims = sum.op.attributes.dimensions ?? []
            guard maxDims.count == 1, sumDims.count == 1,
                  let axis = maxDims.first, axis == sumDims.first else { continue }

            func extractScalarDouble(_ tid: TensorID) -> Double? {
                guard let cv = definingOps[tid]?.op.attributes.constantValue else { return nil }
                switch cv {
                case .scalar(let v), .splat(let v, _): return v
                case .dense(let vs, _) where vs.count == 1: return vs[0]
                default: return nil
                }
            }
            if mx.op.operands.count >= 2, let initMax = extractScalarDouble(mx.op.operands[1]) {
                guard initMax == -.infinity || initMax <= -1e30 else { continue }
            }
            if sum.op.operands.count >= 2, let initSum = extractScalarDouble(sum.op.operands[1]) {
                guard initSum == 0.0 else { continue }
            }

            var indices = [mx.index]
            if let mbc = maxBroadcastDef { indices.append(mbc.index) }
            indices.append(subDef.index)
            indices.append(expDef.index)
            indices.append(sum.index)
            if let sbc = sumBroadcastDef { indices.append(sbc.index) }
            indices.append(rootIdx)

            // Skip if any of the intermediate ops we'd consume is also used
            // elsewhere (an external use means we can't fold them away). The
            // root divide always belongs to the pattern; only check the rest.
            let consumed = Set(indices.dropLast())
            var hasExternalUse = false
            for idx in consumed {
                let result = function.operations[idx].result
                for (otherIdx, otherOp) in function.operations.enumerated() {
                    if consumed.contains(otherIdx) || otherIdx == rootIdx { continue }
                    if otherOp.operands.contains(result) {
                        hasExternalUse = true
                        break
                    }
                }
                if function.returnValues.contains(result) { hasExternalUse = true }
                if hasExternalUse { break }
            }
            if hasExternalUse { continue }

            patterns.append(DetectedPattern(
                type: .softmax,
                operationIndices: indices.sorted(),
                rootIndex: rootIdx,
                metadata: PatternMetadata(axis: axis)
            ))
            for idx in indices { claimed.insert(idx) }
        }

        return patterns
    }

    /// Builds a map from tensor ID to defining operation.
    private func buildDefiningOpsMap(_ function: HLOFunction) -> [TensorID: (op: HLOOperation, index: Int)] {
        var map: [TensorID: (op: HLOOperation, index: Int)] = [:]
        for (index, op) in function.operations.enumerated() {
            map[op.result] = (op, index)
        }
        return map
    }

    /// Detects attention patterns.
    private func detectAttentionPatterns(_ function: HLOFunction, definingOps: [TensorID: (op: HLOOperation, index: Int)], shapes: [TensorID: [Int]]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []

        // Extracts a scalar float constant value (peeling broadcast_in_dim / reshape).
        func extractScalarConstant(_ tid: TensorID) -> Float? {
            var cur = tid
            for _ in 0..<3 {
                guard let def = definingOps[cur] else { return nil }
                if def.op.kind == .constant, let cv = def.op.attributes.constantValue {
                    switch cv {
                    case .scalar(let v), .splat(let v, _): return Float(v)
                    case .dense(let vs, _) where vs.count == 1: return Float(vs[0])
                    default: return nil
                    }
                }
                if (def.op.kind == .broadcastInDim || def.op.kind == .reshape),
                   let first = def.op.operands.first {
                    cur = first
                } else {
                    return nil
                }
            }
            return nil
        }

        // Walks back through the canonical numerically-stable softmax chain
        // (`divide(exp(subtract(scaled, max_bc)), sum_bc)`) to find the
        // matmul that produced `scaled`. Returns (qkMatmulDef, softmaxOpIdx, masked, scale, internalIndices)
        // where `internalIndices` includes every op inside the softmax/scale/mask subgraph.
        func walkExpandedSoftmax(_ rootInput: TensorID) -> (qk: (op: HLOOperation, index: Int), softmaxRootIdx: Int, masked: Bool, scale: Float, internalIndices: [Int])? {
            guard let divDef = definingOps[rootInput],
                  divDef.op.kind == .divide,
                  divDef.op.operands.count == 2,
                  let expDef = definingOps[divDef.op.operands[0]],
                  expDef.op.kind == .exponential,
                  let subDef = definingOps[expDef.op.operands[0]],
                  subDef.op.kind == .subtract,
                  subDef.op.operands.count == 2 else { return nil }

            var internalIdx: [Int] = [divDef.index, expDef.index, subDef.index]
            // Include denominator (sum_bc -> sum) and max (max_bc -> max) ops in internalIdx
            if let sumBcDef = definingOps[divDef.op.operands[1]] {
                internalIdx.append(sumBcDef.index)
                if sumBcDef.op.kind == .broadcastInDim, let s0 = sumBcDef.op.operands.first,
                   let sumDef = definingOps[s0] {
                    internalIdx.append(sumDef.index)
                }
            }
            if let maxBcDef = definingOps[subDef.op.operands[1]] {
                internalIdx.append(maxBcDef.index)
                if maxBcDef.op.kind == .broadcastInDim, let m0 = maxBcDef.op.operands.first,
                   let maxDef = definingOps[m0] {
                    internalIdx.append(maxDef.index)
                }
            }

            // Walk the numerator's pre-shift value back to the Q·Kᵀ matmul,
            // peeling scaling (multiply / divide by constant scalar), casts,
            // reshapes, and causal-mask `select(mask, scores, -inf)`.
            var cur = subDef.op.operands[0]
            var masked = false
            var scale: Float = 1.0
            var hops = 0
            while hops < 8 {
                guard let def = definingOps[cur] else { return nil }
                if def.op.kind == .dot || def.op.kind == .dotGeneral {
                    return (qk: def, softmaxRootIdx: divDef.index, masked: masked, scale: scale, internalIndices: internalIdx)
                }
                internalIdx.append(def.index)
                switch def.op.kind {
                case .multiply:
                    guard def.op.operands.count == 2 else { return nil }
                    if let c = extractScalarConstant(def.op.operands[1]) {
                        scale *= c
                        cur = def.op.operands[0]
                    } else if let c = extractScalarConstant(def.op.operands[0]) {
                        scale *= c
                        cur = def.op.operands[1]
                    } else {
                        return nil
                    }
                case .divide:
                    guard def.op.operands.count == 2,
                          let c = extractScalarConstant(def.op.operands[1]),
                          c != 0 else { return nil }
                    scale /= c
                    cur = def.op.operands[0]
                case .broadcastInDim, .reshape, .convert:
                    guard !def.op.operands.isEmpty else { return nil }
                    cur = def.op.operands[0]
                case .select:
                    guard def.op.operands.count >= 3 else { return nil }
                    // Verify fill value is negative infinity or large negative sentinel.
                    if let fill = extractScalarConstant(def.op.operands[2]), fill <= -1e4 {
                        masked = true
                        cur = def.op.operands[1]
                    } else if let fill = extractScalarConstant(def.op.operands[1]), fill <= -1e4 {
                        masked = true
                        cur = def.op.operands[2]
                    } else {
                        return nil
                    }
                default:
                    return nil
                }
                hops += 1
            }
            return nil
        }

        // Look for Q @ K^T -> softmax -> @ V pattern.
        for (index, op) in function.operations.enumerated() {
            // Look for final matmul (attention @ V)
            guard op.kind == .dot || op.kind == .dotGeneral else { continue }

            var softmaxRootIdx: Int? = nil
            var qkMatmulDef: (op: HLOOperation, index: Int)? = nil
            var masked = false
            var extractedScale: Float? = nil
            var extraInternalIndices: [Int] = []

            // Variant 1: softmax encoded as a single `customCall("softmax")`.
            if let cdef = definingOps[op.operands[0]],
               cdef.op.kind == .customCall,
               cdef.op.attributes.callTargetName?.contains("softmax") == true,
               let qkDef = definingOps[cdef.op.operands[0]],
               (qkDef.op.kind == .dot || qkDef.op.kind == .dotGeneral) {
                softmaxRootIdx = cdef.index
                qkMatmulDef = qkDef
                extractedScale = 1.0
            }

            // Variant 2: numerically-stable softmax expanded into
            // divide / exp / subtract / reduce_max / multiply chain.
            if softmaxRootIdx == nil {
                if let (qk, smRoot, sawMask, sc, internalIdx) = walkExpandedSoftmax(op.operands[0]) {
                    qkMatmulDef = qk
                    softmaxRootIdx = smRoot
                    masked = sawMask
                    extractedScale = sc
                    extraInternalIndices = internalIdx
                }
            }

            guard let smIdx = softmaxRootIdx, let qk = qkMatmulDef else { continue }

            // Found attention pattern! First 3 entries are always [qk, softmaxRoot, finalMatmul],
            // followed by all internal softmax/scale/mask op indices so AttentionFusionPass
            // can accurately verify that no intermediate is consumed outside the pattern.
            let operationIndices = [qk.index, smIdx, index] + extraInternalIndices

            // Extract configuration from shapes
            var metadata = PatternMetadata()
            // Record whether a causal mask sits inside the softmax — a fused
            // attention kernel MUST apply it; dropping it silently miscomputes.
            metadata.causalMask = masked
            metadata.scale = extractedScale
            if let qShape = shapes[qk.op.operands[0]] {
                if qShape.count >= 3 {
                    metadata.numHeads = qShape[qShape.count - 3]
                    metadata.headDim = qShape[qShape.count - 1]
                }
            }

            patterns.append(DetectedPattern(
                type: .attention,
                operationIndices: operationIndices,
                rootIndex: index,
                metadata: metadata
            ))
        }

        return patterns
    }

    /// Detects normalization patterns (LayerNorm, RMSNorm).
    private func detectNormPatterns(_ function: HLOFunction, definingOps: [TensorID: (op: HLOOperation, index: Int)], shapes: [TensorID: [Int]]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []

        for (index, op) in function.operations.enumerated() {
            // Check for custom_call layer_norm or rms_norm
            if op.kind == .customCall {
                if let target = op.attributes.callTargetName {
                    if target.contains("layer_norm") {
                        var metadata = PatternMetadata()
                        metadata.epsilon = op.attributes.epsilon ?? 1e-5
                        if let shape = shapes[op.operands[0]] {
                            metadata.hiddenDim = shape.last
                        }
                        patterns.append(DetectedPattern(
                            type: .layerNorm,
                            operationIndices: [index],
                            rootIndex: index,
                            metadata: metadata
                        ))
                    } else if target.contains("rms_norm") {
                        var metadata = PatternMetadata()
                        metadata.epsilon = op.attributes.epsilon ?? 1e-5
                        if let shape = shapes[op.operands[0]] {
                            metadata.hiddenDim = shape.last
                        }
                        patterns.append(DetectedPattern(
                            type: .rmsNorm,
                            operationIndices: [index],
                            rootIndex: index,
                            metadata: metadata
                        ))
                    }
                }
            }

            // Detect expanded normalization patterns. The core shape is
            //   normalize = multiply(X, broadcast(rsqrt(<variance-chain>)))
            // where the variance chain eventually contains a reduce(...).
            // If X is `subtract(input, broadcast(reduce(input)))` we have
            // LayerNorm; otherwise we have RMSNorm.
            //
            // The optional affine tail
            //   scaled    = multiply(normalize, gamma_bc)
            //   result    = add(scaled, beta_bc)
            // is walked forward by use-finding so the fusion pass sees the
            // full chain — `firstOp.operands[0]` is the input X (set by
            // pointing at the `subtract`/`multiply` op that consumes it),
            // the affine operands carry gamma + beta.
            // Detect expanded normalization patterns. Two canonical forms:
            //   1. `multiply(X, broadcast(rsqrt(<variance-chain>)))` (JAX / MLX)
            //   2. `divide(X, broadcast(sqrt(<variance-chain>)))`   (Tlaloc / PyTorch)
            // where the variance chain eventually contains a reduce(...).
            // If X is `subtract(input, broadcast(reduce(input)))` we have
            // LayerNorm; otherwise we have RMSNorm.
            if (op.kind == .multiply || op.kind == .divide), op.operands.count == 2 {
                let isDivideSqrt = (op.kind == .divide)
                // Resolves a tensor through optional broadcast (and multiply
                // for JAX gamma-folding) to its rsqrt/sqrt definer.
                func rsqrtThrough(_ tid: TensorID) -> (op: HLOOperation, index: Int)? {
                    var stack: [(TensorID, Int)] = [(tid, 0)]
                    while let (cur, hops) = stack.popLast() {
                        if hops > 4 { continue }
                        guard let def = definingOps[cur] else { continue }
                        if isDivideSqrt {
                            if def.op.kind == .sqrt { return def }
                        } else {
                            if def.op.kind == .rsqrt { return def }
                        }
                        if def.op.kind == .broadcastInDim, !def.op.operands.isEmpty {
                            stack.append((def.op.operands[0], hops + 1))
                        } else if !isDivideSqrt && def.op.kind == .multiply {
                            for o in def.op.operands { stack.append((o, hops + 1)) }
                        }
                    }
                    return nil
                }

                // Walks back from the rsqrt's input through add/divide/
                // multiply/broadcast looking for a reduce — confirms this
                // really is a normalization (not just an arbitrary rsqrt).
                func reachesReduce(from tid: TensorID) -> Bool {
                    var stack = [tid]
                    var visited = Set<TensorID>()
                    var hops = 0
                    while let cur = stack.popLast(), hops < 12 {
                        if !visited.insert(cur).inserted { continue }
                        hops += 1
                        guard let def = definingOps[cur] else { continue }
                        if def.op.kind == .reduce { return true }
                        // Walk through arithmetic that's typical inside the
                        // variance computation.
                        switch def.op.kind {
                        case .add, .subtract, .multiply, .divide,
                             .broadcastInDim, .convert, .reshape,
                             .maximum, .minimum:
                            // maximum/minimum: JAX clamps variance to ≥0 via
                            // max(eps, E[x²]−E[x]²) before rsqrt.
                            stack.append(contentsOf: def.op.operands)
                        default:
                            break
                        }
                    }
                    return false
                }

                // Find which operand carries the rsqrt/sqrt; the other carries X.
                let xOperand: TensorID
                let scaleOperand: TensorID
                let rsqrtDef: (op: HLOOperation, index: Int)
                if let r = rsqrtThrough(op.operands[1]) {
                    xOperand = op.operands[0]
                    scaleOperand = op.operands[1]
                    rsqrtDef = r
                } else if !isDivideSqrt, let r = rsqrtThrough(op.operands[0]) {
                    xOperand = op.operands[1]
                    scaleOperand = op.operands[0]
                    rsqrtDef = r
                } else {
                    continue
                }
                if ProcessInfo.processInfo.environment["METALHLO_DEBUG_NORM_DETECT"] == "1" {
                    let rr = !rsqrtDef.op.operands.isEmpty && reachesReduce(from: rsqrtDef.op.operands[0])
                    let xk = definingOps[xOperand]?.op.kind
                    FileHandle.standardError.write("[norm-cand] mul=\(op.result) foundRsqrt=\(rsqrtDef.op.result) reachesReduce=\(rr) xKind=\(String(describing: xk))\n".data(using: .utf8)!)
                }

                // Skip the SCALE multiply `broadcast(rsqrt) * broadcast(gamma)`
                // (gamma fold): there X is a broadcast, not the centered value.
                // The real normalize multiply has X = subtract(input, mean) for
                // LayerNorm, or the input directly for RMSNorm — never a bare
                // broadcast. Matching the scale multiply would treat gamma as
                // the input and double-apply rsqrt.
                if definingOps[xOperand]?.op.kind == .broadcastInDim { continue }

                // Confirm the rsqrt is normalization-shaped (variance chain
                // eventually hits a reduce). Without this, any
                // `multiply(_, rsqrt(_))` would be miscategorised.
                guard !rsqrtDef.op.operands.isEmpty,
                      reachesReduce(from: rsqrtDef.op.operands[0]) else { continue }

                // LayerNorm: X = subtract(input, mean_bc). The kernel input is
                // the subtract's first operand. (RMSNorm has no subtract; skip
                // here — the fused LayerNorm kernel needs the affine tail.)
                guard let xDef = definingOps[xOperand],
                      xDef.op.kind == .subtract, xDef.op.operands.count == 2 else { continue }
                let inputTensor = xDef.op.operands[0]
                guard let inShape = shapes[inputTensor], inShape.count >= 1 else { continue }
                let lastAxis = inShape.count - 1

                // Confirm that BOTH the mean reduce (feeding subtract[1]) and the
                // variance reduce (feeding rsqrt) reduce strictly over the last axis
                // (distinguishes LayerNorm from BatchNorm [0,1,2] or non-last-axis norm).
                func reachesLastAxisReduce(from tid: TensorID) -> Bool {
                    var stack = [tid]
                    var visited = Set<TensorID>()
                    var hops = 0
                    var sawReduce = false
                    while let cur = stack.popLast(), hops < 14 {
                        if !visited.insert(cur).inserted { continue }
                        hops += 1
                        guard let def = definingOps[cur] else { continue }
                        if def.op.kind == .reduce {
                            guard def.op.attributes.dimensions == [lastAxis] else { return false }
                            sawReduce = true
                            continue
                        }
                        switch def.op.kind {
                        case .add, .subtract, .multiply, .divide,
                             .broadcastInDim, .convert, .reshape,
                             .maximum, .minimum:
                            stack.append(contentsOf: def.op.operands)
                        default:
                            break
                        }
                    }
                    return sawReduce
                }
                guard reachesLastAxisReduce(from: xDef.op.operands[1]),
                      reachesLastAxisReduce(from: rsqrtDef.op.operands[0]) else { continue }

                // Extract actual epsilon constant from `add(var, eps)` / `maximum(var, eps)`
                // feeding rsqrt instead of hardcoding 1e-5.
                func extractScalarConst(_ tid: TensorID) -> Double? {
                    var cur = tid
                    for _ in 0..<4 {
                        guard let def = definingOps[cur] else { return nil }
                        if def.op.kind == .constant, let cv = def.op.attributes.constantValue {
                            switch cv {
                            case .scalar(let v), .splat(let v, _): return v
                            case .dense(let vs, _) where vs.count == 1: return vs[0]
                            default: return nil
                            }
                        }
                        if (def.op.kind == .broadcastInDim || def.op.kind == .reshape),
                           let first = def.op.operands.first {
                            cur = first
                        } else {
                            return nil
                        }
                    }
                    return nil
                }
                var detectedEps: Double = 1e-5
                if let varEpsDef = definingOps[rsqrtDef.op.operands[0]],
                   (varEpsDef.op.kind == .add || varEpsDef.op.kind == .maximum),
                   varEpsDef.op.operands.count == 2 {
                    if let e = extractScalarConst(varEpsDef.op.operands[1]), e > 0, e < 1.0 {
                        detectedEps = e
                    } else if let e = extractScalarConst(varEpsDef.op.operands[0]), e > 0, e < 1.0 {
                        detectedEps = e
                    }
                }

                // Unwrap broadcast/reshape down to the underlying param tensor.
                func unwrap(_ tid: TensorID) -> TensorID {
                    var cur = tid; var hops = 0
                    while hops < 5, let d = definingOps[cur],
                          d.op.kind == .broadcastInDim || d.op.kind == .reshape,
                          !d.op.operands.isEmpty {
                        cur = d.op.operands[0]; hops += 1
                    }
                    return cur
                }

                // Pattern A (JAX gamma-folded):
                //   normalize = multiply(centered, multiply(bc(rsqrt), bc(gamma)))
                //   root      = add(normalize, bc(beta))
                // Pattern B (standard unfused):
                //   normalize = multiply(centered, bc(rsqrt))
                //   scaled    = multiply(normalize, bc(gamma))
                //   root      = add(scaled, bc(beta))
                var gammaTensor: TensorID?
                var affineInputResult = op.result
                var searchStartIdx = index
                if let sd = definingOps[scaleOperand], sd.op.kind == .multiply,
                   sd.op.operands.count == 2 {
                    let a = sd.op.operands[0], b = sd.op.operands[1]
                    if rsqrtThrough(a) != nil { gammaTensor = unwrap(b) }
                    else if rsqrtThrough(b) != nil { gammaTensor = unwrap(a) }
                } else {
                    // Pattern B: look for consumer `scaled = multiply(op.result, bc(gamma))`
                    for (i, c) in function.operations.enumerated()
                    where i > index && c.kind == .multiply && c.operands.count == 2 && c.operands.contains(op.result) {
                        for o in c.operands where o != op.result {
                            gammaTensor = unwrap(o)
                            break
                        }
                        affineInputResult = c.result
                        searchStartIdx = i
                        break
                    }
                }

                // Affine tail: add(affineInputResult, broadcast(beta)) → beta + root.
                var rootIdx = searchStartIdx
                var betaTensor: TensorID?
                for (i, c) in function.operations.enumerated()
                where i > searchStartIdx && c.kind == .add && c.operands.contains(affineInputResult) {
                    rootIdx = i
                    for o in c.operands where o != affineInputResult { betaTensor = unwrap(o); break }
                    break
                }
                guard let gammaTensor, let betaTensor else { continue }

                // Shape sanity: LayerNorm preserves shape (out == input) and
                // gamma/beta are 1-D [hiddenDim] matching the input's last dim.
                // Rejects mis-rooted / false-positive matches whose custom_call
                // would claim a wrong result shape (→ invalid dispatch / crash).
                let rootShape = shapes[function.operations[rootIdx].result]
                let gShape = shapes[gammaTensor]
                let bShape = shapes[betaTensor]
                guard let rootShape, rootShape == inShape,
                      let hidden = inShape.last,
                      gShape?.reduce(1, *) == hidden, bShape?.reduce(1, *) == hidden
                else { continue }

                var metadata = PatternMetadata()
                metadata.epsilon = Float(detectedEps)
                metadata.inputTensor = inputTensor
                metadata.gammaTensor = gammaTensor
                metadata.betaTensor = betaTensor
                metadata.outputTensor = function.operations[rootIdx].result
                metadata.hiddenDim = hidden

                // operationIndices empty on purpose: NormFusionPass only
                // REPLACES the root (betaAdd) with the fused custom_call.
                // We do NOT remove the layernorm's intermediate ops — in a
                // training step the mean/rstd/centered values are live into the
                // BACKWARD pass. final-dce then removes whichever forward ops
                // became dead (used only by the now-replaced root), which is
                // correct regardless of backward liveness.
                patterns.append(DetectedPattern(
                    type: .layerNorm,
                    operationIndices: [rootIdx],
                    rootIndex: rootIdx,
                    metadata: metadata
                ))
            }
        }

        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_NORM_DETECT"] == "1" {
            let nMul = function.operations.filter { $0.kind == .multiply }.count
            let nRsqrt = function.operations.filter { $0.kind == .rsqrt }.count
            FileHandle.standardError.write("[norm-detect] fn=\(function.name) ops=\(function.operations.count) multiplies=\(nMul) rsqrts=\(nRsqrt) → layerNorm/rmsNorm patterns=\(patterns.count)\n".data(using: .utf8)!)
        }
        return patterns
    }

    /// Detects the BatchNorm-training apply chain JAX emits for `nn.BatchNorm`.
    ///
    /// JAX produces this canonical structure (NHWC, channel = last axis):
    ///   mean_1d   = reduce(input, axes=[0,1,2]) / N
    ///   var_1d    = max(0, reduce(input², axes=[0,1,2]) / N - mean²)
    ///   mean_bc   = broadcast(reshape(mean_1d, [1,1,1,C]))
    ///   centered  = input - mean_bc
    ///   var_eps   = reshape(var_1d, [1,1,1,C]) + eps
    ///   rsqrt_val = rsqrt(var_eps)
    ///   scale     = rsqrt_val * reshape(gamma, [1,1,1,C])
    ///   scale_bc  = broadcast(scale)
    ///   scaled    = centered * scale_bc            ← detected as the "root multiply"
    ///   beta_bc   = broadcast(reshape(beta, [1,1,1,C]))
    ///   result    = scaled + beta_bc               ← the pattern's rootIndex
    ///
    /// Distinguishes from LayerNorm by:
    ///   - The reduce(input) has multiple axes (e.g. [0,1,2]) producing a 1D
    ///     channel tensor, not a single trailing-axis reduce.
    ///   - Gamma is folded into rsqrt *before* the broadcast (not after).
    ///
    /// The mean / variance / reduce ops upstream are intentionally NOT included
    /// in `operationIndices`. They have external uses (the running-stats
    /// update consumes them too) so leaving them out keeps the existing
    /// dead-op elimination from accidentally removing them — and the fused
    /// custom_call takes the small precomputed mean / variance as inputs.
    private func detectBatchNormPatterns(
        _ function: HLOFunction,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        shapes: [TensorID: [Int]]
    ) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []

        // Walks broadcast → multiply(rsqrt, reshape(gamma_1d)) to extract
        // (rsqrt def, gamma source 1D tensor). Returns nil if the chain
        // doesn't match.
        func parseScaleSide(_ tid: TensorID) -> (rsqrtIdx: Int, rsqrtDef: HLOOperation, gammaSrc: TensorID, scaleBcIdx: Int, scaleMulIdx: Int, gammaReshapeIdx: Int)? {
            guard let bcDef = definingOps[tid], bcDef.op.kind == .broadcastInDim,
                  !bcDef.op.operands.isEmpty else { return nil }
            guard let mulDef = definingOps[bcDef.op.operands[0]], mulDef.op.kind == .multiply,
                  mulDef.op.operands.count == 2 else { return nil }
            // One operand is rsqrt(...) (or broadcast of it for size-1), the
            // other is reshape(gamma_1d, [1,1,...,C]).
            for (rsqrtSlot, gammaSlot) in [(0, 1), (1, 0)] {
                guard let rDef = definingOps[mulDef.op.operands[rsqrtSlot]],
                      rDef.op.kind == .rsqrt else { continue }
                guard let gDef = definingOps[mulDef.op.operands[gammaSlot]],
                      gDef.op.kind == .reshape, !gDef.op.operands.isEmpty else { continue }
                let gammaSrc = gDef.op.operands[0]
                if let gshape = shapes[gammaSrc], gshape.count == 1 {
                    return (rDef.index, rDef.op, gammaSrc, bcDef.index, mulDef.index, gDef.index)
                }
            }
            return nil
        }

        // Walks broadcast → reshape(small_1d) to extract the small tensor id.
        func parseSmallBroadcast(_ tid: TensorID) -> (bcIdx: Int, reshapeIdx: Int, src: TensorID)? {
            guard let bcDef = definingOps[tid], bcDef.op.kind == .broadcastInDim,
                  !bcDef.op.operands.isEmpty else { return nil }
            guard let rsDef = definingOps[bcDef.op.operands[0]], rsDef.op.kind == .reshape,
                  !rsDef.op.operands.isEmpty else { return nil }
            return (bcDef.index, rsDef.index, rsDef.op.operands[0])
        }

        // Walks an rsqrt's input back to the 1D variance tensor (the operand
        // of the reshape that feeds the var+eps add). Also returns eps.
        func parseVarianceSide(_ rsqrtInput: TensorID) -> (varianceSrc: TensorID, varReshapeIdx: Int, varEpsAddIdx: Int, eps: Float)? {
            guard let addDef = definingOps[rsqrtInput], addDef.op.kind == .add,
                  addDef.op.operands.count == 2 else { return nil }
            // One operand is reshape(variance_1d, [1,1,...,1,C]); the other is
            // broadcast(epsilon-shaped scalar). Try both orderings.
            for (varSlot, epsSlot) in [(0, 1), (1, 0)] {
                guard let rsDef = definingOps[addDef.op.operands[varSlot]], rsDef.op.kind == .reshape,
                      !rsDef.op.operands.isEmpty else { continue }
                let varianceSrc = rsDef.op.operands[0]
                guard let vshape = shapes[varianceSrc], vshape.count == 1 else { continue }
                // Resolve eps if we can — it's a broadcast(constant). Default
                // to 1e-5 if the chain is shaped slightly differently.
                var eps: Float = 1e-5
                if let epsBcDef = definingOps[addDef.op.operands[epsSlot]],
                   epsBcDef.op.kind == .broadcastInDim,
                   !epsBcDef.op.operands.isEmpty,
                   let epsConstDef = definingOps[epsBcDef.op.operands[0]],
                   epsConstDef.op.kind == .constant,
                   let cv = epsConstDef.op.attributes.constantValue {
                    switch cv {
                    case .scalar(let d): eps = Float(d)
                    case .splat(let d, _): eps = Float(d)
                    case .dense(let arr, _): if let first = arr.first { eps = Float(first) }
                    case .hexBytes: break  // skip: would require decoding raw bytes
                    }
                }
                return (varianceSrc, rsDef.index, addDef.index, eps)
            }
            return nil
        }

        // Verifies that the 1D mean tensor really came from a reduce over
        // multiple axes (batch + spatial — that's the BN signature, distinct
        // from LayerNorm's last-axis-only reduce).
        func meanFromMultiAxisReduce(_ meanSrc: TensorID, inputRank: Int) -> Bool {
            guard let dDef = definingOps[meanSrc], dDef.op.kind == .divide,
                  !dDef.op.operands.isEmpty else { return false }
            guard let rDef = definingOps[dDef.op.operands[0]], rDef.op.kind == .reduce else {
                return false
            }
            let axes = rDef.op.attributes.dimensions ?? []
            // BN's reduce collapses all-but-feature, so for a 4D input we
            // expect 3 reduction axes. RMS / LN reduce only over the last.
            return axes.count >= 2 && axes.count == inputRank - 1
        }

        for (rootMulIdx, op) in function.operations.enumerated() {
            guard op.kind == .multiply, op.operands.count == 2 else { continue }
            guard let inputShape = shapes[op.result], inputShape.count >= 3 else { continue }

            // Try both operand orderings — which one carries the scale path
            // (broadcast→multiply(rsqrt,reshape(gamma))) depends on JAX's
            // canonicalisation pass, which isn't stable across releases.
            var matched: (scale: (rsqrtIdx: Int, rsqrtDef: HLOOperation, gammaSrc: TensorID, scaleBcIdx: Int, scaleMulIdx: Int, gammaReshapeIdx: Int), centeredIdx: Int, centeredSubIdx: Int, mean: (bcIdx: Int, reshapeIdx: Int, src: TensorID), inputX: TensorID)?
            for (centeredSlot, scaleSlot) in [(0, 1), (1, 0)] {
                guard let scale = parseScaleSide(op.operands[scaleSlot]) else { continue }
                guard let subDef = definingOps[op.operands[centeredSlot]], subDef.op.kind == .subtract,
                      subDef.op.operands.count == 2 else { continue }
                let inputX = subDef.op.operands[0]
                guard let mean = parseSmallBroadcast(subDef.op.operands[1]) else { continue }
                // Confirm the 1D mean came from a multi-axis reduce — this is
                // the test that says "BN, not LN".
                guard meanFromMultiAxisReduce(mean.src, inputRank: inputShape.count) else { continue }
                matched = (scale, subDef.index, subDef.index, mean, inputX)
                break
            }
            guard let m = matched else { continue }

            // Pull eps + variance source through the rsqrt chain.
            guard !m.scale.rsqrtDef.operands.isEmpty,
                  let vinfo = parseVarianceSide(m.scale.rsqrtDef.operands[0]) else { continue }

            // Find the trailing `add(scaled, broadcast(reshape(beta)))`. JAX
            // emits this as the next consumer of the multiply result.
            var betaInfo: (addIdx: Int, betaBcIdx: Int, betaReshapeIdx: Int, betaSrc: TensorID)?
            for (i, candidate) in function.operations.enumerated() where i > rootMulIdx {
                guard candidate.kind == .add, candidate.operands.contains(op.result) else { continue }
                let other = candidate.operands.first(where: { $0 != op.result }) ?? op.result
                guard let bc = parseSmallBroadcast(other) else { break }
                betaInfo = (i, bc.bcIdx, bc.reshapeIdx, bc.src)
                break
            }
            guard let beta = betaInfo else { continue }

            // Build the index set. We do NOT include the upstream reduce /
            // divide / max chain that produces mean_1d and variance_1d — those
            // are also consumed by the running-stats update and must stick
            // around. The pass removes everything in `operationIndices` (when
            // unreferenced externally) and replaces `rootIndex` with the
            // fused custom_call.
            let chainIndices: [Int] = [
                m.centeredSubIdx,
                m.mean.bcIdx, m.mean.reshapeIdx,
                m.scale.gammaReshapeIdx, m.scale.scaleMulIdx, m.scale.scaleBcIdx,
                vinfo.varReshapeIdx, vinfo.varEpsAddIdx, m.scale.rsqrtIdx,
                rootMulIdx,
                beta.betaReshapeIdx, beta.betaBcIdx, beta.addIdx,
            ]

            var metadata = PatternMetadata()
            metadata.epsilon = vinfo.eps
            metadata.hiddenDim = inputShape.last
            // Stash the operand tensor IDs by name in the activation field —
            // a small hack to thread them to the pass without expanding the
            // PatternMetadata API surface. The pass parses these out.
            // Format: "bn:input=<id>;gamma=<id>;beta=<id>;mean=<id>;variance=<id>"
            metadata.activation = "bn:input=\(m.inputX);gamma=\(m.scale.gammaSrc);beta=\(beta.betaSrc);mean=\(m.mean.src);variance=\(vinfo.varianceSrc)"

            patterns.append(DetectedPattern(
                type: .batchNorm,
                operationIndices: chainIndices,
                rootIndex: beta.addIdx,
                metadata: metadata
            ))
        }

        return patterns
    }

    /// Detects activation patterns (GELU, SiLU, etc.).
    private func detectActivationPatterns(_ function: HLOFunction, definingOps: [TensorID: (op: HLOOperation, index: Int)]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []

        for (index, op) in function.operations.enumerated() {
            // Check for custom_call activations
            if op.kind == .customCall {
                if let target = op.attributes.callTargetName {
                    if target.contains("gelu") {
                        var metadata = PatternMetadata()
                        metadata.activation = target.contains("approximate") ? "gelu_approximate" : "gelu_exact"
                        patterns.append(DetectedPattern(
                            type: .gelu,
                            operationIndices: [index],
                            rootIndex: index,
                            metadata: metadata
                        ))
                    } else if target.contains("silu") || target.contains("swish") {
                        patterns.append(DetectedPattern(
                            type: .silu,
                            operationIndices: [index],
                            rootIndex: index,
                            metadata: PatternMetadata(activation: "silu")
                        ))
                    }
                }
            }

            // Detect manual GELU pattern: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
            if op.kind == .multiply {
                if let geluMatch = detectFullGELUPattern(rootOp: op, rootIndex: index, definingOps: definingOps) {
                    patterns.append(geluMatch)
                }
            }

            // Detect SiLU: x * sigmoid(x)
            if op.kind == .multiply {
                if let sigmoidDef = definingOps[op.operands[1]],
                   sigmoidDef.op.kind == .logistic,
                   sigmoidDef.op.operands[0] == op.operands[0] {
                    patterns.append(DetectedPattern(
                        type: .silu,
                        operationIndices: [sigmoidDef.index, index],
                        rootIndex: index,
                        metadata: PatternMetadata(activation: "silu")
                    ))
                }
            }
        }

        return patterns
    }

    // MARK: - GELU Pattern Detection

    /// GELU constants with tolerance for floating-point comparison
    private static let geluHalf: Double = 0.5
    private static let geluSqrt2OverPi: Double = 0.7978845608028654  // sqrt(2/π)
    private static let geluCoefficient: Double = 0.044715
    private static let geluTolerance: Double = 0.01

    /// Detects the full GELU pattern: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    ///
    /// The pattern can appear in different forms depending on how the compiler arranges operations:
    /// - multiply(0.5, multiply(x, add(1, tanh(...))))
    /// - multiply(multiply(0.5, x), add(1, tanh(...)))
    /// - Other equivalent orderings
    private func detectFullGELUPattern(
        rootOp: HLOOperation,
        rootIndex: Int,
        definingOps: [TensorID: (op: HLOOperation, index: Int)]
    ) -> DetectedPattern? {
        guard rootOp.kind == .multiply else { return nil }

        var matchedIndices: Set<Int> = [rootIndex]

        // tanh-approx GELU is  c · x · (1 + tanh(poly(x)))  where c = 0.5, but
        // JAX/XLA group the multiplicative factors arbitrarily — nanoGPT emits
        // `x · (0.5 · (1 + tanh(…)))`, not the `0.5 · (x · (1 + tanh))` the old
        // matcher assumed. Be grouping-agnostic: flatten the product of the
        // root into its leaf factors, then classify them.
        var factors: [TensorID] = []
        func collectFactors(_ id: TensorID, depth: Int) {
            if depth < 16, let def = definingOps[id], def.op.kind == .multiply,
               def.op.operands.count == 2 {
                matchedIndices.insert(def.index)
                collectFactors(def.op.operands[0], depth: depth + 1)
                collectFactors(def.op.operands[1], depth: depth + 1)
            } else {
                factors.append(id)
            }
        }
        for operand in rootOp.operands { collectFactors(operand, depth: 0) }

        // Classify each leaf factor: a scalar constant (their product must be
        // 0.5), the `(1 + tanh(poly))` add, or the input x.
        var constProduct = 1.0
        var sawConst = false
        var tanhAddFactor: TensorID?
        var xCandidates: [TensorID] = []
        for f in factors {
            if let c = getConstantValue(f, definingOps: definingOps) {
                constProduct *= c
                sawConst = true
                if let d = definingOps[f] { matchedIndices.insert(d.index) }
            } else if tanhAddFactor == nil,
                      let d = definingOps[f], d.op.kind == .add,
                      isOnePlusTanh(d.op, definingOps: definingOps) {
                tanhAddFactor = f
            } else {
                xCandidates.append(f)
            }
        }

        guard sawConst, abs(constProduct - Self.geluHalf) < Self.geluTolerance,
              let tanhAdd = tanhAddFactor, definingOps[tanhAdd] != nil,
              xCandidates.count == 1, let x = xCandidates.first else {
            return nil
        }

        // Validate the (1 + tanh(poly)) factor and that its polynomial is in x.
        guard let addDef = definingOps[tanhAdd] else { return nil }
        matchedIndices.insert(addDef.index)
        guard let inputX = onePlusTanhInput(addDef.op, definingOps: definingOps,
                                            matchedIndices: &matchedIndices,
                                            candidateX: x),
              inputX == x else {
            return nil
        }

        return createGELUPattern(
            rootIndex: rootIndex,
            matchedIndices: matchedIndices,
            inputTensorID: x
        )
    }

    /// Cheap structural probe: is `addOp` of the form `1 + tanh(…)`? (No
    /// polynomial validation — that needs the resolved x, done later.)
    private func isOnePlusTanh(
        _ addOp: HLOOperation,
        definingOps: [TensorID: (op: HLOOperation, index: Int)]
    ) -> Bool {
        guard addOp.kind == .add, addOp.operands.count == 2 else { return false }
        for (i, operand) in addOp.operands.enumerated() {
            let other = addOp.operands[1 - i]
            if let c = getConstantValue(operand, definingOps: definingOps),
               abs(c - 1.0) < Self.geluTolerance,
               let tanhDef = definingOps[other], tanhDef.op.kind == .tanh {
                return true
            }
        }
        return false
    }

    private func onePlusTanhInput(
        _ addOp: HLOOperation,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>,
        candidateX: TensorID?
    ) -> TensorID? {
        guard addOp.kind == .add, addOp.operands.count == 2 else { return nil }
        for (i, operand) in addOp.operands.enumerated() {
            let other = addOp.operands[1 - i]
            guard let c = getConstantValue(operand, definingOps: definingOps),
                  abs(c - 1.0) < Self.geluTolerance else { continue }
            guard let tanhDef = definingOps[other], tanhDef.op.kind == .tanh else { continue }
            if let d = definingOps[operand] { matchedIndices.insert(d.index) }
            matchedIndices.insert(tanhDef.index)
            // The polynomial inside tanh anchors x. Pass candidateX when we
            // have one; otherwise let the polynomial detector discover it.
            return detectTanhPolynomialInput(
                tanhOp: tanhDef.op,
                definingOps: definingOps,
                matchedIndices: &matchedIndices,
                candidateX: candidateX ?? other
            )
        }
        return nil
    }

    /// Result of detecting x * (1 + tanh(...)) pattern
    private struct XTimesTanhResult {
        let inputX: TensorID
    }

    /// Detects the x * (1 + tanh(...)) portion of GELU
    private func detectXTimesTanhPlusOne(
        operand: TensorID,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>
    ) -> XTimesTanhResult? {
        guard let mulDef = definingOps[operand],
              mulDef.op.kind == .multiply else { return nil }

        matchedIndices.insert(mulDef.index)

        // Check both orderings: x * (1 + tanh) or (1 + tanh) * x
        for (i, subOperand) in mulDef.op.operands.enumerated() {
            let otherSubOperand = mulDef.op.operands[1 - i]

            // Check if subOperand is the (1 + tanh(...)) part
            if let addDef = definingOps[subOperand],
               addDef.op.kind == .add {
                matchedIndices.insert(addDef.index)

                // Check for add(1, tanh(...)) or add(tanh(...), 1)
                for (j, addOperand) in addDef.op.operands.enumerated() {
                    let otherAddOperand = addDef.op.operands[1 - j]

                    if let constVal = getConstantValue(addOperand, definingOps: definingOps),
                       abs(constVal - 1.0) < Self.geluTolerance {
                        // Mark constant
                        if let constDef = definingOps[addOperand] {
                            matchedIndices.insert(constDef.index)
                        }

                        // Other operand should be tanh(...)
                        if let tanhDef = definingOps[otherAddOperand],
                           tanhDef.op.kind == .tanh {
                            matchedIndices.insert(tanhDef.index)

                            // Validate tanh input has the polynomial structure
                            if let inputX = detectTanhPolynomialInput(
                                tanhOp: tanhDef.op,
                                definingOps: definingOps,
                                matchedIndices: &matchedIndices,
                                candidateX: otherSubOperand
                            ) {
                                // Verify x is consistent (otherSubOperand should be x or derived from same input)
                                return XTimesTanhResult(inputX: inputX)
                            }
                        }
                    }
                }
            }
        }

        return nil
    }

    /// Detects the polynomial input to tanh: sqrt(2/π) * (x + 0.044715 * x³)
    private func detectTanhPolynomialInput(
        tanhOp: HLOOperation,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>,
        candidateX: TensorID
    ) -> TensorID? {
        guard tanhOp.operands.count > 0,
              let tanhInputDef = definingOps[tanhOp.operands[0]] else { return nil }

        // tanh input should be multiply(sqrt(2/π), polynomial) or the polynomial directly
        if tanhInputDef.op.kind == .multiply {
            matchedIndices.insert(tanhInputDef.index)

            // Check for sqrt(2/π) constant
            for (i, operand) in tanhInputDef.op.operands.enumerated() {
                let otherOperand = tanhInputDef.op.operands[1 - i]

                if let constVal = getConstantValue(operand, definingOps: definingOps),
                   abs(constVal - Self.geluSqrt2OverPi) < Self.geluTolerance {
                    if let constDef = definingOps[operand] {
                        matchedIndices.insert(constDef.index)
                    }

                    // Other operand should be (x + 0.044715 * x³)
                    if let inputX = detectPolynomial(
                        operand: otherOperand,
                        definingOps: definingOps,
                        matchedIndices: &matchedIndices,
                        candidateX: candidateX
                    ) {
                        return inputX
                    }
                }
            }
        }

        // Fallback: maybe sqrt(2/π) is baked into other constants
        // Try to detect polynomial directly
        if let inputX = detectPolynomial(
            operand: tanhOp.operands[0],
            definingOps: definingOps,
            matchedIndices: &matchedIndices,
            candidateX: candidateX
        ) {
            return inputX
        }

        // Even more relaxed: just check for tanh with some computational chain
        // that involves the candidate x - this catches variants where constants are different
        if hasOperandInChain(tanhOp.operands[0], target: candidateX, definingOps: definingOps, maxDepth: 6) {
            return candidateX
        }

        return nil
    }

    /// Detects the polynomial: x + 0.044715 * x³
    private func detectPolynomial(
        operand: TensorID,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>,
        candidateX: TensorID
    ) -> TensorID? {
        guard let addDef = definingOps[operand],
              addDef.op.kind == .add else { return nil }

        matchedIndices.insert(addDef.index)

        // Look for x + (0.044715 * x³) pattern
        for (i, addOperand) in addDef.op.operands.enumerated() {
            let otherAddOperand = addDef.op.operands[1 - i]

            // Check if this operand is x (or matches candidateX)
            let isX = (addOperand == candidateX) ||
                      (!definingOps.keys.contains(addOperand))  // Input tensor

            if isX {
                // Other operand should be 0.044715 * x³
                if detectCubicTerm(
                    operand: otherAddOperand,
                    definingOps: definingOps,
                    matchedIndices: &matchedIndices,
                    candidateX: addOperand
                ) {
                    return addOperand
                }
            }
        }

        return nil
    }

    /// Detects the cubic term: 0.044715 * x³
    private func detectCubicTerm(
        operand: TensorID,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>,
        candidateX: TensorID
    ) -> Bool {
        guard let mulDef = definingOps[operand],
              mulDef.op.kind == .multiply else { return false }

        matchedIndices.insert(mulDef.index)

        for (i, mulOperand) in mulDef.op.operands.enumerated() {
            let otherMulOperand = mulDef.op.operands[1 - i]

            // Check for 0.044715 constant
            if let constVal = getConstantValue(mulOperand, definingOps: definingOps),
               abs(constVal - Self.geluCoefficient) < Self.geluTolerance {
                if let constDef = definingOps[mulOperand] {
                    matchedIndices.insert(constDef.index)
                }

                // Other operand should be x³ (power or multiply chain)
                if detectXCubed(
                    operand: otherMulOperand,
                    definingOps: definingOps,
                    matchedIndices: &matchedIndices,
                    candidateX: candidateX
                ) {
                    return true
                }
            }
        }

        return false
    }

    /// Detects x³ as either power(x, 3) or x * x * x
    private func detectXCubed(
        operand: TensorID,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        matchedIndices: inout Set<Int>,
        candidateX: TensorID
    ) -> Bool {
        // Check for power operation
        if let powerDef = definingOps[operand],
           powerDef.op.kind == .power {
            matchedIndices.insert(powerDef.index)

            // Check if exponent is 3
            if powerDef.op.operands.count >= 2,
               let expVal = getConstantValue(powerDef.op.operands[1], definingOps: definingOps),
               abs(expVal - 3.0) < Self.geluTolerance {
                if let expDef = definingOps[powerDef.op.operands[1]] {
                    matchedIndices.insert(expDef.index)
                }
                // Base should be x
                return powerDef.op.operands[0] == candidateX ||
                       hasOperandInChain(powerDef.op.operands[0], target: candidateX, definingOps: definingOps, maxDepth: 2)
            }
        }

        // Check for multiply chain: x * x * x or (x * x) * x
        if let mulDef = definingOps[operand],
           mulDef.op.kind == .multiply {
            matchedIndices.insert(mulDef.index)

            // Check for x * (x * x) pattern
            for (i, mulOperand) in mulDef.op.operands.enumerated() {
                let otherMulOperand = mulDef.op.operands[1 - i]

                let operandIsX = (mulOperand == candidateX) ||
                                 hasOperandInChain(mulOperand, target: candidateX, definingOps: definingOps, maxDepth: 1)

                if operandIsX {
                    // Other should be x * x
                    if let xSquaredDef = definingOps[otherMulOperand],
                       xSquaredDef.op.kind == .multiply {
                        matchedIndices.insert(xSquaredDef.index)

                        let op0IsX = xSquaredDef.op.operands[0] == candidateX ||
                                     hasOperandInChain(xSquaredDef.op.operands[0], target: candidateX, definingOps: definingOps, maxDepth: 1)
                        let op1IsX = xSquaredDef.op.operands[1] == candidateX ||
                                     hasOperandInChain(xSquaredDef.op.operands[1], target: candidateX, definingOps: definingOps, maxDepth: 1)

                        if op0IsX && op1IsX {
                            return true
                        }
                    }
                }
            }
        }

        // Direct x³ reference (operand is x and we're looking for cubic - fallback)
        return operand == candidateX

    }

    /// Checks if a target operand appears in the computation chain
    private func hasOperandInChain(
        _ operand: TensorID,
        target: TensorID,
        definingOps: [TensorID: (op: HLOOperation, index: Int)],
        maxDepth: Int
    ) -> Bool {
        if operand == target { return true }
        if maxDepth <= 0 { return false }

        guard let def = definingOps[operand] else { return false }

        for subOperand in def.op.operands {
            if hasOperandInChain(subOperand, target: target, definingOps: definingOps, maxDepth: maxDepth - 1) {
                return true
            }
        }

        return false
    }

    /// Extracts constant value from a tensor ID (handles both direct constants and constant ops)
    private func getConstantValue(_ tensorID: TensorID, definingOps: [TensorID: (op: HLOOperation, index: Int)], depth: Int = 0) -> Double? {
        guard depth < 8, let def = definingOps[tensorID] else { return nil }

        // JAX lowers a scalar literal then `broadcast_in_dim`s it to the
        // tensor shape before using it (e.g. the 0.5 / 1.0 / 0.7978… constants
        // in GELU). Walk through value-preserving shape ops to the underlying
        // constant so pattern detectors see the literal, not the broadcast.
        switch def.op.kind {
        case .broadcastInDim, .reshape, .convert:
            guard let src = def.op.operands.first else { return nil }
            return getConstantValue(src, definingOps: definingOps, depth: depth + 1)
        case .constant:
            break
        default:
            return nil
        }

        guard let constVal = def.op.attributes.constantValue else {
            return nil
        }

        switch constVal {
        case .scalar(let v):
            return v
        case .splat(let v, _):
            return v
        case .dense(let values, _):
            // For dense, return first value if it's a single-element tensor
            return values.first
        case .hexBytes:
            return nil
        }
    }

    /// Creates a GELU pattern from matched indices
    private func createGELUPattern(
        rootIndex: Int,
        matchedIndices: Set<Int>,
        inputTensorID: TensorID?
    ) -> DetectedPattern {
        var metadata = PatternMetadata()
        metadata.activation = "gelu_approximate"
        // Record the actual GELU input `x` (the value the tanh polynomial is
        // a function of). The fusion pass needs this to build fusedGelu(x);
        // without it, it falls back to a fragile "first matched op's operand"
        // heuristic that can pick an intermediate the pass then removes,
        // orphaning the operand into a mid-encode missingInput crash.
        metadata.inputTensor = inputTensorID

        return DetectedPattern(
            type: .gelu,
            operationIndices: matchedIndices.sorted(),
            rootIndex: rootIndex,
            metadata: metadata
        )
    }

    /// Detects exact, single-pass 2-layer FFN patterns:
    ///   `Y = act(X @ W1 [+ b1]) @ W2 [+ b2]`
    /// strictly gated to pure-forward 2D fp32 standard matmuls with small output
    /// dimension (`O <= 32`) where single-pass tiled execution has ZERO hidden-layer
    /// recomputation and eliminates all intermediate DRAM traffic.
    /// Wider FFNs (`O > 32`, e.g. Transformer 768->3072->768) are left untouched
    /// so `MatMulBiasActFusionPass` fuses each layer with MPP cooperative tensors.
    private func detectFFNPatterns(_ function: HLOFunction, definingOps: [TensorID: (op: HLOOperation, index: Int)], shapes: [TensorID: [Int]]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []
        var consumedIndices = Set<Int>()

        var useCount: [TensorID: Int] = [:]
        for op in function.operations {
            for operand in op.operands {
                useCount[operand, default: 0] += 1
            }
        }
        for retVal in function.returnValues {
            useCount[retVal, default: 0] += 1
        }

        func shapeOf(_ tid: TensorID) -> [Int]? {
            if let s = shapes[tid] { return s }
            if let d = definingOps[tid] { return d.op.resultType.shape }
            return function.inputs.first(where: { $0.name == tid })?.type.shape
        }

        func elemTypeOf(_ tid: TensorID) -> ElementType? {
            if let d = definingOps[tid] { return d.op.resultType.elementType }
            return function.inputs.first(where: { $0.name == tid })?.type.elementType
        }

        func isStandard2DFP32MatMul(_ op: HLOOperation) -> Bool {
            guard (op.kind == .dot || op.kind == .dotGeneral),
                  op.operands.count == 2,
                  op.resultType.elementType == .float32,
                  op.resultType.shape.count == 2,
                  elemTypeOf(op.operands[0]) == .float32,
                  elemTypeOf(op.operands[1]) == .float32 else { return false }
            if op.kind == .dotGeneral {
                if let dn = op.attributes.dotDimensionNumbers {
                    guard dn.lhsBatchingDimensions.isEmpty,
                          dn.rhsBatchingDimensions.isEmpty,
                          dn.lhsContractingDimensions == [1],
                          dn.rhsContractingDimensions == [0] else { return false }
                }
                guard !(op.attributes.lhsTranspose ?? false),
                      !(op.attributes.rhsTranspose ?? false) else { return false }
            }
            return true
        }

        func isZeroScalarOrSplat(_ tid: TensorID) -> Bool {
            var cur = tid
            for _ in 0..<3 {
                guard let def = definingOps[cur] else { return false }
                if def.op.kind == .constant, let cv = def.op.attributes.constantValue {
                    switch cv {
                    case .scalar(let v), .splat(let v, _): return v == 0.0
                    case .dense(let vs, _): return !vs.isEmpty && vs.allSatisfy { $0 == 0.0 }
                    default: return false
                    }
                }
                if (def.op.kind == .broadcastInDim || def.op.kind == .reshape),
                   let first = def.op.operands.first {
                    cur = first
                } else {
                    return false
                }
            }
            return false
        }

        func unwrap1DBias(_ bcastTID: TensorID, expectedCols: Int) -> (bias1D: TensorID, bcastIdx: Int)? {
            guard let bdef = definingOps[bcastTID],
                  bdef.op.kind == .broadcastInDim,
                  bdef.op.operands.count == 1,
                  bdef.op.attributes.dimensions == [1] else { return nil }
            let b1d = bdef.op.operands[0]
            guard shapeOf(b1d) == [expectedCols], elemTypeOf(b1d) == .float32 else { return nil }
            return (b1d, bdef.index)
        }

        for (downIdx, downOp) in function.operations.enumerated() {
            guard isStandard2DFP32MatMul(downOp), !consumedIndices.contains(downIdx) else { continue }
            let M = downOp.resultType.shape[0]
            let O = downOp.resultType.shape[1]
            // Single-pass zero-recomputation gate:
            // - O <= 32 ensures only 1 output column block (zero recomputation of H).
            // - M >= 512 ensures >= 16 threadgroups (BM=32) to saturate GPU cores;
            //   smaller batches run faster as two 2D-parallel fused MatMulBiasAct ops.
            guard M >= 512, O >= 1, O <= 32 else { continue }

            // Check optional trailing bias2 add: add(downOp, broadcast(b2))
            var rootIdx = downIdx
            var rootOp = downOp
            var bias2Tensor: TensorID? = nil
            var extraIndices: [Int] = []
            if useCount[downOp.result, default: 0] == 1,
               let addIdx = function.operations.firstIndex(where: { $0.operands.contains(downOp.result) }),
               addIdx > downIdx,
               !consumedIndices.contains(addIdx) {
                let addOp = function.operations[addIdx]
                if addOp.kind == .add, addOp.operands.count == 2 {
                    let other = addOp.operands[0] == downOp.result ? addOp.operands[1] : addOp.operands[0]
                    if let (b2, b2BcastIdx) = unwrap1DBias(other, expectedCols: O) {
                        rootIdx = addIdx
                        rootOp = addOp
                        bias2Tensor = b2
                        extraIndices.append(addIdx)
                        extraIndices.append(b2BcastIdx)
                    }
                }
            }

            // Activation immediately feeding downOp.operands[0] must be single-use.
            let actTID = downOp.operands[0]
            guard useCount[actTID, default: 0] == 1,
                  let actDef = definingOps[actTID],
                  !consumedIndices.contains(actDef.index) else { continue }

            var activationType: String? = nil
            var actInputTID: TensorID? = nil
            var actIndices: [Int] = [actDef.index]
            var expectedActInputUses = 1

            switch actDef.op.kind {
            case .maximum where actDef.op.operands.count == 2:
                if isZeroScalarOrSplat(actDef.op.operands[1]) {
                    activationType = "relu"
                    actInputTID = actDef.op.operands[0]
                } else if isZeroScalarOrSplat(actDef.op.operands[0]) {
                    activationType = "relu"
                    actInputTID = actDef.op.operands[1]
                }
            case .tanh where actDef.op.operands.count == 1:
                activationType = "tanh"
                actInputTID = actDef.op.operands[0]
            case .logistic where actDef.op.operands.count == 1:
                activationType = "sigmoid"
                actInputTID = actDef.op.operands[0]
            case .customCall where actDef.op.operands.count == 1:
                if let target = actDef.op.attributes.callTargetName {
                    if target.contains("gelu") { activationType = "gelu"; actInputTID = actDef.op.operands[0] }
                    else if target.contains("silu") { activationType = "silu"; actInputTID = actDef.op.operands[0] }
                    else if target.contains("relu") { activationType = "relu"; actInputTID = actDef.op.operands[0] }
                }
            case .multiply where actDef.op.operands.count == 2:
                let a = actDef.op.operands[0], b = actDef.op.operands[1]
                if let bDef = definingOps[b], bDef.op.kind == .logistic, bDef.op.operands.first == a,
                   useCount[b, default: 0] == 1 {
                    activationType = "silu"; actInputTID = a; actIndices.append(bDef.index); expectedActInputUses = 2
                } else if let aDef = definingOps[a], aDef.op.kind == .logistic, aDef.op.operands.first == b,
                          useCount[a, default: 0] == 1 {
                    activationType = "silu"; actInputTID = b; actIndices.append(aDef.index); expectedActInputUses = 2
                }
            default:
                break
            }

            guard let actName = activationType,
                  let preActTID = actInputTID,
                  useCount[preActTID, default: 0] == expectedActInputUses,
                  let preActDef = definingOps[preActTID] else { continue }

            // Peel optional bias1 add before upMatmul
            let upMatmulDef: (op: HLOOperation, index: Int)
            var bias1Tensor: TensorID? = nil
            var upBiasIndices: [Int] = []

            if isStandard2DFP32MatMul(preActDef.op) {
                upMatmulDef = preActDef
            } else if preActDef.op.kind == .add, preActDef.op.operands.count == 2 {
                let H = preActDef.op.resultType.shape.count == 2 ? preActDef.op.resultType.shape[1] : 0
                let pair: ((op: HLOOperation, index: Int), TensorID)? = {
                    if let d0 = definingOps[preActDef.op.operands[0]], isStandard2DFP32MatMul(d0.op) {
                        return (d0, preActDef.op.operands[1])
                    }
                    if let d1 = definingOps[preActDef.op.operands[1]], isStandard2DFP32MatMul(d1.op) {
                        return (d1, preActDef.op.operands[0])
                    }
                    return nil
                }()
                guard let (mmDef, otherBias) = pair,
                      useCount[mmDef.op.result, default: 0] == 1,
                      let (b1, b1BcastIdx) = unwrap1DBias(otherBias, expectedCols: H) else { continue }
                upMatmulDef = mmDef
                bias1Tensor = b1
                upBiasIndices = [preActDef.index, b1BcastIdx]
            } else {
                continue
            }

            guard !consumedIndices.contains(upMatmulDef.index) else { continue }

            // Check dimensions: X[M, K] @ W1[K, H] -> [M, H], [M, H] @ W2[H, O] -> [M, O]
            guard let xShape = shapeOf(upMatmulDef.op.operands[0]),
                  let w1Shape = shapeOf(upMatmulDef.op.operands[1]),
                  let w2Shape = shapeOf(downOp.operands[1]),
                  xShape.count == 2, w1Shape.count == 2, w2Shape.count == 2 else { continue }
            let K = xShape[1]
            let H = w1Shape[1]
            guard xShape[0] == M, w1Shape[0] == K, w2Shape[0] == H, w2Shape[1] == O else { continue }
            // Alignments for fast vectorized/MPP single-pass FFN kernel:
            guard K >= 16 && K % 16 == 0, H >= 32 && H % 32 == 0 else { continue }
            // M == 1 GEMV-FFN stages Hs[H] in threadgroup memory (cap at 16 KB -> H <= 4096).
            if M == 1 && H > 4096 { continue }

            var allIndices = [upMatmulDef.index] + upBiasIndices + actIndices + [downIdx] + extraIndices
            allIndices = Array(Set(allIndices)).sorted()
            if allIndices.contains(where: { consumedIndices.contains($0) }) { continue }

            // Pure-forward safety: no non-root matched op may be returned or consumed outside the pattern.
            let idxSet = Set(allIndices)
            let hasExternalIntermediateUse = allIndices.contains { idx in
                guard idx != rootIdx else { return false }
                let res = function.operations[idx].result
                if function.returnValues.contains(res) { return true }
                return function.operations.enumerated().contains { (i, other) in
                    !idxSet.contains(i) && other.operands.contains(res)
                }
            }
            if hasExternalIntermediateUse { continue }

            var metadata = PatternMetadata()
            metadata.hiddenDim = K
            metadata.activation = actName
            metadata.bias1Tensor = bias1Tensor
            metadata.bias2Tensor = bias2Tensor
            metadata.outputTensor = rootOp.result

            // operationIndices starts with [upMatmulIdx, actIdx, downIdx] so PassManager can
            // locate upMatmul and downMatmul cleanly.
            patterns.append(DetectedPattern(
                type: .ffn,
                operationIndices: [upMatmulDef.index, actDef.index, downIdx] + upBiasIndices + extraIndices,
                rootIndex: rootIdx,
                metadata: metadata
            ))
            for idx in allIndices { consumedIndices.insert(idx) }
        }

        return patterns
    }

    /// Detects matmul + 1D bias + optional activation patterns eligible for
    /// fused register-level epilogue execution (Metal 4 MPP cooperative tensor).
    private func detectMatMulBiasActPatterns(_ function: HLOFunction, definingOps: [TensorID: (op: HLOOperation, index: Int)]) -> [DetectedPattern] {
        var patterns: [DetectedPattern] = []
        var claimed = Set<Int>()

        // Build use count map: how many operations use each result
        var useCount: [TensorID: Int] = [:]
        for op in function.operations {
            for operand in op.operands {
                useCount[operand, default: 0] += 1
            }
        }
        for retVal in function.returnValues {
            useCount[retVal, default: 0] += 1
        }

        func isZeroScalarOrSplat(_ tid: TensorID) -> Bool {
            var cur = tid
            for _ in 0..<3 {
                guard let def = definingOps[cur] else { return false }
                if def.op.kind == .constant, let cv = def.op.attributes.constantValue {
                    switch cv {
                    case .scalar(let v), .splat(let v, _): return v == 0.0
                    case .dense(let vs, _): return !vs.isEmpty && vs.allSatisfy { $0 == 0.0 }
                    default: return false
                    }
                }
                if (def.op.kind == .broadcastInDim || def.op.kind == .reshape),
                   let first = def.op.operands.first {
                    cur = first
                } else {
                    return false
                }
            }
            return false
        }

        // Helper: check if `tid` is an eligible 2D fp32 matmul + 1D [N] bias add.
        // Returns (matmulIdx, addIdx, bias1D, biasBcastIdx?) if valid.
        func matchMatMulBias(_ addTID: TensorID, expectedAddUses: Int) -> (matmulIdx: Int, addIdx: Int, bias1D: TensorID, bcastIdx: Int?)? {
            guard let addDef = definingOps[addTID],
                  addDef.op.kind == .add,
                  addDef.op.operands.count == 2,
                  !claimed.contains(addDef.index) else { return nil }
            guard (useCount[addDef.op.result] ?? 0) == expectedAddUses else { return nil }

            // Either operand may be the matmul; the other is broadcast(bias_1d)
            let pair: ((op: HLOOperation, index: Int), TensorID)? = {
                if let d0 = definingOps[addDef.op.operands[0]],
                   (d0.op.kind == .dot || d0.op.kind == .dotGeneral) {
                    return (d0, addDef.op.operands[1])
                }
                if let d1 = definingOps[addDef.op.operands[1]],
                   (d1.op.kind == .dot || d1.op.kind == .dotGeneral) {
                    return (d1, addDef.op.operands[0])
                }
                return nil
            }()
            guard let (mmDef, otherOperand) = pair,
                  !claimed.contains(mmDef.index),
                  (useCount[mmDef.op.result] ?? 0) == 1 else { return nil }

            // Eligibility for fused MatMul + Bias + Activation:
            // 2D fp32 standard matmul (no batching, contracting [1]x[0], no transpose),
            // either M >= 32 (MPP cooperative tensor / small-N split-K) or M == 1 (GEMV + epilogue),
            // K >= 32 && K % 16 == 0.
            let mmOp = mmDef.op
            guard mmOp.operands.count == 2,
                  mmOp.resultType.elementType == .float32,
                  mmOp.resultType.shape.count == 2 else { return nil }
            let M = mmOp.resultType.shape[0]
            let N = mmOp.resultType.shape[1]
            guard (M >= 32 || M == 1), N >= 1 else { return nil }
            if mmOp.kind == .dotGeneral {
                if let dn = mmOp.attributes.dotDimensionNumbers {
                    guard dn.lhsBatchingDimensions.isEmpty,
                          dn.rhsBatchingDimensions.isEmpty,
                          dn.lhsContractingDimensions == [1],
                          dn.rhsContractingDimensions == [0] else { return nil }
                }
                guard !(mmOp.attributes.lhsTranspose ?? false),
                      !(mmOp.attributes.rhsTranspose ?? false) else { return nil }
            }
            // Look up LHS/RHS shapes to verify K % 16 == 0 && K >= 32
            func shapeOf(_ tid: TensorID) -> [Int]? {
                if let d = definingOps[tid] { return d.op.resultType.shape }
                return function.inputs.first(where: { $0.name == tid })?.type.shape
            }
            func elemTypeOf(_ tid: TensorID) -> ElementType? {
                if let d = definingOps[tid] { return d.op.resultType.elementType }
                return function.inputs.first(where: { $0.name == tid })?.type.elementType
            }
            guard let lhsShape = shapeOf(mmOp.operands[0]),
                  let rhsShape = shapeOf(mmOp.operands[1]),
                  lhsShape.count == 2, rhsShape.count == 2,
                  elemTypeOf(mmOp.operands[0]) == .float32,
                  elemTypeOf(mmOp.operands[1]) == .float32 else { return nil }
            let K = lhsShape[1]
            guard K == rhsShape[0], K >= 32, K % 16 == 0 else { return nil }

            // Unwrap bias: must be broadcast_in_dim(bias_1d[N], dims=[1]) -> [M, N]
            guard let bcastDef = definingOps[otherOperand],
                  bcastDef.op.kind == .broadcastInDim,
                  bcastDef.op.operands.count == 1,
                  bcastDef.op.attributes.dimensions == [1] else { return nil }
            let bias1D = bcastDef.op.operands[0]
            guard let biasShape = shapeOf(bias1D),
                  biasShape == [N],
                  elemTypeOf(bias1D) == .float32 else { return nil }

            return (mmDef.index, addDef.index, bias1D, bcastDef.index)
        }

        // Pass 1: Match MatMul + Bias + Activation (larger patterns first)
        for (index, op) in function.operations.enumerated() {
            guard !claimed.contains(index) else { continue }

            // Variant A: ReLU via maximum(add, 0) or maximum(0, add)
            if op.kind == .maximum, op.operands.count == 2 {
                let candidateAdd: TensorID?
                if isZeroScalarOrSplat(op.operands[1]) {
                    candidateAdd = op.operands[0]
                } else if isZeroScalarOrSplat(op.operands[0]) {
                    candidateAdd = op.operands[1]
                } else {
                    candidateAdd = nil
                }
                if let addTID = candidateAdd,
                   let m = matchMatMulBias(addTID, expectedAddUses: 1) {
                    var indices = [m.matmulIdx, m.addIdx, index]
                    if let bi = m.bcastIdx { indices.append(bi) }
                    var meta = PatternMetadata()
                    meta.activation = "relu"
                    meta.inputTensor = m.bias1D
                    meta.outputTensor = op.result
                    patterns.append(DetectedPattern(
                        type: .matmulBiasActivation,
                        operationIndices: indices.sorted(),
                        rootIndex: index,
                        metadata: meta
                    ))
                    for i in indices { claimed.insert(i) }
                    continue
                }
            }

            // Variant B: SiLU via multiply(x, logistic(x))
            if op.kind == .multiply, op.operands.count == 2 {
                let a = op.operands[0], b = op.operands[1]
                var siluInput: TensorID? = nil
                var sigIdx: Int? = nil
                if let bDef = definingOps[b], bDef.op.kind == .logistic, bDef.op.operands.first == a,
                   (useCount[b] ?? 0) == 1 {
                    siluInput = a; sigIdx = bDef.index
                } else if let aDef = definingOps[a], aDef.op.kind == .logistic, aDef.op.operands.first == b,
                          (useCount[a] ?? 0) == 1 {
                    siluInput = b; sigIdx = aDef.index
                }
                if let addTID = siluInput, let sIdx = sigIdx,
                   let m = matchMatMulBias(addTID, expectedAddUses: 2) {
                    var indices = [m.matmulIdx, m.addIdx, sIdx, index]
                    if let bi = m.bcastIdx { indices.append(bi) }
                    var meta = PatternMetadata()
                    meta.activation = "silu"
                    meta.inputTensor = m.bias1D
                    meta.outputTensor = op.result
                    patterns.append(DetectedPattern(
                        type: .matmulBiasActivation,
                        operationIndices: indices.sorted(),
                        rootIndex: index,
                        metadata: meta
                    ))
                    for i in indices { claimed.insert(i) }
                    continue
                }
            }

            // Variant C: tanh / logistic / customCall(gelu|relu|silu)
            var actName: String? = nil
            if op.kind == .tanh {
                actName = "tanh"
            } else if op.kind == .logistic {
                // Only fuse standalone sigmoid (not the half of a SiLU multiply)
                actName = "sigmoid"
            } else if op.kind == .customCall, let target = op.attributes.callTargetName {
                if target.contains("gelu") { actName = "gelu" }
                else if target.contains("silu") { actName = "silu" }
                else if target.contains("relu") { actName = "relu" }
            }
            if let actName, let firstOp = op.operands.first,
               let m = matchMatMulBias(firstOp, expectedAddUses: 1) {
                var indices = [m.matmulIdx, m.addIdx, index]
                if let bi = m.bcastIdx { indices.append(bi) }
                var meta = PatternMetadata()
                meta.activation = actName
                meta.inputTensor = m.bias1D
                meta.outputTensor = op.result
                patterns.append(DetectedPattern(
                    type: .matmulBiasActivation,
                    operationIndices: indices.sorted(),
                    rootIndex: index,
                    metadata: meta
                ))
                for i in indices { claimed.insert(i) }
                continue
            }
        }

        // Pass 2: Match MatMul + Bias (no activation — e.g. final linear projection)
        for (index, op) in function.operations.enumerated() {
            guard !claimed.contains(index), op.kind == .add else { continue }
            let uses = useCount[op.result] ?? 0
            guard uses >= 1 else { continue }
            if let m = matchMatMulBias(op.result, expectedAddUses: uses) {
                var indices = [m.matmulIdx, m.addIdx]
                if let bi = m.bcastIdx { indices.append(bi) }
                var meta = PatternMetadata()
                meta.activation = "none"
                meta.inputTensor = m.bias1D
                meta.outputTensor = op.result
                patterns.append(DetectedPattern(
                    type: .matmulBiasActivation,
                    operationIndices: indices.sorted(),
                    rootIndex: index,
                    metadata: meta
                ))
                for i in indices { claimed.insert(i) }
            }
        }

        return patterns
    }
}
