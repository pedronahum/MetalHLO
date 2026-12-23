// FusionPatterns.swift
// MetalHLOCore
//
// Pattern implementations for common fused operations.

import Foundation

// MARK: - Softmax Pattern

/// Detects softmax pattern: exp(x - max(x)) / sum(exp(x - max(x)))
///
/// The pattern looks for:
/// 1. reduce_max over an axis
/// 2. subtract (broadcast max)
/// 3. exp
/// 4. reduce_sum
/// 5. divide
public struct SoftmaxPattern: HLOPattern {
    public let name = "softmax"
    public let priority = 100  // High priority

    public init() {}

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // Softmax ends with divide
        guard op.kind == .divide else { return nil }

        // Numerator should be exp
        guard let expOp = definingOps[op.operands[0]]?.op,
              expOp.kind == .exponential else { return nil }

        // Denominator should be reduce (sum)
        guard let sumOp = definingOps[op.operands[1]]?.op,
              sumOp.kind == .reduce else { return nil }

        // Sum's input should be same exp
        guard sumOp.operands.first == expOp.result else { return nil }

        // Exp's input should be subtract
        guard let subOp = definingOps[expOp.operands[0]]?.op,
              subOp.kind == .subtract else { return nil }

        // Subtract's second operand should come from reduce_max (possibly via broadcast)
        let maxSource = subOp.operands[1]
        var maxOp: HLOOperation?
        var broadcastOp: HLOOperation?

        if let directMax = definingOps[maxSource]?.op {
            if directMax.kind == .reduce {
                maxOp = directMax
            } else if directMax.kind == .broadcastInDim {
                broadcastOp = directMax
                if let innerMax = definingOps[directMax.operands[0]]?.op,
                   innerMax.kind == .reduce {
                    maxOp = innerMax
                }
            }
        }

        guard maxOp != nil else { return nil }

        // Collect all matched operations
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []

        // Add operations in dependency order
        if let m = maxOp, let idx = definingOps[m.result]?.index {
            matchedOps.append(m)
            matchedIndices.append(idx)
        }
        if let b = broadcastOp, let idx = definingOps[b.result]?.index {
            matchedOps.append(b)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[subOp.result]?.index {
            matchedOps.append(subOp)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[expOp.result]?.index {
            matchedOps.append(expOp)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[sumOp.result]?.index {
            matchedOps.append(sumOp)
            matchedIndices.append(idx)
        }
        matchedOps.append(op)
        matchedIndices.append(index)

        // Extract axis from reduce_max
        let axis = maxOp?.attributes.dimensions?.first ?? -1

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: ["axis": .int(axis), "pattern": .string("softmax")],
            inputs: [subOp.operands[0]]  // The original input to softmax
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        let axis: Int
        if case .int(let a) = match.metadata["axis"] {
            axis = a
        } else {
            axis = -1
        }
        let input = match.inputs.first ?? match.operations.first!.operands[0]

        // Create custom_call for fused softmax
        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_softmax"
        attributes.backendConfig = "{\"axis\": \(axis)}"

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: [input],
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }
}

// MARK: - GELU Pattern

/// Detects GELU pattern: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
///
/// This is the approximate GELU formula. The exact pattern is complex,
/// so we look for key indicators: multiply, tanh, and specific constants.
public struct GELUPattern: HLOPattern {
    public let name = "gelu"
    public let priority = 90

    public init() {}

    /// Op kinds that are safe to descend into during GELU BFS.
    /// We must NOT cross matmul, reduce, gather, or other non-elementwise
    /// boundaries — otherwise the pattern absorbs preceding ops and the
    /// replacement custom_call drops them from the graph.
    private static let elementwiseKinds: Set<HLOOpKind> = [
        .tanh, .multiply, .add, .subtract, .negate,
        .power, .exponential, .sqrt, .constant, .broadcastInDim, .convert
    ]

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // GELU ends with multiply (0.5 * x * ...)
        guard op.kind == .multiply else { return nil }

        var visited: Set<String> = []
        var foundTanh = false
        var tanhOp: HLOOperation?
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []

        // BFS to find tanh — only descend into elementwise ops.
        var queue: [HLOOperation] = [op]
        while !queue.isEmpty {
            let curr = queue.removeFirst()
            if visited.contains(curr.result) { continue }
            visited.insert(curr.result)

            if curr.kind == .tanh {
                foundTanh = true
                tanhOp = curr
            }

            guard GELUPattern.elementwiseKinds.contains(curr.kind) else { continue }
            for operand in curr.operands {
                if let def = definingOps[operand]?.op {
                    queue.append(def)
                }
            }
        }

        guard foundTanh, let _ = tanhOp else { return nil }

        var hasHalfConstant = false
        var inputOperand: String?

        // Re-traverse to collect matched ops — same elementwise-only bound.
        visited.removeAll()
        queue = [op]
        while !queue.isEmpty {
            let curr = queue.removeFirst()
            if visited.contains(curr.result) { continue }
            visited.insert(curr.result)

            // Stop at non-elementwise boundaries (matmul, reduce, etc.).
            // Treat the boundary op's result as the GELU input — do NOT absorb it.
            guard GELUPattern.elementwiseKinds.contains(curr.kind) else {
                if inputOperand == nil { inputOperand = curr.result }
                continue
            }

            matchedOps.append(curr)
            if let idx = definingOps[curr.result]?.index {
                matchedIndices.append(idx)
            } else if curr.result == op.result {
                matchedIndices.append(index)
            }

            if curr.kind == .constant {
                if let constVal = curr.attributes.constantValue {
                    switch constVal {
                    case .scalar(let v) where abs(v - 0.5) < 0.01:
                        hasHalfConstant = true
                    case .splat(let v, _) where abs(v - 0.5) < 0.01:
                        hasHalfConstant = true
                    default:
                        break
                    }
                }
            }

            for operand in curr.operands {
                if let def = definingOps[operand]?.op {
                    queue.append(def)
                } else if inputOperand == nil {
                    inputOperand = operand
                }
            }
        }

        // Require tanh and 0.5 constant for GELU detection
        guard hasHalfConstant else { return nil }

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: ["pattern": .string("gelu")],
            inputs: inputOperand.map { [$0] } ?? []
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        let input = match.inputs.first ?? match.operations.first!.operands[0]

        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_gelu"

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: [input],
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }
}

// MARK: - LayerNorm Pattern

/// Detects LayerNorm pattern: (x - mean) / sqrt(variance + eps) * gamma + beta
///
/// Key operations:
/// 1. reduce (mean)
/// 2. subtract (center)
/// 3. multiply (squared)
/// 4. reduce (variance)
/// 5. add (eps)
/// 6. rsqrt or sqrt+divide
/// 7. multiply (normalize)
/// 8. multiply (scale by gamma)
/// 9. add (shift by beta)
public struct LayerNormPattern: HLOPattern {
    public let name = "layer_norm"
    public let priority = 95

    public init() {}

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // LayerNorm typically ends with add (beta) or multiply (gamma)
        guard op.kind == .add || op.kind == .multiply else { return nil }

        // Look for rsqrt or sqrt in the chain (variance normalization)
        var foundRsqrt = false
        var foundMeanReduce = false
        var visited: Set<String> = []
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []
        var axis: Int = -1

        var queue: [HLOOperation] = [op]
        while !queue.isEmpty {
            let curr = queue.removeFirst()
            if visited.contains(curr.result) { continue }
            visited.insert(curr.result)
            matchedOps.append(curr)
            if let idx = definingOps[curr.result]?.index {
                matchedIndices.append(idx)
            } else if curr.result == op.result {
                matchedIndices.append(index)
            }

            if curr.kind == .rsqrt || curr.kind == .sqrt {
                foundRsqrt = true
            }
            if curr.kind == .reduce {
                // Check if this could be mean or variance reduce
                if let dims = curr.attributes.dimensions {
                    axis = dims.first ?? -1
                    foundMeanReduce = true
                }
            }

            for operand in curr.operands {
                if let def = definingOps[operand]?.op {
                    queue.append(def)
                }
            }
        }

        // Require rsqrt and at least one reduce for LayerNorm
        guard foundRsqrt && foundMeanReduce else { return nil }

        // Build a set of internally-defined SSA values (results of matched ops).
        // An "external" operand is one whose def is NOT in this set.
        let internalResults = Set(matchedOps.map { $0.result })
        // For tensors that come through a matched broadcast_in_dim, the real
        // external source is the broadcast's operand. Build a result→source map.
        var sourceOfBroadcast: [String: String] = [:]
        for mop in matchedOps where mop.kind == .broadcastInDim && !mop.operands.isEmpty {
            sourceOfBroadcast[mop.result] = mop.operands[0]
        }
        func externalSource(_ name: String) -> String? {
            // Unwrap broadcast_in_dim to find the underlying external operand.
            let resolved = sourceOfBroadcast[name] ?? name
            if internalResults.contains(resolved) {
                return nil
            }
            return resolved
        }
        // Filter out scalar constants used for eps / hidden_size / zero / one.
        func isScalarConst(_ name: String) -> Bool {
            guard let def = definingOps[name]?.op else { return false }
            if def.kind != .constant { return false }
            return (def.resultType.shape.count) == 0
        }

        // x (input) — operand of a reduce op (the mean reduce). reduce.operands[0]
        // is the tensor being reduced; operand[1] is the init scalar.
        var xOperand: String?
        for mop in matchedOps where mop.kind == .reduce && !mop.operands.isEmpty {
            if let ext = externalSource(mop.operands[0]), !isScalarConst(ext) {
                xOperand = ext
                break
            }
        }

        // beta — external (or broadcast-from-external) operand of the root op
        // (final add). Its other operand should be internal (the scaled tensor).
        var betaOperand: String?
        if op.kind == .add {
            for operand in op.operands {
                if let ext = externalSource(operand), !isScalarConst(ext), ext != xOperand {
                    betaOperand = ext
                    break
                }
            }
        }

        // gamma — external operand of a multiply where exactly one operand is
        // external (excludes the squared-centered multiply, which has both
        // operands internal — and excludes any multiply by scalar constants).
        var gammaOperand: String?
        for mop in matchedOps where mop.kind == .multiply {
            var externalCount = 0
            var candidate: String?
            for operand in mop.operands {
                if let ext = externalSource(operand), !isScalarConst(ext) {
                    externalCount += 1
                    candidate = ext
                }
            }
            if externalCount == 1, let c = candidate, c != xOperand, c != betaOperand {
                gammaOperand = c
                break
            }
        }

        // Require all three for fusion. If any is missing, refuse the match —
        // the underlying ops will run as raw stablehlo via MPSGraph (correct,
        // just not fused). Previously, the pattern fired with only the input
        // operand and triggered "Invalid input count: expected 3, got 1" at
        // dispatch time.
        guard let x = xOperand, let gamma = gammaOperand, let beta = betaOperand else {
            return nil
        }

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: ["axis": .int(axis), "pattern": .string("layer_norm")],
            inputs: [x, gamma, beta]
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        let axis: Int
        if case .int(let a) = match.metadata["axis"] {
            axis = a
        } else {
            axis = -1
        }

        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_layer_norm"
        // Handler reads keys "axes" (int array) and "eps" (float); see
        // FusedLayerNormHandler.emit. Match those names exactly.
        attributes.backendConfig = "{\"axes\": [\(axis)], \"eps\": 1e-5}"

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: match.inputs,  // [x, gamma, beta]
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }
}

// MARK: - Attention Pattern

/// Detects scaled dot-product attention pattern:
/// softmax(Q @ K^T * scale + mask) @ V
///
/// The pattern looks for:
/// 1. dot_general (Weights @ V) - the final output
/// 2. softmax feeding into the weights
/// 3. optional scale multiply and mask add
/// 4. dot_general (Q @ K^T) - scores computation
public struct AttentionPattern: HLOPattern {
    public let name = "attention"
    public let priority = 110  // Higher than softmax (100) to check first

    public init() {}

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // Attention ends with dotGeneral (Weights @ V) with standard leading batching dims.
        guard op.kind == .dotGeneral else { return nil }
        if let dn = op.attributes.dotDimensionNumbers {
            guard dn.lhsBatchingDimensions == Array(0..<dn.lhsBatchingDimensions.count),
                  dn.rhsBatchingDimensions == Array(0..<dn.rhsBatchingDimensions.count) else {
                return nil
            }
        }

        // The LHS of final dot should come from softmax (divide op in our decomposed form)
        // or directly if softmax is already fused
        let weightsSource = op.operands[0]
        let vSource = op.operands[1]

        // Try to find softmax pattern feeding into weights
        // Softmax ends with divide: exp(x - max) / sum(exp(x - max))
        guard let softmaxEndOp = definingOps[weightsSource]?.op else { return nil }

        // Check if this is a divide (end of softmax) or already a fused softmax
        var softmaxInputSource: String?
        var softmaxOps: [HLOOperation] = []
        var softmaxIndices: [Int] = []

        if softmaxEndOp.kind == .divide {
            // Walk back through softmax pattern: divide <- exp, sum <- exp <- subtract <- max, input
            guard let expOp = definingOps[softmaxEndOp.operands[0]]?.op,
                  expOp.kind == .exponential else { return nil }

            guard let sumOp = definingOps[softmaxEndOp.operands[1]]?.op,
                  sumOp.kind == .reduce else { return nil }

            // Sum's input should be same exp
            guard sumOp.operands.first == expOp.result else { return nil }

            // Exp's input should be subtract (x - max)
            guard let subOp = definingOps[expOp.operands[0]]?.op,
                  subOp.kind == .subtract else { return nil }

            // Find the max operation (possibly via broadcast)
            let maxSource = subOp.operands[1]
            var maxOp: HLOOperation?
            var broadcastOp: HLOOperation?

            if let directMax = definingOps[maxSource]?.op {
                if directMax.kind == .reduce {
                    maxOp = directMax
                } else if directMax.kind == .broadcastInDim {
                    broadcastOp = directMax
                    if let innerMax = definingOps[directMax.operands[0]]?.op,
                       innerMax.kind == .reduce {
                        maxOp = innerMax
                    }
                }
            }

            guard maxOp != nil else { return nil }

            // Collect softmax operations
            if let m = maxOp, let idx = definingOps[m.result]?.index {
                softmaxOps.append(m)
                softmaxIndices.append(idx)
            }
            if let b = broadcastOp, let idx = definingOps[b.result]?.index {
                softmaxOps.append(b)
                softmaxIndices.append(idx)
            }
            if let idx = definingOps[subOp.result]?.index {
                softmaxOps.append(subOp)
                softmaxIndices.append(idx)
            }
            if let idx = definingOps[expOp.result]?.index {
                softmaxOps.append(expOp)
                softmaxIndices.append(idx)
            }
            if let idx = definingOps[sumOp.result]?.index {
                softmaxOps.append(sumOp)
                softmaxIndices.append(idx)
            }
            if let idx = definingOps[softmaxEndOp.result]?.index {
                softmaxOps.append(softmaxEndOp)
                softmaxIndices.append(idx)
            }

            // The input to softmax is the first operand of subtract
            softmaxInputSource = subOp.operands[0]
        } else {
            // Not a recognized softmax pattern
            return nil
        }

        guard let scoresSource = softmaxInputSource else { return nil }

        // Now look for scale multiply and optional mask add before softmax
        var scaleValue: Float = 1.0
        var hasMask = false
        var maskOperand: String?
        var preOps: [HLOOperation] = []
        var preIndices: [Int] = []
        var qkDotSource: String = scoresSource

        // Check if scores come from add (mask) or multiply (scale) or directly from dot
        if let scoresOp = definingOps[scoresSource]?.op {
            if scoresOp.kind == .add {
                // This might be mask addition: scores + mask
                // One operand should lead to Q@K*scale, other is mask
                let op0 = scoresOp.operands[0]
                let op1 = scoresOp.operands[1]

                // Try to find which one is the scale/dot chain
                var foundChain = false
                for (chainOp, otherOp) in [(op0, op1), (op1, op0)] {
                    if let chainDef = definingOps[chainOp]?.op {
                        if chainDef.kind == .multiply {
                            // This is the scale multiply
                            if let scaleConst = extractScaleConstant(chainDef, definingOps: definingOps) {
                                scaleValue = scaleConst
                            }
                            // The input to multiply should be Q@K
                            qkDotSource = findDotInput(chainDef, definingOps: definingOps)
                            if let idx = definingOps[chainDef.result]?.index {
                                preOps.append(chainDef)
                                preIndices.append(idx)
                            }
                            hasMask = true
                            maskOperand = otherOp
                            foundChain = true
                            break
                        } else if chainDef.kind == .dotGeneral {
                            // Direct Q@K without scale
                            qkDotSource = chainOp
                            hasMask = true
                            maskOperand = otherOp
                            foundChain = true
                            break
                        }
                    }
                }

                if foundChain {
                    if let idx = definingOps[scoresOp.result]?.index {
                        preOps.append(scoresOp)
                        preIndices.append(idx)
                    }
                }
            } else if scoresOp.kind == .multiply {
                // Scale multiply without mask
                if let scaleConst = extractScaleConstant(scoresOp, definingOps: definingOps) {
                    scaleValue = scaleConst
                }
                qkDotSource = findDotInput(scoresOp, definingOps: definingOps)
                if let idx = definingOps[scoresOp.result]?.index {
                    preOps.append(scoresOp)
                    preIndices.append(idx)
                }
            } else if scoresOp.kind == .dotGeneral {
                // Direct Q@K without scale or mask
                qkDotSource = scoresSource
            }
        }

        // Now find the Q @ K^T dot_general
        guard let qkDotOp = definingOps[qkDotSource]?.op,
              qkDotOp.kind == .dotGeneral else { return nil }

        let qOperand = qkDotOp.operands[0]  // Q
        let kRaw = qkDotOp.operands[1]      // K or K^T (may have explicit transpose)

        // Unwrap an explicit K transpose: MPSGraph scaledDotProductAttention takes K
        // in natural orientation [batch, heads, seq_k, head_dim] and handles K^T
        // internally. If the MLIR uses an explicit transpose before the dot, absorb
        // it into the pattern and pass the original K to the custom_call.
        // For square head_dim == seq_k shapes the transposed tensor has the same shape,
        // so this bug only manifests when head_dim ≠ seq_k (e.g. [4,16,256,64]).
        var kOperand = kRaw
        var kTransposeOp: HLOOperation? = nil
        if let kDef = definingOps[kRaw]?.op, kDef.kind == .transpose {
            kTransposeOp = kDef
            kOperand = kDef.operands[0]
        }

        // Verify V is external (not from within this pattern)
        // V should be the second operand of the final dot
        let vOperand = vSource

        // Build the complete list of matched operations
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []

        // Add Q@K dot
        if let idx = definingOps[qkDotOp.result]?.index {
            matchedOps.append(qkDotOp)
            matchedIndices.append(idx)
        }

        // Absorb K transpose (if present) — native SDPA handles K^T internally
        if let kt = kTransposeOp, let idx = definingOps[kt.result]?.index {
            matchedOps.append(kt)
            matchedIndices.append(idx)
        }

        // Add pre-softmax ops (scale, mask)
        matchedOps.append(contentsOf: preOps)
        matchedIndices.append(contentsOf: preIndices)

        // Add softmax ops
        matchedOps.append(contentsOf: softmaxOps)
        matchedIndices.append(contentsOf: softmaxIndices)

        // Add final Weights @ V dot
        matchedOps.append(op)
        matchedIndices.append(index)

        // Build inputs list: Q, K, V, [optional mask]
        var inputs = [qOperand, kOperand, vOperand]
        if hasMask, let mask = maskOperand {
            inputs.append(mask)
        }

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: [
                "scale": .float(scaleValue),
                "has_mask": .bool(hasMask),
                "is_causal": .bool(false),  // Would need more analysis to detect causal
                "pattern": .string("attention")
            ],
            inputs: inputs
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        // Extract configuration from metadata
        var scale: Float = 1.0
        var hasMask = false
        var isCausal = false

        if case .float(let s) = match.metadata["scale"] {
            scale = s
        }
        if case .bool(let m) = match.metadata["has_mask"] {
            hasMask = m
        }
        if case .bool(let c) = match.metadata["is_causal"] {
            isCausal = c
        }

        // Build backend config JSON
        let configDict: [String: Any] = [
            "scale": scale,
            "has_mask": hasMask,
            "is_causal": isCausal
        ]

        let configJSON: String
        if let data = try? JSONSerialization.data(withJSONObject: configDict, options: []),
           let str = String(data: data, encoding: .utf8) {
            configJSON = str
        } else {
            configJSON = "{\"scale\": \(scale), \"has_mask\": \(hasMask), \"is_causal\": \(isCausal)}"
        }

        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_scaled_dot_product_attention"
        attributes.backendConfig = configJSON

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: match.inputs,
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }

    // MARK: - Helper Methods

    /// Extract scale constant from a multiply operation
    private func extractScaleConstant(
        _ mulOp: HLOOperation,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> Float? {
        for operand in mulOp.operands {
            if let constOp = definingOps[operand]?.op,
               constOp.kind == .constant,
               let constVal = constOp.attributes.constantValue {
                switch constVal {
                case .scalar(let v):
                    return Float(v)
                case .splat(let v, _):
                    return Float(v)
                default:
                    break
                }
            }
        }
        return nil
    }

    /// Find the dot operation input from a multiply (skip the constant)
    private func findDotInput(
        _ mulOp: HLOOperation,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> String {
        for operand in mulOp.operands {
            if let def = definingOps[operand]?.op {
                if def.kind != .constant {
                    return operand
                }
            } else {
                // External operand - could be the dot result
                return operand
            }
        }
        return mulOp.operands[0]
    }
}

// MARK: - Depth Attention Pattern (Attention Residuals)

/// Detects the depth-wise attention pattern used in Attention Residuals (AttnRes).
///
/// Block AttnRes aggregates layer representations via learned attention:
///   h_l = Σ α(i→l) · v_i
/// where α = softmax(w_l · stacked_layers) is computed from a single learned
/// pseudo-query vector attending over all prior block outputs.
///
/// In HLO this decomposes to the same structure as standard SDPA but with:
/// - seqLenQ = 1 (single query vector per block boundary)
/// - seqLenKV ≤ 32 (number of preceding blocks, typically 4-16)
/// - numHeads = 1 (depth attention has no multi-head structure)
///
/// We match this with higher priority than AttentionPattern (120 > 110) so the
/// tiny depth case routes to our specialized kernel instead of FlashAttention.
///
/// The pattern is: dot_general(softmax(dot_general(query, keys) * scale), values)
/// where the Q·K^T output has a very small last dimension (≤ maxDepthDim).
public struct DepthAttentionPattern: HLOPattern {
    public let name = "depth_attention"
    public let priority = 120  // Higher than AttentionPattern (110)

    /// Maximum KV sequence length to classify as depth attention.
    /// Block AttnRes typically uses 4-16 blocks; 32 is a generous ceiling.
    public let maxDepthDim: Int

    public init(maxDepthDim: Int = 32) {
        self.maxDepthDim = maxDepthDim
    }

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // Depth attention ends with dot_general (weights @ values)
        guard op.kind == .dotGeneral else { return nil }

        let weightsSource = op.operands[0]
        let vSource = op.operands[1]

        // The weights must come from softmax (divide in decomposed form)
        guard let softmaxEndOp = definingOps[weightsSource]?.op,
              softmaxEndOp.kind == .divide else { return nil }

        // Walk back through softmax: divide ← exp, sum ← exp ← subtract ← max, input
        guard let expOp = definingOps[softmaxEndOp.operands[0]]?.op,
              expOp.kind == .exponential else { return nil }

        guard let sumOp = definingOps[softmaxEndOp.operands[1]]?.op,
              sumOp.kind == .reduce,
              sumOp.operands.first == expOp.result else { return nil }

        guard let subOp = definingOps[expOp.operands[0]]?.op,
              subOp.kind == .subtract else { return nil }

        // Find max op (possibly via broadcast)
        let maxSource = subOp.operands[1]
        var maxOp: HLOOperation?
        var broadcastOp: HLOOperation?

        if let directMax = definingOps[maxSource]?.op {
            if directMax.kind == .reduce {
                maxOp = directMax
            } else if directMax.kind == .broadcastInDim {
                broadcastOp = directMax
                if let innerMax = definingOps[directMax.operands[0]]?.op,
                   innerMax.kind == .reduce {
                    maxOp = innerMax
                }
            }
        }
        guard maxOp != nil else { return nil }

        // The softmax input is the first operand of subtract
        let softmaxInputSource = subOp.operands[0]

        // Walk pre-softmax: optional scale multiply, then Q·K^T dot
        var scaleValue: Float = 1.0
        var qkDotSource = softmaxInputSource
        var preOps: [HLOOperation] = []
        var preIndices: [Int] = []

        if let scoresOp = definingOps[softmaxInputSource]?.op {
            if scoresOp.kind == .multiply {
                if let scaleConst = extractScaleConstant(scoresOp, definingOps: definingOps) {
                    scaleValue = scaleConst
                }
                qkDotSource = findDotInput(scoresOp, definingOps: definingOps)
                if let idx = definingOps[scoresOp.result]?.index {
                    preOps.append(scoresOp)
                    preIndices.append(idx)
                }
            } else if scoresOp.kind == .dotGeneral {
                qkDotSource = softmaxInputSource
            }
        }

        // Find the Q·K^T dot_general
        guard let qkDotOp = definingOps[qkDotSource]?.op,
              qkDotOp.kind == .dotGeneral else { return nil }

        // --- Depth attention discriminator ---
        // Check that the scores (Q·K^T output) have a small last dimension.
        // This is the depth dimension (number of blocks). Standard sequence
        // attention has seqLen in the hundreds/thousands; depth attention ≤ 32.
        let scoresShape = qkDotOp.resultType.shape
        guard let lastDim = scoresShape.last,
              lastDim > 0 && lastDim <= maxDepthDim else {
            return nil  // Not depth attention — let AttentionPattern handle it
        }

        // Also verify the query dimension is small (single-vector or very few queries).
        // In depth attention, Q is a learned weight [1, hidden] or [hidden].
        // After the dot, scores shape is [..., 1, numBlocks] or [..., numBlocks].
        // We check that the second-to-last dim (if it exists) is ≤ maxDepthDim too.
        if scoresShape.count >= 2 {
            let queryDim = scoresShape[scoresShape.count - 2]
            if queryDim > maxDepthDim {
                return nil  // Query dimension too large — this is regular attention
            }
        }

        let qOperand = qkDotOp.operands[0]
        var kOperand = qkDotOp.operands[1]
        let vOperand = vSource

        // Absorb explicit K transpose if present
        var kTransposeOp: HLOOperation? = nil
        if let kDef = definingOps[kOperand]?.op, kDef.kind == .transpose {
            kTransposeOp = kDef
            kOperand = kDef.operands[0]
        }

        // Build matched operations list
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []

        // Q·K^T dot
        if let idx = definingOps[qkDotOp.result]?.index {
            matchedOps.append(qkDotOp)
            matchedIndices.append(idx)
        }

        // K transpose
        if let kt = kTransposeOp, let idx = definingOps[kt.result]?.index {
            matchedOps.append(kt)
            matchedIndices.append(idx)
        }

        // Pre-softmax ops (scale)
        matchedOps.append(contentsOf: preOps)
        matchedIndices.append(contentsOf: preIndices)

        // Softmax chain
        if let m = maxOp, let idx = definingOps[m.result]?.index {
            matchedOps.append(m)
            matchedIndices.append(idx)
        }
        if let b = broadcastOp, let idx = definingOps[b.result]?.index {
            matchedOps.append(b)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[subOp.result]?.index {
            matchedOps.append(subOp)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[expOp.result]?.index {
            matchedOps.append(expOp)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[sumOp.result]?.index {
            matchedOps.append(sumOp)
            matchedIndices.append(idx)
        }
        if let idx = definingOps[softmaxEndOp.result]?.index {
            matchedOps.append(softmaxEndOp)
            matchedIndices.append(idx)
        }

        // Final weights @ V dot
        matchedOps.append(op)
        matchedIndices.append(index)

        let inputs = [qOperand, kOperand, vOperand]

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: [
                "scale": .float(scaleValue),
                "depth_dim": .int(lastDim),
                "pattern": .string("depth_attention")
            ],
            inputs: inputs
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        var scale: Float = 1.0
        var depthDim: Int = 8

        if case .float(let s) = match.metadata["scale"] {
            scale = s
        }
        if case .int(let d) = match.metadata["depth_dim"] {
            depthDim = d
        }

        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_depth_attention"
        attributes.backendConfig = "{\"scale\": \(scale), \"depth_dim\": \(depthDim)}"

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: match.inputs,
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }

    // MARK: - Helpers

    private func extractScaleConstant(
        _ mulOp: HLOOperation,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> Float? {
        for operand in mulOp.operands {
            if let constOp = definingOps[operand]?.op,
               constOp.kind == .constant,
               let constVal = constOp.attributes.constantValue {
                switch constVal {
                case .scalar(let v): return Float(v)
                case .splat(let v, _): return Float(v)
                default: break
                }
            }
        }
        return nil
    }

    private func findDotInput(
        _ mulOp: HLOOperation,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> String {
        for operand in mulOp.operands {
            if let def = definingOps[operand]?.op, def.kind != .constant {
                return operand
            }
        }
        return mulOp.operands[0]
    }
}

// MARK: - RMSNorm Pattern

/// Detects RMSNorm pattern: x / sqrt(mean(x^2) + eps) * gamma
///
/// Simpler than LayerNorm - no mean subtraction.
public struct RMSNormPattern: HLOPattern {
    public let name = "rms_norm"
    public let priority = 94

    public init() {}

    public func match(
        at op: HLOOperation,
        index: Int,
        in function: HLOFunction,
        definingOps: [String: (op: HLOOperation, index: Int)]
    ) -> PatternMatch? {
        // RMSNorm ends with multiply (by gamma) or divide (by rsqrt result)
        guard op.kind == .multiply || op.kind == .divide else { return nil }

        var foundRsqrt = false
        var foundSquare = false
        var foundReduce = false
        var foundMeanSubtract = false  // Should NOT be present for RMSNorm
        var visited: Set<String> = []
        var matchedOps: [HLOOperation] = []
        var matchedIndices: [Int] = []
        var inputOperand: String?
        var axis: Int = -1

        var queue: [HLOOperation] = [op]
        while !queue.isEmpty {
            let curr = queue.removeFirst()
            if visited.contains(curr.result) { continue }
            visited.insert(curr.result)
            matchedOps.append(curr)
            if let idx = definingOps[curr.result]?.index {
                matchedIndices.append(idx)
            } else if curr.result == op.result {
                matchedIndices.append(index)
            }

            if curr.kind == .rsqrt {
                foundRsqrt = true
            }
            if curr.kind == .multiply {
                // Check if this is x * x (squaring)
                if curr.operands.count == 2 && curr.operands[0] == curr.operands[1] {
                    foundSquare = true
                }
            }
            if curr.kind == .reduce {
                foundReduce = true
                if let dims = curr.attributes.dimensions {
                    axis = dims.first ?? -1
                }
            }
            if curr.kind == .subtract {
                // If we see subtract with a reduce input, this is LayerNorm not RMSNorm
                for operand in curr.operands {
                    if let def = definingOps[operand]?.op, def.kind == .reduce {
                        foundMeanSubtract = true
                    }
                }
            }

            for operand in curr.operands {
                if let def = definingOps[operand]?.op {
                    queue.append(def)
                } else if inputOperand == nil {
                    inputOperand = operand
                }
            }
        }

        // RMSNorm: rsqrt + reduce + square, but NO mean subtraction
        guard foundRsqrt && foundReduce && !foundMeanSubtract else { return nil }

        return PatternMatch(
            operations: matchedOps,
            indices: matchedIndices.sorted(),
            rootOperation: op,
            metadata: ["axis": .int(axis), "pattern": .string("rms_norm")],
            inputs: inputOperand.map { [$0] } ?? []
        )
    }

    public func replacement(for match: PatternMatch, in function: HLOFunction) -> [HLOOperation] {
        let axis: Int
        if case .int(let a) = match.metadata["axis"] {
            axis = a
        } else {
            axis = -1
        }
        let input = match.inputs.first ?? match.operations.first!.operands[0]

        var attributes = HLOAttributes()
        attributes.callTargetName = "fused_rms_norm"
        attributes.backendConfig = "{\"axis\": \(axis), \"epsilon\": 1e-5}"

        return [HLOOperation(
            result: match.rootOperation.result,
            kind: .customCall,
            operands: [input],
            resultType: match.rootOperation.resultType,
            attributes: attributes
        )]
    }
}
