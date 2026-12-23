// PhaseACorrectnessTests.swift
// MetalHLOTests
//
// Regression tests for Phase A correctness fixes:
// 1. GEMV split-K threadgroup dispatch & f16 type guard
// 2. Standalone BatchNorm codegen (uses provided mean/variance, not LayerNorm)
// 3. ConstantFoldingPass / AlgebraicSimplifierPass equal-op-count rewrites & stale patterns invalidation
// 4. Canonicalizers preserving returnValues on folded/eliminated ops
// 5. ReduceFusion non-identity init value & non-contiguous reduction axes guards
// 6. Float4 row reduction non-multiple-of-4 outputCount OOB guard

import Testing
import Foundation
import MetalHLO
import MetalHLOCore

@Suite("Phase A Correctness Regressions", .serialized)
struct PhaseACorrectnessTests {

    private func assertClose(
        _ actual: [Float],
        _ expected: [Float],
        tolerance: Float = 1e-4,
        context: String
    ) {
        #expect(actual.count == expected.count, "\(context): count \(actual.count) != \(expected.count)")
        var maxDiff: Float = 0
        for (a, e) in zip(actual, expected) {
            #expect(!a.isNaN && !a.isInfinite, "\(context): non-finite output \(a)")
            let diff = abs(a - e)
            if diff > maxDiff { maxDiff = diff }
        }
        #expect(maxDiff <= tolerance, "\(context): maxDiff \(maxDiff) > \(tolerance)")
    }

    // MARK: - 1. GEMV split-K dispatch & fp16 guard

    @Test("GEMV 1x256 @ 256x256 fp32 matches exact CPU sum across O0-O3")
    func testGEMVFloat32Exact() throws {
        let mlir = """
        module @gemv_exact {
          func.func @main(%arg0: tensor<1x256xf32>, %arg1: tensor<256x256xf32>) -> (tensor<1x256xf32>) {
            %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<1x256xf32>, tensor<256x256xf32>) -> tensor<1x256xf32>
            return %0 : tensor<1x256xf32>
          }
        }
        """
        let client = try Client.create()
        let lhs = [Float](repeating: 1.0, count: 256)
        var rhs = [Float](repeating: 0.0, count: 256 * 256)
        for k in 0..<256 {
            for n in 0..<256 {
                rhs[k * 256 + n] = Float((n % 5) + 1) * 0.5
            }
        }
        // Expected: column n has constant value ((n % 5) + 1) * 0.5 summed 256 times
        let expected = (0..<256).map { n in Float((n % 5) + 1) * 0.5 * 256.0 }

        for level in OptimizationLevel.allCases {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let out = try exe.execute([
                client.createBuffer(lhs, shape: [1, 256]),
                client.createBuffer(rhs, shape: [256, 256]),
            ])
            let actual = try out[0].toFloatArray()
            assertClose(actual, expected, tolerance: 1e-2, context: "GEMV fp32 O\(level.rawValue)")
        }
    }

    @Test("GEMV 1x64 @ 64x64 fp16 does not miscompile into fp32 GEMV")
    func testGEMVFloat16() throws {
        let mlir = """
        module @gemv_f16 {
          func.func @main(%arg0: tensor<1x64xf16>, %arg1: tensor<64x64xf16>) -> (tensor<1x64xf16>) {
            %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<1x64xf16>, tensor<64x64xf16>) -> tensor<1x64xf16>
            return %0 : tensor<1x64xf16>
          }
        }
        """
        let client = try Client.create()
        let lhs = (0..<64).map { Float($0 % 5) * 0.1 + 0.1 }
        let rhs = (0..<(64 * 64)).map { Float($0 % 7) * 0.05 + 0.05 }

        let refExe = try client.compile(mlir)
        let refOut = try refExe.execute([
            try client.createBuffer(lhs, shape: [1, 64], elementType: .float16),
            try client.createBuffer(rhs, shape: [64, 64], elementType: .float16),
        ])[0].toFloat16Array().map { Float($0) }

        for level in [OptimizationLevel.O0, .O2, .O3] {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([
                try client.createBuffer(lhs, shape: [1, 64], elementType: .float16),
                try client.createBuffer(rhs, shape: [64, 64], elementType: .float16),
            ])[0].toFloat16Array().map { Float($0) }
            assertClose(actual, refOut, tolerance: 5e-2, context: "GEMV fp16 O\(level.rawValue)")
        }
    }

    // MARK: - 2. Standalone BatchNorm codegen

    @Test("Standalone BatchNorm apply chain matches MPSGraph at O0, O2, O3")
    func testStandaloneBatchNorm() throws {
        let mlir = """
        module @batch_norm_apply {
          func.func @main(%x: tensor<2x4x4x8xf32>, %mean: tensor<8xf32>, %var: tensor<8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> (tensor<2x4x4x8xf32>) {
            %eps = stablehlo.constant dense<1.0e-5> : tensor<8xf32>
            %var_eps = stablehlo.add %var, %eps : tensor<8xf32>
            %inv_std = stablehlo.rsqrt %var_eps : tensor<8xf32>
            %mean_b = stablehlo.broadcast_in_dim %mean, dims = [3] : (tensor<8xf32>) -> tensor<2x4x4x8xf32>
            %inv_b = stablehlo.broadcast_in_dim %inv_std, dims = [3] : (tensor<8xf32>) -> tensor<2x4x4x8xf32>
            %gamma_b = stablehlo.broadcast_in_dim %gamma, dims = [3] : (tensor<8xf32>) -> tensor<2x4x4x8xf32>
            %beta_b = stablehlo.broadcast_in_dim %beta, dims = [3] : (tensor<8xf32>) -> tensor<2x4x4x8xf32>
            %centered = stablehlo.subtract %x, %mean_b : tensor<2x4x4x8xf32>
            %normed = stablehlo.multiply %centered, %inv_b : tensor<2x4x4x8xf32>
            %scaled = stablehlo.multiply %normed, %gamma_b : tensor<2x4x4x8xf32>
            %out = stablehlo.add %scaled, %beta_b : tensor<2x4x4x8xf32>
            return %out : tensor<2x4x4x8xf32>
          }
        }
        """
        let client = try Client.create()
        let xCount = 2 * 4 * 4 * 8
        let x: [Float] = (0..<xCount).map { i in Float(i % 17) * 0.25 - 2.0 }
        // Deliberately non-empirical mean/var so LayerNorm would give wildly wrong results
        let mean: [Float] = [1.5, -2.0, 0.75, 3.0, -0.5, 2.25, -1.25, 0.1]
        let variance: [Float] = [0.25, 4.0, 1.5, 0.5, 2.0, 0.8, 3.2, 1.1]
        let gamma: [Float] = [1.2, 0.8, 1.5, 0.9, 1.1, 2.0, 0.5, 1.3]
        let beta: [Float] = [0.1, -0.3, 0.5, -0.2, 0.4, 0.0, -0.6, 0.2]

        let refExe = try client.compile(mlir)
        let refOut = try refExe.execute([
            client.createBuffer(x, shape: [2, 4, 4, 8]),
            client.createBuffer(mean, shape: [8]),
            client.createBuffer(variance, shape: [8]),
            client.createBuffer(gamma, shape: [8]),
            client.createBuffer(beta, shape: [8]),
        ])[0].toFloatArray()

        for level in [OptimizationLevel.O0, .O2, .O3] {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([
                client.createBuffer(x, shape: [2, 4, 4, 8]),
                client.createBuffer(mean, shape: [8]),
                client.createBuffer(variance, shape: [8]),
                client.createBuffer(gamma, shape: [8]),
                client.createBuffer(beta, shape: [8]),
            ])[0].toFloatArray()
            assertClose(actual, refOut, tolerance: 1e-4, context: "BatchNorm O\(level.rawValue)")
        }
    }

    // MARK: - 3. Equal-op-count ConstantFolding / AlgebraicSimplifier & stale pattern invalidation

    @Test("ConstantFoldingPass and AlgebraicSimplifierPass commit equal-op-count rewrites")
    func testEqualOpCountRewritesCommitted() throws {
        let mlir = """
        module @equal_op_fold {
          func.func @main(%x: tensor<4xf32>) -> (tensor<4xf32>) {
            %z = stablehlo.constant dense<0.0> : tensor<4xf32>
            %0 = stablehlo.multiply %x, %z : tensor<4xf32>
            return %0 : tensor<4xf32>
          }
        }
        """
        let module = try Parser(source: mlir).parse()
        let analysis = Analyzer().analyze(module.function)
        let pm = PassManager(config: PassManager.Config(enabledPasses: ["constant-folding", "algebraic-simplifier", "dead-code-elimination"]))
        let (optimized, _) = pm.runPhase(.simplification, on: module.function, analysis: analysis)
        // `multiply(x, 0)` should have simplified to a constant zero (and dead %z removed by DCE)
        let hasMultiply = optimized.operations.contains { $0.kind == .multiply }
        #expect(!hasMultiply, "multiply(x, 0) should be simplified to constant 0 and committed by PassManager")
        #expect(optimized.operations.count == 1 && optimized.operations[0].kind == .constant)
    }

    @Test("Dead ops before softmax do not leave stale pattern indices at O2/O3")
    func testStalePatternIndicesAfterDCE() throws {
        let mlir = """
        module @dead_before_softmax {
          func.func @main(%x: tensor<4x16xf32>) -> (tensor<4x16xf32>) {
            %dead0 = stablehlo.negate %x : tensor<4x16xf32>
            %dead1 = stablehlo.abs %dead0 : tensor<4x16xf32>
            %dead2 = stablehlo.exponential %dead1 : tensor<4x16xf32>
            %init_max = stablehlo.constant dense<0xFF800000> : tensor<f32>
            %max = stablehlo.reduce(%x init: %init_max) applies stablehlo.maximum across dimensions = [1] : (tensor<4x16xf32>, tensor<f32>) -> tensor<4xf32>
            %max_b = stablehlo.broadcast_in_dim %max, dims = [0] : (tensor<4xf32>) -> tensor<4x16xf32>
            %sub = stablehlo.subtract %x, %max_b : tensor<4x16xf32>
            %exp = stablehlo.exponential %sub : tensor<4x16xf32>
            %init_sum = stablehlo.constant dense<0.0> : tensor<f32>
            %sum = stablehlo.reduce(%exp init: %init_sum) applies stablehlo.add across dimensions = [1] : (tensor<4x16xf32>, tensor<f32>) -> tensor<4xf32>
            %sum_b = stablehlo.broadcast_in_dim %sum, dims = [0] : (tensor<4xf32>) -> tensor<4x16xf32>
            %out = stablehlo.divide %exp, %sum_b : tensor<4x16xf32>
            return %out : tensor<4x16xf32>
          }
        }
        """
        let client = try Client.create()
        let x = (0..<(4 * 16)).map { Float($0 % 11) * 0.2 - 1.0 }
        let refOut = try client.compile(mlir).execute([client.createBuffer(x, shape: [4, 16])])[0].toFloatArray()

        for level in [OptimizationLevel.O2, .O3] {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([client.createBuffer(x, shape: [4, 16])])[0].toFloatArray()
            assertClose(actual, refOut, tolerance: 1e-4, context: "Dead ops + Softmax O\(level.rawValue)")
        }
    }

    // MARK: - 4. Canonicalizers preserving returnValues

    @Test("Returned identity broadcast, reshape, and transpose preserve valid returnValues")
    func testCanonicalizerReturnValuesPreserved() throws {
        let programs: [(String, String, [Float], [Int])] = [
            ("identity_broadcast", """
            module @id_bcast {
              func.func @main(%x: tensor<4xf32>) -> (tensor<4xf32>) {
                %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                return %0 : tensor<4xf32>
              }
            }
            """, [1, 2, 3, 4], [4]),
            ("identity_reshape", """
            module @id_reshape {
              func.func @main(%x: tensor<4xf32>) -> (tensor<4xf32>) {
                %0 = stablehlo.reshape %x : (tensor<4xf32>) -> tensor<4xf32>
                return %0 : tensor<4xf32>
              }
            }
            """, [1, 2, 3, 4], [4]),
            ("identity_transpose", """
            module @id_transpose {
              func.func @main(%x: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
                %0 = stablehlo.transpose %x, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2xf32>
                return %0 : tensor<2x2xf32>
              }
            }
            """, [1, 2, 3, 4], [2, 2]),
            ("returned_intermediate_reshape", """
            module @ret_inter_reshape {
              func.func @main(%x: tensor<2x3xf32>) -> (tensor<6xf32>, tensor<3x2xf32>) {
                %0 = stablehlo.reshape %x : (tensor<2x3xf32>) -> tensor<6xf32>
                %1 = stablehlo.reshape %0 : (tensor<6xf32>) -> tensor<3x2xf32>
                return %0, %1 : tensor<6xf32>, tensor<3x2xf32>
              }
            }
            """, [1, 2, 3, 4, 5, 6], [2, 3]),
        ]

        let client = try Client.create()
        for (name, mlir, data, shape) in programs {
            let refExe = try client.compile(mlir)
            let refOuts = try refExe.execute([client.createBuffer(data, shape: shape)])
            let o2Exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            let o2Outs = try o2Exe.execute([client.createBuffer(data, shape: shape)])
            #expect(o2Outs.count == refOuts.count, "\(name): output count mismatch")
            for i in 0..<refOuts.count {
                assertClose(try o2Outs[i].toFloatArray(), try refOuts[i].toFloatArray(), tolerance: 1e-5, context: "\(name) out[\(i)]")
            }
        }
    }

    // MARK: - 5. ReduceFusion non-identity init & non-contiguous axes

    @Test("ReduceFusion respects non-zero init value and non-contiguous dims")
    func testReduceFusionGuards() throws {
        let nonZeroInitMLIR = """
        module @reduce_nonzero_init {
          func.func @main(%x: tensor<4x8xf32>) -> (tensor<4xf32>) {
            %sq = stablehlo.multiply %x, %x : tensor<4x8xf32>
            %init = stablehlo.constant dense<10.0> : tensor<f32>
            %sum = stablehlo.reduce(%sq init: %init) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
            return %sum : tensor<4xf32>
          }
        }
        """
        let nonContigMLIR = """
        module @reduce_noncontig {
          func.func @main(%x: tensor<2x3x4xf32>) -> (tensor<3xf32>) {
            %sq = stablehlo.multiply %x, %x : tensor<2x3x4xf32>
            %init = stablehlo.constant dense<0.0> : tensor<f32>
            %sum = stablehlo.reduce(%sq init: %init) applies stablehlo.add across dimensions = [0, 2] : (tensor<2x3x4xf32>, tensor<f32>) -> tensor<3xf32>
            return %sum : tensor<3xf32>
          }
        }
        """

        let client = try Client.create()
        let x1 = (0..<32).map { Float($0 % 4) * 0.5 }
        let ref1 = try client.compile(nonZeroInitMLIR).execute([client.createBuffer(x1, shape: [4, 8])])[0].toFloatArray()
        for level in [OptimizationLevel.O2, .O3] {
            let exe = try client.compile(nonZeroInitMLIR, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([client.createBuffer(x1, shape: [4, 8])])[0].toFloatArray()
            assertClose(actual, ref1, tolerance: 1e-4, context: "Reduce non-zero init O\(level.rawValue)")
        }

        let x2 = (0..<24).map { Float($0) * 0.25 }
        let ref2 = try client.compile(nonContigMLIR).execute([client.createBuffer(x2, shape: [2, 3, 4])])[0].toFloatArray()
        for level in [OptimizationLevel.O2, .O3] {
            let exe = try client.compile(nonContigMLIR, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([client.createBuffer(x2, shape: [2, 3, 4])])[0].toFloatArray()
            assertClose(actual, ref2, tolerance: 1e-4, context: "Reduce non-contiguous dims O\(level.rawValue)")
        }
    }

    // MARK: - 6. Float4 row reduction non-multiple-of-4 outputCount

    @Test("Float4 row reduction handles outputCount=2049 without out-of-bounds reads")
    func testRowReductionFloat4NonMultipleOf4() throws {
        let mlir = """
        module @row_reduce_2049 {
          func.func @main(%x: tensor<2049x128xf32>) -> (tensor<2049xf32>) {
            %init = stablehlo.constant dense<0.0> : tensor<f32>
            %sum = stablehlo.reduce(%x init: %init) applies stablehlo.add across dimensions = [1] : (tensor<2049x128xf32>, tensor<f32>) -> tensor<2049xf32>
            return %sum : tensor<2049xf32>
          }
        }
        """
        let client = try Client.create()
        let x = (0..<(2049 * 128)).map { Float($0 % 13) * 0.1 - 0.5 }
        let refOut = try client.compile(mlir).execute([client.createBuffer(x, shape: [2049, 128])])[0].toFloatArray()

        for level in [OptimizationLevel.O0, .O2] {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level, enableCaching: false))
            let actual = try exe.execute([client.createBuffer(x, shape: [2049, 128])])[0].toFloatArray()
            assertClose(actual, refOut, tolerance: 1e-3, context: "RowReduce 2049x128 O\(level.rawValue)")
        }
    }
}
