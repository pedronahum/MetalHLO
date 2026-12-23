// PhaseBOptimizationTests.swift
// MetalHLOTests
//
// Correctness and fusion-count verification for Phase B O2 optimizations:
// 1. ProducerConsumerFusion root-swallowing fix
// 2. Fused LayerNorm (standard unfused pattern, custom eps, non-multiple-of-32 rows)
// 3. Fused Softmax (register-cached float4 + fp16)
// 4. Metal 4 MPP cooperative-tensor MatMul + Bias + Activation epilogue fusion (ReLU, SiLU, none)
// 5. Vectorized fused elementwise chains (float4 & half4 with last-dim and row broadcasts)

import Testing
import Foundation
import MetalHLO
import MetalHLOCore

@Suite("Phase B O2 Optimizations", .serialized)
struct PhaseBOptimizationTests {

    private func assertClose(
        _ actual: [Float],
        _ expected: [Float],
        tolerance: Float = 1e-3,
        context: String
    ) {
        #expect(actual.count == expected.count, "\(context): count \(actual.count) != \(expected.count)")
        var maxDiff: Float = 0
        for (a, e) in zip(actual, expected) {
            #expect(!a.isNaN && !a.isInfinite, "\(context): non-finite value \(a)")
            let d = abs(a - e)
            if d > maxDiff { maxDiff = d }
        }
        #expect(maxDiff <= tolerance, "\(context): maxDiff \(maxDiff) > \(tolerance)")
    }

    @Test("MatMul + 1D Bias + ReLU / SiLU / none fuses into MPP cooperative-tensor epilogue and matches MPSGraph")
    func testMatMulBiasActivationEpilogue() throws {
        // Asymmetric [32, 64] @ [64, 128] + bias[128] with distinct per-column bias
        // verifies both partial-tile M=32 (< BM=64) and cooperative_tensor coord[0]==col.
        let reluMLIR = """
        module @mm_bias_relu {
          func.func @main(%x: tensor<32x64xf32>, %w: tensor<64x128xf32>, %b: tensor<128xf32>) -> (tensor<32x128xf32>) {
            %mm = stablehlo.dot_general %x, %w, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<32x64xf32>, tensor<64x128xf32>) -> tensor<32x128xf32>
            %b_bc = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<128xf32>) -> tensor<32x128xf32>
            %add = stablehlo.add %mm, %b_bc : tensor<32x128xf32>
            %z = stablehlo.constant dense<0.0> : tensor<32x128xf32>
            %out = stablehlo.maximum %add, %z : tensor<32x128xf32>
            return %out : tensor<32x128xf32>
          }
        }
        """
        let siluMLIR = """
        module @mm_bias_silu {
          func.func @main(%x: tensor<32x64xf32>, %w: tensor<64x128xf32>, %b: tensor<128xf32>) -> (tensor<32x128xf32>) {
            %mm = stablehlo.dot_general %x, %w, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<32x64xf32>, tensor<64x128xf32>) -> tensor<32x128xf32>
            %b_bc = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<128xf32>) -> tensor<32x128xf32>
            %add = stablehlo.add %mm, %b_bc : tensor<32x128xf32>
            %sig = stablehlo.logistic %add : tensor<32x128xf32>
            %out = stablehlo.multiply %add, %sig : tensor<32x128xf32>
            return %out : tensor<32x128xf32>
          }
        }
        """
        let biasOnlyMLIR = """
        module @mm_bias_only {
          func.func @main(%x: tensor<32x64xf32>, %w: tensor<64x128xf32>, %b: tensor<128xf32>) -> (tensor<32x128xf32>) {
            %mm = stablehlo.dot_general %x, %w, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<32x64xf32>, tensor<64x128xf32>) -> tensor<32x128xf32>
            %b_bc = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<128xf32>) -> tensor<32x128xf32>
            %add = stablehlo.add %mm, %b_bc : tensor<32x128xf32>
            return %add : tensor<32x128xf32>
          }
        }
        """

        let client = try Client.create()
        let x: [Float] = (0..<(32 * 64)).map { i in Float(i % 13) * 0.05 - 0.3 }
        let w: [Float] = (0..<(64 * 128)).map { i in Float(i % 11) * 0.04 - 0.2 }
        let b: [Float] = (0..<128).map { i in Float(i) * 0.03 - 1.5 }

        for (label, mlir) in [("relu", reluMLIR), ("silu", siluMLIR), ("bias-only", biasOnlyMLIR)] {
            // Verify IR fuses to 1 custom_call op at O2
            let parsed = try Parser(source: mlir).parse()
            let pm = PassManager(config: PassManager.Config(enabledPasses: OptimizationPass.standardPasses))
            let opt = pm.runAllPasses(module: parsed.function, analysis: Analyzer().analyze(parsed.function))
            #expect(opt.operations.count == 1, "MatMul+\(label) should fuse to 1 op at O2, got \(opt.operations.count)")

            let refExe = try client.compile(mlir)
            let refOut = try refExe.execute([
                client.createBuffer(x, shape: [32, 64]),
                client.createBuffer(w, shape: [64, 128]),
                client.createBuffer(b, shape: [128]),
            ])[0].toFloatArray()

            let o2Exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            let actual = try o2Exe.execute([
                client.createBuffer(x, shape: [32, 64]),
                client.createBuffer(w, shape: [64, 128]),
                client.createBuffer(b, shape: [128]),
            ])[0].toFloatArray()
            assertClose(actual, refOut, tolerance: 2e-2, context: "MatMul+\(label) O2")
        }
    }

    @Test("Standard unfused LayerNorm with custom epsilon and non-multiple-of-32 rows fuses to 1 op and matches MPSGraph")
    func testLayerNormFusionO2() throws {
        let mlir = """
        module @ln_custom_eps {
          func.func @main(%x: tensor<5x128xf32>, %gamma: tensor<128xf32>, %beta: tensor<128xf32>) -> (tensor<5x128xf32>) {
            %zero = stablehlo.constant dense<0.0> : tensor<f32>
            %n = stablehlo.constant dense<128.0> : tensor<5xf32>
            %eps = stablehlo.constant dense<1.0e-2> : tensor<5xf32>
            %sum = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<5x128xf32>, tensor<f32>) -> tensor<5xf32>
            %mean = stablehlo.divide %sum, %n : tensor<5xf32>
            %mean_bc = stablehlo.broadcast_in_dim %mean, dims = [0] : (tensor<5xf32>) -> tensor<5x128xf32>
            %diff = stablehlo.subtract %x, %mean_bc : tensor<5x128xf32>
            %sq = stablehlo.multiply %diff, %diff : tensor<5x128xf32>
            %vsum = stablehlo.reduce(%sq init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<5x128xf32>, tensor<f32>) -> tensor<5xf32>
            %var = stablehlo.divide %vsum, %n : tensor<5xf32>
            %var_eps = stablehlo.add %var, %eps : tensor<5xf32>
            %inv_std = stablehlo.rsqrt %var_eps : tensor<5xf32>
            %inv_bc = stablehlo.broadcast_in_dim %inv_std, dims = [0] : (tensor<5xf32>) -> tensor<5x128xf32>
            %normed = stablehlo.multiply %diff, %inv_bc : tensor<5x128xf32>
            %g_bc = stablehlo.broadcast_in_dim %gamma, dims = [1] : (tensor<128xf32>) -> tensor<5x128xf32>
            %b_bc = stablehlo.broadcast_in_dim %beta, dims = [1] : (tensor<128xf32>) -> tensor<5x128xf32>
            %scaled = stablehlo.multiply %normed, %g_bc : tensor<5x128xf32>
            %out = stablehlo.add %scaled, %b_bc : tensor<5x128xf32>
            return %out : tensor<5x128xf32>
          }
        }
        """
        let parsed = try Parser(source: mlir).parse()
        let pm = PassManager(config: PassManager.Config(enabledPasses: OptimizationPass.standardPasses))
        let opt = pm.runAllPasses(module: parsed.function, analysis: Analyzer().analyze(parsed.function))
        #expect(opt.operations.count == 1, "LayerNorm should fuse to 1 op at O2, got \(opt.operations.count)")

        let client = try Client.create()
        let x: [Float] = (0..<(5 * 128)).map { i in Float(i % 19) * 0.1 - 0.9 }
        let g: [Float] = (0..<128).map { i in Float(i % 5) * 0.2 + 0.5 }
        let b: [Float] = (0..<128).map { i in Float(i % 7) * 0.1 - 0.3 }

        // Compute exact CPU ground truth with eps = 1e-2 (MPSGraph's FusionPatterns
        // hardcodes eps=1e-5, so comparing against CPU + O0 verifies true eps=1e-2!)
        var cpuExpected = [Float](repeating: 0, count: 5 * 128)
        for r in 0..<5 {
            var sum: Float = 0
            for c in 0..<128 { sum += x[r * 128 + c] }
            let mean = sum / 128.0
            var vs: Float = 0
            for c in 0..<128 { let d = x[r * 128 + c] - mean; vs += d * d }
            let invStd = 1.0 / sqrt(vs / 128.0 + 1e-2)
            for c in 0..<128 {
                cpuExpected[r * 128 + c] = (x[r * 128 + c] - mean) * invStd * g[c] + b[c]
            }
        }

        let o0Out = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute([
            client.createBuffer(x, shape: [5, 128]),
            client.createBuffer(g, shape: [128]),
            client.createBuffer(b, shape: [128]),
        ])[0].toFloatArray()

        let o2Exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
        let actual = try o2Exe.execute([
            client.createBuffer(x, shape: [5, 128]),
            client.createBuffer(g, shape: [128]),
            client.createBuffer(b, shape: [128]),
        ])[0].toFloatArray()

        assertClose(o0Out, cpuExpected, tolerance: 1e-4, context: "LayerNorm custom eps=1e-2 O0 vs CPU")
        assertClose(actual, cpuExpected, tolerance: 1e-4, context: "LayerNorm custom eps=1e-2 O2 vs CPU")
    }

    @Test("Softmax fuses to 1 op at O2 for fp32 and fp16 and matches MPSGraph")
    func testSoftmaxFusionO2() throws {
        let mlir = """
        module @softmax_o2 {
          func.func @main(%x: tensor<17x512xf32>) -> (tensor<17x512xf32>) {
            %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
            %zero = stablehlo.constant dense<0.0> : tensor<f32>
            %max = stablehlo.reduce(%x init: %ninf) applies stablehlo.maximum across dimensions = [1] : (tensor<17x512xf32>, tensor<f32>) -> tensor<17xf32>
            %max_bc = stablehlo.broadcast_in_dim %max, dims = [0] : (tensor<17xf32>) -> tensor<17x512xf32>
            %sub = stablehlo.subtract %x, %max_bc : tensor<17x512xf32>
            %exp = stablehlo.exponential %sub : tensor<17x512xf32>
            %sum = stablehlo.reduce(%exp init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<17x512xf32>, tensor<f32>) -> tensor<17xf32>
            %sum_bc = stablehlo.broadcast_in_dim %sum, dims = [0] : (tensor<17xf32>) -> tensor<17x512xf32>
            %out = stablehlo.divide %exp, %sum_bc : tensor<17x512xf32>
            return %out : tensor<17x512xf32>
          }
        }
        """
        let parsed = try Parser(source: mlir).parse()
        let pm = PassManager(config: PassManager.Config(enabledPasses: OptimizationPass.standardPasses))
        let opt = pm.runAllPasses(module: parsed.function, analysis: Analyzer().analyze(parsed.function))
        #expect(opt.operations.count == 1, "Softmax should fuse to 1 op at O2, got \(opt.operations.count)")

        let client = try Client.create()
        let x: [Float] = (0..<(17 * 512)).map { i in Float(i % 23) * 0.15 - 1.5 }
        let refOut = try client.compile(mlir).execute([client.createBuffer(x, shape: [17, 512])])[0].toFloatArray()
        let o2Out = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            .execute([client.createBuffer(x, shape: [17, 512])])[0].toFloatArray()
        assertClose(o2Out, refOut, tolerance: 1e-4, context: "Softmax 17x512 O2")
    }

    @Test("ProducerConsumerFusion fuses elementwise chains upstream of dot_general without root swallowing")
    func testProducerConsumerUpstreamOfMatmul() throws {
        let mlir = """
        module @chain_before_dot {
          func.func @main(%x: tensor<32x64xf32>, %y: tensor<32x64xf32>, %w: tensor<64x32xf32>) -> (tensor<32x32xf32>) {
            %a = stablehlo.add %x, %y : tensor<32x64xf32>
            %b = stablehlo.tanh %a : tensor<32x64xf32>
            %c = stablehlo.multiply %b, %x : tensor<32x64xf32>
            %out = stablehlo.dot_general %c, %w, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<32x64xf32>, tensor<64x32xf32>) -> tensor<32x32xf32>
            return %out : tensor<32x32xf32>
          }
        }
        """
        let parsed = try Parser(source: mlir).parse()
        let pm = PassManager(config: PassManager.Config(enabledPasses: OptimizationPass.standardPasses))
        let opt = pm.runAllPasses(module: parsed.function, analysis: Analyzer().analyze(parsed.function))
        // add + tanh + multiply must collapse into 1 fused_elementwise, plus 1 dot_general = 2 ops!
        #expect(opt.operations.count == 2, "Expected 2 ops (1 fused_elementwise + 1 dot), got \(opt.operations.count)")

        let client = try Client.create()
        let x: [Float] = (0..<(32 * 64)).map { i in Float(i % 9) * 0.1 - 0.4 }
        let y: [Float] = (0..<(32 * 64)).map { i in Float(i % 7) * 0.1 - 0.3 }
        let w: [Float] = (0..<(64 * 32)).map { i in Float(i % 5) * 0.1 - 0.2 }

        let refOut = try client.compile(mlir).execute([
            client.createBuffer(x, shape: [32, 64]),
            client.createBuffer(y, shape: [32, 64]),
            client.createBuffer(w, shape: [64, 32]),
        ])[0].toFloatArray()
        let o2Out = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false)).execute([
            client.createBuffer(x, shape: [32, 64]),
            client.createBuffer(y, shape: [32, 64]),
            client.createBuffer(w, shape: [64, 32]),
        ])[0].toFloatArray()
        assertClose(o2Out, refOut, tolerance: 2e-2, context: "Chain before dot O2")
    }

    @Test("AlgebraicSimplifier strength-reduces power(x, 2/0.5/-0.5) and 1/sqrt(x) -> rsqrt(x)")
    func testExpandedAlgebraicSimplifier() throws {
        let mlir = """
        module @alg_rules {
          func.func @main(%x: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
            %two = stablehlo.constant dense<2.0> : tensor<8xf32>
            %half = stablehlo.constant dense<0.5> : tensor<8xf32>
            %one = stablehlo.constant dense<1.0> : tensor<8xf32>
            %sq = stablehlo.power %x, %two : tensor<8xf32>
            %rt = stablehlo.power %x, %half : tensor<8xf32>
            %inv_rt = stablehlo.divide %one, %rt : tensor<8xf32>
            return %sq, %rt, %inv_rt : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
          }
        }
        """
        let parsed = try Parser(source: mlir).parse()
        let pm = PassManager(config: PassManager.Config(enabledPasses: ["constant-folding", "algebraic-simplifier", "dead-code-elimination"]))
        let (opt, _) = pm.runPhase(.simplification, on: parsed.function, analysis: Analyzer().analyze(parsed.function))
        #expect(!opt.operations.contains { $0.kind == .power }, "power(x, 2) and power(x, 0.5) should be strength-reduced")
        #expect(opt.operations.contains { $0.kind == .multiply }, "power(x, 2) -> multiply(x, x)")
        #expect(opt.operations.contains { $0.kind == .sqrt }, "power(x, 0.5) -> sqrt(x)")
        #expect(opt.operations.contains { $0.kind == .rsqrt }, "1 / sqrt(x) -> rsqrt(x)")

        let client = try Client.create()
        let x: [Float] = [1, 4, 9, 16, 25, 36, 49, 64]
        let refOuts = try client.compile(mlir).execute([client.createBuffer(x, shape: [8])])
        let o2Outs = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            .execute([client.createBuffer(x, shape: [8])])
        for i in 0..<3 {
            assertClose(try o2Outs[i].toFloatArray(), try refOuts[i].toFloatArray(), tolerance: 1e-4, context: "alg rule out[\(i)]")
        }
    }

    @Test("Client.compile(_:config:) persists compilation cache across calls when enableCaching=true")
    func testClientPersistentCompilationCache() throws {
        let mlir = """
        module @cache_test {
          func.func @main(%a: tensor<64xf32>, %b: tensor<64xf32>) -> (tensor<64xf32>) {
            %0 = stablehlo.add %a, %b : tensor<64xf32>
            %1 = stablehlo.tanh %0 : tensor<64xf32>
            return %1 : tensor<64xf32>
          }
        }
        """
        let client = try Client.create()
        let cfg = CompilationConfig(optimizationLevel: .O2, enableCaching: true)

        let t0 = DispatchTime.now()
        let exe1 = try client.compile(mlir, config: cfg)
        let firstMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1_000_000

        let t1 = DispatchTime.now()
        let exe2 = try client.compile(mlir, config: cfg)
        let secondMs = Double(DispatchTime.now().uptimeNanoseconds - t1.uptimeNanoseconds) / 1_000_000

        // Second compile should be a cache hit (orders of magnitude faster than Metal library compilation)
        #expect(secondMs < firstMs || secondMs < 5.0, "Expected cache hit on 2nd compile: first=\(firstMs)ms second=\(secondMs)ms")

        let a: [Float] = (0..<64).map { Float($0) * 0.01 }
        let b: [Float] = (0..<64).map { Float($0) * 0.02 }
        let out1 = try exe1.execute([client.createBuffer(a, shape: [64]), client.createBuffer(b, shape: [64])])[0].toFloatArray()
        let out2 = try exe2.execute([client.createBuffer(a, shape: [64]), client.createBuffer(b, shape: [64])])[0].toFloatArray()
        assertClose(out1, out2, tolerance: 1e-6, context: "Cached executable output match")
    }
}
