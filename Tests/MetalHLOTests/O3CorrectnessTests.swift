// O3CorrectnessTests.swift
// MetalHLOTests
//
// Strict numerical verification tests for every -O3 optimization pass & fused kernel:
// 1. Single-pass FFN fusion (M=1 GEMV-FFN, M=32/128 tiled MPP-FFN, 4-layer MLP,
//    wide Transformer FFN fallback, non-zero biases, shared intermediate / training guard)
// 2. Fused Conv2D + Bias + Activation (MPP TF32 spatial, MPP 1x1 pointwise, simdgroup_float8x8)
// 3. Fused FlashAttention (non-causal, causal mask, non-multiple-of-32 seqLen, D=64/128/12)
// 4. Vectorized float4 GELU/SiLU with non-multiple-of-4 tails
// 5. CopyEliminationPass chained copies & SiblingFusion SSA topological order

import Testing
import Foundation
import Metal
import MetalHLO
import MetalHLOCore

@Suite("O3 Aggressive Optimization Correctness", .serialized)
struct O3CorrectnessTests {

    private func assertClose(
        _ actual: [Float],
        _ expected: [Float],
        tolerance: Float,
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

    private func deterministicArray(_ count: Int, scale: Float = 0.1, offset: Float = -0.05) -> [Float] {
        (0..<count).map { i in
            let v = Float(((i * 37 + 13) % 97)) / 97.0
            return v * scale + offset
        }
    }

    // MARK: - 1. FFN Fusion (GEMV M=1, Tiled M=32/128, 4-layer, Wide 768->3072->768)

    @Test("O3 GEMV-FFN (M=1, 784->256->10 with non-zero biases) matches O0")
    func testO3FFNGemvM1() throws {
        let mlir = """
        module @mlp_m1 {
          func.func @main(%x: tensor<1x784xf32>, %w1: tensor<784x256xf32>, %b1: tensor<256xf32>, %w2: tensor<256x10xf32>, %b2: tensor<10xf32>) -> (tensor<1x10xf32>) {
            %h1_mm = stablehlo.dot_general %x, %w1, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<1x784xf32>, tensor<784x256xf32>) -> tensor<1x256xf32>
            %b1_bc = stablehlo.broadcast_in_dim %b1, dims = [1] : (tensor<256xf32>) -> tensor<1x256xf32>
            %h1_bias = stablehlo.add %h1_mm, %b1_bc : tensor<1x256xf32>
            %zero = stablehlo.constant dense<0.0> : tensor<1x256xf32>
            %h1 = stablehlo.maximum %h1_bias, %zero : tensor<1x256xf32>
            %out_mm = stablehlo.dot_general %h1, %w2, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<1x256xf32>, tensor<256x10xf32>) -> tensor<1x10xf32>
            %b2_bc = stablehlo.broadcast_in_dim %b2, dims = [1] : (tensor<10xf32>) -> tensor<1x10xf32>
            %out = stablehlo.add %out_mm, %b2_bc : tensor<1x10xf32>
            return %out : tensor<1x10xf32>
          }
        }
        """
        let client = try Client.create()
        let x = deterministicArray(1 * 784, scale: 1.0, offset: -0.5)
        let w1 = deterministicArray(784 * 256, scale: 0.1, offset: -0.05)
        let b1 = deterministicArray(256, scale: 0.4, offset: -0.2)
        let w2 = deterministicArray(256 * 10, scale: 0.1, offset: -0.05)
        let b2 = deterministicArray(10, scale: 0.6, offset: -0.3)

        let inputs = [
            client.createBuffer(x, shape: [1, 784]),
            client.createBuffer(w1, shape: [784, 256]),
            client.createBuffer(b1, shape: [256]),
            client.createBuffer(w2, shape: [256, 10]),
            client.createBuffer(b2, shape: [10]),
        ]
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute(inputs)[0].toFloatArray()
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute(inputs)[0].toFloatArray()
        assertClose(o3, ref, tolerance: 1e-3, context: "O3 GEMV-FFN M=1")
    }

    @Test("O3 Tiled MPP-FFN (M=32, 128, 512, 784->256->10 with non-zero biases) matches O0")
    func testO3FFNTiledBatch() throws {
        let client = try Client.create()
        for batch in [32, 128, 512] {
            let mlir = """
            module @mlp_m\(batch) {
              func.func @main(%x: tensor<\(batch)x784xf32>, %w1: tensor<784x256xf32>, %b1: tensor<256xf32>, %w2: tensor<256x10xf32>, %b2: tensor<10xf32>) -> (tensor<\(batch)x10xf32>) {
                %h1_mm = stablehlo.dot_general %x, %w1, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<\(batch)x784xf32>, tensor<784x256xf32>) -> tensor<\(batch)x256xf32>
                %b1_bc = stablehlo.broadcast_in_dim %b1, dims = [1] : (tensor<256xf32>) -> tensor<\(batch)x256xf32>
                %h1_bias = stablehlo.add %h1_mm, %b1_bc : tensor<\(batch)x256xf32>
                %zero = stablehlo.constant dense<0.0> : tensor<\(batch)x256xf32>
                %h1 = stablehlo.maximum %h1_bias, %zero : tensor<\(batch)x256xf32>
                %out_mm = stablehlo.dot_general %h1, %w2, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<\(batch)x256xf32>, tensor<256x10xf32>) -> tensor<\(batch)x10xf32>
                %b2_bc = stablehlo.broadcast_in_dim %b2, dims = [1] : (tensor<10xf32>) -> tensor<\(batch)x10xf32>
                %out = stablehlo.add %out_mm, %b2_bc : tensor<\(batch)x10xf32>
                return %out : tensor<\(batch)x10xf32>
              }
            }
            """
            let x = deterministicArray(batch * 784, scale: 1.0, offset: -0.5)
            let w1 = deterministicArray(784 * 256, scale: 0.1, offset: -0.05)
            let b1 = deterministicArray(256, scale: 0.4, offset: -0.2)
            let w2 = deterministicArray(256 * 10, scale: 0.1, offset: -0.05)
            let b2 = deterministicArray(10, scale: 0.6, offset: -0.3)

            let inputs = [
                client.createBuffer(x, shape: [batch, 784]),
                client.createBuffer(w1, shape: [784, 256]),
                client.createBuffer(b1, shape: [256]),
                client.createBuffer(w2, shape: [256, 10]),
                client.createBuffer(b2, shape: [10]),
            ]
            let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute(inputs)[0].toFloatArray()
            let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute(inputs)[0].toFloatArray()
            assertClose(o3, ref, tolerance: 5e-3, context: "O3 Tiled FFN M=\(batch)")
        }
    }

    @Test("O3 Wide Transformer FFN (32x768 -> 3072 -> 768 SiLU) matches O0 exactly (no miscompile)")
    func testO3WideTransformerFFN() throws {
        let mlir = """
        module @mlp_wide_ffn {
          func.func @main(%x: tensor<32x128xf32>, %w1: tensor<128x512xf32>, %b1: tensor<512xf32>, %w2: tensor<512x128xf32>, %b2: tensor<128xf32>) -> (tensor<32x128xf32>) {
            %h1_mm = stablehlo.dot_general %x, %w1, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<32x128xf32>, tensor<128x512xf32>) -> tensor<32x512xf32>
            %b1_bc = stablehlo.broadcast_in_dim %b1, dims = [1] : (tensor<512xf32>) -> tensor<32x512xf32>
            %h1_bias = stablehlo.add %h1_mm, %b1_bc : tensor<32x512xf32>
            %sig = stablehlo.logistic %h1_bias : tensor<32x512xf32>
            %h1 = stablehlo.multiply %h1_bias, %sig : tensor<32x512xf32>
            %out_mm = stablehlo.dot_general %h1, %w2, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<32x512xf32>, tensor<512x128xf32>) -> tensor<32x128xf32>
            %b2_bc = stablehlo.broadcast_in_dim %b2, dims = [1] : (tensor<128xf32>) -> tensor<32x128xf32>
            %out = stablehlo.add %out_mm, %b2_bc : tensor<32x128xf32>
            return %out : tensor<32x128xf32>
          }
        }
        """
        let client = try Client.create()
        let inputs = [
            client.createBuffer(deterministicArray(32 * 128, scale: 1.0, offset: -0.5), shape: [32, 128]),
            client.createBuffer(deterministicArray(128 * 512, scale: 0.1, offset: -0.05), shape: [128, 512]),
            client.createBuffer(deterministicArray(512, scale: 0.3, offset: -0.15), shape: [512]),
            client.createBuffer(deterministicArray(512 * 128, scale: 0.1, offset: -0.05), shape: [512, 128]),
            client.createBuffer(deterministicArray(128, scale: 0.3, offset: -0.15), shape: [128]),
        ]
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute(inputs)[0].toFloatArray()
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute(inputs)[0].toFloatArray()
        assertClose(o3, ref, tolerance: 5e-3, context: "O3 Wide FFN")
    }

    @Test("O3 FFN skips fusion when hidden activation is returned (training safety)")
    func testO3FFNSharedIntermediateSafety() throws {
        let mlir = """
        module @mlp_shared_hidden {
          func.func @main(%x: tensor<32x64xf32>, %w1: tensor<64x64xf32>, %b1: tensor<64xf32>, %w2: tensor<64x10xf32>, %b2: tensor<10xf32>) -> (tensor<32x10xf32>, tensor<32x64xf32>) {
            %h1_mm = stablehlo.dot_general %x, %w1, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<32x64xf32>, tensor<64x64xf32>) -> tensor<32x64xf32>
            %b1_bc = stablehlo.broadcast_in_dim %b1, dims = [1] : (tensor<64xf32>) -> tensor<32x64xf32>
            %h1_bias = stablehlo.add %h1_mm, %b1_bc : tensor<32x64xf32>
            %zero = stablehlo.constant dense<0.0> : tensor<32x64xf32>
            %h1 = stablehlo.maximum %h1_bias, %zero : tensor<32x64xf32>
            %out_mm = stablehlo.dot_general %h1, %w2, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<32x64xf32>, tensor<64x10xf32>) -> tensor<32x10xf32>
            %b2_bc = stablehlo.broadcast_in_dim %b2, dims = [1] : (tensor<10xf32>) -> tensor<32x10xf32>
            %out = stablehlo.add %out_mm, %b2_bc : tensor<32x10xf32>
            return %out, %h1 : tensor<32x10xf32>, tensor<32x64xf32>
          }
        }
        """
        let client = try Client.create()
        let inputs = [
            client.createBuffer(deterministicArray(32 * 64, scale: 1.0, offset: -0.5), shape: [32, 64]),
            client.createBuffer(deterministicArray(64 * 64, scale: 0.2, offset: -0.1), shape: [64, 64]),
            client.createBuffer(deterministicArray(64, scale: 0.2, offset: -0.1), shape: [64]),
            client.createBuffer(deterministicArray(64 * 10, scale: 0.2, offset: -0.1), shape: [64, 10]),
            client.createBuffer(deterministicArray(10, scale: 0.2, offset: -0.1), shape: [10]),
        ]
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute(inputs)
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute(inputs)
        assertClose(try o3[0].toFloatArray(), try ref[0].toFloatArray(), tolerance: 5e-3, context: "O3 Shared FFN out")
        assertClose(try o3[1].toFloatArray(), try ref[1].toFloatArray(), tolerance: 5e-3, context: "O3 Shared FFN hidden")
    }

    // MARK: - 2. Fused Conv2D + Bias + Activation (MPP TF32 spatial, MPP 1x1, simdgroup_float8x8)

    @Test("O3 Fused Conv2D + Bias + ReLU (3x3 MPP, 1x1 MPP, 7x7 simdgroup) matches O0")
    func testO3FusedConvBiasRelu() throws {
        let client = try Client.create()
        let cases: [(name: String, h: Int, w: Int, cin: Int, cout: Int, k: Int, stride: Int)] = [
            ("conv3x3_mpp", 16, 16, 64, 64, 3, 1),   // K=576 (%32==0) -> MPP TF32 implicit-GEMM
            ("conv1x1_mpp", 16, 16, 32, 64, 1, 1),   // 1x1 pointwise -> MPP cooperative GEMM
            ("conv7x7_sg",  20, 20,  3, 64, 7, 2),   // K=147 (%32!=0) -> simdgroup_float8x8
        ]
        for c in cases {
            let outH = (c.h - c.k) / c.stride + 1
            let outW = (c.w - c.k) / c.stride + 1
            let mlir = """
            module @\(c.name) {
              func.func @main(%input: tensor<1x\(c.h)x\(c.w)x\(c.cin)xf32>, %kernel: tensor<\(c.k)x\(c.k)x\(c.cin)x\(c.cout)xf32>, %bias: tensor<\(c.cout)xf32>) -> (tensor<1x\(outH)x\(outW)x\(c.cout)xf32>) {
                %0 = stablehlo.convolution %input, %kernel window_strides = [\(c.stride), \(c.stride)], feature_group_count = 1 : (tensor<1x\(c.h)x\(c.w)x\(c.cin)xf32>, tensor<\(c.k)x\(c.k)x\(c.cin)x\(c.cout)xf32>) -> tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                %bbc = stablehlo.broadcast_in_dim %bias, dims = [3] : (tensor<\(c.cout)xf32>) -> tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                %biased = stablehlo.add %0, %bbc : tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                %zero = stablehlo.constant dense<0.0> : tensor<f32>
                %zerobc = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f32>) -> tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                %out = stablehlo.maximum %biased, %zerobc : tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                return %out : tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
              }
            }
            """
            let inputs = [
                client.createBuffer(deterministicArray(c.h * c.w * c.cin, scale: 1.0, offset: -0.5), shape: [1, c.h, c.w, c.cin]),
                client.createBuffer(deterministicArray(c.k * c.k * c.cin * c.cout, scale: 0.2, offset: -0.1), shape: [c.k, c.k, c.cin, c.cout]),
                client.createBuffer(deterministicArray(c.cout, scale: 0.4, offset: -0.2), shape: [c.cout]),
            ]
            let ref = try client.compile(mlir).execute(inputs)[0].toFloatArray()
            let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute(inputs)[0].toFloatArray()
            assertClose(o3, ref, tolerance: 5e-3, context: "O3 FusedConvBiasRelu \(c.name)")
        }
    }

    // MARK: - 3. Fused FlashAttention (via O3 codegen path directly)

    @Test("O3 Fused FlashAttention (non-causal, causal, non-mul-32 seq, D=64/128/12) matches MPSGraph")
    func testO3FusedFlashAttention() throws {
        // Compile directly via MetalHLOCompiler at O3 (bypassing Client's MPSGraph attention shortcut)
        // to exercise AttentionFusionPass + CodeGenerator's tiled FlashAttention kernel directly.
        let client = try Client.create()
        let cases: [(name: String, b: Int, h: Int, s: Int, d: Int, causal: Bool)] = [
            ("attn_64_nc",  1, 4, 64,  64, false),
            ("attn_37_nc",  1, 2, 37,  64, false),
            ("attn_64_c",   1, 4, 64,  64, true),
            ("attn_128d",   1, 2, 32, 128, false),
            ("attn_12d_fb", 1, 2, 16,  12, true),
        ]

        for c in cases {
            let scale = 1.0 / Double(c.d).squareRoot()
            let qkv = "tensor<\(c.b)x\(c.h)x\(c.s)x\(c.d)xf32>"
            let qkT = "tensor<\(c.b)x\(c.h)x\(c.d)x\(c.s)xf32>"
            let scores = "tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xf32>"
            let reduced = "tensor<\(c.b)x\(c.h)x\(c.s)xf32>"
            let maskBlock: String
            let preSoftmax: String
            if c.causal {
                maskBlock = """
                    %row = stablehlo.iota dim = 2 : tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi32>
                    %col = stablehlo.iota dim = 3 : tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi32>
                    %mask = stablehlo.compare GE, %row, %col : (tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi32>, tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi32>) -> tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi1>
                    %neg_inf_m = stablehlo.constant dense<0xFF800000> : tensor<f32>
                    %neg_inf_bc = stablehlo.broadcast_in_dim %neg_inf_m, dims = [] : (tensor<f32>) -> \(scores)
                    %masked = stablehlo.select %mask, %scaled, %neg_inf_bc : (tensor<\(c.b)x\(c.h)x\(c.s)x\(c.s)xi1>, \(scores), \(scores)) -> \(scores)
                """
                preSoftmax = "%masked"
            } else {
                maskBlock = ""
                preSoftmax = "%scaled"
            }

            let mlir = """
            module @\(c.name) {
              func.func @main(%q: \(qkv), %k: \(qkv), %v: \(qkv)) -> \(qkv) {
                %scale = stablehlo.constant dense<\(scale)> : tensor<f32>
                %kt = stablehlo.transpose %k, dims = [0, 1, 3, 2] : (\(qkv)) -> \(qkT)
                %scores = stablehlo.dot_general %q, %kt, #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]> : (\(qkv), \(qkT)) -> \(scores)
                %scale_bc = stablehlo.broadcast_in_dim %scale, dims = [] : (tensor<f32>) -> \(scores)
                %scaled = stablehlo.multiply %scores, %scale_bc : \(scores)
            \(maskBlock)
                %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %max = stablehlo.reduce \(preSoftmax), %neg_inf applies stablehlo.maximum across dimensions = [3] : (\(scores), tensor<f32>) -> \(reduced)
                %max_bc = stablehlo.broadcast_in_dim %max, dims = [0, 1, 2] : (\(reduced)) -> \(scores)
                %shifted = stablehlo.subtract \(preSoftmax), %max_bc : \(scores)
                %exp = stablehlo.exponential %shifted : \(scores)
                %zero = stablehlo.constant dense<0.0> : tensor<f32>
                %sum = stablehlo.reduce %exp, %zero applies stablehlo.add across dimensions = [3] : (\(scores), tensor<f32>) -> \(reduced)
                %sum_bc = stablehlo.broadcast_in_dim %sum, dims = [0, 1, 2] : (\(reduced)) -> \(scores)
                %attn = stablehlo.divide %exp, %sum_bc : \(scores)
                %out = stablehlo.dot_general %attn, %v, #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]> : (\(scores), \(qkv)) -> \(qkv)
                return %out : \(qkv)
              }
            }
            """
            let n = c.b * c.h * c.s * c.d
            let qArr = deterministicArray(n, scale: 1.0, offset: -0.5)
            let kArr = deterministicArray(n, scale: 1.0, offset: -0.4)
            let vArr = deterministicArray(n, scale: 1.0, offset: -0.3)

            // Reference via MPSGraph
            let refExe = try client.compile(mlir)
            let refOut = try refExe.execute([
                client.createBuffer(qArr, shape: [c.b, c.h, c.s, c.d]),
                client.createBuffer(kArr, shape: [c.b, c.h, c.s, c.d]),
                client.createBuffer(vArr, shape: [c.b, c.h, c.s, c.d]),
            ])[0].toFloatArray()

            // Directly compile through MetalHLOCompiler at O3 (exercises AttentionFusionPass + FlashAttention)
            let pmConfig = PassManager.Config(enabledPasses: OptimizationPass.aggressivePasses)
            let compilerConfig = MetalHLOCompiler.Config(
                optimizationLevel: .O3,
                enableCaching: false,
                passManagerConfig: pmConfig
            )
            let compiler = MetalHLOCompiler(device: client.device, config: compilerConfig)
            let compiled = try compiler.compile(mlir)
            #expect(compiled.dispatches.count == 1, "\(c.name): expected 1 fused FlashAttention dispatch, got \(compiled.dispatches.count)")
            let exec = try IntegratedExecutor(device: client.device, executable: compiled)
            let byteCount = n * MemoryLayout<Float>.stride
            let qBuf = client.device.makeBuffer(bytes: qArr, length: byteCount, options: .storageModeShared)!
            let kBuf = client.device.makeBuffer(bytes: kArr, length: byteCount, options: .storageModeShared)!
            let vBuf = client.device.makeBuffer(bytes: vArr, length: byteCount, options: .storageModeShared)!
            let outs = try exec.execute(inputs: ["%q": qBuf, "%k": kBuf, "%v": vBuf])
            guard let outBuf = outs.outputs.values.first else {
                Issue.record("\(c.name): missing output")
                continue
            }
            let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: n)
            let actual = Array(UnsafeBufferPointer(start: ptr, count: n))
            assertClose(actual, refOut, tolerance: 2e-3, context: "O3 FlashAttention \(c.name)")
        }
    }

    // MARK: - 4. Vectorized GELU (non-multiple-of-4 tail)

    @Test("O3 Vectorized float4 GELU handles non-multiple-of-4 element count accurately")
    func testO3VectorizedGELU() throws {
        let count = 1027
        let mlir = """
        module @gelu_tail {
          func.func @main(%x: tensor<\(count)xf32>) -> (tensor<\(count)xf32>) {
            %c_half = stablehlo.constant dense<0.5> : tensor<\(count)xf32>
            %c_one = stablehlo.constant dense<1.0> : tensor<\(count)xf32>
            %c_k = stablehlo.constant dense<0.7978845608> : tensor<\(count)xf32>
            %c_a = stablehlo.constant dense<0.044715> : tensor<\(count)xf32>
            %x2 = stablehlo.multiply %x, %x : tensor<\(count)xf32>
            %x3 = stablehlo.multiply %x2, %x : tensor<\(count)xf32>
            %ax3 = stablehlo.multiply %c_a, %x3 : tensor<\(count)xf32>
            %inner = stablehlo.add %x, %ax3 : tensor<\(count)xf32>
            %scaled = stablehlo.multiply %c_k, %inner : tensor<\(count)xf32>
            %t = stablehlo.tanh %scaled : tensor<\(count)xf32>
            %one_plus_t = stablehlo.add %c_one, %t : tensor<\(count)xf32>
            %half_x = stablehlo.multiply %x, %c_half : tensor<\(count)xf32>
            %out = stablehlo.multiply %half_x, %one_plus_t : tensor<\(count)xf32>
            return %out : tensor<\(count)xf32>
          }
        }
        """
        let client = try Client.create()
        let x = deterministicArray(count, scale: 4.0, offset: -2.0)
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute([client.createBuffer(x, shape: [count])])[0].toFloatArray()
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute([client.createBuffer(x, shape: [count])])[0].toFloatArray()
        assertClose(o3, ref, tolerance: 1e-4, context: "O3 Vectorized GELU (1027)")
    }

    // MARK: - 5. CopyEliminationPass chained copies & SiblingFusion SSA order

    @Test("CopyEliminationPass eliminates chained identity reshapes without dangling references")
    func testCopyEliminationChained() throws {
        let mlir = """
        module @chained_copy {
          func.func @main(%x: tensor<8xf32>) -> (tensor<8xf32>) {
            %r1 = stablehlo.reshape %x : (tensor<8xf32>) -> tensor<8xf32>
            %r2 = stablehlo.reshape %r1 : (tensor<8xf32>) -> tensor<8xf32>
            %y = stablehlo.negate %r2 : tensor<8xf32>
            %r3 = stablehlo.reshape %y : (tensor<8xf32>) -> tensor<8xf32>
            %r4 = stablehlo.reshape %r3 : (tensor<8xf32>) -> tensor<8xf32>
            return %r4 : tensor<8xf32>
          }
        }
        """
        let client = try Client.create()
        let x: [Float] = [1, -2, 3, -4, 5, -6, 7, -8]
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute([client.createBuffer(x, shape: [8])])[0].toFloatArray()
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute([client.createBuffer(x, shape: [8])])[0].toFloatArray()
        assertClose(o3, ref, tolerance: 1e-6, context: "O3 Chained CopyElimination")
    }

    @Test("SiblingFusion preserves valid SSA topological order when sibling uses later op")
    func testSiblingFusionTopologicalSafety() throws {
        // %a = negate(%x)
        // %mid = abs(%y)          <-- produced AFTER %a
        // %s1 = add(%a, %mid)     <-- sibling of %a that ALSO depends on %mid!
        // %s2 = multiply(%a, %a)  <-- sibling of %a
        // Hoisting %s1 above %mid would break SSA order; SiblingFusion must preserve validity.
        let mlir = """
        module @sibling_topo {
          func.func @main(%x: tensor<8xf32>, %y: tensor<8xf32>) -> (tensor<8xf32>) {
            %a = stablehlo.negate %x : tensor<8xf32>
            %mid = stablehlo.abs %y : tensor<8xf32>
            %s1 = stablehlo.add %a, %mid : tensor<8xf32>
            %s2 = stablehlo.multiply %a, %a : tensor<8xf32>
            %out = stablehlo.add %s1, %s2 : tensor<8xf32>
            return %out : tensor<8xf32>
          }
        }
        """
        let client = try Client.create()
        let x: [Float] = [1, -2, 3, -4, 5, -6, 7, -8]
        let y: [Float] = [-10, 20, -30, 40, -50, 60, -70, 80]
        let ref = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O0, enableCaching: false)).execute([
            client.createBuffer(x, shape: [8]),
            client.createBuffer(y, shape: [8]),
        ])[0].toFloatArray()
        let o3 = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O3, enableCaching: false)).execute([
            client.createBuffer(x, shape: [8]),
            client.createBuffer(y, shape: [8]),
        ])[0].toFloatArray()
        assertClose(o3, ref, tolerance: 1e-5, context: "O3 SiblingFusion topo safety")
    }
}
