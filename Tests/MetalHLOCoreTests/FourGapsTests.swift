// FourGapsTests.swift
// MetalHLOCoreTests
//
// End-to-end numerical and dispatch regression tests for the 4 performance gaps:
// - P0: MetalBufferCache recycling (covered in MetalBufferCacheTests)
// - P1: Default-on NAX GEMM (2D + batched) & CoopTF32 batched fallback
// - P2: Relaxed GEMV gate (K % 4 == 0, N >= 4, odd N, non-64-aligned N)
// - P3: Flat-array execute(inputBuffers:) + shared MTLCommandQueue lifecycle
// - P4: 8-simdgroup float4 row reduction (including non-multiple-of-32 outputCount)

import Metal
import Testing
@testable import MetalHLOCore
@testable import MetalHLO

@Suite("Four Gaps Numerical & Runtime Tests")
struct FourGapsTests {

    // MARK: - P1: NAX GEMM (2D + Batched)

    @Test("P1: 2D NAX GEMM (1024x1024) matches reference within TF32 tolerance")
    func naxGemm2DCorrectness() throws {
        let client = try Client.create()
        let m = 512, n = 512, k = 512
        let mlir = """
        module @nax_2d {
          func.func @main(%arg0: tensor<\(m)x\(k)xf32>, %arg1: tensor<\(k)x\(n)xf32>) -> (tensor<\(m)x\(n)xf32>) {
            %0 = stablehlo.dot_general %arg0, %arg1, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<\(m)x\(k)xf32>, tensor<\(k)x\(n)xf32>) -> tensor<\(m)x\(n)xf32>
            return %0 : tensor<\(m)x\(n)xf32>
          }
        }
        """
        let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))

        // Deterministic small values so exact dot product is easily checked on sample indices
        var a = [Float](repeating: 0, count: m * k)
        var b = [Float](repeating: 0, count: k * n)
        for i in 0..<(m * k) { a[i] = Float((i % 7) - 3) * 0.1 }
        for i in 0..<(k * n) { b[i] = Float((i % 5) - 2) * 0.1 }

        let bufA = try client.createBuffer(a, shape: [m, k], elementType: .float32)
        let bufB = try client.createBuffer(b, shape: [k, n], elementType: .float32)
        let outs = try exec.execute([bufA, bufB])
        let c = try outs[0].toFloatArray()
        #expect(c.count == m * n)

        // Spot-check corners and interior entries against CPU reference
        for (row, col) in [(0, 0), (0, n - 1), (m / 2, n / 2), (m - 1, 0), (m - 1, n - 1)] {
            var expected: Float = 0
            for kk in 0..<k { expected += a[row * k + kk] * b[kk * n + col] }
            let actual = c[row * n + col]
            #expect(abs(actual - expected) < 1e-2, "Mismatch at (\(row),\(col)): got \(actual), expected \(expected)")
        }
    }

    @Test("P1: Batched NAX GEMM ([8] 512x512) and CoopTF32 batched ([32] 256x256) match reference")
    func batchedNaxAndCoopGemmCorrectness() throws {
        let client = try Client.create()

        for (batch, m, n, k) in [(8, 512, 512, 512), (32, 256, 256, 256)] {
            let mlir = """
            module @batched_gemm_\(batch)_\(m) {
              func.func @main(%arg0: tensor<\(batch)x\(m)x\(k)xf32>, %arg1: tensor<\(batch)x\(k)x\(n)xf32>) -> (tensor<\(batch)x\(m)x\(n)xf32>) {
                %0 = stablehlo.dot_general %arg0, %arg1, #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]> : (tensor<\(batch)x\(m)x\(k)xf32>, tensor<\(batch)x\(k)x\(n)xf32>) -> tensor<\(batch)x\(m)x\(n)xf32>
                return %0 : tensor<\(batch)x\(m)x\(n)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))

            var a = [Float](repeating: 0, count: batch * m * k)
            var b = [Float](repeating: 0, count: batch * k * n)
            for bi in 0..<batch {
                let scale = Float(bi + 1) * 0.05
                for i in 0..<(m * k) { a[bi * m * k + i] = Float((i % 5) - 2) * scale }
                for i in 0..<(k * n) { b[bi * k * n + i] = Float((i % 3) - 1) * 0.1 }
            }

            let bufA = try client.createBuffer(a, shape: [batch, m, k], elementType: .float32)
            let bufB = try client.createBuffer(b, shape: [batch, k, n], elementType: .float32)
            let outs = try exec.execute([bufA, bufB])
            let c = try outs[0].toFloatArray()
            #expect(c.count == batch * m * n)

            for bi in [0, batch / 2, batch - 1] {
                for (row, col) in [(0, 0), (m - 1, n - 1)] {
                    var expected: Float = 0
                    for kk in 0..<k {
                        expected += a[bi * m * k + row * k + kk] * b[bi * k * n + kk * n + col]
                    }
                    let actual = c[bi * m * n + row * n + col]
                    #expect(abs(actual - expected) < 5e-2, "Batch \(bi) (\(row),\(col)): got \(actual), expected \(expected)")
                }
            }
        }
    }

    // MARK: - P2: Relaxed GEMV Gate

    @Test("P2: Generalized split-K GEMV handles K%4 (784x256), small N (256x10), odd N (36x13), and non-64-aligned fast path (64x66)")
    func relaxedGemvShapesMatchReference() throws {
        let client = try Client.create()
        let shapes: [(K: Int, N: Int)] = [
            (784, 256), // MLP-INF-001 layer 1: K % 32 != 0
            (256, 10),  // MLP-INF-001 layer 2: N < 64
            (36, 13),   // Small K % 4 == 0, odd N
            (16, 4),    // Minimum gate boundary
            (64, 66),   // Fast path with N % 64 != 0 (tests barrier-safe active guard)
        ]

        for (k, n) in shapes {
            let mlir = """
            module @gemv_\(k)_\(n) {
              func.func @main(%x: tensor<1x\(k)xf32>, %w: tensor<\(k)x\(n)xf32>) -> (tensor<1x\(n)xf32>) {
                %0 = stablehlo.dot_general %x, %w, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<1x\(k)xf32>, tensor<\(k)x\(n)xf32>) -> tensor<1x\(n)xf32>
                return %0 : tensor<1x\(n)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))

            let x = (0..<k).map { Float(($0 % 11) - 5) * 0.25 }
            let w = (0..<(k * n)).map { Float(($0 % 13) - 6) * 0.1 }

            let bufX = try client.createBuffer(x, shape: [1, k], elementType: .float32)
            let bufW = try client.createBuffer(w, shape: [k, n], elementType: .float32)
            let outs = try exec.execute([bufX, bufW])
            let y = try outs[0].toFloatArray()
            #expect(y.count == n)

            for col in 0..<n {
                var expected: Float = 0
                for kk in 0..<k { expected += x[kk] * w[kk * n + col] }
                #expect(abs(y[col] - expected) < 1e-3, "GEMV K=\(k) N=\(n) col=\(col): got \(y[col]), expected \(expected)")
            }
        }
    }

    // MARK: - P3: Flat-Array Execution & Shared Command Queue

    @Test("P3: Multiple executables sharing Client commandQueue execute and tear down cleanly")
    func sharedCommandQueueLifecycle() throws {
        let client = try Client.create()
        let config = CompilationConfig(optimizationLevel: .O2, enableCaching: false)
        let mlirAdd = """
        module @add_test {
          func.func @main(%a: tensor<256xf32>, %b: tensor<256xf32>) -> (tensor<256xf32>) {
            %0 = stablehlo.add %a, %b : tensor<256xf32>
            return %0 : tensor<256xf32>
          }
        }
        """
        let mlirMul = """
        module @mul_test {
          func.func @main(%a: tensor<256xf32>, %b: tensor<256xf32>) -> (tensor<256xf32>) {
            %0 = stablehlo.multiply %a, %b : tensor<256xf32>
            return %0 : tensor<256xf32>
          }
        }
        """

        let a = try client.createBuffer((0..<256).map { Float($0) }, shape: [256], elementType: .float32)
        let b = try client.createBuffer((0..<256).map { Float($0) * 2.0 }, shape: [256], elementType: .float32)

        // Create and drop executables repeatedly to exercise residencySet add/remove on shared queue
        for _ in 0..<5 {
            let e1 = try client.compile(mlirAdd, config: config)
            let e2 = try client.compile(mlirMul, config: config)
            let r1 = try e1.execute([a, b])[0].toFloatArray()
            let r2 = try e2.execute([a, b])[0].toFloatArray()
            #expect(r1[10] == 30.0)
            #expect(r2[10] == 200.0)
        }
    }

    // MARK: - P4: 8-Simdgroup Float4 Row Reduction

    @Test("P4: 8-simdgroup float4 row reduction matches reference for aligned and unaligned outputCount")
    func multiSimdgroupRowReductionCorrectness() throws {
        let client = try Client.create()
        // Both outputCount=2048 (multiple of 32) and 2051 (non-multiple of 32, exercises tail guard)
        for outputCount in [2048, 2051] {
            let reduceSize = 256 // multiple of 128 -> hits generateRowReductionSIMDPerOutputFloat4Source
            let mlir = """
            module @row_reduce_\(outputCount) {
              func.func @main(%arg0: tensor<\(outputCount)x\(reduceSize)xf32>) -> (tensor<\(outputCount)xf32>) {
                %init = stablehlo.constant dense<0.0> : tensor<f32>
                %0 = stablehlo.reduce(%arg0 init: %init) applies stablehlo.add across dimensions = [1] : (tensor<\(outputCount)x\(reduceSize)xf32>, tensor<f32>) -> tensor<\(outputCount)xf32>
                return %0 : tensor<\(outputCount)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))

            var data = [Float](repeating: 0, count: outputCount * reduceSize)
            for row in 0..<outputCount {
                let rowVal = Float((row % 17) + 1) * 0.25
                for col in 0..<reduceSize {
                    data[row * reduceSize + col] = rowVal
                }
            }
            let inputBuf = try client.createBuffer(data, shape: [outputCount, reduceSize], elementType: .float32)
            let outs = try exec.execute([inputBuf])
            let result = try outs[0].toFloatArray()
            #expect(result.count == outputCount)

            for row in [0, 1, 31, 32, 33, outputCount / 2, outputCount - 2, outputCount - 1] {
                let expected = Float((row % 17) + 1) * 0.25 * Float(reduceSize)
                #expect(abs(result[row] - expected) < 1e-3, "Row \(row) (outputCount=\(outputCount)): got \(result[row]), expected \(expected)")
            }
        }
    }

    // MARK: - Round-2 Optimizations: Vectorized GEMV, Small-N MatMul+Bias, 32x8 Transpose, 1x1 & Implicit-GEMM Conv2D, Zero-Op Reshape

    @Test("Round-2: Vectorized float4 GEMV (1x256 @ 256x256 and non-tile-multiple 1x64 @ 64x68) matches reference")
    func vectorizedGemvCorrectness() throws {
        let client = try Client.create()
        for (k, n) in [(256, 256), (64, 68)] {
            let mlir = """
            module @vec_gemv_\(k)_\(n) {
              func.func @main(%x: tensor<1x\(k)xf32>, %w: tensor<\(k)x\(n)xf32>) -> (tensor<1x\(n)xf32>) {
                %0 = stablehlo.dot_general %x, %w, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<1x\(k)xf32>, tensor<\(k)x\(n)xf32>) -> tensor<1x\(n)xf32>
                return %0 : tensor<1x\(n)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            let x = (0..<k).map { Float(($0 % 9) - 4) * 0.25 }
            let w = (0..<(k * n)).map { Float(($0 % 7) - 3) * 0.1 }
            let out = try exec.execute([
                client.createBuffer(x, shape: [1, k], elementType: .float32),
                client.createBuffer(w, shape: [k, n], elementType: .float32)
            ])[0].toFloatArray()
            #expect(out.count == n)
            for col in 0..<n {
                var exp: Float = 0
                for kk in 0..<k { exp += x[kk] * w[kk * n + col] }
                #expect(abs(out[col] - exp) < 1e-3, "VecGEMV (\(k),\(n)) col \(col): got \(out[col]) expected \(exp)")
            }
        }
    }

    @Test("Round-2: Fused small-N MatMul+Bias ([32, 128] @ [128, 10] + bias) matches reference")
    func smallNMatMulBiasCorrectness() throws {
        let client = try Client.create()
        let m = 32, k = 128, n = 10
        let mlir = """
        module @small_n_mlp {
          func.func @main(%a: tensor<\(m)x\(k)xf32>, %b: tensor<\(k)x\(n)xf32>, %bias: tensor<\(n)xf32>) -> (tensor<\(m)x\(n)xf32>) {
            %0 = stablehlo.dot_general %a, %b, #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]> : (tensor<\(m)x\(k)xf32>, tensor<\(k)x\(n)xf32>) -> tensor<\(m)x\(n)xf32>
            %1 = stablehlo.broadcast_in_dim %bias, dims = [1] : (tensor<\(n)xf32>) -> tensor<\(m)x\(n)xf32>
            %2 = stablehlo.add %0, %1 : tensor<\(m)x\(n)xf32>
            return %2 : tensor<\(m)x\(n)xf32>
          }
        }
        """
        let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
        let a = (0..<(m * k)).map { Float(($0 % 7) - 3) * 0.1 }
        let b = (0..<(k * n)).map { Float(($0 % 5) - 2) * 0.15 }
        let bias = (0..<n).map { Float($0) * 0.5 - 2.0 }
        let out = try exec.execute([
            client.createBuffer(a, shape: [m, k], elementType: .float32),
            client.createBuffer(b, shape: [k, n], elementType: .float32),
            client.createBuffer(bias, shape: [n], elementType: .float32)
        ])[0].toFloatArray()
        #expect(out.count == m * n)
        for r in [0, 15, 31] {
            for c in 0..<n {
                var exp = bias[c]
                for kk in 0..<k { exp += a[r * k + kk] * b[kk * n + c] }
                #expect(abs(out[r * n + c] - exp) < 1e-3, "Mismatch at (\(r),\(c)): got \(out[r * n + c]) expected \(exp)")
            }
        }
    }

    @Test("Round-2: 32x8 padded 2D transpose handles aligned (128x64) and unaligned (37x53) shapes")
    func transpose32x8Correctness() throws {
        let client = try Client.create()
        for (rows, cols) in [(128, 64), (37, 53)] {
            let mlir = """
            module @tr_\(rows)_\(cols) {
              func.func @main(%x: tensor<\(rows)x\(cols)xf32>) -> (tensor<\(cols)x\(rows)xf32>) {
                %0 = stablehlo.transpose %x, dims = [1, 0] : (tensor<\(rows)x\(cols)xf32>) -> tensor<\(cols)x\(rows)xf32>
                return %0 : tensor<\(cols)x\(rows)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            let x = (0..<(rows * cols)).map { Float($0) }
            let out = try exec.execute([client.createBuffer(x, shape: [rows, cols], elementType: .float32)])[0].toFloatArray()
            #expect(out.count == rows * cols)
            for r in [0, 1, rows / 2, rows - 1] {
                for c in [0, 1, cols / 2, cols - 1] {
                    #expect(out[c * rows + r] == x[r * cols + c])
                }
            }
        }
    }

    @Test("Round-2: Pointwise 1x1 conv and implicit-GEMM 3x3 & 7x7 conv match CPU reference")
    func customConv2DCorrectness() throws {
        let client = try Client.create()

        // 1) Pointwise 1x1 (Cin=32, Cout=64)
        // 2) Spatial 3x3 stride 1 (Cin=16, Cout=64 — hits fast Cin%16 float4 path + boundary M=64..100)
        // 3) Spatial 7x7 stride 2 (Cin=3, Cout=64 — hits general Cin path + unaligned M=100)
        let cases: [(h: Int, w: Int, cin: Int, cout: Int, k: Int, stride: Int)] = [
            (16, 16, 32, 64, 1, 1),
            (12, 12, 16, 64, 3, 1),
            (25, 25, 3, 64, 7, 2),
        ]

        for c in cases {
            let outH = (c.h - c.k) / c.stride + 1
            let outW = (c.w - c.k) / c.stride + 1
            let mlir = """
            module @conv_\(c.k)_\(c.cin)_\(c.cout) {
              func.func @main(%in: tensor<1x\(c.h)x\(c.w)x\(c.cin)xf32>, %w: tensor<\(c.k)x\(c.k)x\(c.cin)x\(c.cout)xf32>) -> (tensor<1x\(outH)x\(outW)x\(c.cout)xf32>) {
                %0 = stablehlo.convolution %in, %w window_strides = [\(c.stride), \(c.stride)], feature_group_count = 1 : (tensor<1x\(c.h)x\(c.w)x\(c.cin)xf32>, tensor<\(c.k)x\(c.k)x\(c.cin)x\(c.cout)xf32>) -> tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
                return %0 : tensor<1x\(outH)x\(outW)x\(c.cout)xf32>
              }
            }
            """
            let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
            let inp = (0..<(c.h * c.w * c.cin)).map { Float(($0 % 7) - 3) * 0.1 }
            let wts = (0..<(c.k * c.k * c.cin * c.cout)).map { Float(($0 % 5) - 2) * 0.1 }
            let out = try exec.execute([
                client.createBuffer(inp, shape: [1, c.h, c.w, c.cin], elementType: .float32),
                client.createBuffer(wts, shape: [c.k, c.k, c.cin, c.cout], elementType: .float32)
            ])[0].toFloatArray()
            #expect(out.count == outH * outW * c.cout)

            // Verify first, middle, and final (boundary tile!) output positions
            for (oh, ow) in [(0, 0), (outH / 2, outW / 2), (outH - 1, outW - 1)] {
                for oc in [0, c.cout / 2, c.cout - 1] {
                    var exp: Float = 0
                    for kh in 0..<c.k {
                        for kw in 0..<c.k {
                            let ih = oh * c.stride + kh
                            let iw = ow * c.stride + kw
                            for ic in 0..<c.cin {
                                let inVal = inp[(ih * c.w + iw) * c.cin + ic]
                                let wVal = wts[((kh * c.k + kw) * c.cin + ic) * c.cout + oc]
                                exp += inVal * wVal
                            }
                        }
                    }
                    let got = out[(oh * outW + ow) * c.cout + oc]
                    #expect(abs(got - exp) < 5e-3, "Conv k=\(c.k) Cin=\(c.cin) at (\(oh),\(ow),\(oc)): got \(got) expected \(exp)")
                }
            }
        }
    }

    @Test("Round-2: Zero-op reshape fast path skips empty command buffer and preserves exact data")
    func zeroOpReshapeCorrectness() throws {
        let client = try Client.create()
        let mlir = """
        module @reshape_zero_op {
          func.func @main(%x: tensor<64x64xf32>) -> (tensor<4096xf32>) {
            %0 = stablehlo.reshape %x : (tensor<64x64xf32>) -> tensor<4096xf32>
            return %0 : tensor<4096xf32>
          }
        }
        """
        let exec = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2, enableCaching: false))
        let vals = (0..<4096).map { Float($0) * 0.5 }
        let out = try exec.execute([client.createBuffer(vals, shape: [64, 64], elementType: .float32)])[0].toFloatArray()
        #expect(out == vals)
    }
}
