// JAX012CompatibilityTests.swift
// MetalHLOCoreTests
//
// Regression tests for compatibility issues discovered while verifying
// JAX 0.12.2, Flax 0.12.12, and Optax 0.2.9 on MetalHLO.

import Testing
import Foundation
@testable import MetalHLO
@testable import MetalHLOCore

@Suite("JAX 0.12 Compatibility Regressions", .serialized)
struct JAX012CompatibilityTests {

    @Test("Input-passthrough output retains buffer across MetalBufferCache recycling")
    func passthroughBufferLifetime() throws {
        let mlir = """
        module @passthrough {
          func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
            return %arg0 : tensor<4xf32>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))

        // Execute passthrough inside a scope so the input buffer is released
        // before another same-sized buffer is allocated from MetalBufferCache.
        let output: Buffer = try {
            let input = try client.createBuffer([1, 2, 3, 4] as [Float], shape: [4], elementType: .float32)
            let outs = try exe.execute([input])
            return outs[0]
        }()

        // Allocate several buffers of identical size with distinct data to
        // trigger cache reuse if the output's MTLBuffer were prematurely recycled.
        var distractors: [Buffer] = []
        for k in 0..<8 {
            let v = Float(100 + k)
            distractors.append(try client.createBuffer([v, v, v, v], shape: [4], elementType: .float32))
        }
        _ = distractors

        #expect(try output.toFloatArray() == [1, 2, 3, 4])
    }

    @Test("Parser skips sdy.mesh with nested trailing stablehlo.mesh attribute block")
    func parseSdyMeshTrailingAttributes() throws {
        let mlir = """
        module @sdy_mesh_attr {
          sdy.mesh @empty_mesh = <[]> {stablehlo.mesh = {axes = []}}
          func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
            %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
            return %0 : tensor<4xf32>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        let x = try client.createBuffer([1, 2, 3, 4] as [Float], shape: [4], elementType: .float32)
        let out = try exe.execute([x])
        #expect(try out[0].toFloatArray() == [2, 4, 6, 8])
    }

    @Test("stablehlo.fma parses and executes accurately across O0/O2/O3")
    func stablehloFma() throws {
        let mlir = """
        module @fma_test {
          func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> (tensor<4xf32>) {
            %0 = stablehlo.fma %arg0, %arg1, %arg2 : tensor<4xf32>
            %1 = stablehlo.fma %0, %arg1, %arg2 : tensor<4xf32>
            return %1 : tensor<4xf32>
          }
        }
        """
        let client = try Client.create()
        let a = try client.createBuffer([1, 2, 3, 4] as [Float], shape: [4], elementType: .float32)
        let b = try client.createBuffer([2, 3, 4, 5] as [Float], shape: [4], elementType: .float32)
        let c = try client.createBuffer([0.5, -1.0, 2.0, 0.25] as [Float], shape: [4], elementType: .float32)
        // %0 = [2.5, 5, 14, 20.25], %1 = %0 * b + c = [5.5, 14, 58, 101.5]
        let expected: [Float] = [5.5, 14.0, 58.0, 101.5]
        for level in [OptimizationLevel.O0, .O2, .O3] {
            let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: level))
            let out = try exe.execute([a, b, c])
            let got = try out[0].toFloatArray()
            for (g, e) in zip(got, expected) {
                #expect(abs(g - e) < 1e-5)
            }
        }
    }

    @Test("bfloat16 vectorized unary sqrt compiles and executes")
    func bfloat16VectorizedSqrt() throws {
        let mlir = """
        module @bf16_sqrt {
          func.func @main(%arg0: tensor<8xbf16>) -> (tensor<8xbf16>) {
            %0 = stablehlo.sqrt %arg0 : tensor<8xbf16>
            return %0 : tensor<8xbf16>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        // Encode [1, 4, 9, 16, 25, 36, 49, 64] as bf16 (upper 16 bits of IEEE f32)
        let floats: [Float] = [1, 4, 9, 16, 25, 36, 49, 64]
        let bf16Bits: [UInt16] = floats.map { UInt16($0.bitPattern >> 16) }
        let inputData = bf16Bits.withUnsafeBytes { Data($0) }
        let x = try client.createBuffer(bytes: inputData, shape: [8], elementType: .bfloat16)
        let out = try exe.execute([x])
        let outData = try out[0].toData()
        let outFloats: [Float] = outData.withUnsafeBytes { raw in
            raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
        }
        #expect(outFloats == [1, 2, 3, 4, 5, 6, 7, 8])
    }

    @Test("stablehlo.not on i1 performs logical NOT rather than bitwise ~int")
    func logicalNotOnI1() throws {
        let mlir = """
        module @bool_not {
          func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
            %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
            %b = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
            %gt = stablehlo.compare GT, %arg0, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
            %ng = stablehlo.not %gt : tensor<4xi1>
            %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
            %ones = stablehlo.broadcast_in_dim %one, dims = [] : (tensor<f32>) -> tensor<4xf32>
            %neg = stablehlo.constant dense<-1.000000e+00> : tensor<f32>
            %negs = stablehlo.broadcast_in_dim %neg, dims = [] : (tensor<f32>) -> tensor<4xf32>
            %res = stablehlo.select %ng, %ones, %negs : tensor<4xi1>, tensor<4xf32>
            return %res : tensor<4xf32>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        let x = try client.createBuffer([2.0, -3.0, 0.5, -0.1] as [Float], shape: [4], elementType: .float32)
        let out = try exe.execute([x])
        // gt = [T, F, T, F] -> not(gt) = [F, T, F, T] -> select = [-1, 1, -1, 1]
        #expect(try out[0].toFloatArray() == [-1, 1, -1, 1])
    }

    @Test("Narrow integer shifts (ui16) compile and execute without integer-promotion as_type error")
    func narrowIntegerShifts() throws {
        let mlir = """
        module @ui16_shifts {
          func.func @main(%arg0: tensor<4xui16>, %arg1: tensor<4xui16>) -> (tensor<4xui16>, tensor<4xui16>) {
            %0 = stablehlo.shift_right_logical %arg0, %arg1 : tensor<4xui16>
            %1 = stablehlo.shift_left %arg0, %arg1 : tensor<4xui16>
            return %0, %1 : tensor<4xui16>, tensor<4xui16>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        let vals: [UInt16] = [0x8000, 0x00F0, 0x1234, 0x00FF]
        let shifts: [UInt16] = [1, 4, 8, 16]
        let a = try client.createBuffer(bytes: vals.withUnsafeBytes { Data($0) }, shape: [4], elementType: .uint16)
        let b = try client.createBuffer(bytes: shifts.withUnsafeBytes { Data($0) }, shape: [4], elementType: .uint16)
        let outs = try exe.execute([a, b])
        let srl: [UInt16] = try outs[0].toData().withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        let shl: [UInt16] = try outs[1].toData().withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        #expect(srl == [0x4000, 0x000F, 0x0012, 0x0000])
        #expect(shl == [0x0000, 0x0F00, 0x3400, 0x0000])
    }

    @Test("Pretty-printed stablehlo.sort with ': i64' dimension suffix parses and executes")
    func sortWithKeywordIntTypeSuffix() throws {
        let mlir = """
        module @sort_i64_suffix {
          func.func @main(%arg0: tensor<5xf32>) -> (tensor<5xf32>) {
            %0 = stablehlo.sort %arg0, dimension = 0 : i64, is_stable = true ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %c = stablehlo.compare LT, %a, %b, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
              stablehlo.return %c : tensor<i1>
            }) : (tensor<5xf32>) -> tensor<5xf32>
            return %0 : tensor<5xf32>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        let x = try client.createBuffer([4, -1, 3, 2, 0] as [Float], shape: [5], elementType: .float32)
        let out = try exe.execute([x])
        #expect(try out[0].toFloatArray() == [-1, 0, 2, 3, 4])
    }

    @Test("Full scalar reduction broadcast to [1] preserves rank and feeds dynamic_update_slice")
    func scalarReduceBroadcastTo1AndDynamicUpdateSlice() throws {
        let mlir = """
        module @scalar_reduce_dus {
          func.func @main(%arg0: tensor<4xf32>) -> (tensor<3xf32>, tensor<1xf32>) {
            %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
            %sum = stablehlo.reduce(%arg0 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
            %sum1 = stablehlo.broadcast_in_dim %sum, dims = [] : (tensor<f32>) -> tensor<1xf32>
            %arr = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f32>) -> tensor<3xf32>
            %idx = stablehlo.constant dense<1> : tensor<i32>
            %updated = stablehlo.dynamic_update_slice %arr, %sum1, %idx : (tensor<3xf32>, tensor<1xf32>, tensor<i32>) -> tensor<3xf32>
            return %updated, %sum1 : tensor<3xf32>, tensor<1xf32>
          }
        }
        """
        let client = try Client.create()
        let exe = try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2))
        let x = try client.createBuffer([1, 2, 3, 4] as [Float], shape: [4], elementType: .float32)
        let outs = try exe.execute([x])
        #expect(outs[0].shape == [3])
        #expect(try outs[0].toFloatArray() == [0, 10, 0])
        #expect(outs[1].shape == [1])
        #expect(try outs[1].toFloatArray() == [10])
    }

    @Test("More than 32 live executables on one Client do not exceed Metal residency-set queue limit")
    func moreThan32LiveExecutables() throws {
        let client = try Client.create()
        var executables: [Executable] = []
        executables.reserveCapacity(40)
        for k in 1...40 {
            let mlir = """
            module @live_exe_\(k) {
              func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
                %c = stablehlo.constant dense<\(Float(k))> : tensor<f32>
                %b = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<f32>) -> tensor<4xf32>
                %0 = stablehlo.add %arg0, %b : tensor<4xf32>
                return %0 : tensor<4xf32>
              }
            }
            """
            executables.append(try client.compile(mlir, config: CompilationConfig(optimizationLevel: .O2)))
        }
        let x = try client.createBuffer([1, 2, 3, 4] as [Float], shape: [4], elementType: .float32)
        let out = try executables[39].execute([x])
        #expect(try out[0].toFloatArray() == [41, 42, 43, 44])
    }
}
