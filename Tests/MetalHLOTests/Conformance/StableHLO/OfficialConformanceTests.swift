// OfficialConformanceTests.swift
// MetalHLOTests
//
// Conformance tests using official StableHLO test suite from:
// https://github.com/openxla/stablehlo/tree/main/stablehlo/tests
//
// Directory structure mirrors official StableHLO:
// - tests/interpret/ - Interpreter conformance tests (99 files)
// - tests/math/      - Math operation tests
// - tests/transforms/ - Transformation tests

import Testing
import Foundation
@testable import MetalHLO

// Wrapper to serialize all Official test suites.
// Without this, each child @Suite runs in parallel with others,
// causing concurrent MPSGraph access that leads to signal 11 crashes.
@Suite("StableHLO Official Tests", .serialized)
enum StableHLOOfficialTestsWrapper {

// MARK: - Interpret Tests (Official Conformance)

@Suite("StableHLO Official: Interpret", .serialized)
struct OfficialInterpretTests {

    // MARK: - Core Math Operations

    @Test("abs.mlir - Absolute value")
    func testAbs() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("abs.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("Debug f64 test")
    func debugF64Test() async throws {
        let runner = try InterpretTestRunner()
        try await runner.runTestFileDebug("abs.mlir", testName: "abs_op_test_f64", category: .interpret)
    }

    @Test("Debug scalar f8 test (dot_general)")
    func debugScalarF8Test() async throws {
        // Tests scalar output (tensor<f8E3M4> -> tensor<f16>)
        let runner = try InterpretTestRunner()
        try await runner.runTestFileDebug("dot_general.mlir", testName: "add_op_test_f8E3M4", category: .interpret)
    }

    @Test("Debug transpose test")
    func debugTransposeTest() async throws {
        let runner = try InterpretTestRunner()
        try await runner.runTestFileDebug("transpose.mlir", testName: "transpose_op_test_si32", category: .interpret)
    }

    @Test("Debug ui8 test")
    func debugUi8Test() async throws {
        let runner = try InterpretTestRunner()
        try await runner.runTestFileDebug("add.mlir", testName: "add_op_test_ui8", category: .interpret)
    }

    @Test("Debug iota test")
    func debugIotaTest() async throws {
        let runner = try InterpretTestRunner()
        try await runner.runTestFileDebug("iota.mlir", testName: "iota_op_test_si8_dim_0", category: .interpret)
    }


    @Test("Debug compare test")
    func debugCompareTest() async throws {
        // This test was used for debugging - now just verify the fix works
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("compare.mlir", category: .interpret)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        print("Compare tests: Passed: \(passed), Skipped: \(skipped), Failed: \(failed)")
        #expect(failed == 0, "All compare tests should pass (excluding skipped)")
    }

    @Test("add.mlir - Addition")
    func testAdd() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("add.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("multiply.mlir - Multiplication")
    func testMultiply() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("multiply.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("subtract.mlir - Subtraction")
    func testSubtract() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("subtract.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("divide.mlir - Division")
    func testDivide() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("divide.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Unary Math Operations

    @Test("exponential.mlir - Exponential")
    func testExponential() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("exponential.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("log.mlir - Natural logarithm")
    func testLog() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("log.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("sqrt.mlir - Square root")
    func testSqrt() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("sqrt.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("negate.mlir - Negation")
    func testNegate() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("negate.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Trigonometric Operations

    @Test("sine.mlir - Sine")
    func testSine() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("sine.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("cosine.mlir - Cosine")
    func testCosine() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("cosine.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("tanh.mlir - Hyperbolic tangent")
    func testTanh() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("tanh.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Comparison Operations

    @Test("compare.mlir - Comparison operations")
    func testCompare() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("compare.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Shape Operations

    @Test("broadcast_in_dim.mlir - Broadcasting")
    func testBroadcastInDim() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("broadcast_in_dim.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("reshape.mlir - Reshape")
    func testReshape() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("reshape.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("concatenate.mlir - Concatenation")
    func testConcatenate() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("concatenate.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("transpose.mlir - Transpose")
    func testTranspose() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("transpose.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Reduction Operations

    @Test("reduce.mlir - Reduction")
    func testReduce() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("reduce.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Matrix Operations

    @Test("dot_general.mlir - General dot product")
    func testDotGeneral() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("dot_general.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("dot_general.mlir - Integer matmul with integrated backend")
    func testDotGeneralIntegerIntegrated() async throws {
        // Use the integrated backend which now supports native integer matmul
        let config = CompilationConfig(optimizationLevel: .O0)
        let runner = try InterpretTestRunner(config: config)
        let results = try await runner.runTestFile("dot_general.mlir", category: .interpret)

        // Print detailed results
        var integerPassed = 0
        var integerSkipped = 0
        var integerFailed = 0

        for result in results {
            // Check if this is an integer test (si64, si32, etc.)
            let isIntegerTest = result.testName.contains("si64") ||
                               result.testName.contains("si32") ||
                               result.testName.contains("ui64") ||
                               result.testName.contains("ui32")

            if isIntegerTest {
                print("Integer test: \(result.summary)")
                if result.errorMessage?.contains("SKIPPED") == true {
                    integerSkipped += 1
                } else if result.passed {
                    integerPassed += 1
                } else {
                    integerFailed += 1
                }
            }
        }

        print("\n=== Integer Matmul Summary (Integrated Backend) ===")
        print("Passed: \(integerPassed), Skipped: \(integerSkipped), Failed: \(integerFailed)")

        // With the integrated backend, integer matmul tests should run (not skip)
        #expect(integerPassed > 0 || integerFailed > 0, "Integer matmul tests should run with integrated backend")
    }

    // MARK: - Control Flow

    @Test("select.mlir - Select operation")
    func testSelect() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("select.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("clamp.mlir - Clamp operation")
    func testClamp() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("clamp.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Bitwise Operations

    @Test("and.mlir - Bitwise AND")
    func testAnd() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("and.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("or.mlir - Bitwise OR")
    func testOr() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("or.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    @Test("xor.mlir - Bitwise XOR")
    func testXor() async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile("xor.mlir", category: .interpret)

        printResults(results)

        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count
        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }

    // MARK: - Helpers

    private func printResults(_ results: [InterpretTestResult]) {
        let total = results.count
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "Unexpected test failures: \(failed)")
        #expect(passed > 0, "No tests passed (total=\(total), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Additional Math Operations

@Suite("StableHLO Official: Extended Math", .serialized)
struct OfficialExtendedMathTests {

    @Test("floor.mlir - Floor")
    func testFloor() async throws {
        try await runTestFile("floor.mlir")
    }

    @Test("ceil.mlir - Ceiling")
    func testCeil() async throws {
        try await runTestFile("ceil.mlir")
    }

    @Test("round_nearest_afz.mlir - Round away from zero")
    func testRoundNearestAfz() async throws {
        try await runTestFile("round_nearest_afz.mlir")
    }

    @Test("round_nearest_even.mlir - Round to nearest even")
    func testRoundNearestEven() async throws {
        try await runTestFile("round_nearest_even.mlir")
    }

    @Test("rsqrt.mlir - Reciprocal square root")
    func testRsqrt() async throws {
        try await runTestFile("rsqrt.mlir")
    }

    @Test("cbrt.mlir - Cube root")
    func testCbrt() async throws {
        try await runTestFile("cbrt.mlir")
    }

    @Test("power.mlir - Power")
    func testPower() async throws {
        try await runTestFile("power.mlir")
    }

    @Test("atan2.mlir - Arc tangent 2")
    func testAtan2() async throws {
        try await runTestFile("atan2.mlir")
    }

    @Test("tan.mlir - Tangent")
    func testTan() async throws {
        try await runTestFile("tan.mlir")
    }

    @Test("sign.mlir - Sign")
    func testSign() async throws {
        try await runTestFile("sign.mlir")
    }

    @Test("logistic.mlir - Logistic (sigmoid)")
    func testLogistic() async throws {
        try await runTestFile("logistic.mlir")
    }

    @Test("exponential_minus_one.mlir - exp(x) - 1")
    func testExponentialMinusOne() async throws {
        try await runTestFile("exponential_minus_one.mlir")
    }

    @Test("log_plus_one.mlir - log(1 + x)")
    func testLogPlusOne() async throws {
        try await runTestFile("log_plus_one.mlir")
    }

    @Test("is_finite.mlir - Is finite")
    func testIsFinite() async throws {
        try await runTestFile("is_finite.mlir")
    }

    @Test("maximum.mlir - Element-wise maximum")
    func testMaximum() async throws {
        try await runTestFile("maximum.mlir")
    }

    @Test("minimum.mlir - Element-wise minimum")
    func testMinimum() async throws {
        try await runTestFile("minimum.mlir")
    }

    @Test("remainder.mlir - Remainder")
    func testRemainder() async throws {
        try await runTestFile("remainder.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Bitwise and Logical Operations

@Suite("StableHLO Official: Bitwise & Logical", .serialized)
struct OfficialBitwiseTests {

    @Test("not.mlir - Bitwise NOT")
    func testNot() async throws {
        try await runTestFile("not.mlir")
    }

    @Test("popcnt.mlir - Population count")
    func testPopcnt() async throws {
        try await runTestFile("popcnt.mlir")
    }

    @Test("count_leading_zeros.mlir - Count leading zeros")
    func testCountLeadingZeros() async throws {
        try await runTestFile("count_leading_zeros.mlir")
    }

    @Test("shift_left.mlir - Shift left")
    func testShiftLeft() async throws {
        try await runTestFile("shift_left.mlir")
    }

    @Test("shift_right_arithmetic.mlir - Arithmetic shift right")
    func testShiftRightArithmetic() async throws {
        try await runTestFile("shift_right_arithmetic.mlir")
    }

    @Test("shift_right_logical.mlir - Logical shift right")
    func testShiftRightLogical() async throws {
        try await runTestFile("shift_right_logical.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Shape and Data Movement Operations

@Suite("StableHLO Official: Shape & Data Movement", .serialized)
struct OfficialShapeTests {

    @Test("pad.mlir - Pad")
    func testPad() async throws {
        try await runTestFile("pad.mlir")
    }

    @Test("reverse.mlir - Reverse")
    func testReverse() async throws {
        try await runTestFile("reverse.mlir")
    }

    @Test("iota.mlir - Iota")
    func testIota() async throws {
        try await runTestFile("iota.mlir")
    }

    @Test("constant.mlir - Constant")
    func testConstant() async throws {
        try await runTestFile("constant.mlir")
    }

    @Test("convert.mlir - Convert")
    func testConvert() async throws {
        try await runTestFile("convert.mlir")
    }

    @Test("bitcast_convert.mlir - Bitcast convert")
    func testBitcastConvert() async throws {
        try await runTestFile("bitcast_convert.mlir")
    }

    @Test("slice.mlir - Slice operation")
    func testSlice() async throws {
        try await runTestFile("slice.mlir")
    }

    // Note: gather, scatter work for simple patterns but official tests use
    // advanced features (batching dimensions, computation regions) that we don't support

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Reduction and Window Operations

@Suite("StableHLO Official: Reductions & Windows", .serialized)
struct OfficialReductionTests {

    @Test("reduce_precision.mlir - Reduce precision")
    func testReducePrecision() async throws {
        try await runTestFile("reduce_precision.mlir")
    }

    // Note: reduce_window, select_and_scatter disabled due to complex region handling

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Neural Network Operations

@Suite("StableHLO Official: Neural Network", .serialized)
struct OfficialNNTests {

    @Test("sort.mlir - Sort")
    func testSort() async throws {
        try await runTestFile("sort.mlir")
    }

    // Note: convolution disabled due to complex attribute handling

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Dynamic Shape Operations

@Suite("StableHLO Official: Dynamic Shapes", .serialized)
struct OfficialDynamicTests {

    @Test("dynamic_slice.mlir - Dynamic slice")
    func testDynamicSlice() async throws {
        // Note: Works when slice_sizes equal input dimensions (start indices clamped to 0)
        try await runTestFile("dynamic_slice.mlir")
    }

    @Test("dynamic_reshape.mlir - Dynamic reshape")
    func testDynamicReshape() async throws {
        try await runTestFile("dynamic_reshape.mlir")
    }

    @Test("dynamic_broadcast_in_dim.mlir - Dynamic broadcast")
    func testDynamicBroadcast() async throws {
        try await runTestFile("dynamic_broadcast_in_dim.mlir")
    }

    @Test("dynamic_iota.mlir - Dynamic iota")
    func testDynamicIota() async throws {
        try await runTestFile("dynamic_iota.mlir")
    }

    @Test("get_dimension_size.mlir - Get dimension size")
    func testGetDimensionSize() async throws {
        try await runTestFile("get_dimension_size.mlir")
    }

    // Note: dynamic_update_slice, dynamic_gather, dynamic_pad, dynamic_conv
    // disabled - require runtime tensor index reading which MPS doesn't support

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Control Flow Operations

@Suite("StableHLO Official: Control Flow", .serialized)
struct OfficialControlFlowTests {

    @Test("if.mlir - If conditional")
    func testIf() async throws {
        try await runTestFile("if.mlir")
    }

    @Test("while.mlir - While loop")
    func testWhile() async throws {
        try await runTestFile("while.mlir")
    }

    @Test("case.mlir - Case/switch")
    func testCase() async throws {
        try await runTestFile("case.mlir")
    }

    @Test("call.mlir - Function call")
    func testCall() async throws {
        try await runTestFile("call.mlir")
    }

    @Test("map.mlir - Map")
    func testMap() async throws {
        try await runTestFile("map.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Complex Number Operations (expected to skip)

@Suite("StableHLO Official: Complex Numbers", .serialized)
struct OfficialComplexTests {

    @Test("complex.mlir - Complex construction")
    func testComplex() async throws {
        try await runTestFile("complex.mlir")
    }

    @Test("real.mlir - Real part")
    func testReal() async throws {
        try await runTestFile("real.mlir")
    }

    @Test("imag.mlir - Imaginary part")
    func testImag() async throws {
        try await runTestFile("imag.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Tuple Operations

@Suite("StableHLO Official: Tuples", .serialized)
struct OfficialTupleTests {

    @Test("tuple_and_get_tuple_element.mlir - Tuple operations")
    func testTuple() async throws {
        try await runTestFile("tuple_and_get_tuple_element.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Quantization Operations

@Suite("StableHLO Official: Quantization", .serialized)
struct OfficialQuantizationTests {

    @Test("quantized_ops.mlir - Quantized operations")
    func testQuantizedOps() async throws {
        try await runTestFile("quantized_ops.mlir")
    }

    private func runTestFile(_ filename: String) async throws {
        let runner = try InterpretTestRunner()
        let results = try await runner.runTestFile(filename, category: .interpret)
        assertStrictResults(results, filename: filename)
    }

    private func assertStrictResults(_ results: [InterpretTestResult], filename: String) {
        let passed = results.filter { $0.passed }.count
        let skipped = results.filter { $0.errorMessage?.contains("SKIPPED") == true }.count
        let failed = results.filter { !$0.passed && $0.errorMessage?.contains("SKIPPED") != true }.count

        #expect(failed == 0, "\(filename): \(failed) test(s) failed")
        #expect(passed > 0, "\(filename): No tests passed (total=\(results.count), skipped=\(skipped))")
        if skipped > 0 {
            print("WARNING: \(filename): \(skipped) test(s) skipped (may be expected for unsupported types)")
        }
    }
}

// MARK: - Batch Test Runner

@Suite("StableHLO Official: Batch Runner", .serialized)
struct OfficialBatchTests {

    @Test("Download and list interpret tests")
    func downloadInterpretTests() async throws {
        let manager = OfficialTestManager.shared

        // List available tests
        let files = try await manager.listTestFiles(in: .interpret)

        print("Available interpret tests: \(files.count)")
        for file in files.prefix(20) {
            print("  - \(file)")
        }
        if files.count > 20 {
            print("  ... and \(files.count - 20) more")
        }

        #expect(files.count > 50, "Should have at least 50 interpret tests")
    }

    @Test("Run priority interpret tests")
    func runPriorityInterpretTests() async throws {
        let runner = try InterpretTestRunner()

        // Priority operations for LLM workloads
        let priorityTests = [
            "abs.mlir",
            "add.mlir",
            "multiply.mlir",
            "divide.mlir",
            "exponential.mlir",
            "tanh.mlir",
            "negate.mlir",
        ]

        var totalPassed = 0
        var totalFailed = 0
        var totalSkipped = 0

        for testFile in priorityTests {
            print("\n=== Testing \(testFile) ===")

            do {
                let results = try await runner.runTestFile(testFile, category: .interpret)

                for result in results {
                    if result.errorMessage?.contains("SKIPPED") == true {
                        totalSkipped += 1
                        print("  SKIP: \(result.testName)")
                    } else if result.passed {
                        totalPassed += 1
                        print("  PASS: \(result.testName)")
                    } else {
                        totalFailed += 1
                        print("  FAIL: \(result.testName) - \(result.errorMessage ?? "unknown")")
                    }
                }
            } catch {
                print("  ERROR: \(error)")
                totalFailed += 1
            }
        }

        print("\n=== Final Summary ===")
        print("Passed: \(totalPassed)")
        print("Skipped: \(totalSkipped)")
        print("Failed: \(totalFailed)")

        // At least some tests should pass
        #expect(totalPassed > 0, "At least some priority tests should pass")
    }

    @Test("Run ALL interpret tests (comprehensive)", .disabled("Runs 50+ files through MPSGraph; causes resource exhaustion when combined with other suites"))
    func runAllInterpretTests() async throws {
        let runner = try InterpretTestRunner()
        let manager = OfficialTestManager.shared

        // Get all test files
        let allTests = try await manager.listTestFiles(in: .interpret)

        // Skip tests that require features we can't support or cause crashes
        let skipFiles = [
            // Distributed/collective operations (require multi-device)
            "all_gather.mlir", "all_reduce.mlir", "all_to_all.mlir",
            "collective_broadcast.mlir", "collective_permute.mlir",
            "reduce_scatter.mlir", "partition_id.mlir", "replica_id.mlir",
            // I/O operations
            "infeed.mlir", "outfeed.mlir", "send_recv.mlir",
            // Synchronization primitives
            "after_all.mlir", "optimization_barrier.mlir",
            // Testing infrastructure (not actual ops)
            "check.mlir", "printing.mlir", "probe.mlir",
            "api_input_arguments.mlir", "composite.mlir",
            // Operations with advanced features we don't support
            // (batching dimensions, computation regions, dynamic shapes)
            "scatter.mlir", "gather.mlir",  // Work for simple patterns but official tests use advanced features
            "dynamic_update_slice.mlir", "dynamic_gather.mlir",
            "dynamic_pad.mlir", "dynamic_conv.mlir",
            "reduce_window.mlir", "select_and_scatter.mlir",
            // Convolution tests - complex attribute handling
            "convolution.mlir",
            // Control flow with nested regions - causes MPSGraph issues
            "while.mlir", "if.mlir", "case.mlir", "map.mlir",
            // Sorting - requires computation regions
            "sort.mlir",
            // Quantized operations - not supported
            "quantized_ops.mlir",
            // Tuple operations - not supported in MPSGraph
            "tuple_and_get_tuple_element.mlir",
            // Complex number operations - MPSGraph aborts on complex types
            "complex.mlir", "real.mlir", "imag.mlir",
        ]

        var totalPassed = 0
        var totalFailed = 0
        var totalSkipped = 0
        var totalError = 0
        var failedTests: [(String, String)] = []

        // Limit test count to prevent memory exhaustion (MPSGraph can leak resources)
        let maxTests = 50
        var testCount = 0

        for testFile in allTests {
            if skipFiles.contains(testFile) {
                totalSkipped += 1
                continue
            }

            // Limit total tests to prevent resource exhaustion
            if testCount >= maxTests {
                print("Reached max test limit (\(maxTests)), stopping early")
                break
            }

            do {
                let results = try await runner.runTestFile(testFile, category: .interpret)
                testCount += 1

                for result in results {
                    if result.errorMessage?.contains("SKIPPED") == true {
                        totalSkipped += 1
                    } else if result.passed {
                        totalPassed += 1
                    } else {
                        totalFailed += 1
                        failedTests.append((result.testName, result.errorMessage ?? "unknown"))
                    }
                }
            } catch {
                totalError += 1
                failedTests.append((testFile, "ERROR: \(error)"))
            }
        }

        print("\n========================================")
        print("=== COMPREHENSIVE TEST SUMMARY ===")
        print("========================================")
        print("Total test files: \(allTests.count)")
        print("Passed: \(totalPassed)")
        print("Skipped: \(totalSkipped)")
        print("Failed: \(totalFailed)")
        print("Errors: \(totalError)")

        if !failedTests.isEmpty {
            print("\n--- Failed Tests ---")
            for (test, msg) in failedTests.prefix(20) {
                print("  \(test): \(msg.prefix(80))")
            }
            if failedTests.count > 20 {
                print("  ... and \(failedTests.count - 20) more failures")
            }
        }

        // Calculate pass rate (excluding skipped)
        let tested = totalPassed + totalFailed + totalError
        if tested > 0 {
            let passRate = Double(totalPassed) / Double(tested) * 100
            print("\nPass rate: \(String(format: "%.1f", passRate))%")
        }
    }
}

} // end StableHLOOfficialTestsWrapper
