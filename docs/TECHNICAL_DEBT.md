# Technical Debt & Future Work

This document tracks known technical debt and planned improvements.

## Priority Legend

- **P0**: Critical — affects correctness or blocks releases
- **P1**: High — significant impact on maintainability or performance
- **P2**: Medium — important but not urgent
- **P3**: Low — nice to have

---

## P1: Modularization of Large Files

### Problem

Three core files have grown too large, concentrating too many responsibilities:

| File | Size | Responsibilities |
|------|------|-------------------|
| `CodeGenerator.swift` | ~485KB | Metal shader generation for all operators |
| `MPSGraphCompiler.swift` | ~277KB | MPSGraph lowering for all operators |
| `Parser.swift` | ~217KB | Lexing, parsing, verification, serialization |

### Proposed Split

#### CodeGenerator.swift →
- `CodeGenerator/` (directory)
  - `CodeGenerator.swift` — Main entry point, orchestration
  - `ElementwiseCodeGen.swift` — Element-wise operations
  - `MatmulCodeGen.swift` — Dot, dot_general, convolution
  - `ReductionCodeGen.swift` — Reduce, argmax, argmin
  - `AttentionCodeGen.swift` — FlashAttention, SDPA
  - `MemoryCodeGen.swift` — Buffer management, memory planning

#### MPSGraphCompiler.swift →
- `MPSGraphCompiler/` (directory)
  - `MPSGraphCompiler.swift` — Main entry point
  - `MPSGraphElementwise.swift` — Element-wise ops
  - `MPSGraphMatmul.swift` — Matmul, convolution
  - `MPSGraphControlFlow.swift` — While, if, case

#### Parser.swift →
- `Parser/` (already a directory)
  - `Parser.swift` — Main parsing logic
  - `Lexer.swift` — Tokenization (already separate)
  - `OperationParser.swift` — Operation-specific parsing
  - `TypeParser.swift` — Type parsing
  - `AttributeParser.swift` — Attribute parsing

### Migration Strategy

1. Create new files with extracted code
2. Update imports and access control
3. Verify tests pass after each extraction
4. Delete old monolithic file

---

## P1: Typed IR-Based Backend Routing

### Problem

Backend selection currently uses string matching:
```swift
if mlir.contains("stablehlo.dot_general") && mlir.contains("stablehlo.exponential") {
    // Route to attention backend
}
```

This is fragile and doesn't scale.

### Proposed Solution

Create a `BackendRouter` that uses typed IR analyses:

```swift
public struct BackendRouter {
    public static func selectBackend(
        for module: HLOModule,
        config: CompilationConfig
    ) -> Backend {
        let analysis = IRAnalysis.analyze(module)
        
        if analysis.hasControlFlow { return .mpsGraph }
        if analysis.attentionPatterns.isEmpty == false { 
            return selectAttentionBackend(analysis, config)
        }
        if analysis.convolutionOps.isEmpty == false {
            return selectConvolutionBackend(analysis, config)
        }
        return .customMetal
    }
}
```

### Migration Strategy

1. Create `IRAnalysis` struct with typed pattern detection
2. Create `BackendRouter` using IRAnalysis
3. Gradually replace string matching with router calls
4. Remove string matching code

---

## P2: Integration Test Failures

### Known Failures

#### MPP Cooperative Tensor Tests
- **Tests**: `PhaseBOptimizationTests`, `O3CorrectnessTests` (MPP-related)
- **Cause**: Require macOS 26+ / Apple9+ GPU with Metal 4 MPP support
- **Fix**: Run on compatible hardware or skip on unsupported runners

#### Conformance Test Failures
- **Tests**: `power.mlir`, `tan.mlir` (and possibly others)
- **Cause**: Under investigation — may be pre-existing or related to bytecode converter changes
- **Fix**: Debug individual test failures, compare against StableHLO reference

### Re-enabling Integration Tests

1. Fix or skip MPP-dependent tests on CI runners
2. Investigate and fix conformance test failures
3. Re-add `integration-tests` job to CI workflow

---

## P2: Semantic Versioning & Release Process

See [RELEASING.md](RELEASING.md) for the full release process.

### Action Items

- [ ] Configure branch protection on `main`
- [ ] Create first tagged release (v0.1.0)
- [ ] Set up automated changelog generation
- [ ] Create arm64 Python wheels

---

## P3: Performance Optimization

Per the holistic assessment, prioritize:

1. **End-to-end training step time** over isolated kernel wins
2. **Host dispatch overhead** reduction
3. **Memory efficiency** (StaticMemoryPlanner improvements)
4. **Compile latency** (bytecode conversion caching by hash)

---

## P3: Documentation Drift

### Known Issues

- README claims vs actual behavior for some operators
- Benchmark tables need date/commit/device labels
- Python README vs root README version discrepancies

### Action Items

- [ ] Audit README claims against code
- [ ] Add benchmark metadata (date, commit, device)
- [ ] Sync Python README with root README

---

## Completed Items

See [CHANGELOG.md](../CHANGELOG.md) for completed work.
