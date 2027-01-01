# MetalHLO Architecture

This document describes the high-level architecture of MetalHLO.

## Overview

MetalHLO compiles and executes [StableHLO](https://github.com/openxla/stablehlo) MLIR programs on Apple Silicon GPUs. It provides three API surfaces:

- **Swift API** (`MetalHLO` module): Native Swift interface
- **C API** (`CMetalHLO` module): C/C++ interop
- **PJRT plugin** (`PJRTMetalHLO` module): JAX/XLA integration via PJRT C API

## Compilation Pipeline

```
StableHLO MLIR Text/Bytecode
         │
         ▼
┌─────────────────┐
│  Frontend       │
│  - Parser.swift │  Text → HLOModule IR
│  - bytecode_    │  Bytecode → Text (via Python)
│    to_text.py   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Optimizer      │
│  - HLOOptimizer │  Fusion, simplification, canonicalization
│  - PassManager  │  O0-O3 optimization levels
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Backend Router │  Select execution backend
│  (Client.swift) │  based on graph analysis
└────────┬────────┘
         │
    ┌────┴────┬──────────┐
    ▼         ▼          ▼
┌───────┐ ┌───────┐ ┌──────────────┐
│MPSGraph│ │Custom │ │Heterogeneous │
│        │ │Metal  │ │GPU+ANE+CPU   │
└───────┘ └───────┘ └──────────────┘
```

## Core Components

### Parser (`MetalHLOCore/Parser/`)

- **`Parser.swift`** (~217KB): Handwritten MLIR text parser → HLOModule IR
- **`Lexer.swift`**: Tokenization
- **`NarrowFloatLegalization.swift`**: FP8/FP4 widening to FP32

### Intermediate Representation (`MetalHLOCore/IR/`)

- **`HLOModule.swift`**: Module, function, operation definitions
- **`HLOOperation.swift`**: Operation kinds and attributes
- **`ElementType.swift`**: Data type system

### Optimizer (`MetalHLOCore/Compiler/`)

- **`HLOOptimizer.swift`**: Pattern-based fusion (attention, softmax, GELU, layerNorm)
- **`PassManager.swift`**: Optimization pass infrastructure
- **`TF32Transform.swift`**: FP32→FP16→FP32 conversion (opt-in via `METALHLO_MATMUL_TF32=1`)

### Code Generation (`MetalHLOCore/Compiler/`)

- **`CodeGenerator.swift`** (~485KB): Metal shader generation
- **`MPSGraphCompiler.swift`** (~277KB): MPSGraph backend

### Execution (`MetalHLO/`)

- **`Client.swift`**: Main entry point, backend routing
- **`Executable.swift`**: Compiled program execution
- **`Buffer.swift`**: Device memory management

### PJRT Plugin (`PJRTMetalHLO/`)

- **`PJRTClient.swift`**: PJRT client implementation
- **`PJRTExecutable.swift`**: Compilation and execution via PJRT
- **`bytecode_to_text.py`**: Canonical bytecode converter (single source of truth)

## Backend Selection

The `Client.compile(_:config:)` method routes to one of three backends:

| Backend | When Used | Characteristics |
|---------|-----------|-----------------|
| **MPSGraph** | Control flow, broad op compatibility, `compile(_:)` no-config | Native Apple framework, broad op support |
| **Custom Metal** | O2/O3 optimized, attention/conv fast paths | Peak performance, custom kernels |
| **Heterogeneous** | `devicePolicy != .gpuOnly` | GPU+ANE+CPU parallel execution |

### Routing Decision Tree

```
compile(mlir, config)
  │
  ├─ devicePolicy != .gpuOnly → Heterogeneous
  │     ├─ Has control flow → MPSGraph
  │     ├─ No ANE benefit → GPU codegen
  │     └─ Otherwise → Heterogeneous executor
  │
  └─ devicePolicy == .gpuOnly → GPU-only routing
        ├─ Has control flow (if/case/while) → MPSGraph
        ├─ Attention pattern detected
        │     ├─ O3 + Apple9+ + D=64 → MPP FlashAttention-2
        │     └─ Otherwise → MPSGraph SDPA
        ├─ Convolution detected
        │     ├─ Fast 1x1/small spatial → Custom Metal
        │     └─ Otherwise → MPSGraph or Heterogeneous
        └─ Default → Custom Metal codegen
```

## Precision Handling

Following the 2027-01 assessment fixes:

- **Precision attributes preserved**: `precision_config` and `precision` are no longer stripped by bytecode converters
- **Direct text parser**: Records `exactFp32` for `dot_general` when `HIGHEST` precision or explicit FP32 algorithm is seen
- **TF32**: Opt-in via `METALHLO_MATMUL_TF32=1` (FP32→FP16→FP32)
- **Narrow floats**: FP8/FP4 legalized to FP32 compute with narrow storage at buffer boundaries

## Testing Strategy

### Test Pyramid

```
        /\
       /  \     O3 Correctness (optimized vs O0)
      /────\    Conformance (StableHLO spec)
     /──────\   Integration (end-to-end)
    /────────\  Core (unit tests)
   /──────────\
```

### Key Test Suites

- **`MetalHLOCoreTests`**: 800 tests, fast, CI-blocking
- **`MetalHLOTests`**: Integration + conformance, some pre-existing failures
- **`O3CorrectnessTests`**: Optimized output vs O0/MPSGraph with tolerances
- **`OfficialConformanceTests`**: StableHLO spec compliance (strict assertions)

## Known Limitations

See [CHANGELOG.md](../CHANGELOG.md) for current known issues and planned work.

### Large Files (Modularization Needed)

- `CodeGenerator.swift` (~485KB): Split by backend/operator family
- `MPSGraphCompiler.swift` (~277KB): Split by operation category
- `Parser.swift` (~217KB): Split parsing, verification, serialization

### String-Based Routing

Backend selection uses `mlir.contains(...)` string matching. Should be replaced with typed IR analyses.

## Performance Optimization Priorities

Per the 2027-01 assessment, prioritize:

1. **End-to-end training step time** over isolated kernel wins
2. **Host dispatch overhead** reduction
3. **Memory efficiency** (StaticMemoryPlanner improvements)
4. **Compile latency** (bytecode conversion caching)
