# MetalHLO

**StableHLO execution on Apple Metal.**

MetalHLO compiles and executes [StableHLO](https://github.com/openxla/stablehlo) MLIR
programs on Apple Silicon GPUs. It ships Swift, C, and
[PJRT](https://github.com/openxla/xla/tree/main/xla/pjrt/c) APIs, so it works as a JAX
backend or as a standalone library for anything that emits StableHLO.

- **JAX & Tlaloc PJRT backend** via the standard PJRT C API plugin — runs both Python
  `jax` and Kotlin [Tlaloc](https://github.com/pedronahum/tlaloc) workloads on the Apple
  GPU, with direct single-copy host↔device buffer transfers, `CompileOptionsProto`
  (`O0`–`O3` + `env_option_overrides`), v2 executable serialization, and live/peak
  device memory stats (`pjrt_device_memory_stats`).
- **Three execution backends** — MPSGraph (broad compatibility & native control flow),
  custom Metal / Metal 4 MPP kernels (peak performance — **1.32× (32%) faster than MLX**
  geomean across 65 benchmarks at `-O3` on Apple M5 Pro, winning all 8 categories), and
  heterogeneous GPU+ANE+CPU (parallel execution across all three compute units sharing
  unified memory).
- **XLA-style optimizer (O0–O3)** — simplification, canonicalization, producer-consumer
  fusion (including mixed-type compare/select/broadcast chains and exact-arithmetic FP
  ordering), MatMul/Conv epilogue fusion, register-resident FlashAttention-2, and an
  O(N²) `StaticMemoryPlanner` + O(N log N) memory-aware scheduler with zero-copy
  `optimization_barrier` rematerialization views.
- **Training & LLM serving support** — full forward and backward passes; verified
  end-to-end against JAX CPU on ResNet18 (**8.7× faster**), nanoGPT, and Flax models,
  and across **238/238 executed tests** in Tlaloc's `runtime-pjrt` device suite (MoE
  `chlo.ragged_dot`, paged attention, FP8/NVFP4 quantized paths, speculative decode,
  remat training, and StableHLO token sampling). End-to-end through Tlaloc's Kotlin/JVM
  PJRT stack, MetalHLO `-O3` runs **1.21× faster than MLX** geomean across all 65
  1:1-matched benchmarks (winning all 8 categories at **99.3%** of native Swift speed,
  with +2.1 µs median bridge overhead).

Tested against **JAX 0.12.2**, **Flax 0.12.12**, and **optax 0.2.9** (Python 3.12+;
`flax.linen` works out of the box, while upstream `flax 0.12.12`'s `nnx` imports the
removed `jax._src.tree_util._registry` on JAX 0.12.x — MetalHLO passes all 12 NNX tests
once that symbol is shimmed).

## Requirements

- **macOS** 14.0+ (Sonoma); **macOS 26+** (Apple9+ GPU) for Metal 4
  `MetalPerformancePrimitives` (MPP) cooperative-tensor GEMM, FlashAttention-2, and
  implicit-GEMM Conv2D kernels
- **Swift** 6.0+, **Xcode** 15.0+
- **Apple Silicon** (M1 / M2 / M3 / M4 / M5)

## Installation

### Swift Package Manager

There are no tagged releases yet, so depend on the `main` branch (or pin a specific
commit):

```swift
dependencies: [
    .package(url: "https://github.com/pedronahum/MetalHLO.git", branch: "main")
]
```

### Build from source

```bash
git clone https://github.com/pedronahum/MetalHLO.git
cd MetalHLO

# Build the core library
swift build
swift test --no-parallel

# Build the PJRT plugin for JAX integration
swift build -c release --product PJRTMetalHLO

# Build and run benchmarks (separate package)
cd Benchmarks
swift build -c release --product mlx-comparison
.build/release/mlx-comparison -O3
```

> **Note (Xcode 27+):** If `swift build` / `swift test` hits a Metal library compilation
> issue with SwiftPM's default SwiftBuild driver on MLX's `.metal` targets, pass
> `--build-system native`.

### JAX backend

```bash
# Registers MetalHLO as a JAX backend (builds against the PJRT plugin above)
pip install -e python/
```

If the plugin dylib isn't found automatically, point to it explicitly:

```bash
export METALHLO_PLUGIN_PATH=/path/to/libPJRTMetalHLO.dylib
```

The PJRT plugin requires the canonical bytecode converter script
(`python/jax_plugins/metalhlo/bytecode_to_text.py`) at runtime. It is located
automatically in source builds. For bundled installations, set:

```bash
export METALHLO_BYTECODE_CONVERTER=/path/to/bytecode_to_text.py
# Or set the source root:
export METALHLO_SOURCE_ROOT=/path/to/MetalHLO
```

## Quick Start

### JAX

```python
import jax
import jax.numpy as jnp

print(jax.devices())          # includes the MetalHLO device

x = jnp.array([1.0, 2.0, 3.0, 4.0])
y = jnp.array([5.0, 6.0, 7.0, 8.0])
result = x + y                # executes on the Apple GPU via MetalHLO
```

`jit`, `grad`, `vmap`, `scan`, and full optax training steps all work — see
[JAX & Flax Compatibility](#jax--flax-compatibility).

### Swift

```swift
import MetalHLO

let client = try Client.create()

let mlir = """
module @add {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>) {
    %0 = stablehlo.add %a, %b : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""
let executable = try client.compile(mlir)                  // O2 by default

let a = client.createBuffer([1, 2, 3, 4] as [Float], shape: [4])
let b = client.createBuffer([10, 20, 30, 40] as [Float], shape: [4])
let outputs = try executable.execute([a, b])
print(try outputs[0].toFloatArray())                       // [11, 22, 33, 44]
```

Compilation presets: `.debug` (O0), `.fast` (O1), `.default` (O2), `.release` (O3 +
caching). Pass `devicePolicy: .auto` to enable heterogeneous GPU+ANE+CPU execution. The C
API mirrors this surface — see [`metalhlo.h`](Sources/CMetalHLO/include/metalhlo.h).

## JAX & Flax Compatibility

MetalHLO is a fully-functional JAX backend. Each row links to the test that exercises it.

### JAX primitives

| Capability | Test |
|---|---|
| `jit`, `value_and_grad`, full training step with optax (SGD, Adam) | [flax_metalhlo_training.py](Examples/FlaxExample/flax_metalhlo_training.py) |
| `vmap`, `vmap` of `grad`, nested `vmap`, non-default `in_axes`/`out_axes` | [flax_metalhlo_vmap.py](Examples/FlaxExample/flax_metalhlo_vmap.py) |
| `jax.lax.scan`, `flax.linen.scan` forward, `nn.scan` + `grad` (RNN training) | [flax_metalhlo_scan.py](Examples/FlaxExample/flax_metalhlo_scan.py) |
| `jax.checkpoint` / `jax.remat`, `jax.lax.optimization_barrier` | [OptimizationBarrierTest.swift](Tests/MetalHLOCoreTests/OptimizationBarrierTest.swift) |
| `jax.lax.top_k`, `jnp.argmax`/`argmin` (in-`jit`), `jnp.cumsum`/`cumprod`/`cummax`/`cumlogsumexp`, `jnp.arctan2`, `jax.lax.reduce_precision`, `jnp.searchsorted`, `jnp.unique(size=K)`, `jnp.sort`/`argsort`/`lexsort` | [Tests/MetalHLOCoreTests](Tests/MetalHLOCoreTests) |
| `jax.lax.switch` (multi-branch), `jax.lax.cond` | [CaseSwitchTest.swift](Tests/MetalHLOCoreTests/CaseSwitchTest.swift) |
| `jax.scipy.linalg.cholesky` / `solve_triangular`, `jnp.linalg.svd` / `qr` / `eigh` (routed from JAX's LAPACK FFI to Accelerate), `jax.lax.lgamma` / `digamma` / `erf` | [LapackRoutingTest.swift](Tests/MetalHLOCoreTests/LapackRoutingTest.swift) |
| `jax.random` — bit-exact threefry2x32 (`bits`/`uniform` match JAX CPU exactly) | [ThreefryRngTest.swift](Tests/MetalHLOCoreTests/ThreefryRngTest.swift) |
| `jax.debug.print` / `jax.debug.callback` (side-effect-only host callbacks) | [HostCallbackTest.swift](Tests/MetalHLOCoreTests/HostCallbackTest.swift) |
| `jax.shard_map` + `jax.lax.psum` / `pmean` (data-parallel, `METALHLO_NUM_DEVICES=N`, single-process sim — experimental) | [ManualComputationTest.swift](Tests/MetalHLOCoreTests/ManualComputationTest.swift), [AllReduceTest.swift](Tests/MetalHLOCoreTests/AllReduceTest.swift) |

### Dtypes

| Dtype | Forward | Grad | Mixed precision |
|---|---|---|---|
| `float32` | ✓ | ✓ | n/a |
| `float16` | ✓ | ✓ | ✓ (fp32 params + fp16 compute) |
| `bfloat16` | ✓ | ✓ | ✓ (fp32 params + bf16 compute), Adam step |

### Flax layers (`nn.compact` and `nnx`)

| Layer family | Verified |
|---|---|
| Dense, MLP, Sequential, ReLU/Tanh/SiLU/GELU, Softmax, Embed, Classifier | [flax_metalhlo_example.py](Examples/FlaxExample/flax_metalhlo_example.py) |
| Conv1D/2D, ConvTranspose, depthwise/grouped conv, max/avg pool | [flax_metalhlo_layers.py](Examples/FlaxExample/flax_metalhlo_layers.py) |
| BatchNorm (train + inference), LayerNorm, RMSNorm, GroupNorm, Dropout | [flax_metalhlo_layers.py](Examples/FlaxExample/flax_metalhlo_layers.py) |
| MultiHeadDotProductAttention (+ causal masking), Transformer block | [flax_metalhlo_layers.py](Examples/FlaxExample/flax_metalhlo_layers.py) |
| LSTMCell, GRUCell | [flax_metalhlo_layers.py](Examples/FlaxExample/flax_metalhlo_layers.py) |
| `flax.nnx`: Linear, Conv, LayerNorm, RMSNorm, Embed, MLP, MHA, Dropout, BatchNorm | [flax_metalhlo_nnx.py](Examples/FlaxExample/flax_metalhlo_nnx.py) |
| End-to-end: Mini-BERT, Mini-ResNet, Mini-CNN, Autoencoder (multi-step Adam) | [flax_metalhlo_e2e.py](Examples/FlaxExample/flax_metalhlo_e2e.py) |
| ResNet18 on CIFAR-10 (batch 256, fp32, Adam) — **8.7× over JAX CPU** (M5 Pro) | [Examples/Benchmarks/resnet_cifar10](Examples/Benchmarks/resnet_cifar10) |
| Karpathy's atomic GPT (1-layer, names dataset) | [Examples/Benchmarks/karpathy_gpt](Examples/Benchmarks/karpathy_gpt) |

## Optimization Levels

| Level | Passes Enabled | Use Case |
|-------|----------------|----------|
| **O0** | None (direct lowering) | Debugging, fastest compilation |
| **O1** | Constant folding, algebraic simplification, DCE, `dot_general` layout canonicalization | Quick iteration |
| **O2** *(default)* | O1 + CSE, shape canonicalization (reshape/transpose/broadcast), producer-consumer elementwise fusion, LayerNorm/RMSNorm/BatchNorm fusion, softmax fusion, MatMul+Bias+Activation epilogue fusion (MPP cooperative tensor & `M=1` GEMV), transpose folding | General production |
| **O3** *(aggressive)* | O2 + register-resident Metal 4 MPP TF32 FlashAttention-2 (`attention-fusion`), fused Conv2D+Bias+Activation MPP/simdgroup epilogues (`conv-bias-act-fusion`), single-pass tiled MPP FFN (`ffn-fusion` for large-batch small-output MLPs), vectorized `float4` GELU/SiLU (`gelu-fusion`), sibling fusion, copy elimination, and memory-aware scheduling | Maximum inference throughput |

All four optimization levels pass the full 1,324-test suite (including strict O3-vs-O0
and O3-vs-MPSGraph numerical verification in
[O3CorrectnessTests.swift](Tests/MetalHLOTests/O3CorrectnessTests.swift)). Pure-forward
guards on `attention-fusion`, `gelu-fusion`, `conv-bias-act-fusion`, and `ffn-fusion`
automatically preserve intermediate activations needed by reverse-mode autodiff in
training graphs.

The pipeline runs in phases:
**Simplification → Canonicalization → Pattern Fusion → Generic Fusion → Cross-Layer → Layout & Scheduling → Cleanup → Metal Kernel Codegen**.

## Architecture

```
  JAX / XLA            C/C++ projects          Swift projects
      │                      │                       │
  PJRT plugin            C API                  Swift API
  GetPjrtApi()           mhlo_*                 MetalHLO.Client
      └──────────────────────┴───────────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │  MetalHLOCore       │
                  │  Parser → Optimizer │
                  │      (PassManager)  │
                  └──────────┬──────────┘
            ┌────────────────┼────────────────┐
            ▼                ▼                 ▼
       ┌─────────┐     ┌──────────┐    ┌──────────────┐
       │ MPSGraph│     │  Metal   │    │ Heterogeneous│
       │(default)│     │ kernels  │    │ GPU+ANE+CPU  │
       └─────────┘     └──────────┘    └──────────────┘
            └────────────────┴─────────────────┘
                             ▼
                Apple Metal / MPSGraph / ANE / CPU
```

**Heterogeneous execution** (`devicePolicy: .auto`) is the one differentiator worth
calling out: Apple Silicon's unified memory lets the GPU, Neural Engine (via MPS), and CPU
cores read/write the same buffers with zero transfer cost. A profitability-gated 4-pass
pipeline partitions only the operations where multi-unit dispatch provably wins — in
practice, vocabulary-scale projections (≥ 10M output elements, N ≥ 32K). Everything else
falls through to single-unit execution with zero overhead. Validated on GPT-2 (124M):
1.91× on the logit projection, zero regressions. See
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#heterogeneous-execution-gpt-2-validation).

## Supported Operations

Broad StableHLO coverage — the operations below span ~99% of what production ML
workloads need.

| Category | Operations |
|----------|------------|
| **Binary** | add, subtract, multiply, divide, maximum, minimum, power, atan2, fma |
| **Unary** | negate, abs, exp, log, sqrt, rsqrt, sin, cos, tan, tanh, floor, ceil, sign, logistic, is_finite, expm1, log1p, cbrt, round_nearest_afz, round_nearest_even |
| **Bitwise** | not, and, or, xor, shift_left, shift_right_arithmetic, shift_right_logical, popcnt |
| **Type conversion** | convert, bitcast_convert, reduce_precision |
| **Matrix** | dot, dot_general (default TF32 MPP & exact FP32 via `precision = [HIGHEST, HIGHEST]` / `algorithm`), chlo.ragged_dot, transpose, reshape, broadcast_in_dim, reverse |
| **Dynamic shape** | dynamic_slice, dynamic_update_slice, dynamic_reshape, dynamic_broadcast_in_dim, dynamic_pad, dynamic_iota, dynamic_gather |
| **Reduction** | reduce (sum/max/min/mean), reduce_window, argmax/argmin, cumulative (cumsum/cumprod/cummax/cumlogsumexp) |
| **Normalization** | batch_norm_inference, batch_norm_training, batch_norm_grad |
| **FFT** | fft (FFT, IFFT, RFFT, IRFFT) |
| **Sorting** | sort / argsort / lexsort (stable, any axis), top_k (`chlo.top_k`), searchsorted |
| **Special** | erf, lgamma, digamma |
| **Comparison** | compare (EQ/NE/LT/LE/GT/GE), select, clamp |
| **Indexing** | slice, pad, concatenate, gather, scatter, select_and_scatter |
| **Convolution** | convolution |
| **RNG** | rng (uniform, normal), rng_bit_generator (threefry2x32, bit-exact with JAX) |
| **Control flow** | while, if (`cond`), case (`switch`), optimization_barrier (`remat`) |
| **Constants** | constant (including lossless 64-bit integer constants), iota |
| **Quantization** | uniform_quantize, uniform_dequantize |
| **Complex** | complex, real, imag |
| **Custom calls** | fused attention (FlashAttention-2) / depth-attention / layer_norm / rms_norm / matmul-bias-activation / conv-bias-activation / ffn / softmax / gelu / rope |

**Linear algebra.** The dense `jnp.linalg` / `jax.scipy.linalg` surface is reachable
end-to-end: JAX-CPU lowers to LAPACK FFI `custom_call`s, which the parser decodes and
routes to native MPSGraph (`cholesky`, `triangular_solve`) or to Apple's Accelerate
framework run host-side over the shared buffers (`svd`, `qr`, `eigh` — the same LAPACK
JAX-CPU itself calls). Verified against JAX CPU by reconstruction.

**Collectives (experimental).** `stablehlo.all_reduce` is supported, and
`jax.shard_map` with `jax.lax.psum` / `pmean` runs end-to-end — see **Distributed
(experimental)** under [Limitations](#limitations).

**Excluded by design.** Communication primitives (infeed, outfeed) and tuple ops.

## Performance

### MetalHLO vs MLX (Apple M5 Pro, 48 GB, macOS 26.6.2)

Measured with the Release `mlx-comparison` suite (65 benchmarks across 8 categories,
10 warmup + 50 timed iterations per benchmark). Ratios are **speedup over MLX**
(`MLX time / MetalHLO time`; higher is better — e.g. **`1.25×` = 25% faster**,
**`1.32×` = 32% faster**, **`2.00×` = 2× as fast / 50% less time**). MetalHLO beats MLX in
**all 8 categories** at both `-O2` and `-O3`, and `-O3` improves overall geomean speedup
from **1.26× (+26%) → 1.32× (+32%)** (and average from **1.48× → 1.55×**) with zero
regressions vs `-O2`:

| Category | Count | `-O2` speedup vs MLX (geomean) | `-O3` speedup vs MLX (geomean) | Key `-O3` Kernels / Highlights |
|----------|------:|-------------------------------:|-------------------------------:|--------------------------------|
| **Normalization** (`LayerNorm`) | 4 | **2.43×** (4/4) | **2.45×** (4/4) | SIMD-per-row fused LayerNorm (up to **5.47×** faster on `NORM-LN-004`) |
| **Model MLP** (`2–4L`, `FFN`) | 5 | **1.69×** (3/5) | **1.81×** (3/5) | MPP cooperative-tensor `MatMul+Bias+Act` & `M=1` GEMV epilogues (**14.38×** faster on `768→3072→768` FFN) |
| **Model Transformer** (`Attn`, `Softmax`) | 5 | **1.05×** (3/5) | **1.55×** (5/5) | Register-resident Metal 4 MPP TF32 FlashAttention-2 (**1.38×–1.88×** faster than MLX across `ATTN-001..004`, **1.45×–1.74× faster than `-O2`**) |
| **Convolution** (`Conv2D`, `Conv+Bias+ReLU`) | 8 | **1.28×** (8/8) | **1.28×** (8/8) | MPP TF32 / `simdgroup_float8x8` implicit-GEMM Conv2D + fused in-register Bias+ReLU (**1.41×** faster on `CONV-008`) |
| **Arithmetic** (binary, unary, broadcast) | 17 | **1.19×** (17/17) | **1.21×** (15/17) | Vectorized `float4` elementwise & fused chains (up to **3.80×** faster on `ARITH-B-003`) |
| **Matrix** (`GEMM`, batched, transpose, reshape) | 16 | **1.21×** (16/16) | **1.20×** (15/16) | NAX / MPP TF32 GEMM (`4096²` at **1.01×** MLX), `float4` batched GEMM & transpose |
| **Indexing** (`slice`, `gather`, `pad`, `concat`) | 4 | **1.13×** (4/4) | **1.18×** (4/4) | Zero-alloc buffer cache + custom Metal indexing kernels |
| **Reduction** (`sum`, `max`, global/row/col) | 6 | **1.04×** (5/6) | **1.07×** (5/6) | 2-stage split global reduction, coalesced column reduction, `float4` row reduction |
| **Overall** | **65** | **1.26×** (+26%, 60/65) | **1.32×** (+32%, 59/65) | **All 8/8 categories faster than MLX** (1.55× arithmetic mean at `-O3`) |

### End-to-End Training & Multi-Backend Campaigns

Full historical and architecture benchmarks are in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**:

- **ResNet18 / CIFAR-10** (batch 256, fp32, Adam, Flax NNX, M5 Pro) — **0.276 s/step vs
  2.40 s on JAX CPU = 8.7× faster**, three runs at zero variance. Loss tracks the CPU
  reference (1.729 vs 1.725 at step 30). See [the benchmark](Examples/Benchmarks/resnet_cifar10).
- **nanoGPT** (6L/384d, batch 16, seq 256, M5 Pro) — **74.4 ms/step vs MLX 59.5 ms
  (1.25× slower / 0.80× MLX speed)**, where GPU-busy (~60.8 ms) already matches MLX's
  entire step; the residual is host dispatch overhead on reverse-mode autodiff graphs. See
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#end-to-end-training-gap-nanogpt--investigation-status).
- **Tlaloc (Kotlin PJRT, Apple M5 Pro, macOS 26.6.2)** — **238/238 executed `runtime-pjrt`
  tests passing** (0 failures), including rematerialized training (2.2×–3.1× lower peak
  device memory), MoE (`chlo.ragged_dot`), FP8/NVFP4 quantized inference, Inkling
  speculative decode, Qwen4-Exp/MTP, and StableHLO token sampling. On
  `examples/training-step-on-device` (2-layer CausalLM, 311,936 params, batch 4×16,
  parity ≤ `2.0e-6`), on-device donated AdamW runs in **1.30 ms/step** (**437.8×** over
  Tlaloc's JVM host interpreter); on Tlaloc's `BenchRegistry`, MetalHLO `-O2` beats `-O0`
  MPSGraph by **1.94×** on `log_softmax_cross_entropy_grad_256x32k` (`3.18 ms` vs `6.18 ms`)
  and **1.76×** on `causal_lm_device_adamw_step` (`1.28 ms` vs `2.25 ms`) with 33.5 MB
  lower peak device memory.
- **Multi-backend (M1)** — across MetalHLO's own backends, custom Metal kernels beat
  MPSGraph 1.2–3.4× on element-wise ops, batch norm, transpose/reshape, and MLP/FFN
  inference; MPSGraph remains available for broad op coverage and large-batch training.

**Performance tips:** reuse compiled executables (compile once, execute many), use
`-O3` (`.release`) for inference workloads with attention / Conv+Bias+Act / MLP patterns,
enable caching, and profile with `executeWithTiming()`.

## Limitations

**Execution model.** One physical Apple GPU; static shapes only (no dynamic shape
inference); Apple Silicon + macOS only. Data parallelism runs across N *virtual*
devices on that one GPU (see Distributed below) — not real multi-GPU/multi-host yet.

**Distributed (experimental).** `jax.shard_map` with data-parallel collectives
(`jax.lax.psum` / `pmean`, i.e. `stablehlo.all_reduce`) runs end-to-end through
JAX → PJRT → MetalHLO. Set `METALHLO_NUM_DEVICES=N` to advertise N devices; JAX
places an N-device mesh and MetalHLO runs it as a **single-process simulation** —
the sharded body is desugared into a flat program (slice per shard → replay →
cross-shard combine → reassemble) and every shard executes on the one GPU. This
validates the full collective compiler+runtime path; a real multi-Mac transport
(e.g. RDMA over Thunderbolt) would replace the in-process combine. Not yet:
automatic `pjit` auto-sharding (needs XLA's SPMD partitioner), sharded outputs
(FSDP), the other collectives (`all_gather` / `reduce_scatter` / `collective_permute`
/ `all_to_all`), and non-leading-axis / multi-axis sharding.

**Numerics / known gaps.**
- `jax.random.normal` diverges ~2.4e-7 from JAX — the threefry *bits* are exact, but the
  downstream `ndtri` inverse-CDF rounds differently in fp32 (not the RNG itself).
- `jnp.linalg.qr` feeding a downstream op inside the same `jit` falls through to the
  unsupported MPSGraph path; returning the Q/R factors works. `triangular_solve` with
  `left_side=false` is not yet implemented.
- Host callbacks: `jax.debug.print`/`callback` work (side effect dropped, numerics exact);
  `pure_callback`/`io_callback` are unsupported and fail loudly.
- Multi-step CNN training may drift up to ~0.1 absolute after step 0 (MPSGraph internal
  small-op fusion); `nn.custom_vjp` and quantization training are untested.

**Unsupported types.** `i2`/`i4`/`ui2`/`ui4` (overflow semantics), exotic floats
(`f4E2M1FN`, etc.), 64-bit integer bitwise, and full complex arithmetic. For compatibility,
the runtime promotes unsupported types where it can (`f64`→`f32`, `bf16`→`f32`, small
floats→`f16`, integers→`f32`). `dot`/`convolution`/`fft` are float-only in MPSGraph.

**Operation-specific.** `gather`/`scatter` support all opt levels and add/max/min/mul
scatter modes; batching dims are best-tested at leading positions. `reduce_window` and
`convolution` cover common patterns; unusual dimension permutations may fail. `while` loops
≤ 1000 iterations are unrolled inline; larger loops fall back to MPSGraph, which can crash
on complex multi-op loop bodies (`jax.lax.scan` with very large iteration counts) — under
active investigation.

## Testing

```bash
swift test --no-parallel                                # full suite (1,324 tests across 180 suites)
swift test --filter 'MetalHLOCoreTests' --no-parallel   # core compiler/optimizer (800 tests)
swift test --filter 'O3CorrectnessTests' --no-parallel  # O3 fused-kernel numerical verification
```

| Target | Description | Tests |
|--------|-------------|------:|
| `MetalHLOCoreTests` | Core parser, optimizer passes, codegen, and runtime | 800 |
| `MetalHLOTests` | End-to-end integration, O0–O3 correctness, and StableHLO conformance | 445 |
| `ANERuntimeTests` | Apple Neural Engine runtime & heterogeneous partitioning | 66 |
| `PJRTMetalHLOTests` | PJRT C API plugin lifecycle and execution | 13 |
| **Total** | **180 test suites** | **1,324** |

> Passing `--no-parallel` is recommended to avoid concurrent Metal GPU contention during
> test execution.

**StableHLO conformance:** 191 of 277 official interpreter tests pass, 0 fail, 86 skipped
for fundamental MPS/Metal limitations (complex types, small/large integers, integer
matmul/conv/FFT, exotic floats).

```bash
swift test --filter "Official" --no-parallel
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## References

- [StableHLO Specification](https://github.com/openxla/stablehlo/blob/main/docs/spec.md)
- [OpenXLA/XLA Compiler](https://github.com/openxla/xla)
- [MLX by Apple ML Research](https://github.com/ml-explore/mlx)
- [MPSGraph Documentation](https://developer.apple.com/documentation/metalperformanceshadersgraph)
- [PJRT C API Specification](https://github.com/openxla/xla/tree/main/xla/pjrt/c)
- [MLIR Language Reference](https://mlir.llvm.org/docs/LangRef/)
