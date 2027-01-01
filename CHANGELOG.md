# Changelog

All notable changes to MetalHLO are documented in this file.

## [Unreleased]

### Fixed (P0 - Correctness & Semantic Fidelity)

- **Precision attribute preservation**: Both bytecode converters (embedded Swift in `PJRTExecutable.swift` and standalone `bytecode_to_text.py`) now preserve `precision_config` and `precision` attributes instead of stripping them. This ensures consistent behavior between direct text parsing and JAX bytecode paths.

- **Configuration propagation**: Fixed compilation routes that were dropping the requested `CompilationConfig`:
  - `Client.compile(_:)` now delegates to `compile(_:config:)` with a default O2 configuration instead of calling `compileMPSGraph` directly
  - Internal routing within `compileGPUOnly` now calls `compileMPSGraph` directly instead of recursing through the public `compile(_:)` method
  - PJRT compilation path now always passes the full configuration, even when `needsMPSGraph` is true, ensuring metadata matches the applied configuration

### Fixed (P0 - Test Integrity)

- **Strict conformance assertions**: Replaced print-only test helpers with strict assertions that fail on:
  - Any unexpected test failure
  - Any unexpected skip
  - All-skipped test files
  - Zero passing tests

- **Removed skip-as-pass pattern**: Tests no longer count skipped tests as passing. All 24 instances of `passed || SKIPPED` patterns replaced with strict separate counts for passed, skipped, and failed.

- **Pinned test corpus**: Added `pinnedCommit` constant to both `OfficialTestManager` and `StableHLOTestManager` for reproducible test corpus downloads (currently set to `main` with TODO for pinning to specific hash after validation).

### Fixed (P0 - Benchmark Validity)

- **Equivalent timing metrics**: MLX comparison now uses MetalHLO `totalTime` (wall-clock including host dispatch, GPU execution, and output extraction) instead of `gpuTime` (GPU-only). This matches MLX's `meanTimeSeconds` which includes `Stream.gpu.synchronize()`.

### Added (P1 - Provenance)

- **THIRD_PARTY_NOTICES.md**: Documents provenance for vendored PJRT C API header, StableHLO test corpus, and MLX Swift dependency.

## Notes for Maintainers

### Action Required

1. **Pin StableHLO commit**: Update `pinnedCommit` in both test managers from `"main"` to a specific commit hash after validating the test corpus.
2. **Pin PJRT header version**: Record the exact upstream commit for `pjrt_c_api.h` in THIRD_PARTY_NOTICES.md.
3. **Add numerical equivalence checks**: The MLX comparison should verify output correctness before computing speedup (not yet implemented).
4. **Interleaved benchmark ordering**: MLX comparison should randomize/interleave execution order to control for thermal and cache effects (not yet implemented).

### Known Remaining Issues (from holistic assessment)

- P1: Package structure still mixes benchmarks with core library
- P1: Documentation drift between README and code behavior
- P1: No CI configuration
- P1: No semantic versioning or release process
- P2: Large core files need modularization (CodeGenerator.swift ~485KB, MPSGraphCompiler.swift ~277KB, Parser.swift ~217KB)
