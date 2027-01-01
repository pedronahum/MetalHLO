# Changelog

All notable changes to MetalHLO are documented in this file.

## [Unreleased]

### Fixed (P0 - Correctness & Semantic Fidelity)

- **Precision attribute preservation**: Both bytecode converters now preserve `precision_config` and `precision` attributes instead of stripping them. This ensures consistent behavior between direct text parsing and JAX bytecode paths.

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

- **Pinned test corpus**: Added `pinnedCommit` constant to both `OfficialTestManager` and `StableHLOTestManager` for reproducible test corpus downloads.

### Fixed (P0 - Benchmark Validity)

- **Equivalent timing metrics**: MLX comparison now uses MetalHLO `totalTime` (wall-clock including host dispatch, GPU execution, and output extraction) instead of `gpuTime` (GPU-only). This matches MLX's `meanTimeSeconds` which includes `Stream.gpu.synchronize()`.

### Added (P1 - CI & Packaging)

- **CI configuration**: Added `.github/workflows/ci.yml` with macOS build and test jobs for core library, all targets, and Python plugin.

- **Package separation**: Split benchmarks into a separate `Benchmarks/Package.swift`. The core `Package.swift` now only includes the core library products (MetalHLO, CMetalHLO, PJRTMetalHLO, ANERuntime) without benchmark or debug executable targets.

- **THIRD_PARTY_NOTICES.md**: Documents provenance for vendored PJRT C API header, StableHLO test corpus, and MLX Swift dependency.

### Fixed (P1 - Architecture)

- **Consolidated bytecode converters**: Removed the embedded Python converter from `PJRTExecutable.swift`. The Swift code now reads the canonical `python/jax_plugins/metalhlo/bytecode_to_text.py` at runtime via `findBytecodeConverterScript()`. This eliminates the drift risk between two divergent converter implementations. The script can be located via:
  1. `METALHLO_BYTECODE_CONVERTER` environment variable (explicit path)
  2. Alongside the executable
  3. Source tree relative paths
  4. `METALHLO_SOURCE_ROOT` environment variable

### Added (P2 - Governance & Documentation)

- **CONTRIBUTING.md**: Comprehensive contributor guide with build instructions, testing guidelines, project structure, and areas needing help.
- **docs/ARCHITECTURE.md**: System architecture documentation covering compilation pipeline, core components, backend selection, precision handling, and testing strategy.
- **Issue templates**: Bug report and feature request templates for standardized issue reporting.
- **PR template**: Standardized pull request template with summary, motivation, verification, and checklist sections.

### Added (P1/P2 - Release & Planning)

- **Pinned StableHLO commit**: Test corpus pinned to `68a5b4e48593bcd2f6147248ff3eb67cb0a758a8` (2026-12-31)
- **Pinned PJRT header**: Documented upstream commit `b39355f031d95a2361b99204a8f53f3cc24ad86b` (2026-12-23)
- **docs/RELEASING.md**: Semantic versioning policy, release checklist, branch protection requirements, compatibility matrix
- **docs/TECHNICAL_DEBT.md**: Prioritized technical debt tracker with modularization plan, typed IR routing migration, and integration test fix strategy

## Notes for Maintainers

### Completed Action Items

1. ✅ **Pin StableHLO commit**: Pinned to `68a5b4e` in both test managers
2. ✅ **Pin PJRT header version**: Documented in THIRD_PARTY_NOTICES.md
3. ✅ **Release process**: Documented in docs/RELEASING.md
4. ✅ **Technical debt tracking**: Documented in docs/TECHNICAL_DEBT.md

### Remaining Action Items

1. **Add numerical equivalence checks**: The MLX comparison should verify output correctness before computing speedup. This requires exposing output values from benchmark results.
2. **Interleaved benchmark ordering**: MLX comparison should randomize/interleave execution order to control for thermal and cache effects.
3. **Fix integration test failures**: See docs/TECHNICAL_DEBT.md for known failures and fix strategy.
4. **Modularize large files**: See docs/TECHNICAL_DEBT.md for proposed file splits.
5. **Typed IR routing**: See docs/TECHNICAL_DEBT.md for migration plan.
6. **Configure branch protection**: Require PR reviews and passing CI on `main`.
7. **Create first release**: Tag v0.1.0 when ready.
8. **Backup maintainer**: Identify and onboard a backup maintainer or release owner.
