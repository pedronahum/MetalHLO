# Third Party Notices

This file documents third-party components included in MetalHLO and their provenance.

## PJRT C API Header

- **File:** `Sources/CPJRTApi/include/pjrt_c_api.h`
- **Source:** OpenXLA Project (https://github.com/openxla/xla)
- **License:** Apache License 2.0
- **Upstream commit:** `main` (TODO: Pin to specific commit hash)
- **Copyright:** 2022 The OpenXLA Authors
- **Modifications:** None; vendored as-is for PJRT plugin implementation

The full Apache 2.0 license text is retained in the header file itself.

## StableHLO Test Corpus

- **Source:** OpenXLA StableHLO (https://github.com/openxla/stablehlo)
- **License:** Apache License 2.0
- **Pinned commit:** See `StableHLOTestCategory.pinnedCommit` in test managers
- **Usage:** Test files are downloaded at test time and cached locally

## MLX Swift

- **Source:** ml-explore/mlx-swift (https://github.com/ml-explore/mlx-swift)
- **License:** MIT
- **Usage:** Package dependency for benchmark comparisons only
- **Version:** >= 0.21.0 (see Package.swift)

## Swift Package Manager Dependencies

All Swift package dependencies are managed through Swift Package Manager
and their licenses are available in their respective repositories.
