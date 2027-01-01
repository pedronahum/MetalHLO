# Third Party Notices

This file documents third-party components included in MetalHLO and their provenance.

## PJRT C API Header

- **File:** `Sources/CPJRTApi/include/pjrt_c_api.h`
- **Source:** OpenXLA Project (https://github.com/openxla/xla)
- **License:** Apache License 2.0
- **Upstream commit:** `b39355f031d95a2361b99204a8f53f3cc24ad86b` (2026-12-23)
- **Upstream path:** `xla/pjrt/c/pjrt_c_api.h`
- **Copyright:** 2022 The OpenXLA Authors
- **Modifications:** None; vendored as-is for PJRT plugin implementation
- **Pinned:** 2027-01-01

The full Apache 2.0 license text is retained in the header file itself.

## StableHLO Test Corpus

- **Source:** OpenXLA StableHLO (https://github.com/openxla/stablehlo)
- **License:** Apache License 2.0
- **Pinned commit:** `68a5b4e48593bcd2f6147248ff3eb67cb0a758a8` (2026-12-31)
- **Pinned:** 2027-01-01
- **Usage:** Test files are downloaded at test time and cached locally
- **Configuration:** See `StableHLOTestCategory.pinnedCommit` in test managers

## MLX Swift

- **Source:** ml-explore/mlx-swift (https://github.com/ml-explore/mlx-swift)
- **License:** MIT
- **Usage:** Package dependency for benchmark comparisons only
- **Version:** >= 0.21.0 (see Package.swift)

## Swift Package Manager Dependencies

All Swift package dependencies are managed through Swift Package Manager
and their licenses are available in their respective repositories.
