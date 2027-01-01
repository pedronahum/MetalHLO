# Contributing to MetalHLO

Thank you for your interest in contributing to MetalHLO! This document provides guidelines and information for contributors.

## Code of Conduct

Be respectful, constructive, and collaborative. We're all here to build something great.

## Getting Started

### Prerequisites

- macOS 14.0+ (Sonoma); macOS 26+ for Metal 4 MPP features
- Swift 6.0+, Xcode 15.0+
- Apple Silicon Mac (M1/M2/M3/M4/M5)
- For JAX plugin work: Python 3.11+, JAX 0.4.0+

### Building

```bash
git clone https://github.com/pedronahum/MetalHLO.git
cd MetalHLO
swift build
swift test --filter MetalHLOCoreTests
```

### Running Tests

```bash
# Core tests (fast, no GPU required for most)
swift test --filter MetalHLOCoreTests

# All tests (requires Apple Silicon GPU)
swift test --no-parallel

# Specific test suite
swift test --filter ReducePrecisionTests
```

## Project Structure

```
MetalHLO/
├── Sources/
│   ├── MetalHLO/           # Public Swift API (Client, Executable, Buffer)
│   ├── MetalHLOCore/       # Core compiler (Parser, IR, Optimizer, CodeGen)
│   ├── CMetalHLO/          # C API
│   ├── PJRTMetalHLO/       # PJRT plugin for JAX/XLA
│   ├── ANERuntime/         # Apple Neural Engine runtime
│   ├── CPJRTApi/           # Vendored PJRT C API header
│   └── HeterogeneousFusion/ # GPU+ANE+CPU execution
├── Tests/
│   ├── MetalHLOCoreTests/  # Core compiler tests
│   ├── MetalHLOTests/      # Integration & conformance tests
│   ├── PJRTMetalHLOTests/  # PJRT plugin tests
│   └── ANERuntimeTests/    # ANE runtime tests
├── Benchmarks/             # Separate package for benchmarks
├── python/                 # Python JAX plugin
└── docs/                   # Documentation
```

## Making Changes

### Branch Naming

- `vibe/<short-slug>-<suffix>` for automated changes
- `<your-name>/<feature-or-fix>` for manual contributions

### Commit Messages

Use clear, descriptive commit messages:

```
Short summary (50 chars or less)

More detailed explanation if needed. Include:
- What changed and why
- Any breaking changes
- References to issues
```

### Pull Requests

1. Create a feature branch from `main`
2. Make your changes
3. Ensure tests pass: `swift test --filter MetalHLOCoreTests`
4. Update documentation if needed
5. Add entry to CHANGELOG.md
6. Submit PR with clear description

## Testing Guidelines

### Test Categories

- **Core tests** (`MetalHLOCoreTests`): Fast, test individual components
- **Integration tests** (`MetalHLOTests`): Test end-to-end compilation and execution
- **Conformance tests**: Verify StableHLO specification compliance
- **O3 correctness tests**: Verify optimized output matches O0

### Writing Tests

- Use the `Testing` framework (`@Test`, `#expect`)
- Mark GPU-dependent tests with `.serialized` to avoid concurrent Metal access
- Include reference values from JAX CPU when verifying numerical correctness
- Fail on unexpected failures; warn on expected skips (unsupported types)

### Test Integrity

Following the 2027-01 holistic assessment, tests must:
- Fail on any unexpected numerical failure
- Not count skipped tests as passing
- Use strict assertions (not print-only helpers)
- Pin upstream test corpus to specific commits

## Areas Needing Help

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for system design and
[CHANGELOG.md](CHANGELOG.md) for known issues and planned work.

### High-Priority Areas

1. **Modularization**: Split large files (CodeGenerator.swift ~485KB, Parser.swift ~217KB)
2. **Typed IR routing**: Replace string-based backend selection with typed IR analyses
3. **CI expansion**: Re-enable integration tests on Apple Silicon runners
4. **Documentation**: Keep README in sync with code behavior

### Good First Issues

Look for issues labeled `good-first-issue` or `help-wanted`.

## Release Process

(To be defined — see P1 findings in CHANGELOG.md)

## Getting Help

- Open an issue for bugs or feature requests
- Check existing issues before creating new ones
- Provide minimal reproducible examples for bugs
