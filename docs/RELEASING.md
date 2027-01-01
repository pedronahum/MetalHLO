# Release Process

This document describes the release process for MetalHLO.

## Versioning

MetalHLO follows [Semantic Versioning](https://semver.org/):

- **MAJOR** (`X.0.0`): Breaking API changes
- **MINOR** (`0.X.0`): New features, backward-compatible
- **PATCH** (`0.0.X`): Bug fixes, backward-compatible

### Pre-1.0 Versioning

Until the first stable release (1.0.0), the API should be considered unstable.
Breaking changes may occur in MINOR releases.

## Release Checklist

### Before Release

- [ ] All CI checks pass on `main`
- [ ] CHANGELOG.md is up to date
- [ ] Version number bumped in relevant files
- [ ] Third-party notices are current
- [ ] Documentation is accurate

### Creating a Release

1. **Update version**: Create a PR bumping version numbers
2. **Tag the release**:
   ```bash
   git tag -a v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
  ```
3. **Create GitHub release**: Use the GitHub UI or `gh` CLI:
   ```bash
   gh release create v0.1.0 --title "v0.1.0" --notes-file CHANGELOG.md
  ```

### After Release

- [ ] Announce in discussions/issues
- [ ] Update any downstream dependencies
- [ ] Plan next milestone

## Branch Protection

The `main` branch should have:

- [ ] Require pull request reviews before merging
- [ ] Require status checks to pass (CI)
- [ ] Require branches to be up to date before merging
- [ ] Do not allow force pushes
- [ ] Do not allow deletions

## Supported Versions

| Version | macOS | Swift | Xcode | JAX | Status |
|---------|-------|-------|-------|-----|--------|
| 0.1.x | 14.0+ | 6.0+ | 15.0+ | 0.4.0+ | Development |

### Metal 4 MPP Features

Features requiring Metal 4 MetalPerformancePrimitives (MPP) need:
- macOS 26.0+
- Apple9+ GPU (M4 or later)
- Xcode 26.0+

## Python Package Releases

For Python package releases:

1. Build the PJRT plugin: `swift build -c release --product PJRTMetalHLO`
2. Copy the dylib into the Python package
3. Build the wheel: `cd python && python -m build`
4. Upload to PyPI: `python -m twine upload dist/*`

### Platform Wheels

Target: `macosx_14_0_arm64` (Apple Silicon only)

## Compatibility Matrix

### JAX Version Support

| MetalHLO | JAX | jaxlib | Status |
|----------|-----|--------|--------|
| 0.1.x | 0.4.0 - 0.12.x | matched | Tested |

### macOS Version Support

| MetalHLO | macOS | GPU Family | MPP Support |
|----------|-------|------------|-------------|
| 0.1.x | 14.0+ | Apple7+ | No |
| 0.1.x | 26.0+ | Apple9+ | Yes |
