// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "MetalHLO",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        // Swift Public API
        .library(
            name: "MetalHLO",
            targets: ["MetalHLO"]
        ),
        // C API (dynamic library for C/C++ interop)
        .library(
            name: "CMetalHLO",
            type: .dynamic,
            targets: ["CMetalHLO"]
        ),
        // PJRT plugin (dynamic library for JAX/XLA integration)
        .library(
            name: "PJRTMetalHLO",
            type: .dynamic,
            targets: ["PJRTMetalHLO"]
        ),
        // ANE Runtime
        .library(
            name: "ANERuntime",
            targets: ["ANERuntime"]
        ),
    ],
    dependencies: [],
    targets: [
        // MARK: - Public Swift API
        .target(
            name: "MetalHLO",
            dependencies: ["MetalHLOCore"],
            path: "Sources/MetalHLO"
        ),

        // MARK: - Core Implementation
        .target(
            name: "MetalHLOCore",
            dependencies: ["ANERuntime"],
            path: "Sources/MetalHLOCore",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShadersGraph"),
            ]
        ),

        // MARK: - C API
        .target(
            name: "CMetalHLO",
            dependencies: ["MetalHLO", "ANERuntime"],
            path: "Sources/CMetalHLO",
            publicHeadersPath: "include"
        ),

        // MARK: - PJRT C API Header (vendored from OpenXLA)
        .target(
            name: "CPJRTApi",
            dependencies: [],
            path: "Sources/CPJRTApi",
            publicHeadersPath: "include"
        ),

        // MARK: - PJRT Plugin Implementation
        .target(
            name: "PJRTMetalHLO",
            dependencies: ["MetalHLO", "MetalHLOCore", "CPJRTApi", "ANERuntime"],
            path: "Sources/PJRTMetalHLO",
            linkerSettings: [
                .linkedFramework("Metal"),
            ]
        ),

        // MARK: - ANE Runtime
        .target(
            name: "ANERuntime",
            dependencies: [],
            path: "Sources/ANERuntime",
            linkerSettings: [
                .linkedFramework("IOSurface"),
                .linkedFramework("CoreML"),
            ]
        ),

        // MARK: - Heterogeneous Fusion (cross-unit GPU+ANE+CPU execution)
        .target(
            name: "HeterogeneousFusion",
            dependencies: [],
            path: "Sources/HeterogeneousFusion",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
                .linkedFramework("Accelerate"),
            ]
        ),

        // MARK: - Tests
        .testTarget(
            name: "MetalHLOTests",
            dependencies: ["MetalHLO", "CMetalHLO"],
            path: "Tests/MetalHLOTests"
        ),
        .testTarget(
            name: "MetalHLOCoreTests",
            dependencies: ["MetalHLOCore", "MetalHLO"],
            path: "Tests/MetalHLOCoreTests"
        ),
        .testTarget(
            name: "PJRTMetalHLOTests",
            dependencies: ["PJRTMetalHLO", "MetalHLO"],
            path: "Tests/PJRTMetalHLOTests"
        ),
        .testTarget(
            name: "ANERuntimeTests",
            dependencies: ["ANERuntime", "MetalHLOCore"],
            path: "Tests/ANERuntimeTests"
        ),
    ],
    swiftLanguageModes: [.v6]
)
