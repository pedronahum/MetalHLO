// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "MetalHLOBenchmarks",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "MetalHLOBenchmarks",
            targets: ["MetalHLOBenchmarks"]
        ),
        .library(
            name: "MLXBenchmarks",
            targets: ["MLXBenchmarks"]
        ),
        .executable(
            name: "benchmark-runner",
            targets: ["BenchmarkRunner"]
        ),
        .executable(
            name: "mlx-comparison",
            targets: ["MLXComparison"]
        ),
        .executable(
            name: "HeterogeneousFusionBenchmark",
            targets: ["HeterogeneousFusionBenchmark"]
        ),
        .executable(
            name: "GPT2EndToEnd",
            targets: ["GPT2EndToEnd"]
        ),
        .executable(
            name: "CalibrateTest",
            targets: ["CalibrateTest"]
        ),
        .executable(
            name: "DepthAttentionBenchmark",
            targets: ["DepthAttentionBenchmark"]
        ),
    ],
    dependencies: [
        .package(path: ".."),
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.21.0"),
    ],
    targets: [
        .target(
            name: "MetalHLOBenchmarks",
            dependencies: [
                .product(name: "MetalHLO", package: "MetalHLO"),
            ],
            path: "../Sources/MetalHLOBenchmarks"
        ),
        .executableTarget(
            name: "BenchmarkRunner",
            dependencies: ["MetalHLOBenchmarks"],
            path: "../Sources/BenchmarkRunner"
        ),
        .target(
            name: "MLXBenchmarks",
            dependencies: [
                "MetalHLOBenchmarks",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "../Sources/MLXBenchmarks"
        ),
        .executableTarget(
            name: "MLXComparison",
            dependencies: ["MLXBenchmarks", "MetalHLOBenchmarks"],
            path: "../Sources/MLXComparison"
        ),
        .executableTarget(
            name: "HeterogeneousFusionBenchmark",
            dependencies: [
                .product(name: "HeterogeneousFusion", package: "MetalHLO"),
            ],
            path: "../Sources/HeterogeneousFusionBenchmark"
        ),
        .executableTarget(
            name: "GPT2EndToEnd",
            dependencies: [
                .product(name: "HeterogeneousFusion", package: "MetalHLO"),
            ],
            path: "../Sources/GPT2EndToEnd"
        ),
        .executableTarget(
            name: "CalibrateTest",
            dependencies: [
                .product(name: "HeterogeneousFusion", package: "MetalHLO"),
            ],
            path: "../Sources/CalibrateTest"
        ),
        .executableTarget(
            name: "DepthAttentionBenchmark",
            dependencies: [
                "MetalHLOBenchmarks",
                .product(name: "MetalHLO", package: "MetalHLO"),
            ],
            path: "../Sources/DepthAttentionBenchmark",
            swiftSettings: [.unsafeFlags(["-enable-testing"])]
        ),
    ],
    swiftLanguageModes: [.v6]
)
