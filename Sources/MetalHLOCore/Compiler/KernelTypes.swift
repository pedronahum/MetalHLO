// KernelTypes.swift
// MetalHLOCore
//
// Types for kernel specification, dispatch configuration, and compiled executables.

import Foundation
@preconcurrency import Metal

// MARK: - Dispatch Configuration

/// Configuration for how to dispatch a Metal kernel.
public struct DispatchConfig: Sendable, Hashable {
    /// Grid size (number of threadgroups).
    public let gridSize: MTLSize

    /// Threadgroup size (threads per threadgroup).
    public let threadgroupSize: MTLSize

    /// Whether to use non-uniform threadgroups.
    public let useNonUniform: Bool

    public init(gridSize: MTLSize, threadgroupSize: MTLSize, useNonUniform: Bool = false) {
        self.gridSize = gridSize
        self.threadgroupSize = threadgroupSize
        self.useNonUniform = useNonUniform
    }

    /// Creates a 1D dispatch configuration.
    public static func dispatch1D(elements: Int, threadgroupSize: Int = 256) -> DispatchConfig {
        let tgSize = min(threadgroupSize, elements)
        let gridWidth = (elements + tgSize - 1) / tgSize
        return DispatchConfig(
            gridSize: MTLSize(width: gridWidth, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: tgSize, height: 1, depth: 1)
        )
    }

    /// Creates a 2D dispatch configuration.
    public static func dispatch2D(width: Int, height: Int, tileWidth: Int = 16, tileHeight: Int = 16) -> DispatchConfig {
        let twSize = min(tileWidth, width)
        let thSize = min(tileHeight, height)
        let gridWidth = (width + twSize - 1) / twSize
        let gridHeight = (height + thSize - 1) / thSize
        return DispatchConfig(
            gridSize: MTLSize(width: gridWidth, height: gridHeight, depth: 1),
            threadgroupSize: MTLSize(width: twSize, height: thSize, depth: 1)
        )
    }

    /// Creates a 3D dispatch configuration.
    public static func dispatch3D(width: Int, height: Int, depth: Int, tileSize: Int = 8) -> DispatchConfig {
        let gridWidth = (width + tileSize - 1) / tileSize
        let gridHeight = (height + tileSize - 1) / tileSize
        let gridDepth = (depth + tileSize - 1) / tileSize
        return DispatchConfig(
            gridSize: MTLSize(width: gridWidth, height: gridHeight, depth: gridDepth),
            threadgroupSize: MTLSize(width: tileSize, height: tileSize, depth: tileSize)
        )
    }

    /// Total number of threads.
    public var totalThreads: Int {
        gridSize.width * gridSize.height * gridSize.depth *
        threadgroupSize.width * threadgroupSize.height * threadgroupSize.depth
    }

    /// Total number of threadgroups.
    public var totalThreadgroups: Int {
        gridSize.width * gridSize.height * gridSize.depth
    }
}

// Hashable conformance for MTLSize
extension MTLSize: @retroactive Hashable {
    public func hash(into hasher: inout Hasher) {
        hasher.combine(width)
        hasher.combine(height)
        hasher.combine(depth)
    }
}

extension MTLSize: @retroactive Equatable {
    public static func == (lhs: MTLSize, rhs: MTLSize) -> Bool {
        lhs.width == rhs.width && lhs.height == rhs.height && lhs.depth == rhs.depth
    }
}

// MARK: - Buffer Source

/// Where buffer data comes from.
public enum BufferSource: Sendable, Hashable {
    /// External input buffer (user-provided).
    case input(name: String)

    /// External output buffer (user-provided or unified).
    case output(name: String)

    /// Offset within the unified intermediate buffer.
    case unified(offset: Int)

    /// Inline constant data.
    case constant(id: String)

    /// Threadgroup (shared) memory.
    case threadgroup(size: Int)

    /// Scalar uniform value (passed via setBytes).
    case scalar(UInt32)
}

// MARK: - Buffer Binding

/// How to bind a buffer to a kernel argument.
public struct BufferBinding: Sendable, Hashable {
    /// Argument index in the kernel function.
    public let index: Int

    /// Where the buffer data comes from.
    public let source: BufferSource

    /// Offset within the source buffer.
    public let offset: Int

    /// Size in bytes (for validation).
    public let size: Int

    /// Access mode.
    public let access: AccessMode

    public enum AccessMode: String, Sendable, Hashable {
        case read
        case write
        case readWrite
    }

    public init(index: Int, source: BufferSource, offset: Int = 0, size: Int = 0, access: AccessMode = .read) {
        self.index = index
        self.source = source
        self.offset = offset
        self.size = size
        self.access = access
    }
}

// MARK: - Tuning Configuration

/// Tuning parameters for a kernel.
public struct TuningConfig: Sendable, Hashable {
    /// Tile size in M dimension (for matmul).
    public var tileM: Int?

    /// Tile size in N dimension (for matmul).
    public var tileN: Int?

    /// Tile size in K dimension (for matmul).
    public var tileK: Int?

    /// Block size for reductions.
    public var blockSize: Int?

    /// Whether to use shared memory.
    public var useSharedMemory: Bool

    /// Whether to use SIMD groups.
    public var useSIMDGroups: Bool

    /// Unroll factor for inner loops.
    public var unrollFactor: Int?

    /// Number of elements per thread.
    public var elementsPerThread: Int?

    /// Use row reduction kernel (one thread per row, no threadgroup cooperation).
    public var useRowReduction: Bool

    /// Use column reduction kernel (one thread per column, no threadgroup cooperation).
    public var useColumnReduction: Bool

    /// Use the coalesced 2D-threadgroup column reduction kernel: a (32 cols × 8
    /// row-groups) threadgroup where adjacent threads own adjacent columns
    /// (coalesced reads) and the row-groups split the reduce axis for occupancy,
    /// then combine via threadgroup memory. For long-axis column reductions.
    public var useCoalescedColumnReduction: Bool

    /// Use SIMD-per-output reduction kernel: each simdgroup of 32 threads
    /// cooperatively reduces one or more outputs, with 32 simdgroups per
    /// threadgroup. Each TG handles `32 * simdPerOutputNWrites` outputs.
    public var useSIMDPerOutputReduction: Bool

    /// Number of outputs each simdgroup handles sequentially when
    /// `useSIMDPerOutputReduction` is set. Increases TG output count
    /// (and decreases TG count) to reduce per-TG dispatch overhead.
    public var simdPerOutputNWrites: Int

    /// Use the dedicated GEMV (matrix-vector) kernel. The kernel uses one
    /// simdgroup per `gemvNWrites` output columns; dispatch is
    /// `ceildiv(N, gemvNWrites)` 32-thread TGs.
    public var useGEMV: Bool

    /// Outputs per simdgroup when `useGEMV` is set (e.g. 4).
    public var gemvNWrites: Int

    /// MLX-style L2 swizzle for matmul dispatch. When set, the (M, N)
    /// tile grid is launched as (tn*(1<<log), ceildiv(tm, 1<<log), batch).
    /// The kernel decodes the swizzled launch index back to logical
    /// (tile_m, tile_n). Improves L2 reuse across concurrent threadgroups
    /// by clustering tiles that share rows of B (or cols of A).
    /// nil = no swizzle (legacy behaviour).
    public var swizzleLog: Int?

    /// Optional explicit 3D threadgroup dimensions (e.g. (32, wn, wm) for NAX GEMM).
    /// When set, overrides the 1D (blockSize, 1, 1) threadgroup shape.
    public var threadgroupDims: (Int, Int, Int)?

    public init(
        tileM: Int? = nil,
        tileN: Int? = nil,
        tileK: Int? = nil,
        blockSize: Int? = nil,
        useSharedMemory: Bool = false,
        useSIMDGroups: Bool = false,
        unrollFactor: Int? = nil,
        elementsPerThread: Int? = nil,
        useRowReduction: Bool = false,
        useColumnReduction: Bool = false,
        useCoalescedColumnReduction: Bool = false,
        useSIMDPerOutputReduction: Bool = false,
        simdPerOutputNWrites: Int = 1,
        useGEMV: Bool = false,
        gemvNWrites: Int = 1,
        swizzleLog: Int? = nil,
        threadgroupDims: (Int, Int, Int)? = nil
    ) {
        self.tileM = tileM
        self.tileN = tileN
        self.tileK = tileK
        self.blockSize = blockSize
        self.useSharedMemory = useSharedMemory
        self.useSIMDGroups = useSIMDGroups
        self.unrollFactor = unrollFactor
        self.elementsPerThread = elementsPerThread
        self.useRowReduction = useRowReduction
        self.useColumnReduction = useColumnReduction
        self.useCoalescedColumnReduction = useCoalescedColumnReduction
        self.useSIMDPerOutputReduction = useSIMDPerOutputReduction
        self.simdPerOutputNWrites = simdPerOutputNWrites
        self.useGEMV = useGEMV
        self.gemvNWrites = gemvNWrites
        self.swizzleLog = swizzleLog
        self.threadgroupDims = threadgroupDims
    }

    public static func == (lhs: TuningConfig, rhs: TuningConfig) -> Bool {
        lhs.tileM == rhs.tileM &&
        lhs.tileN == rhs.tileN &&
        lhs.tileK == rhs.tileK &&
        lhs.blockSize == rhs.blockSize &&
        lhs.useSharedMemory == rhs.useSharedMemory &&
        lhs.useSIMDGroups == rhs.useSIMDGroups &&
        lhs.unrollFactor == rhs.unrollFactor &&
        lhs.elementsPerThread == rhs.elementsPerThread &&
        lhs.useRowReduction == rhs.useRowReduction &&
        lhs.useColumnReduction == rhs.useColumnReduction &&
        lhs.useCoalescedColumnReduction == rhs.useCoalescedColumnReduction &&
        lhs.useSIMDPerOutputReduction == rhs.useSIMDPerOutputReduction &&
        lhs.simdPerOutputNWrites == rhs.simdPerOutputNWrites &&
        lhs.useGEMV == rhs.useGEMV &&
        lhs.gemvNWrites == rhs.gemvNWrites &&
        lhs.swizzleLog == rhs.swizzleLog &&
        lhs.threadgroupDims?.0 == rhs.threadgroupDims?.0 &&
        lhs.threadgroupDims?.1 == rhs.threadgroupDims?.1 &&
        lhs.threadgroupDims?.2 == rhs.threadgroupDims?.2
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(tileM)
        hasher.combine(tileN)
        hasher.combine(tileK)
        hasher.combine(blockSize)
        hasher.combine(useSharedMemory)
        hasher.combine(useSIMDGroups)
        hasher.combine(unrollFactor)
        hasher.combine(elementsPerThread)
        hasher.combine(useRowReduction)
        hasher.combine(useColumnReduction)
        hasher.combine(useCoalescedColumnReduction)
        hasher.combine(useSIMDPerOutputReduction)
        hasher.combine(simdPerOutputNWrites)
        hasher.combine(useGEMV)
        hasher.combine(gemvNWrites)
        hasher.combine(swizzleLog)
        hasher.combine(threadgroupDims?.0)
        hasher.combine(threadgroupDims?.1)
        hasher.combine(threadgroupDims?.2)
    }

    /// Default tuning for small operations.
    public static let small = TuningConfig(
        blockSize: 256,
        useSharedMemory: false,
        useSIMDGroups: false
    )

    /// Default tuning for matrix operations.
    public static let matmul = TuningConfig(
        tileM: 32,
        tileN: 32,
        tileK: 32,
        useSharedMemory: true,
        useSIMDGroups: true
    )

    /// Default tuning for attention.
    public static let attention = TuningConfig(
        tileM: 64,
        tileN: 64,
        tileK: 64,
        useSharedMemory: true,
        useSIMDGroups: true,
        unrollFactor: 4
    )
}

// MARK: - Kernel Spec

/// Complete specification for a compiled kernel.
public struct KernelSpec: Sendable {
    /// Operation ID this kernel implements.
    public let opID: OpID

    /// Generated Metal source code.
    public let metalSource: String

    /// Entry point function name.
    public let entryPoint: String

    /// Dispatch configuration.
    public let dispatch: DispatchConfig

    /// Buffer bindings.
    public let bindings: [BufferBinding]

    /// Tuning configuration used.
    public let tuning: TuningConfig?

    /// Shared memory size required.
    public let sharedMemorySize: Int

    /// Number of threadgroup memory buffers (default 1, matmul uses 2).
    public let threadgroupBufferCount: Int

    /// Input tensor shapes (for validation).
    public let inputShapes: [[Int]]

    /// Output tensor shapes.
    public let outputShapes: [[Int]]

    public init(
        opID: OpID,
        metalSource: String,
        entryPoint: String,
        dispatch: DispatchConfig,
        bindings: [BufferBinding],
        tuning: TuningConfig? = nil,
        sharedMemorySize: Int = 0,
        threadgroupBufferCount: Int = 1,
        inputShapes: [[Int]] = [],
        outputShapes: [[Int]] = []
    ) {
        self.opID = opID
        self.metalSource = metalSource
        self.entryPoint = entryPoint
        self.dispatch = dispatch
        self.bindings = bindings
        self.tuning = tuning
        self.sharedMemorySize = sharedMemorySize
        self.threadgroupBufferCount = threadgroupBufferCount
        self.inputShapes = inputShapes
        self.outputShapes = outputShapes
    }
}

// MARK: - Tensor Spec

/// Specification for an input or output tensor.
public struct TensorSpec: Sendable, Hashable {
    /// Tensor name.
    public let name: String

    /// Shape dimensions.
    public let shape: [Int]

    /// Element type.
    public let elementType: ElementType

    /// Size in bytes.
    public var byteSize: Int {
        let count = shape.reduce(1, *)
        if elementType == .int1 {
            return count  // 1 byte per bool for storage
        }
        return count * elementType.byteSize
    }

    public init(name: String, shape: [Int], elementType: ElementType) {
        self.name = name
        self.shape = shape
        self.elementType = elementType
    }

    public init(from param: TensorParam) {
        self.name = param.name
        self.shape = param.type.shape
        self.elementType = param.type.elementType
    }

    public init(from info: TensorInfo) {
        self.name = info.id
        self.shape = info.shape
        self.elementType = info.elementType
    }
}

// MARK: - Compiled Executable

/// A fully compiled executable ready for execution.
public final class CompiledExecutable: @unchecked Sendable {

    /// Compiled pipeline states for each operation.
    public let pipelines: [OpID: MTLComputePipelineState]

    /// Dispatch configurations for each operation.
    public let dispatches: [OpID: DispatchConfig]

    /// Buffer bindings for each operation.
    public let bindings: [OpID: [BufferBinding]]

    /// Shared (threadgroup) memory sizes for each operation.
    public let sharedMemorySizes: [OpID: Int]

    /// Number of threadgroup memory buffers for each operation.
    /// Most operations use 1 buffer, but matmul uses 2 (tileA and tileB).
    public let threadgroupBufferCounts: [OpID: Int]

    /// Memory plan for the unified buffer.
    public let memoryPlan: MemoryPlan

    /// Input tensor specifications.
    public let inputSpecs: [String: TensorSpec]

    /// Ordered list of input names (preserves function signature order).
    public let inputOrder: [String]

    /// Output tensor specifications.
    public let outputSpecs: [String: TensorSpec]

    /// Ordered list of output names (preserves function signature order).
    public let outputOrder: [String]

    /// Constant buffers (pre-created).
    public let constantBuffers: [String: MTLBuffer]

    /// View mappings for zero-copy operations (transpose, reshape).
    /// Maps output tensor ID to its view definition pointing to base tensor.
    public let viewMappings: [TensorID: StridedTensorView]

    /// Execution order (excludes constant and view operations which don't have pipelines).
    public var executionOrder: [OpID] {
        memoryPlan.executionOrder
            .map { String($0) }
            .filter { pipelines[$0] != nil }
    }

    /// Total memory required for intermediates.
    public var totalMemoryBytes: Int {
        memoryPlan.totalBytes
    }

    public init(
        pipelines: [OpID: MTLComputePipelineState],
        dispatches: [OpID: DispatchConfig],
        bindings: [OpID: [BufferBinding]],
        sharedMemorySizes: [OpID: Int] = [:],
        threadgroupBufferCounts: [OpID: Int] = [:],
        memoryPlan: MemoryPlan,
        inputSpecs: [String: TensorSpec],
        inputOrder: [String],
        outputSpecs: [String: TensorSpec],
        outputOrder: [String],
        constantBuffers: [String: MTLBuffer] = [:],
        viewMappings: [TensorID: StridedTensorView] = [:]
    ) {
        self.pipelines = pipelines
        self.dispatches = dispatches
        self.bindings = bindings
        self.sharedMemorySizes = sharedMemorySizes
        self.threadgroupBufferCounts = threadgroupBufferCounts
        self.memoryPlan = memoryPlan
        self.inputSpecs = inputSpecs
        self.inputOrder = inputOrder
        self.outputSpecs = outputSpecs
        self.outputOrder = outputOrder
        self.constantBuffers = constantBuffers
        self.viewMappings = viewMappings
    }

    /// Resolves a tensor ID through view chain to find the ultimate base tensor.
    /// Returns the base tensor ID and total byte offset.
    public func resolveViewChain(_ tensorID: TensorID) -> (baseTensorID: TensorID, byteOffset: Int) {
        var currentID = tensorID
        var totalOffset = 0

        while let view = viewMappings[currentID] {
            totalOffset += view.byteOffset
            currentID = view.baseTensorID
        }

        return (currentID, totalOffset)
    }

    /// Validates that the provided inputs match the expected specs.
    public func validateInputs(_ inputs: [String: MTLBuffer]) throws {
        for (name, spec) in inputSpecs {
            guard let buffer = inputs[name] else {
                throw CompiledExecutableError.missingInput(name)
            }
            guard buffer.length >= spec.byteSize else {
                throw CompiledExecutableError.inputTooSmall(
                    name: name,
                    expected: spec.byteSize,
                    actual: buffer.length
                )
            }
        }
    }

    /// Returns statistics about this executable.
    public var statistics: Statistics {
        Statistics(
            numOperations: pipelines.count,
            totalMemoryBytes: totalMemoryBytes,
            peakMemoryBytes: memoryPlan.peakMemory,
            numInputs: inputSpecs.count,
            numOutputs: outputSpecs.count,
            numConstants: constantBuffers.count
        )
    }

    public struct Statistics: Sendable {
        public let numOperations: Int
        public let totalMemoryBytes: Int
        public let peakMemoryBytes: Int
        public let numInputs: Int
        public let numOutputs: Int
        public let numConstants: Int
    }
}

/// Errors that can occur with compiled executables.
public enum CompiledExecutableError: Error, Sendable {
    case missingInput(String)
    case inputTooSmall(name: String, expected: Int, actual: Int)
    case missingPipeline(OpID)
    case executionFailed(String)
}

// MARK: - Execution Result

/// Result of executing a compiled executable.
public struct ExecutionResult: Sendable {
    /// Output buffers.
    public let outputs: [String: MTLBuffer]

    /// Total execution time in milliseconds (includes output extraction).
    public let executionTimeMs: Double

    /// GPU-only execution time in milliseconds (excludes output buffer allocation and copy).
    /// This is the time from command buffer commit to GPU completion.
    public let gpuTimeMs: Double

    /// Per-kernel timing (if profiling enabled).
    public let kernelTimings: [OpID: Double]?

    public init(
        outputs: [String: MTLBuffer],
        executionTimeMs: Double,
        gpuTimeMs: Double? = nil,
        kernelTimings: [OpID: Double]? = nil
    ) {
        self.outputs = outputs
        self.executionTimeMs = executionTimeMs
        self.gpuTimeMs = gpuTimeMs ?? executionTimeMs
        self.kernelTimings = kernelTimings
    }
}
