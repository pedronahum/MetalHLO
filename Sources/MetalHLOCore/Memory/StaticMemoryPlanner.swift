// StaticMemoryPlanner.swift
// MetalHLOCore
//
// Static memory planning for zero-allocation execution.
// Computes all memory requirements at compile time.

import Foundation

// MARK: - Type Aliases

/// Unique identifier for a tensor in the computation graph.
public typealias TensorID = String

/// Unique identifier for an operation.
public typealias OperationID = Int

// MARK: - Scheduled Tensor Lifetime

/// Represents the lifetime of a tensor during execution with scheduling info.
/// Named differently to avoid conflict with existing TensorLifetime in BufferAssignment.
public struct ScheduledTensorLifetime: Sendable {
    /// Operation index where the tensor is created.
    public let createdAt: Int

    /// Operation index where the tensor is last used.
    public let lastUsedAt: Int

    /// Size in bytes.
    public let byteSize: Int

    /// Whether this tensor is an input (never freed).
    public let isInput: Bool

    /// Whether this tensor is an output (kept until end).
    public let isOutput: Bool

    /// Whether this tensor is a constant (stored in separate constant buffer).
    public let isConstant: Bool

    public init(createdAt: Int, lastUsedAt: Int, byteSize: Int, isInput: Bool = false, isOutput: Bool = false, isConstant: Bool = false) {
        self.createdAt = createdAt
        self.lastUsedAt = lastUsedAt
        self.byteSize = byteSize
        self.isInput = isInput
        self.isOutput = isOutput
        self.isConstant = isConstant
    }

    /// Returns true if this tensor is live at the given operation index.
    public func isLiveAt(_ opIndex: Int) -> Bool {
        return opIndex >= createdAt && opIndex <= lastUsedAt
    }
}

// MARK: - Memory Interference Graph

/// Graph representing which tensors cannot share memory (for memory planning).
/// Named differently to avoid conflict with existing InterferenceGraph in BufferAssignment.
public struct MemoryInterferenceGraph: Sendable {
    /// Adjacency list: tensor -> set of conflicting tensors
    private var adjacency: [TensorID: Set<TensorID>]

    public init() {
        self.adjacency = [:]
    }

    /// Adds an interference edge between two tensors.
    public mutating func addEdge(_ a: TensorID, _ b: TensorID) {
        adjacency[a, default: []].insert(b)
        adjacency[b, default: []].insert(a)
    }

    /// Returns true if two tensors conflict (cannot share memory).
    public func conflicts(_ a: TensorID, _ b: TensorID) -> Bool {
        return adjacency[a]?.contains(b) ?? false
    }

    /// Returns all tensors that conflict with the given tensor.
    public func neighbors(_ tensor: TensorID) -> Set<TensorID> {
        return adjacency[tensor] ?? []
    }
}

// MARK: - Memory Plan

/// A byte range within the unified buffer.
public struct ByteRange: Sendable, Hashable {
    public let offset: Int
    public let length: Int

    public init(offset: Int, length: Int) {
        self.offset = offset
        self.length = length
    }
}

/// Complete memory plan for zero-allocation execution.
public struct MemoryPlan: Sendable {
    /// Total bytes needed (allocate once).
    public let totalBytes: Int

    /// Offset for each tensor within the unified buffer.
    public let tensorOffsets: [TensorID: Int]

    /// Which tensors share memory (for debugging).
    public let sharingGroups: [[TensorID]]

    /// Execution order that minimizes peak memory.
    public let executionOrder: [OperationID]

    /// Peak memory usage during execution.
    public let peakMemory: Int

    /// Sub-ranges of the unified buffer that MUST be zeroed before each
    /// execution (e.g. f32 atomic add-scatter destinations). When empty,
    /// the executor skips per-call host `memset` of the unified slab.
    public let zeroInitRanges: [ByteRange]

    /// Output tensors excluded from the unified buffer so the GPU writes
    /// directly into the returned per-output `MTLBuffer` (eliminating the
    /// `extractOutputs` host `memcpy`).
    public let directOutputs: Set<TensorID>

    /// Statistics about the memory plan.
    public var statistics: Statistics {
        Statistics(
            totalBytes: totalBytes,
            peakMemory: peakMemory,
            numTensors: tensorOffsets.count,
            numSharingGroups: sharingGroups.count,
            memoryReuse: Double(sharingGroups.filter { $0.count > 1 }.count) / Double(max(1, tensorOffsets.count))
        )
    }

    /// Memory plan statistics.
    public struct Statistics: Sendable {
        public let totalBytes: Int
        public let peakMemory: Int
        public let numTensors: Int
        public let numSharingGroups: Int
        public let memoryReuse: Double
    }

    public init(
        totalBytes: Int,
        tensorOffsets: [TensorID: Int],
        sharingGroups: [[TensorID]],
        executionOrder: [OperationID],
        peakMemory: Int,
        zeroInitRanges: [ByteRange] = [],
        directOutputs: Set<TensorID> = []
    ) {
        self.totalBytes = totalBytes
        self.tensorOffsets = tensorOffsets
        self.sharingGroups = sharingGroups
        self.executionOrder = executionOrder
        self.peakMemory = peakMemory
        self.zeroInitRanges = zeroInitRanges
        self.directOutputs = directOutputs
    }
}

// MARK: - Static Memory Planner

/// Computes static memory layouts for zero-allocation execution.
///
/// The planner analyzes tensor lifetimes and finds an optimal memory layout
/// where tensors that don't overlap in time can share memory.
public final class StaticMemoryPlanner: @unchecked Sendable {

    /// Configuration for memory planning.
    public struct Config: Sendable {
        /// Buffer alignment requirement (Metal typically needs 256).
        public var bufferAlignment: Int = 256

        /// Page alignment for total buffer size.
        public var pageAlignment: Int = 4096

        /// Whether to optimize execution order for memory.
        public var optimizeExecutionOrder: Bool = true

        /// Maximum iterations for optimization.
        public var maxOptimizationIterations: Int = 100

        /// When true, eligible computed return-value tensors are excluded from
        /// the unified buffer so kernels write directly into per-output
        /// `MTLBuffer`s instead of copying out of the slab.
        public var excludeDirectOutputs: Bool = false

        public init() {}
    }

    private let config: Config

    public init(config: Config = Config()) {
        self.config = config
    }

    // MARK: - Planning

    /// Creates a memory plan for the given HLO function.
    ///
    /// - Parameter function: The function to plan memory for.
    /// - Returns: A complete memory plan.
    public func plan(_ function: HLOFunction) -> MemoryPlan {
        // 1. Compute tensor lifetimes
        let lifetimes = computeLifetimes(function)

        // 2. Optionally optimize execution order
        let order: [OperationID]
        let orderedLifetimes: [TensorID: ScheduledTensorLifetime]

        if config.optimizeExecutionOrder {
            order = optimizeExecutionOrder(function, lifetimes: lifetimes)
            orderedLifetimes = computeLifetimesWithOrder(function, order: order)
        } else {
            order = Array(0..<function.operations.count)
            orderedLifetimes = lifetimes
        }

        // 2b. Keep view-source tensors alive across their views.
        // The code generator folds a reshape of a contiguous source into a
        // zero-copy view aliasing the source's slab slot; the source must
        // therefore outlive the view's readers (see tryGenerateReshapeView).
        let viewSafeLifetimes = extendViewSourceLiveness(function, orderedLifetimes)

        // 3. Build interference graph
        let interference = buildInterferenceGraph(viewSafeLifetimes)

        // 3b. Identify direct outputs (computed return-value tensors that
        // can be written directly into caller-owned MTLBuffers without
        // passing through the unified buffer and host memcpy).
        // Excludes: inputs, constants, reshapes (folded into zero-copy views
        // of their source tensor), zero-size tensors, and f32 add-scatter
        // outputs (which need pre-zeroed slots).
        var directOutputs: Set<TensorID> = []
        if config.excludeDirectOutputs {
            let returnSet = Set(function.returnValues)
            for op in function.operations {
                guard returnSet.contains(op.result),
                      op.kind != .constant,
                      op.kind != .reshape,
                      op.resultType.byteCount > 0,
                      !Self.needsZeroedSlot(op) else { continue }
                directOutputs.insert(op.result)
            }
        }

        // 4. Filter out inputs, constants, and direct outputs - they come from external buffers, not the unified buffer
        let intermediateLifetimes = viewSafeLifetimes.filter {
            !$0.value.isInput && !$0.value.isConstant && !directOutputs.contains($0.key)
        }

        // 5. Assign offsets.
        //
        // The interference-graph-based offset assignment uses the lifetimes
        // computed under the planner's execution order. Earlier that order
        // was non-deterministic (Swift dictionary iteration in
        // `optimizeExecutionOrder`), which produced inconsistent interference
        // graphs and intermittently aliased tensors that still had readers in
        // flight — the long-running symptom of "BERT works with NO_REUSE=1,
        // breaks without". With deterministic ordering the interference graph
        // is consistent run-to-run, so reuse is back on by default.
        // METALHLO_NO_REUSE=1 still forces the flat-offset path for
        // bisection.
        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            for (id, lt) in intermediateLifetimes.sorted(by: { $0.key < $1.key }) {
                FileHandle.standardError.write(
                    "[lifetime] \(id): created=\(lt.createdAt) lastUsed=\(lt.lastUsedAt) bytes=\(lt.byteSize)\n"
                        .data(using: .utf8)!)
            }
        }
        let (offsets, totalSize, peakMemory): ([TensorID: Int], Int, Int)
        let reuseOff = ProcessInfo.processInfo.environment["METALHLO_NO_REUSE"] != nil
        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            FileHandle.standardError.write("[planner] reuseOff=\(reuseOff)\n".data(using: .utf8)!)
        }
        if reuseOff {
            var offs: [TensorID: Int] = [:]
            var next = 0
            let a = config.bufferAlignment
            for (id, lt) in intermediateLifetimes.sorted(by: { $0.key < $1.key }) {
                next = ((next + a - 1) / a) * a
                offs[id] = next
                next += lt.byteSize
            }
            offsets = offs
            totalSize = next
            peakMemory = next
        } else {
            (offsets, totalSize, peakMemory) = assignOffsets(intermediateLifetimes, interference: interference)
        }

        if ProcessInfo.processInfo.environment["METALHLO_DEBUG_LIFETIMES"] != nil {
            for (id, off) in offsets.sorted(by: { $0.key < $1.key }) {
                FileHandle.standardError.write(
                    "[offset] \(id): offset=\(off)\n".data(using: .utf8)!)
            }
        }
        // 5. Identify sharing groups
        let groups = findSharingGroups(offsets, interference: interference, lifetimes: viewSafeLifetimes)

        // 6. Record only the unified-buffer slots that genuinely require
        // zero-initialization before execution (f32 atomic add-scatter).
        var zeroInitRanges: [ByteRange] = []
        for op in function.operations where Self.needsZeroedSlot(op) {
            if let off = offsets[op.result], op.resultType.byteCount > 0 {
                zeroInitRanges.append(ByteRange(offset: off, length: op.resultType.byteCount))
            }
        }

        return MemoryPlan(
            totalBytes: align(totalSize, to: config.pageAlignment),
            tensorOffsets: offsets,
            sharingGroups: groups,
            executionOrder: order,
            peakMemory: peakMemory,
            zeroInitRanges: zeroInitRanges,
            directOutputs: directOutputs
        )
    }

    // MARK: - Lifetime Analysis

    /// Computes tensor lifetimes for a function.
    private func computeLifetimes(_ function: HLOFunction) -> [TensorID: ScheduledTensorLifetime] {
        var lifetimes: [TensorID: ScheduledTensorLifetime] = [:]

        // Inputs are live from -1 (before all ops) to their last use
        for input in function.inputs {
            let lastUse = findLastUse(input.name, in: function)
            let byteSize = input.type.byteCount
            lifetimes[input.name] = ScheduledTensorLifetime(
                createdAt: -1,
                lastUsedAt: lastUse,
                byteSize: byteSize,
                isInput: true
            )
        }

        // Track operation results
        for (index, op) in function.operations.enumerated() {
            let lastUse = findLastUse(op.result, in: function, startingFrom: index)
            let isOutput = function.returnValues.contains(op.result)
            let byteSize = op.resultType.byteCount
            let isConstant = op.kind == .constant

            lifetimes[op.result] = ScheduledTensorLifetime(
                createdAt: Self.needsZeroedSlot(op) ? -1 : index,
                lastUsedAt: isOutput ? function.operations.count : lastUse,
                byteSize: byteSize,
                isOutput: isOutput,
                isConstant: isConstant
            )
        }

        return lifetimes
    }

    /// Whether `op`'s kernel accumulates into its output with atomics and so
    /// needs the slot zeroed when it starts (the f32 add-scatter of
    /// `CodeGenerator.generateScatterKernel`). Such a result is treated as live
    /// from before the first op, so no earlier tensor shares its slot and the
    /// executor's per-call slab memset leaves it at zero.
    static func needsZeroedSlot(_ op: HLOOperation) -> Bool {
        op.kind == .scatter && op.attributes.scatterComputationKind == .add
            && op.resultType.elementType == .float32
    }

    /// Extends the lifetime of any tensor feeding a `reshape` to cover the
    /// reshape result's last use.
    ///
    /// The code generator folds a reshape of a contiguous source (a compute
    /// kernel output or a function input) into a zero-copy view that aliases the
    /// source's slab slot (`tryGenerateReshapeView`). The source must stay live
    /// for as long as the view is read; otherwise the offset assigner — seeing
    /// the source "die" at the reshape op — would reuse its slot for a later
    /// tensor and silently corrupt the view (the documented prior regression:
    /// loss 4.567 → 4.239). Extending the source's lifetime makes the
    /// interference graph keep the slot reserved.
    ///
    /// Reshapes are processed by result-creation time, latest first, so the
    /// extension propagates through chains (reshape-of-reshape): a later view's
    /// readers extend its immediate source, which in turn extends the base.
    /// Extending a source whose reshape does NOT fold to a view (none today, but
    /// future copy-reshapes) is harmless — it only reserves the slot longer.
    ///
    /// Internal (not private) so the mechanism can be unit-tested directly.
    func extendViewSourceLiveness(
        _ function: HLOFunction,
        _ lifetimes: [TensorID: ScheduledTensorLifetime]
    ) -> [TensorID: ScheduledTensorLifetime] {
        var reshapes: [(source: TensorID, result: TensorID)] = []
        for op in function.operations where op.kind == .reshape {
            guard let source = op.operands.first else { continue }
            reshapes.append((source: source, result: op.result))
        }
        guard !reshapes.isEmpty else { return lifetimes }

        var out = lifetimes
        reshapes.sort { (out[$0.result]?.createdAt ?? 0) > (out[$1.result]?.createdAt ?? 0) }
        for (source, result) in reshapes {
            guard let src = out[source], let res = out[result] else { continue }
            guard res.lastUsedAt > src.lastUsedAt else { continue }
            out[source] = ScheduledTensorLifetime(
                createdAt: src.createdAt,
                lastUsedAt: res.lastUsedAt,
                byteSize: src.byteSize,
                isInput: src.isInput,
                isOutput: src.isOutput,
                isConstant: src.isConstant
            )
        }
        return out
    }

    /// Computes lifetimes with a specific execution order.
    private func computeLifetimesWithOrder(_ function: HLOFunction, order: [OperationID]) -> [TensorID: ScheduledTensorLifetime] {
        var lifetimes: [TensorID: ScheduledTensorLifetime] = [:]

        // Build index mapping
        var orderIndex: [OperationID: Int] = [:]
        for (i, opID) in order.enumerated() {
            orderIndex[opID] = i
        }

        // Inputs
        for input in function.inputs {
            let lastUse = findLastUseInOrder(input.name, in: function, orderIndex: orderIndex)
            lifetimes[input.name] = ScheduledTensorLifetime(
                createdAt: -1,
                lastUsedAt: lastUse,
                byteSize: input.type.byteCount,
                isInput: true
            )
        }

        // Operations
        for (originalIndex, op) in function.operations.enumerated() {
            let scheduledIndex = orderIndex[originalIndex] ?? originalIndex
            let lastUse = findLastUseInOrder(op.result, in: function, orderIndex: orderIndex, startingFrom: scheduledIndex)
            let isOutput = function.returnValues.contains(op.result)
            let isConstant = op.kind == .constant

            lifetimes[op.result] = ScheduledTensorLifetime(
                createdAt: Self.needsZeroedSlot(op) ? -1 : scheduledIndex,
                lastUsedAt: isOutput ? order.count : lastUse,
                byteSize: op.resultType.byteCount,
                isOutput: isOutput,
                isConstant: isConstant
            )
        }

        return lifetimes
    }

    /// Finds the last use of a tensor.
    private func findLastUse(_ tensorID: TensorID, in function: HLOFunction, startingFrom: Int = 0) -> Int {
        var lastUse = startingFrom

        for (index, op) in function.operations.enumerated() where index >= startingFrom {
            if op.operands.contains(tensorID) {
                lastUse = max(lastUse, index)
            }
        }

        // Check return values
        if function.returnValues.contains(tensorID) {
            lastUse = function.operations.count
        }

        return lastUse
    }

    /// Finds the last use with a custom execution order.
    private func findLastUseInOrder(_ tensorID: TensorID, in function: HLOFunction, orderIndex: [OperationID: Int], startingFrom: Int = 0) -> Int {
        var lastUse = startingFrom

        for (originalIndex, op) in function.operations.enumerated() {
            if op.operands.contains(tensorID) {
                let scheduledIndex = orderIndex[originalIndex] ?? originalIndex
                if scheduledIndex >= startingFrom {
                    lastUse = max(lastUse, scheduledIndex)
                }
            }
        }

        if function.returnValues.contains(tensorID) {
            lastUse = orderIndex.values.max() ?? function.operations.count
        }

        return lastUse
    }

    // MARK: - Execution Order Optimization

    /// Optimizes execution order to minimize peak memory.
    private func optimizeExecutionOrder(_ function: HLOFunction, lifetimes: [TensorID: ScheduledTensorLifetime]) -> [OperationID] {
        // Build dependency graph
        var dependencies: [OperationID: Set<OperationID>] = [:]
        var produced: [TensorID: OperationID] = [:]

        // Map tensors to their producing operations
        for (index, op) in function.operations.enumerated() {
            produced[op.result] = index
            dependencies[index] = []
        }

        // Build dependency edges
        for (index, op) in function.operations.enumerated() {
            for operand in op.operands {
                if let producer = produced[operand] {
                    dependencies[index]?.insert(producer)
                }
            }
        }

        // Greedy scheduling: pick operation that minimizes memory delta
        var scheduled: [OperationID] = []
        var completed: Set<OperationID> = []
        var available: Set<TensorID> = Set(function.inputs.map { $0.name })

        while scheduled.count < function.operations.count {
            // Find ready operations.
            //
            // Iterate over a sorted opID range rather than the `dependencies`
            // dictionary — Swift dictionary iteration order is non-deterministic
            // across runs (hash seed randomization), and when multiple ready ops
            // tie on `bestDelta` below, the picker keeps the first one seen.
            // Without sorted iteration, that "first one" varied run-to-run,
            // producing different execution orders and (under some memory
            // layouts) different numerical results. Sorted iteration makes the
            // tie-break deterministic.
            var ready: [OperationID] = []
            for opID in 0..<function.operations.count {
                if completed.contains(opID) { continue }
                if dependencies[opID]?.isSubset(of: completed) ?? true {
                    ready.append(opID)
                }
            }

            if ready.isEmpty { break }

            // Pick operation with best memory delta
            var bestOp = ready[0]
            var bestDelta = Int.max

            for opID in ready {
                let op = function.operations[opID]
                let allocate = op.resultType.byteCount

                // Memory freed = operands whose last use is this operation
                var freed = 0
                for operand in op.operands {
                    if let lifetime = lifetimes[operand],
                       lifetime.lastUsedAt == opID,
                       !lifetime.isOutput {
                        freed += lifetime.byteSize
                    }
                }

                let delta = allocate - freed
                if delta < bestDelta {
                    bestDelta = delta
                    bestOp = opID
                }
            }

            // Schedule the best operation
            scheduled.append(bestOp)
            completed.insert(bestOp)
            available.insert(function.operations[bestOp].result)
        }

        return scheduled
    }

    // MARK: - Interference Graph

    /// Builds an interference graph for tensors.
    private func buildInterferenceGraph(_ lifetimes: [TensorID: ScheduledTensorLifetime]) -> MemoryInterferenceGraph {
        var graph = MemoryInterferenceGraph()
        let tensorIDs = Array(lifetimes.keys)

        for i in 0..<tensorIDs.count {
            for j in (i + 1)..<tensorIDs.count {
                let a = tensorIDs[i]
                let b = tensorIDs[j]

                guard let lifetimeA = lifetimes[a],
                      let lifetimeB = lifetimes[b] else { continue }

                // Check if lifetimes overlap
                if lifetimesOverlap(lifetimeA, lifetimeB) {
                    graph.addEdge(a, b)
                }
            }
        }

        return graph
    }

    /// Checks if two lifetimes overlap.
    private func lifetimesOverlap(_ a: ScheduledTensorLifetime, _ b: ScheduledTensorLifetime) -> Bool {
        return a.createdAt <= b.lastUsedAt && b.createdAt <= a.lastUsedAt
    }

    // MARK: - Offset Assignment

    /// Assigns memory offsets using best-fit decreasing bin packing.
    private func assignOffsets(
        _ lifetimes: [TensorID: ScheduledTensorLifetime],
        interference: MemoryInterferenceGraph
    ) -> (offsets: [TensorID: Int], totalSize: Int, peakMemory: Int) {
        var offsets: [TensorID: Int] = [:]
        var allocatedRegions: [(start: Int, end: Int, tensor: TensorID)] = []

        // Sort tensors by size (largest first) for better packing.
        // Use tensor ID as tiebreaker for deterministic ordering.
        let sortedTensors = lifetimes.sorted {
            if $0.value.byteSize != $1.value.byteSize {
                return $0.value.byteSize > $1.value.byteSize
            }
            return $0.key < $1.key
        }

        for (tensorID, lifetime) in sortedTensors {
            let size = lifetime.byteSize
            let alignment = config.bufferAlignment

            // Find best offset that doesn't conflict
            var bestOffset: Int?
            var bestWaste = Int.max

            // Candidate offsets: 0 and end of each existing region
            var candidateOffsets = [0]
            for (_, end, _) in allocatedRegions {
                candidateOffsets.append(align(end, to: alignment))
            }

            for offset in candidateOffsets {
                let alignedOffset = align(offset, to: alignment)
                let regionEnd = alignedOffset + size

                // Check for conflicts
                var hasConflict = false
                for (start, end, existingTensor) in allocatedRegions {
                    // Spatial overlap?
                    if alignedOffset < end && regionEnd > start {
                        // Temporal overlap (interference)?
                        if interference.conflicts(tensorID, existingTensor) {
                            hasConflict = true
                            break
                        }
                    }
                }

                if !hasConflict {
                    let waste = alignedOffset - offset
                    if waste < bestWaste || (waste == bestWaste && alignedOffset < (bestOffset ?? Int.max)) {
                        bestWaste = waste
                        bestOffset = alignedOffset
                    }
                }
            }

            let finalOffset = bestOffset ?? align(allocatedRegions.last?.end ?? 0, to: alignment)
            offsets[tensorID] = finalOffset
            allocatedRegions.append((finalOffset, finalOffset + size, tensorID))
            allocatedRegions.sort { $0.start < $1.start }
        }

        let totalSize = allocatedRegions.map { $0.end }.max() ?? 0

        // Compute peak memory (maximum live memory at any point)
        let peakMemory = computePeakMemory(lifetimes)

        return (offsets, totalSize, peakMemory)
    }

    /// Computes the peak memory usage.
    private func computePeakMemory(_ lifetimes: [TensorID: ScheduledTensorLifetime]) -> Int {
        guard !lifetimes.isEmpty else { return 0 }

        let maxOp = lifetimes.values.map { $0.lastUsedAt }.max() ?? 0

        var peak = 0
        for opIndex in -1...maxOp {
            var liveMemory = 0
            for (_, lifetime) in lifetimes {
                if lifetime.isLiveAt(opIndex) {
                    liveMemory += lifetime.byteSize
                }
            }
            peak = max(peak, liveMemory)
        }

        return peak
    }

    // MARK: - Sharing Groups

    /// Finds groups of tensors that share memory.
    private func findSharingGroups(
        _ offsets: [TensorID: Int],
        interference: MemoryInterferenceGraph,
        lifetimes: [TensorID: ScheduledTensorLifetime]
    ) -> [[TensorID]] {
        // Group tensors by their offset
        var offsetGroups: [Int: [TensorID]] = [:]
        for (tensorID, offset) in offsets {
            offsetGroups[offset, default: []].append(tensorID)
        }

        // Only report groups where tensors actually share memory (same offset, no interference)
        var sharingGroups: [[TensorID]] = []

        for (_, tensors) in offsetGroups {
            if tensors.count > 1 {
                // Verify they don't interfere
                var canShare = true
                for i in 0..<tensors.count {
                    for j in (i + 1)..<tensors.count {
                        if interference.conflicts(tensors[i], tensors[j]) {
                            canShare = false
                            break
                        }
                    }
                    if !canShare { break }
                }

                if canShare {
                    sharingGroups.append(tensors)
                }
            }
        }

        return sharingGroups
    }

    // MARK: - Utilities

    /// Aligns a value to the given alignment.
    private func align(_ value: Int, to alignment: Int) -> Int {
        guard alignment > 0 else { return value }
        return (value + alignment - 1) / alignment * alignment
    }
}
