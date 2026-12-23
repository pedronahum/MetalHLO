// IntegratedExecutor.swift
// MetalHLOCore
//
// Executor for running compiled executables with unified buffer management.

import Foundation
@preconcurrency import Metal

// MARK: - Integrated Executor

/// Executes compiled executables with zero-allocation runtime.
///
/// The executor uses a single pre-allocated unified buffer for all intermediate
/// tensors, eliminating per-inference memory allocation overhead.
///
/// Example:
/// ```swift
/// let compiler = MetalHLOCompiler(device: device)
/// let executable = try compiler.compile(mlir)
/// let executor = IntegratedExecutor(device: device, executable: executable)
///
/// let outputs = try executor.execute(inputs: ["x": inputBuffer])
/// ```
public final class IntegratedExecutor: @unchecked Sendable {

    // MARK: - Properties

    /// Metal device.
    public let device: MTLDevice

    /// Command queue for execution.
    private let commandQueue: MTLCommandQueue

    /// The compiled executable.
    public let executable: CompiledExecutable

    /// Pre-allocated unified buffer for all intermediates.
    /// `var` (not `let`) because the METALHLO_DEBUG_NO_BUFFER_REUSE
    /// diagnostic mode swaps a fresh allocation in at the start of every
    /// execute() to test whether cross-call buffer reuse is what's
    /// causing #18 BERT cross-call NaN.
    private var unifiedBuffer: MTLBuffer

    /// Constant buffers (created once).
    private var constantBuffers: [String: MTLBuffer]

    /// Pre-resolved op plans in execution order. `executable.bindings[opID]`
    /// walks the StableHLO view chain and does multiple dictionary lookups
    /// per binding; that all resolves to a static answer (the offsets and
    /// constant buffers are fixed by the memory planner). Caching as a flat
    /// array indexed by execution position lets the hot loop skip both the
    /// view-chain walk *and* the `Dictionary` hashing per op.
    private let resolvedPlanOrdered: [ResolvedOpPlan]

    /// Op indices (into resolvedPlanOrdered) that need an explicit
    /// `encoder.memoryBarrier(scope: .buffers)` BEFORE them. Computed
    /// at init time from the unified-buffer access ranges of each op;
    /// covers the producer→consumer / WAW edges that Metal would
    /// otherwise auto-barrier via its hazard tracker. Pre-set so the
    /// hot loop only does a `Set.contains(i)` lookup per op.
    private let barrierBeforeOp: Set<Int>

    /// MTLResidencySet holding the unified buffer + constants so the GPU
    /// driver doesn't redo residency tracking on every dispatch (MLX
    /// device.cpp:274-276 pattern). Per-execute inputs / outputs get added
    /// transiently. nil if METALHLO_EXPLICIT_BARRIERS is off (default).
    /// Type-erased as `Any?` because MTLResidencySet is macOS 15+ — the
    /// downcast `as? MTLResidencySet` is `#available`-gated at every use.
    private var residencySet: Any?

    /// Hardware event used to order pipelined command-buffer chunks when
    /// `unifiedBuffer` uses `.hazardTrackingModeUntracked` (Metal does not
    /// auto-synchronize untracked buffers across command buffers).
    private let chunkSyncEvent: MTLEvent?

    /// Monotonically increasing signal value for `chunkSyncEvent` (guarded by `executeLock`).
    private var chunkEventValue: UInt64 = 0

    /// True when explicit barriers + residency set + unretained command buffers
    /// are enabled (default ON; opt out with METALHLO_EXPLICIT_BARRIERS=0, or
    /// disabled under METALHLO_PROFILE_PER_OP=1).
    private let useDispatchOpts: Bool

    /// Direct-output entries (computed outputs written straight into their
    /// returned per-execute MTLBuffer instead of unifiedBuffer + memcpy).
    private let directOutputEntries: [(name: String, byteSize: Int)]

    /// Maps direct output tensor ID -> index into `directOutputEntries`.
    private let directOutputSlotMap: [String: Int]

    /// Device-scoped exact-size MTLBuffer recycling cache.
    private let bufferCache: MetalBufferCache

    /// Cached env-flag: zero-copy fresh output buffers per execute() (default ON).
    private let zeroCopyOutputs: Bool

    /// Cached env-flag: always zero full unified slab (diagnostic escape hatch).
    private let alwaysZeroSlab: Bool

    /// Cached env-flags (avoid per-execute ProcessInfo.processInfo.environment dictionary copies).
    private let freshUnified: Bool
    private let perOpBarrier: Bool
    private let debugDispatch: Bool
    private let profilePerOp: Bool
    private let profilePerOpMinOps: Int
    private let pipelineChunk: Int
    private let dumpDispatchSummary: Bool
    private let profileGPU: Bool

    /// Precomputed input order & expected byte sizes for flat-array execution.
    private let inputOrder: [String]
    private let inputExpectedByteSizes: [Int]
    private let inputSlotMap: [String: Int]

    /// Precomputed output direct-slot mapping aligned with `executable.outputOrder`.
    /// When `allOutputsDirectAndUnique` is true, `directOutputBuffers[outputDirectSlots[i]!]`
    /// is guaranteed to be a freshly allocated, exclusively-owned MTLBuffer for output `i`.
    private let outputDirectSlots: [Int?]
    private let allOutputsDirectAndUnique: Bool

    // NOTE: an MTLIndirectCommandBuffer migration was attempted here. It
    // *does* run the full program from a single `executeCommandsInBuffer`
    // call (one driver dispatch instead of 12k+ setBuffer + setBytes +
    // dispatch calls per step) but MTLIndirectCommandType for compute is
    // only `.concurrentDispatch` — the parent .serial encoder doesn't
    // serialise commands *inside* an ICB, and the Metal driver can't see
    // our sub-buffer hazards because every intermediate tensor lives at a
    // distinct offset inside a single unifiedBuffer it tracks as one
    // resource. Result: scatter-then-read pairs race and we get NaN
    // (verified on a 3-op chain `a @ b + c`). Revisiting this needs a
    // dependency-aware chunking pass that inserts explicit
    // `executeCommandsInBuffer`+`memoryBarrier` pairs between independent
    // chunks; not worth the code right now since the cached binding plan
    // already gets us to ~190 ms / step.

    /// Pre-resolved binding for a single kernel argument slot. Keeps the
    /// per-op encode loop branch-light and avoids per-call dictionary work.
    fileprivate enum ResolvedBinding {
        /// `setBytes` of a 32-bit scalar (compile-time constant).
        case scalar(value: UInt32, index: Int)
        /// `setBuffer(unifiedBuffer, offset:)` — offset is precomputed.
        case unified(offset: Int, index: Int)
        /// `setBuffer(constantBuffer, offset:)` — constant buffer is fixed at
        /// init time.
        case constant(buffer: MTLBuffer, offset: Int, index: Int)
        /// `setBuffer(inputs[name], offset:)` — resolved to `inputSlot` when
        /// `name` is in `executable.inputOrder` so the flat-array fast path
        /// indexes directly into `[MTLBuffer]` with zero dictionary lookups.
        case input(name: String, extraOffset: Int, index: Int)
        case inputSlot(slot: Int, name: String, extraOffset: Int, index: Int)
        /// `setBuffer(directOutputs[slot], offset:)` — writes or reads a
        /// per-execute direct output buffer with zero slab memcpy.
        case directOutput(slot: Int, extraOffset: Int, index: Int)
    }

    /// A byte range inside the unified buffer this op reads or writes.
    /// Used at init time to compute the producer→consumer barrier set so
    /// the executor can run with `hazardTrackingModeUntracked` on the
    /// unified buffer (MLX pattern).
    fileprivate struct UnifiedRange {
        let lo: Int       // start byte
        let hi: Int       // end byte (exclusive)
        let isWrite: Bool // true for write, false for read
    }

    /// Direct-output access entry for barrier analysis.
    fileprivate struct DirectAccess {
        let slot: Int
        let isWrite: Bool
    }

    /// Per-op cached dispatch + bindings. Reading the three executable
    /// dictionaries (pipelines / dispatches / bindings) on every op is what
    /// the encode loop used to spend most of its time on.
    fileprivate struct ResolvedOpPlan {
        let pipeline: MTLComputePipelineState
        let dispatch: DispatchConfig
        let bindings: [ResolvedBinding]
        /// (threadgroupMemorySize, bufferCount) — both zero when the op
        /// doesn't ask for shared memory.
        let sharedMemoryBytes: Int
        let threadgroupBufferCount: Int
        /// Original op ID, kept for diagnostics (`METALHLO_DEBUG_DISPATCH`).
        let opID: OpID
        /// Byte ranges this op reads / writes inside the unified buffer.
        /// Drives the explicit-barrier insertion when hazard tracking is
        /// off; ignored otherwise.
        let unifiedRanges: [UnifiedRange]
        /// Direct output slots this op reads / writes.
        let directAccesses: [DirectAccess]
    }

    /// Configuration.
    public let config: Config

    /// Execution statistics.
    public private(set) var statistics: ExecutionStatistics

    /// Output buffer pool for reuse (optional).
    private var outputBufferPool: OutputBufferPool?

    // MARK: - Configuration

    public struct Config: Sendable {
        /// Whether to profile kernel execution times.
        public var enableProfiling: Bool

        /// Whether to wait for completion synchronously.
        public var synchronous: Bool

        /// Whether to validate inputs before execution.
        public var validateInputs: Bool

        /// Label for command buffers (for debugging).
        public var debugLabel: String?

        /// Whether to pool output buffers for reuse across executions.
        public var enableOutputPooling: Bool

        /// Number of output buffers to pre-allocate per output (when pooling enabled).
        public var outputPoolSize: Int

        public init(
            enableProfiling: Bool = false,
            synchronous: Bool = true,
            validateInputs: Bool = true,
            debugLabel: String? = nil,
            enableOutputPooling: Bool = true,
            outputPoolSize: Int = 3
        ) {
            self.enableProfiling = enableProfiling
            self.synchronous = synchronous
            self.validateInputs = validateInputs
            self.debugLabel = debugLabel
            self.enableOutputPooling = enableOutputPooling
            self.outputPoolSize = outputPoolSize
        }

        public static let `default` = Config()

        public static let profiling = Config(enableProfiling: true)

        public static let async = Config(synchronous: false)

        public static let noPooling = Config(enableOutputPooling: false)
    }

    // MARK: - Initialization

    /// Creates an executor for a compiled executable.
    /// - Parameters:
    ///   - device: The Metal device.
    ///   - commandQueue: Optional shared `MTLCommandQueue`. When omitted, a new
    ///     queue is created on `device`.
    ///   - executable: The compiled executable.
    ///   - config: Execution configuration.
    /// - Throws: `IntegratedExecutorError.commandQueueCreationFailed` or `IntegratedExecutorError.bufferAllocationFailed`
    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue? = nil,
        executable: CompiledExecutable,
        config: Config = .default
    ) throws {
        self.device = device

        if let sharedQueue = commandQueue {
            self.commandQueue = sharedQueue
        } else {
            guard let createdQueue = device.makeCommandQueue() else {
                throw IntegratedExecutorError.commandQueueCreationFailed
            }
            self.commandQueue = createdQueue
        }

        self.executable = executable
        self.config = config
        self.statistics = ExecutionStatistics()
        self.constantBuffers = executable.constantBuffers
        self.bufferCache = MetalBufferCache.shared(for: device)

        // Pre-allocate unified buffer for ALL intermediate tensors.
        // METALHLO_EXPLICIT_BARRIERS=1 opts into the MLX pattern:
        // `hazardTrackingModeUntracked` on the unified buffer plus
        // explicit `encoder.memoryBarrier(scope: .buffers)` emitted only
        // at producer→consumer / WAW edges (see computeBarrierEdges).
        // Without that flag we keep Metal's auto-hazard-tracking — safe
        // default for any code path that still aliases unified offsets
        // in ways the static analysis cannot see.
        //
        // METALHLO_PROFILE_PER_OP overrides this back to OFF: that mode
        // opens a fresh encoder per op, and `memoryBarrier(scope:.buffers)`
        // only orders WITHIN one encoder. With hazard tracking off, the
        // GPU is free to interleave commands across separate encoders →
        // RAW races. Fall back to the safe path for measurement.
        let bufferSize = max(executable.memoryPlan.totalBytes, 256)
        let env = ProcessInfo.processInfo.environment
        // Default ON: MLX-style untracked unified buffer + MTLResidencySet +
        // unretained command buffers + explicit sub-buffer memoryBarriers.
        // Opt out with METALHLO_EXPLICIT_BARRIERS=0; also disabled under
        // METALHLO_PROFILE_PER_OP=1 (separate encoder per op).
        let profilePerOpFlag = env["METALHLO_PROFILE_PER_OP"] == "1"
        let untrackedHazards =
            env["METALHLO_EXPLICIT_BARRIERS"] != "0" &&
            !profilePerOpFlag
        let zeroCopyOutputs = env["METALHLO_ZEROCOPY_OUTPUTS"] != "0"
        self.zeroCopyOutputs = zeroCopyOutputs
        self.alwaysZeroSlab = env["METALHLO_ALWAYS_ZERO_SLAB"] == "1"
        self.freshUnified = env["METALHLO_FRESH_UNIFIED"] == "1"
        self.perOpBarrier = env["METALHLO_BARRIER_PER_OP"] == "1"
        self.debugDispatch = env["METALHLO_DEBUG_DISPATCH"] != nil
        self.profilePerOp = profilePerOpFlag
        self.profilePerOpMinOps = Int(env["METALHLO_PROFILE_PER_OP_MIN"] ?? "0") ?? 0
        self.pipelineChunk = {
            if let raw = env["METALHLO_PIPELINE_CHUNK"], let n = Int(raw) { return n }
            return 128
        }()
        self.dumpDispatchSummary = env["METALHLO_DUMP_DISPATCH_SUMMARY"] != nil
        self.profileGPU = env["METALHLO_PROFILE_GPU"] == "1"

        let unifiedOpts: MTLResourceOptions = untrackedHazards
            ? [.storageModeShared, .hazardTrackingModeUntracked]
            : [.storageModeShared]
        guard let unifiedBuffer = device.makeBuffer(
            length: bufferSize,
            options: unifiedOpts
        ) else {
            throw IntegratedExecutorError.bufferAllocationFailed(size: bufferSize)
        }
        self.unifiedBuffer = unifiedBuffer

        if let label = config.debugLabel {
            self.unifiedBuffer.label = "\(label)_unified"
        }

        // Only pre-allocate the output buffer pool when pooling is enabled AND
        // zero-copy fresh outputs are disabled (when zeroCopyOutputs is true,
        // the pool is never acquired and pre-allocating 3× output memory is pure waste).
        if config.enableOutputPooling && !zeroCopyOutputs {
            self.outputBufferPool = OutputBufferPool(
                device: device,
                outputSpecs: executable.outputSpecs,
                poolSize: config.outputPoolSize
            )
        }

        // Build direct-output table for outputs excluded from unifiedBuffer.
        var directEntries: [(name: String, byteSize: Int)] = []
        var directSlotMap: [String: Int] = [:]
        for name in executable.outputOrder where executable.memoryPlan.directOutputs.contains(name) {
            if let spec = executable.outputSpecs[name], directSlotMap[name] == nil {
                directSlotMap[name] = directEntries.count
                directEntries.append((name: name, byteSize: spec.byteSize))
            }
        }
        // Fallback for executables constructed without outputOrder populated
        for (name, spec) in executable.outputSpecs.sorted(by: { $0.key < $1.key })
            where executable.memoryPlan.directOutputs.contains(name) && directSlotMap[name] == nil {
            directSlotMap[name] = directEntries.count
            directEntries.append((name: name, byteSize: spec.byteSize))
        }
        self.directOutputEntries = directEntries
        self.directOutputSlotMap = directSlotMap

        // Precompute flat input slot mapping and expected byte sizes.
        let inOrder = executable.inputOrder
        var inSlotMap: [String: Int] = [:]
        inSlotMap.reserveCapacity(inOrder.count)
        var inSizes: [Int] = []
        inSizes.reserveCapacity(inOrder.count)
        for (i, name) in inOrder.enumerated() {
            inSlotMap[name] = i
            inSizes.append(executable.inputSpecs[name]?.byteSize ?? 0)
        }
        self.inputOrder = inOrder
        self.inputSlotMap = inSlotMap
        self.inputExpectedByteSizes = inSizes

        // Precompute direct-output slot alignment with `executable.outputOrder`.
        // `allOutputsDirectAndUnique` is true when every returned output maps to
        // a distinct direct output slot (not constant, not input passthrough, not aliased).
        let outOrder = executable.outputOrder
        var outDirectSlots: [Int?] = []
        outDirectSlots.reserveCapacity(outOrder.count)
        var seenDirectSlots = Set<Int>()
        var allDirectUnique = !outOrder.isEmpty
        for name in outOrder {
            if let slot = directSlotMap[name],
               executable.constantBuffers[name] == nil,
               inSlotMap[name] == nil,
               !seenDirectSlots.contains(slot) {
                outDirectSlots.append(slot)
                seenDirectSlots.insert(slot)
            } else {
                outDirectSlots.append(nil)
                allDirectUnique = false
            }
        }
        self.outputDirectSlots = outDirectSlots
        self.allOutputsDirectAndUnique = allDirectUnique

        // Build the per-op resolved plan once. Walk every binding through
        // the view chain + memory plan now so the encode hot path skips
        // those lookups entirely.
        var planArr: [ResolvedOpPlan] = []
        planArr.reserveCapacity(executable.executionOrder.count)
        let memoryPlan = executable.memoryPlan
        let constants = executable.constantBuffers
        for opID in executable.executionOrder {
            guard let pipeline = executable.pipelines[opID],
                  let dispatch = executable.dispatches[opID],
                  let bindings = executable.bindings[opID] else { continue }
            var resolved: [ResolvedBinding] = []
            resolved.reserveCapacity(bindings.count)
            var ranges: [UnifiedRange] = []
            var directAccs: [DirectAccess] = []
            for binding in bindings {
                // Record unified-buffer access ranges so the barrier-edge
                // computation below can spot RAW/WAR/WAW overlaps.
                func recordUnifiedRange(_ offset: Int) {
                    let size = binding.size > 0 ? binding.size : 1
                    let isWrite = (binding.access == .write || binding.access == .readWrite)
                    let isRead = (binding.access == .read || binding.access == .readWrite)
                    if isWrite {
                        ranges.append(UnifiedRange(lo: offset, hi: offset + size, isWrite: true))
                    }
                    if isRead {
                        ranges.append(UnifiedRange(lo: offset, hi: offset + size, isWrite: false))
                    }
                }
                func recordDirectAccess(_ slot: Int) {
                    let isWrite = (binding.access == .write || binding.access == .readWrite)
                    let isRead = (binding.access == .read || binding.access == .readWrite)
                    if isWrite { directAccs.append(DirectAccess(slot: slot, isWrite: true)) }
                    if isRead { directAccs.append(DirectAccess(slot: slot, isWrite: false)) }
                }
                switch binding.source {
                case .scalar(let value):
                    resolved.append(.scalar(value: value, index: binding.index))
                case .unified(let offset):
                    let finalOff = offset + binding.offset
                    resolved.append(.unified(offset: finalOff, index: binding.index))
                    recordUnifiedRange(finalOff)
                case .constant(let id):
                    guard let buf = constants[id] else { continue }
                    resolved.append(.constant(buffer: buf, offset: binding.offset, index: binding.index))
                case .input(let name):
                    let (baseName, viewOffset) = executable.resolveViewChain(name)
                    if let slot = directSlotMap[baseName] {
                        resolved.append(.directOutput(slot: slot, extraOffset: binding.offset + viewOffset, index: binding.index))
                        recordDirectAccess(slot)
                    } else if let inSlot = inSlotMap[baseName] {
                        resolved.append(.inputSlot(slot: inSlot, name: baseName, extraOffset: binding.offset + viewOffset, index: binding.index))
                    } else {
                        resolved.append(.input(name: baseName, extraOffset: binding.offset + viewOffset, index: binding.index))
                    }
                case .output(let name):
                    let (baseName, viewOffset) = executable.resolveViewChain(name)
                    if let slot = directSlotMap[baseName] {
                        resolved.append(.directOutput(slot: slot, extraOffset: binding.offset + viewOffset, index: binding.index))
                        recordDirectAccess(slot)
                    } else if let off = memoryPlan.tensorOffsets[baseName] {
                        let finalOff = off + binding.offset + viewOffset
                        resolved.append(.unified(offset: finalOff, index: binding.index))
                        recordUnifiedRange(finalOff)
                    } else if let off = memoryPlan.tensorOffsets[name] {
                        let finalOff = off + binding.offset
                        resolved.append(.unified(offset: finalOff, index: binding.index))
                        recordUnifiedRange(finalOff)
                    } else if let inSlot = inSlotMap[name] {
                        resolved.append(.inputSlot(slot: inSlot, name: name, extraOffset: binding.offset, index: binding.index))
                    } else {
                        // Direct output without a plan entry — fall back to
                        // the input slot the caller will provide.
                        resolved.append(.input(name: name, extraOffset: binding.offset, index: binding.index))
                    }
                case .threadgroup:
                    continue  // never bound as a buffer
                }
            }
            planArr.append(ResolvedOpPlan(
                pipeline: pipeline,
                dispatch: dispatch,
                bindings: resolved,
                sharedMemoryBytes: executable.sharedMemorySizes[opID] ?? 0,
                threadgroupBufferCount: executable.threadgroupBufferCounts[opID] ?? 1,
                opID: opID,
                unifiedRanges: ranges,
                directAccesses: directAccs
            ))
        }
        self.resolvedPlanOrdered = planArr
        self.barrierBeforeOp = Self.computeBarrierEdges(plan: planArr)
        self.useDispatchOpts = untrackedHazards
        self.chunkSyncEvent = untrackedHazards ? device.makeEvent() : nil

        // MLX-style residency set holding the unified buffer + all constant
        // buffers. The Metal driver stops re-validating residency of these
        // (large, long-lived) buffers on every dispatch. Per-execute input
        // and output buffers are not added — they change every call and
        // residency-set churn would defeat the purpose.
        if untrackedHazards, #available(macOS 15, *) {
            let desc = MTLResidencySetDescriptor()
            desc.label = "metalhlo_executor"
            desc.initialCapacity = 1 + self.constantBuffers.count
            if let rs = try? device.makeResidencySet(descriptor: desc) {
                rs.addAllocation(unifiedBuffer)
                for (_, buf) in self.constantBuffers {
                    rs.addAllocation(buf)
                }
                rs.commit()
                rs.requestResidency()
                self.residencySet = rs
            }
        }

        if env["METALHLO_DEBUG_BARRIERS"] != nil {
            FileHandle.standardError.write(
                "[barriers] \(self.barrierBeforeOp.count) / \(planArr.count) ops need explicit barriers\n"
                    .data(using: .utf8)!)
        }
    }

    deinit {
        if #available(macOS 15, *), let rs = residencySet as? MTLResidencySet {
            rs.endResidency()
        }
    }

    /// Compute the set of op indices that need an explicit
    /// `memoryBarrier(scope: .buffers)` BEFORE them. Conservative
    /// producer→consumer / WAR / WAW detection: an op needs a barrier
    /// if any of its unified-buffer byte ranges overlap with the ranges
    /// of any prior op since the last barrier, with a hazardous
    /// access pattern (RAW / WAR / WAW).
    ///
    /// We compute this once at init time so the encode hot loop just
    /// does a `Set.contains(i)` lookup. The barrier set is a SUPERSET
    /// of strictly necessary edges (we conservatively bucket all
    /// pending accesses together and reset on barrier rather than
    /// tracking per-byte) which is the same trade Metal's own hazard
    /// tracker makes — and is correct.
    private static func computeBarrierEdges(plan: [ResolvedOpPlan]) -> Set<Int> {
        var result = Set<Int>()
        var pendingWrites: [UnifiedRange] = []
        var pendingReads: [UnifiedRange] = []
        var pendingDirectWrites = Set<Int>()
        var pendingDirectReads = Set<Int>()

        @inline(__always) func overlaps(_ a: UnifiedRange, _ b: UnifiedRange) -> Bool {
            return a.lo < b.hi && b.lo < a.hi
        }

        for (i, op) in plan.enumerated() {
            var conflict = false
            for r in op.unifiedRanges {
                if r.isWrite {
                    // WAW or WAR
                    for w in pendingWrites where overlaps(r, w) { conflict = true; break }
                    if conflict { break }
                    for rr in pendingReads where overlaps(r, rr) { conflict = true; break }
                } else {
                    // RAW
                    for w in pendingWrites where overlaps(r, w) { conflict = true; break }
                }
                if conflict { break }
            }
            if !conflict {
                for d in op.directAccesses {
                    if d.isWrite {
                        if pendingDirectWrites.contains(d.slot) || pendingDirectReads.contains(d.slot) {
                            conflict = true
                            break
                        }
                    } else {
                        if pendingDirectWrites.contains(d.slot) {
                            conflict = true
                            break
                        }
                    }
                }
            }
            if conflict {
                result.insert(i)
                pendingWrites.removeAll(keepingCapacity: true)
                pendingReads.removeAll(keepingCapacity: true)
                pendingDirectWrites.removeAll(keepingCapacity: true)
                pendingDirectReads.removeAll(keepingCapacity: true)
            }
            // Record this op's accesses as pending for subsequent ops.
            for r in op.unifiedRanges {
                if r.isWrite {
                    pendingWrites.append(r)
                } else {
                    pendingReads.append(r)
                }
            }
            for d in op.directAccesses {
                if d.isWrite {
                    pendingDirectWrites.insert(d.slot)
                } else {
                    pendingDirectReads.insert(d.slot)
                }
            }
        }
        return result
    }

    // MARK: - Execution

    /// Executes the compiled executable with the given inputs.
    ///
    /// - Parameter inputs: Dictionary mapping input names to Metal buffers.
    /// - Returns: Execution result with output buffers.
    /// - Throws: `ExecutorError` if execution fails.
    public func execute(inputs: [String: MTLBuffer]) throws -> ExecutionResult {
        // Wrap the whole body in an autoreleasepool. MTLCommandBuffer (and the
        // resources it retains — pipeline state, buffer bindings, including the
        // *previous* unifiedBuffer that we replaced earlier this call) is an
        // NSObject and only gets released when its autorelease pool drains.
        // Without an explicit pool here, every execute() leaves the just-used
        // command buffer plus its unifiedBuffer retention alive until the next
        // top-level runloop turn — which never comes when JAX is calling us in
        // a tight Python loop. Measured at full nanoGPT scale: ~2.64 GB leak
        // per step until OOM at ~step 14 in a 51 GB machine.
        // One call at a time per executor: every call zeroes and fills the same
        // unifiedBuffer slab, so concurrent calls on one executable would
        // overwrite each other's intermediates. Different executables (each
        // with its own executor and slab) still run concurrently.
        executeLock.lock()
        defer { executeLock.unlock() }
        return try autoreleasepool {
            try executeImpl(inputs: inputs)
        }
    }

    private let executeLock = NSLock()

    /// Result of flat-array execution aligned with `executable.outputOrder`.
    public struct ArrayExecutionResult: @unchecked Sendable {
        /// Output buffers aligned with `executable.outputOrder` (nil when an
        /// output is a constant or passthrough resolved by the caller).
        public let outputs: [MTLBuffer?]
        /// True when every non-nil entry in `outputs` is a freshly allocated,
        /// exclusively-owned buffer safe to recycle into `MetalBufferCache`.
        public let allOutputsExclusivelyOwned: Bool
        /// Total execution time in milliseconds.
        public let executionTimeMs: Double
        /// GPU execution time in milliseconds.
        public let gpuTimeMs: Double
    }

    /// Flat-array fast path: executes with inputs ordered by `executable.inputOrder`,
    /// avoiding per-call `[String: MTLBuffer]` input and output dictionary creation.
    public func execute(inputBuffers: [MTLBuffer]) throws -> ArrayExecutionResult {
        executeLock.lock()
        defer { executeLock.unlock() }
        return try autoreleasepool {
            try executeArrayImpl(inputBuffers: inputBuffers)
        }
    }

    private func executeArrayImpl(inputBuffers: [MTLBuffer]) throws -> ArrayExecutionResult {
        let startTime = DispatchTime.now()

        // Validate inputs by flat index (zero dictionary lookups)
        if config.validateInputs {
            let expectedCount = inputExpectedByteSizes.count
            if inputBuffers.count < expectedCount {
                throw CompiledExecutableError.missingInput(inputOrder[inputBuffers.count])
            }
            for i in 0..<expectedCount {
                let expected = inputExpectedByteSizes[i]
                let actual = inputBuffers[i].length
                if actual < expected {
                    throw CompiledExecutableError.inputTooSmall(
                        name: inputOrder[i],
                        expected: expected,
                        actual: actual
                    )
                }
            }
        }

        let (directOutputBuffers, gpuTimeMs) = try dispatchAndWait(
            startTime: startTime,
            resolveInputSlot: { slot, name in
                if slot < inputBuffers.count { return inputBuffers[slot] }
                throw IntegratedExecutorError.missingInput(name)
            },
            resolveInputName: { name in
                if let slot = inputSlotMap[name], slot < inputBuffers.count {
                    return inputBuffers[slot]
                }
                throw IntegratedExecutorError.missingInput(name)
            }
        )

        // Ultra-fast path: every output in `outputOrder` is a unique direct
        // output freshly acquired from `bufferCache` (zero dictionaries, zero copies).
        if allOutputsDirectAndUnique {
            var ordered: [MTLBuffer?] = []
            ordered.reserveCapacity(outputDirectSlots.count)
            for slot in outputDirectSlots {
                ordered.append(directOutputBuffers[slot!])
            }
            let executionTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000
            statistics.executionCount += 1
            statistics.totalExecutionTimeMs += executionTimeMs
            statistics.lastExecutionTimeMs = executionTimeMs
            return ArrayExecutionResult(
                outputs: ordered,
                allOutputsExclusivelyOwned: zeroCopyOutputs,
                executionTimeMs: executionTimeMs,
                gpuTimeMs: gpuTimeMs
            )
        }

        // General path: materialize mixed direct / slab / view / passthrough outputs.
        var inputDict: [String: MTLBuffer] = [:]
        inputDict.reserveCapacity(inputOrder.count)
        for (i, name) in inputOrder.enumerated() where i < inputBuffers.count {
            inputDict[name] = inputBuffers[i]
        }
        let dictOutputs = try extractOutputs(inputs: inputDict, directOutputBuffers: directOutputBuffers)
        var ordered: [MTLBuffer?] = []
        ordered.reserveCapacity(executable.outputOrder.count)
        for name in executable.outputOrder {
            ordered.append(dictOutputs[name])
        }
        let executionTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000
        statistics.executionCount += 1
        statistics.totalExecutionTimeMs += executionTimeMs
        statistics.lastExecutionTimeMs = executionTimeMs
        return ArrayExecutionResult(
            outputs: ordered,
            allOutputsExclusivelyOwned: false,
            executionTimeMs: executionTimeMs,
            gpuTimeMs: gpuTimeMs
        )
    }

    private func executeImpl(inputs: [String: MTLBuffer]) throws -> ExecutionResult {
        let startTime = DispatchTime.now()

        // Validate inputs
        if config.validateInputs {
            try executable.validateInputs(inputs)
        }

        let (directOutputBuffers, gpuTimeMs) = try dispatchAndWait(
            startTime: startTime,
            resolveInputSlot: { _, name in
                guard let buf = inputs[name] else {
                    throw IntegratedExecutorError.missingInput(name)
                }
                return buf
            },
            resolveInputName: { name in
                guard let buf = inputs[name] else {
                    throw IntegratedExecutorError.missingInput(name)
                }
                return buf
            }
        )

        // Extract outputs (direct outputs are returned with zero memcpy)
        let outputs = try extractOutputs(inputs: inputs, directOutputBuffers: directOutputBuffers)

        let executionTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000

        // Update statistics
        statistics.executionCount += 1
        statistics.totalExecutionTimeMs += executionTimeMs
        statistics.lastExecutionTimeMs = executionTimeMs

        return ExecutionResult(
            outputs: outputs,
            executionTimeMs: executionTimeMs,
            gpuTimeMs: gpuTimeMs,
            kernelTimings: nil
        )
    }

    private func dispatchAndWait(
        startTime: DispatchTime,
        resolveInputSlot: (Int, String) throws -> MTLBuffer,
        resolveInputName: (String) throws -> MTLBuffer
    ) throws -> (directOutputBuffers: [MTLBuffer], gpuTimeMs: Double) {
        if freshUnified {
            let bufferSize = unifiedBuffer.length
            let opts: MTLResourceOptions = useDispatchOpts
                ? [.storageModeShared, .hazardTrackingModeUntracked]
                : [.storageModeShared]
            if let fresh = device.makeBuffer(length: bufferSize, options: opts) {
                fresh.label = unifiedBuffer.label
                unifiedBuffer = fresh
            }
        }
        // Only zero the specific unified-buffer ranges that require zero-init
        // (f32 atomic add-scatter). Skipping the full-slab memset saves
        // 0.3–1.1 ms per execute() and avoids dirtying CPU caches before GPU writes.
        if alwaysZeroSlab {
            memset(unifiedBuffer.contents(), 0, unifiedBuffer.length)
        } else if !executable.memoryPlan.zeroInitRanges.isEmpty {
            let base = unifiedBuffer.contents()
            for r in executable.memoryPlan.zeroInitRanges {
                memset(base.advanced(by: r.offset), 0, r.length)
            }
        }

        // Allocate per-execute direct output buffers so kernels write straight
        // into caller-owned buffers with zero extractOutputs() memcpy.
        // Kept alive in this local array past waitUntilCompleted() so unretained
        // command buffers always see valid allocations.
        let directOutputBuffers = try allocateDirectOutputBuffers()

        // Fast path for zero-op graphs (e.g. pure reshape-as-view / passthrough /
        // constant return): no GPU work exists, so skip creating, committing, and
        // waiting on an empty MTLCommandBuffer (~0.15 ms saved).
        if resolvedPlanOrdered.isEmpty {
            return (directOutputBuffers, 0.0)
        }

        func makeConfiguredCommandBuffer() throws -> MTLCommandBuffer {
            let made: MTLCommandBuffer?
            if useDispatchOpts {
                let cbDesc = MTLCommandBufferDescriptor()
                cbDesc.retainedReferences = false
                made = commandQueue.makeCommandBuffer(descriptor: cbDesc)
            } else {
                made = commandQueue.makeCommandBuffer()
            }
            guard let cb = made else { throw IntegratedExecutorError.commandBufferCreationFailed }
            if #available(macOS 15, *), let rs = residencySet as? MTLResidencySet {
                cb.useResidencySet(rs)
            }
            if let label = config.debugLabel { cb.label = label }
            return cb
        }

        var commandBuffer = try makeConfiguredCommandBuffer()

        guard let firstEncoder = commandBuffer.makeComputeCommandEncoder() else {
            throw IntegratedExecutorError.encoderCreationFailed
        }
        var encoder = firstEncoder
        if let label = config.debugLabel {
            encoder.label = label
        }

        let perOpBarrier = self.perOpBarrier
        let useExplicitBarriers = useDispatchOpts
        let barrierSet = barrierBeforeOp
        let debugDispatch = self.debugDispatch
        let unified = unifiedBuffer
        let plan = resolvedPlanOrdered
        let lastIdx = plan.count - 1
        var lastPipeline: MTLComputePipelineState? = nil

        let profilePerOp = self.profilePerOp
        let opsPerChunk = 1024
        var perOpSampleBuffers: [MTLCounterSampleBuffer] = []
        if profilePerOp && plan.count > 0,
           device.supportsCounterSampling(.atStageBoundary),
           let tsSet = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) {
            let numChunks = (plan.count + opsPerChunk - 1) / opsPerChunk
            for chunk in 0..<numChunks {
                let opsInChunk = min(opsPerChunk, plan.count - chunk * opsPerChunk)
                let desc = MTLCounterSampleBufferDescriptor()
                desc.counterSet = tsSet
                desc.label = "metalhlo-per-op-timestamps-\(chunk)"
                desc.storageMode = .shared
                desc.sampleCount = opsInChunk * 2
                if let buf = try? device.makeCounterSampleBuffer(descriptor: desc) {
                    perOpSampleBuffers.append(buf)
                } else {
                    perOpSampleBuffers.removeAll()
                    break
                }
            }
        }
        let perOpProfilingActive = !perOpSampleBuffers.isEmpty
        if perOpProfilingActive {
            encoder.endEncoding()
        }

        let pipelineChunk = perOpProfilingActive ? 0 : self.pipelineChunk
        let pipelined = pipelineChunk > 0 && plan.count > pipelineChunk

        func encodeOneOp(_ i: Int, into opEncoder: MTLComputeCommandEncoder,
                         _ lastPipeline: inout MTLComputePipelineState?) throws {
            if useExplicitBarriers && !perOpProfilingActive && barrierSet.contains(i) {
                opEncoder.memoryBarrier(scope: .buffers)
            }
            let opPlan = plan[i]
            if opPlan.pipeline !== lastPipeline {
                opEncoder.setComputePipelineState(opPlan.pipeline)
                lastPipeline = opPlan.pipeline
            }
            for binding in opPlan.bindings {
                switch binding {
                case .scalar(let value, let index):
                    var v = value
                    opEncoder.setBytes(&v, length: MemoryLayout<UInt32>.size, index: index)
                case .unified(let offset, let index):
                    opEncoder.setBuffer(unified, offset: offset, index: index)
                case .constant(let buffer, let offset, let index):
                    opEncoder.setBuffer(buffer, offset: offset, index: index)
                case .inputSlot(let slot, let name, let extraOffset, let index):
                    let inputBuffer = try resolveInputSlot(slot, name)
                    opEncoder.setBuffer(inputBuffer, offset: extraOffset, index: index)
                case .input(let name, let extraOffset, let index):
                    let inputBuffer = try resolveInputName(name)
                    opEncoder.setBuffer(inputBuffer, offset: extraOffset, index: index)
                case .directOutput(let slot, let extraOffset, let index):
                    opEncoder.setBuffer(directOutputBuffers[slot], offset: extraOffset, index: index)
                }
            }
            if opPlan.sharedMemoryBytes > 0 {
                if opPlan.threadgroupBufferCount == 2 {
                    let tileSize = opPlan.sharedMemoryBytes / 2
                    opEncoder.setThreadgroupMemoryLength(tileSize, index: 0)
                    opEncoder.setThreadgroupMemoryLength(tileSize, index: 1)
                } else {
                    opEncoder.setThreadgroupMemoryLength(opPlan.sharedMemoryBytes, index: 0)
                }
            }
            let dispatch = opPlan.dispatch
            if dispatch.useNonUniform {
                let totalThreads = MTLSize(
                    width: dispatch.gridSize.width * dispatch.threadgroupSize.width,
                    height: dispatch.gridSize.height * dispatch.threadgroupSize.height,
                    depth: dispatch.gridSize.depth * dispatch.threadgroupSize.depth
                )
                opEncoder.dispatchThreads(totalThreads, threadsPerThreadgroup: dispatch.threadgroupSize)
            } else {
                opEncoder.dispatchThreadgroups(dispatch.gridSize, threadsPerThreadgroup: dispatch.threadgroupSize)
            }
            if debugDispatch {
                FileHandle.standardError.write(
                    "[disp] op=\(opPlan.opID) pipeline=\(opPlan.pipeline.label ?? "<unlabelled>") dispatch=tg(\(dispatch.gridSize.width)x\(dispatch.gridSize.height)x\(dispatch.gridSize.depth)) x \(dispatch.threadgroupSize.width)x\(dispatch.threadgroupSize.height)x\(dispatch.threadgroupSize.depth)\n"
                        .data(using: .utf8)!)
            }
            if perOpBarrier && i < lastIdx {
                opEncoder.memoryBarrier(scope: .buffers)
            }
        }

        var openEncoder: MTLComputeCommandEncoder? = perOpProfilingActive ? nil : encoder
        var lastCommittedChunk: MTLCommandBuffer? = nil
        var finalCompleted = false
        defer {
            openEncoder?.endEncoding()
            if !finalCompleted, let committed = lastCommittedChunk {
                committed.waitUntilCompleted()
            }
        }

        for i in 0..<plan.count {
            if perOpProfilingActive {
                let chunkIdx = i / opsPerChunk
                let localIdx = i % opsPerChunk
                let sb = perOpSampleBuffers[chunkIdx]
                let passDesc = MTLComputePassDescriptor()
                passDesc.dispatchType = .serial
                passDesc.sampleBufferAttachments[0].sampleBuffer = sb
                passDesc.sampleBufferAttachments[0].startOfEncoderSampleIndex = localIdx * 2
                passDesc.sampleBufferAttachments[0].endOfEncoderSampleIndex = localIdx * 2 + 1
                guard let e = commandBuffer.makeComputeCommandEncoder(descriptor: passDesc) else {
                    throw IntegratedExecutorError.encoderCreationFailed
                }
                openEncoder = e
                lastPipeline = nil
                try encodeOneOp(i, into: e, &lastPipeline)
                e.endEncoding()
                openEncoder = nil
                continue
            }

            try encodeOneOp(i, into: encoder, &lastPipeline)

            if pipelined && (i + 1) % pipelineChunk == 0 && (i + 1) < plan.count {
                encoder.endEncoding()
                openEncoder = nil
                if useDispatchOpts, let event = chunkSyncEvent {
                    chunkEventValue += 1
                    commandBuffer.encodeSignalEvent(event, value: chunkEventValue)
                }
                commandBuffer.commit()
                lastCommittedChunk = commandBuffer
                commandBuffer = try makeConfiguredCommandBuffer()
                if useDispatchOpts, let event = chunkSyncEvent {
                    commandBuffer.encodeWaitForEvent(event, value: chunkEventValue)
                }
                guard let nextEncoder = commandBuffer.makeComputeCommandEncoder() else {
                    throw IntegratedExecutorError.encoderCreationFailed
                }
                if let label = config.debugLabel { nextEncoder.label = label }
                encoder = nextEncoder
                openEncoder = nextEncoder
                lastPipeline = nil
            }
        }

        if !perOpProfilingActive {
            encoder.endEncoding()
            openEncoder = nil
        }

        if dumpDispatchSummary {
            var byPipeline: [String: (count: Int, threads: Int)] = [:]
            for opID in executable.executionOrder {
                let pipeline = executable.pipelines[opID]
                let label = pipeline?.label ?? "<unlabelled>"
                let dispatch = executable.dispatches[opID]
                let threads = dispatch.map { Int($0.gridSize.width * $0.gridSize.height * $0.gridSize.depth * $0.threadgroupSize.width * $0.threadgroupSize.height * $0.threadgroupSize.depth) } ?? 0
                let prev = byPipeline[label] ?? (count: 0, threads: 0)
                byPipeline[label] = (count: prev.count + 1, threads: prev.threads + threads)
            }
            let sorted = byPipeline.sorted { $0.value.threads > $1.value.threads }
            FileHandle.standardError.write("[dispatch_summary] \(executable.executionOrder.count) ops in this execute()\n".data(using: .utf8)!)
            for (label, info) in sorted.prefix(20) {
                FileHandle.standardError.write(String(format: "  %-40s  count=%4d  total_threads=%12d\n", label.prefix(40).description, info.count, info.threads).data(using: .utf8)!)
            }
        }

        commandBuffer.commit()

        var gpuTimeMs: Double = 0
        commandBuffer.waitUntilCompleted()
        finalCompleted = true
        if config.synchronous {
            gpuTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000
        }
        if profileGPU {
            let gpuOnly = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1000.0
            FileHandle.standardError.write(String(format: "[gpu_time] ops=%d wall=%.2fms gpu=%.2fms\n",
                executable.executionOrder.count, gpuTimeMs, gpuOnly).data(using: .utf8)!)
        }
        if perOpProfilingActive {
            let minOpsForDump = self.profilePerOpMinOps
            var timestamps: [UInt64] = []
            timestamps.reserveCapacity(plan.count * 2)
            for (chunk, buf) in perOpSampleBuffers.enumerated() {
                let opsInChunk = min(opsPerChunk, plan.count - chunk * opsPerChunk)
                let samples = opsInChunk * 2
                guard let data = try? buf.resolveCounterRange(0..<samples),
                      data.count >= samples * MemoryLayout<UInt64>.size else {
                    timestamps.removeAll()
                    break
                }
                let chunkTs: [UInt64] = data.withUnsafeBytes { raw in
                    Array(raw.bindMemory(to: UInt64.self).prefix(samples))
                }
                timestamps.append(contentsOf: chunkTs)
            }
            if timestamps.count == plan.count * 2, plan.count >= minOpsForDump {
                let firstStart = timestamps.first ?? 0
                let lastEnd = timestamps.last ?? firstStart
                let tickSpan = Double(lastEnd &- firstStart)
                let secSpan = max(commandBuffer.gpuEndTime - commandBuffer.gpuStartTime, 1e-9)
                let secsPerTick: Double = tickSpan > 0 ? secSpan / tickSpan : 0
                var byKind: [String: (count: Int, totalMs: Double)] = [:]
                for i in 0..<plan.count {
                    var label = plan[i].pipeline.label ?? "<unlabelled>"
                    if label.hasPrefix("kernel_matmul") {
                        var m: UInt32 = 0, n: UInt32 = 0, k: UInt32 = 0, b: UInt32 = 1
                        for binding in plan[i].bindings {
                            if case let .scalar(value, index) = binding {
                                switch index {
                                case 3: m = value
                                case 4: n = value
                                case 5: k = value
                                case 6: b = value
                                default: break
                                }
                            }
                        }
                        let d = plan[i].dispatch
                        label = "kernel_matmul|M=\(m) N=\(n) K=\(k) batch=\(b)|tg=\(d.threadgroupSize.width)"
                    }
                    let s = timestamps[i * 2]
                    let e = timestamps[i * 2 + 1]
                    let ms = Double(e &- s) * secsPerTick * 1000.0
                    let prev = byKind[label] ?? (0, 0)
                    byKind[label] = (prev.count + 1, prev.totalMs + ms)
                }
                let sorted = byKind.sorted { $0.value.totalMs > $1.value.totalMs }
                let totalMs = sorted.reduce(0.0) { $0 + $1.value.totalMs }
                let gpuMs = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1000.0
                var out = "[per_op] \(plan.count) ops, summed=\(String(format: "%.2f", totalMs))ms, gpu_wall=\(String(format: "%.2f", gpuMs))ms\n"
                for (label, info) in sorted.prefix(25) {
                    let avgUs = info.totalMs * 1000.0 / Double(info.count)
                    let share = info.totalMs / max(totalMs, 1e-9) * 100
                    let truncatedLabel = String(label.prefix(85))
                    let padded = truncatedLabel.padding(toLength: 85, withPad: " ", startingAt: 0)
                    out += "  \(padded)  n=\(String(format: "%4d", info.count))  total=\(String(format: "%7.2f", info.totalMs))ms  avg=\(String(format: "%7.2f", avgUs))us  share=\(String(format: "%5.1f", share))%\n"
                }
                FileHandle.standardError.write(out.data(using: .utf8)!)
            }
        }
        if let error = commandBuffer.error {
            throw IntegratedExecutorError.executionFailed(error.localizedDescription)
        }
        return (directOutputBuffers, gpuTimeMs)
    }

    /// Executes asynchronously, returning immediately.
    ///
    /// - Parameters:
    ///   - inputs: Dictionary mapping input names to Metal buffers.
    ///   - completion: Called when execution completes.
    public func executeAsync(
        inputs: [String: MTLBuffer],
        completion: @escaping (Result<ExecutionResult, Error>) -> Void
    ) {
        let startTime = DispatchTime.now()

        let directOutputBuffers: [MTLBuffer]
        do {
            if config.validateInputs {
                try executable.validateInputs(inputs)
            }
            if !executable.memoryPlan.zeroInitRanges.isEmpty {
                let base = unifiedBuffer.contents()
                for r in executable.memoryPlan.zeroInitRanges {
                    memset(base.advanced(by: r.offset), 0, r.length)
                }
            }
            directOutputBuffers = try allocateDirectOutputBuffers()
        } catch {
            completion(.failure(error))
            return
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            completion(.failure(IntegratedExecutorError.commandBufferCreationFailed))
            return
        }

        var kernelTimings: [OpID: Double]?
        if config.enableProfiling {
            kernelTimings = [:]
        }

        // Create a single encoder for all operations
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            completion(.failure(IntegratedExecutorError.encoderCreationFailed))
            return
        }

        if let label = config.debugLabel {
            encoder.label = label
        }

        do {
            for (index, opID) in executable.executionOrder.enumerated() {
                try encodeOperationToEncoder(
                    opID,
                    encoder: encoder,
                    inputs: inputs,
                    directOutputBuffers: directOutputBuffers,
                    kernelTimings: &kernelTimings
                )

                // Add memory barrier between operations for data hazard protection
                if index < executable.executionOrder.count - 1 {
                    encoder.memoryBarrier(scope: .buffers)
                }
            }
        } catch {
            encoder.endEncoding()
            completion(.failure(error))
            return
        }

        encoder.endEncoding()

        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard let self = self else { return }

            if let error = buffer.error {
                completion(.failure(IntegratedExecutorError.executionFailed(error.localizedDescription)))
                return
            }

            do {
                let outputs = try self.extractOutputs(inputs: inputs, directOutputBuffers: directOutputBuffers)
                let executionTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000

                self.statistics.executionCount += 1
                self.statistics.totalExecutionTimeMs += executionTimeMs
                self.statistics.lastExecutionTimeMs = executionTimeMs

                let result = ExecutionResult(
                    outputs: outputs,
                    executionTimeMs: executionTimeMs,
                    kernelTimings: kernelTimings
                )

                completion(.success(result))
            } catch {
                completion(.failure(error))
            }
        }

        commandBuffer.commit()
    }

    /// Executes using Swift concurrency (async/await).
    ///
    /// This is the preferred method for modern Swift code. It uses the
    /// underlying async execution and wraps it in Swift's structured concurrency.
    ///
    /// - Parameter inputs: Dictionary mapping input names to Metal buffers.
    /// - Returns: Execution result with output buffers.
    /// - Throws: `IntegratedExecutorError` if execution fails.
    @available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 6.0, *)
    public func execute(inputs: [String: MTLBuffer]) async throws -> ExecutionResult {
        try await withCheckedThrowingContinuation { continuation in
            executeAsync(inputs: inputs) { result in
                switch result {
                case .success(let executionResult):
                    continuation.resume(returning: executionResult)
                case .failure(let error):
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Private Methods

    /// Encodes a single operation to an existing encoder.
    /// This avoids the overhead of creating/ending encoders for each operation.
    private func encodeOperationToEncoder(
        _ opID: OpID,
        encoder: MTLComputeCommandEncoder,
        inputs: [String: MTLBuffer],
        directOutputBuffers: [MTLBuffer] = [],
        kernelTimings: inout [OpID: Double]?
    ) throws {
        guard let pipeline = executable.pipelines[opID] else {
            throw IntegratedExecutorError.missingPipeline(opID)
        }

        guard let dispatch = executable.dispatches[opID] else {
            throw IntegratedExecutorError.missingDispatch(opID)
        }

        guard let bindings = executable.bindings[opID] else {
            throw IntegratedExecutorError.missingBindings(opID)
        }

        // Set pipeline state (Metal driver optimizes consecutive same-pipeline dispatches)
        encoder.setComputePipelineState(pipeline)

        // Debug logging — when METALHLO_DEBUG_DISPATCH is set, log every
        // kernel dispatch with the buffers and offsets it binds plus the
        // grid/threadgroup geometry. Lets us cross-reference an in-flight
        // GPU page fault to the offending dispatch.
        let debugDispatch = ProcessInfo.processInfo.environment["METALHLO_DEBUG_DISPATCH"] != nil

        // Bind all buffers and scalars
        for binding in bindings {
            switch binding.source {
            case .scalar(let value):
                // Use setBytes for scalar uniform values
                var scalarValue = value
                encoder.setBytes(&scalarValue, length: MemoryLayout<UInt32>.size, index: binding.index)
                if debugDispatch {
                    FileHandle.standardError.write(
                        "[disp] op=\(opID) bind[\(binding.index)]=scalar(\(scalarValue))\n"
                            .data(using: .utf8)!)
                }
            default:
                // Use setBuffer for all other sources
                let (buffer, offset) = try resolveBinding(binding, inputs: inputs, directOutputBuffers: directOutputBuffers)
                encoder.setBuffer(buffer, offset: offset, index: binding.index)
                if debugDispatch {
                    let bufLen = buffer.length
                    let bufId = ObjectIdentifier(buffer).hashValue & 0xFFFFFF
                    FileHandle.standardError.write(
                        "[disp] op=\(opID) bind[\(binding.index)]=buf(id=\(String(bufId, radix: 16)),len=\(bufLen),off=\(offset),source=\(binding.source))\n"
                            .data(using: .utf8)!)
                }
            }
        }

        // Set threadgroup memory if needed (for operations like matmul and transpose)
        if let sharedMemSize = executable.sharedMemorySizes[opID], sharedMemSize > 0 {
            let bufferCount = executable.threadgroupBufferCounts[opID] ?? 1
            if bufferCount == 2 {
                // Two buffers (e.g., matmul with tileA and tileB)
                let tileSize = sharedMemSize / 2
                encoder.setThreadgroupMemoryLength(tileSize, index: 0)
                encoder.setThreadgroupMemoryLength(tileSize, index: 1)
            } else {
                // Single buffer (e.g., transpose)
                encoder.setThreadgroupMemoryLength(sharedMemSize, index: 0)
            }
        }

        // Dispatch
        if dispatch.useNonUniform {
            let totalThreads = MTLSize(
                width: dispatch.gridSize.width * dispatch.threadgroupSize.width,
                height: dispatch.gridSize.height * dispatch.threadgroupSize.height,
                depth: dispatch.gridSize.depth * dispatch.threadgroupSize.depth
            )
            if debugDispatch {
                FileHandle.standardError.write(
                    "[disp] op=\(opID) pipeline=\(pipeline.label ?? "<unlabelled>") dispatch=threads(\(totalThreads.width)x\(totalThreads.height)x\(totalThreads.depth)) tg=\(dispatch.threadgroupSize.width)x\(dispatch.threadgroupSize.height)x\(dispatch.threadgroupSize.depth)\n"
                        .data(using: .utf8)!)
            }
            encoder.dispatchThreads(totalThreads, threadsPerThreadgroup: dispatch.threadgroupSize)
        } else {
            if debugDispatch {
                FileHandle.standardError.write(
                    "[disp] op=\(opID) pipeline=\(pipeline.label ?? "<unlabelled>") dispatch=tg(\(dispatch.gridSize.width)x\(dispatch.gridSize.height)x\(dispatch.gridSize.depth)) x \(dispatch.threadgroupSize.width)x\(dispatch.threadgroupSize.height)x\(dispatch.threadgroupSize.depth)\n"
                        .data(using: .utf8)!)
            }
            encoder.dispatchThreadgroups(dispatch.gridSize, threadsPerThreadgroup: dispatch.threadgroupSize)
        }

        // Note: endEncoding() is NOT called here - it's called once after all operations
    }

    /// Resolves a buffer binding to an actual buffer and offset.
    /// Handles view resolution - if a tensor is a view of another tensor,
    /// resolves to the base tensor's memory location with appropriate offset.
    private func resolveBinding(
        _ binding: BufferBinding,
        inputs: [String: MTLBuffer],
        directOutputBuffers: [MTLBuffer] = []
    ) throws -> (MTLBuffer, Int) {
        switch binding.source {
        case .input(let name):
            // Check if this input is actually a view of another tensor
            let (baseTensorID, viewOffset) = executable.resolveViewChain(name)

            if let slot = directOutputSlotMap[baseTensorID], slot < directOutputBuffers.count {
                return (directOutputBuffers[slot], binding.offset + viewOffset)
            }

            // Try to get from inputs first (for direct inputs)
            if let buffer = inputs[baseTensorID] {
                return (buffer, binding.offset + viewOffset)
            }

            // Original input lookup
            guard let buffer = inputs[name] else {
                throw IntegratedExecutorError.missingInput(name)
            }
            return (buffer, binding.offset)

        case .output(let name):
            // Resolve view chain to get base tensor and offset
            let (baseTensorID, viewOffset) = executable.resolveViewChain(name)

            // Direct output buffer (written straight to returned MTLBuffer)
            if let slot = directOutputSlotMap[baseTensorID], slot < directOutputBuffers.count {
                return (directOutputBuffers[slot], binding.offset + viewOffset)
            }

            // Outputs come from the unified buffer
            // First try the base tensor's offset (for views)
            if let outputOffset = executable.memoryPlan.tensorOffsets[baseTensorID] {
                return (unifiedBuffer, outputOffset + binding.offset + viewOffset)
            }

            // Fall back to original name lookup
            if let outputOffset = executable.memoryPlan.tensorOffsets[name] {
                return (unifiedBuffer, outputOffset + binding.offset)
            }

            // If not in memory plan, it's a direct output
            guard let buffer = inputs[name] else {
                // Output will be extracted later from unified buffer
                return (unifiedBuffer, binding.offset)
            }
            return (buffer, binding.offset)

        case .unified(let offset):
            return (unifiedBuffer, offset + binding.offset)

        case .constant(let id):
            guard let buffer = constantBuffers[id] else {
                throw IntegratedExecutorError.missingConstant(id)
            }
            return (buffer, binding.offset)

        case .threadgroup:
            // Threadgroup memory is handled by the encoder, not buffer binding
            throw IntegratedExecutorError.invalidBinding("Threadgroup memory cannot be bound as buffer")

        case .scalar:
            // Scalar bindings are handled separately via setBytes, not resolveBinding
            throw IntegratedExecutorError.invalidBinding("Scalar bindings should use setBytes, not buffer binding")
        }
    }

    /// Allocates per-execute direct output buffers (one per entry in `directOutputEntries`).
    private func allocateDirectOutputBuffers() throws -> [MTLBuffer] {
        guard !directOutputEntries.isEmpty else { return [] }
        var buffers: [MTLBuffer] = []
        buffers.reserveCapacity(directOutputEntries.count)
        let pooled = !zeroCopyOutputs
        for entry in directOutputEntries {
            if pooled, let pool = outputBufferPool, let acquired = pool.acquire(entry.name) {
                buffers.append(acquired)
            } else {
                guard let newBuf = bufferCache.acquire(length: entry.byteSize) else {
                    throw IntegratedExecutorError.bufferAllocationFailed(size: entry.byteSize)
                }
                if let dbg = config.debugLabel { newBuf.label = "\(dbg)_output_\(entry.name)" }
                buffers.append(newBuf)
            }
        }
        return buffers
    }

    /// Extracts output buffers from the unified buffer (or returns direct output
    /// buffers with zero host memcpy).
    /// Handles views - if an output is a view, extracts from the base tensor location.
    private func extractOutputs(
        inputs: [String: MTLBuffer],
        directOutputBuffers: [MTLBuffer] = []
    ) throws -> [String: MTLBuffer] {
        let zeroCopyOutputs = self.zeroCopyOutputs

        // Fast path: every output is a direct output (common for single/multi-output
        // inference graphs) — return them immediately with zero memcpy and zero
        // extra array allocations.
        if directOutputEntries.count == executable.outputSpecs.count && !directOutputEntries.isEmpty {
            var outputs: [String: MTLBuffer] = [:]
            outputs.reserveCapacity(directOutputEntries.count)
            for (i, entry) in directOutputEntries.enumerated() {
                outputs[entry.name] = directOutputBuffers[i]
            }
            return outputs
        }

        // Resolve each output to a direct buffer, a copy source (slab or
        // direct-output view), or an in-place input passthrough.
        enum OutputPlan {
            case copy(srcOffset: Int, size: Int, label: String)
            case copyFromBuffer(buffer: MTLBuffer, srcOffset: Int, size: Int, label: String)
            case passthrough(MTLBuffer)
        }
        let entries = Array(executable.outputSpecs)
        var plans: [OutputPlan?] = Array(repeating: nil, count: entries.count)
        for (i, entry) in entries.enumerated() {
            let (name, spec) = entry
            if let slot = directOutputSlotMap[name], slot < directOutputBuffers.count {
                plans[i] = .passthrough(directOutputBuffers[slot])
                continue
            }
            let (baseTensorID, viewOffset) = executable.resolveViewChain(name)
            if let slot = directOutputSlotMap[baseTensorID], slot < directOutputBuffers.count {
                // View of a direct output (e.g. reshape of another returned tensor)
                plans[i] = .copyFromBuffer(
                    buffer: directOutputBuffers[slot],
                    srcOffset: viewOffset,
                    size: spec.byteSize,
                    label: name
                )
            } else if let offset = executable.memoryPlan.tensorOffsets[baseTensorID] {
                plans[i] = .copy(srcOffset: offset + viewOffset, size: spec.byteSize, label: name)
            } else if let offset = executable.memoryPlan.tensorOffsets[name] {
                plans[i] = .copy(srcOffset: offset, size: spec.byteSize, label: name)
            } else if let inputBuffer = inputs[name] {
                // Output was written directly to input buffer (in-place).
                plans[i] = .passthrough(inputBuffer)
            } else if let inputBuffer = inputs[baseTensorID] {
                // View of a function input
                plans[i] = .copyFromBuffer(
                    buffer: inputBuffer,
                    srcOffset: viewOffset,
                    size: spec.byteSize,
                    label: name
                )
            }
        }

        let unifiedPtr = unifiedBuffer.contents()
        let allocFailed = ManagedAtomicFlag()

        func allocOutBuffer(size: Int, label: String, pooled: Bool) -> MTLBuffer? {
            if pooled, let pool = outputBufferPool, let acquired = pool.acquire(label) {
                return acquired
            }
            guard let newBuffer = bufferCache.acquire(length: max(size, 1)) else {
                allocFailed.set()
                return nil
            }
            if let dbg = config.debugLabel { newBuffer.label = "\(dbg)_output_\(label)" }
            return newBuffer
        }

        func materialize(_ i: Int, pooled: Bool) -> MTLBuffer? {
            switch plans[i] {
            case .none:
                return nil
            case .passthrough(let buffer):
                return buffer
            case .copy(let srcOffset, let size, let label):
                guard let outputBuffer = allocOutBuffer(size: size, label: label, pooled: pooled) else {
                    return nil
                }
                if size > 0 {
                    memcpy(outputBuffer.contents(), unifiedPtr.advanced(by: srcOffset), size)
                }
                return outputBuffer
            case .copyFromBuffer(let srcBuf, let srcOffset, let size, let label):
                guard let outputBuffer = allocOutBuffer(size: size, label: label, pooled: pooled) else {
                    return nil
                }
                if size > 0 {
                    memcpy(outputBuffer.contents(), srcBuf.contents().advanced(by: srcOffset), size)
                }
                return outputBuffer
            }
        }

        let results = [MTLBuffer?](unsafeUninitializedCapacity: entries.count) { buf, count in
            count = entries.count
            let base = buf.baseAddress!
            if zeroCopyOutputs && entries.count > 1 {
                // Each slot is initialized exactly once by one thread; disjoint
                // pointer initialization is safe under concurrency.
                DispatchQueue.concurrentPerform(iterations: entries.count) { i in
                    (base + i).initialize(to: materialize(i, pooled: false))
                }
            } else {
                for i in 0..<entries.count {
                    (base + i).initialize(to: materialize(i, pooled: !zeroCopyOutputs))
                }
            }
        }

        if allocFailed.isSet {
            throw IntegratedExecutorError.bufferAllocationFailed(size: 0)
        }

        var outputs: [String: MTLBuffer] = [:]
        outputs.reserveCapacity(entries.count)
        for (i, entry) in entries.enumerated() where results[i] != nil {
            outputs[entry.0] = results[i]
        }
        return outputs
    }

    /// Minimal lock-guarded flag for signalling a failure out of concurrentPerform.
    private final class ManagedAtomicFlag: @unchecked Sendable {
        private var flag = false
        private let lock = NSLock()
        func set() { lock.lock(); flag = true; lock.unlock() }
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    }

    /// Releases output buffers back to the pool for reuse.
    /// Call this when done processing outputs to enable buffer reuse.
    public func releaseOutputs(_ outputs: [String: MTLBuffer]) {
        outputBufferPool?.releaseAll(outputs)
    }

    // MARK: - Utilities

    /// Resets execution statistics.
    public func resetStatistics() {
        statistics = ExecutionStatistics()
    }

    /// Returns memory usage information.
    public var memoryUsage: MemoryUsage {
        MemoryUsage(
            unifiedBufferBytes: unifiedBuffer.length,
            constantBufferBytes: constantBuffers.values.reduce(0) { $0 + $1.length },
            peakMemoryBytes: executable.memoryPlan.peakMemory
        )
    }

    public struct MemoryUsage: Sendable {
        public let unifiedBufferBytes: Int
        public let constantBufferBytes: Int
        public let peakMemoryBytes: Int

        public var totalBytes: Int {
            unifiedBufferBytes + constantBufferBytes
        }
    }
}

// MARK: - Execution Statistics

/// Statistics about executor execution.
public struct ExecutionStatistics: Sendable {
    /// Number of executions.
    public var executionCount: Int = 0

    /// Total execution time in milliseconds.
    public var totalExecutionTimeMs: Double = 0

    /// Last execution time in milliseconds.
    public var lastExecutionTimeMs: Double = 0

    /// Average execution time in milliseconds.
    public var averageExecutionTimeMs: Double {
        executionCount > 0 ? totalExecutionTimeMs / Double(executionCount) : 0
    }
}

// MARK: - Executor Errors

/// Errors that can occur during execution.
public enum IntegratedExecutorError: Error, Sendable {
    case commandQueueCreationFailed
    case commandBufferCreationFailed
    case encoderCreationFailed
    case bufferAllocationFailed(size: Int)
    case missingPipeline(OpID)
    case missingDispatch(OpID)
    case missingBindings(OpID)
    case missingInput(String)
    case missingConstant(String)
    case invalidBinding(String)
    case executionFailed(String)
}

// MARK: - Output Buffer Pool

/// Pool of pre-allocated output buffers for reuse across executions.
///
/// The pool maintains a set of buffers for each output tensor name.
/// When `acquire()` is called, it returns an available buffer from the pool
/// or allocates a new one if the pool is exhausted. When `release()` is called,
/// the buffer is returned to the pool for reuse.
///
/// This eliminates per-execution allocation overhead for repeated inference.
public final class OutputBufferPool: @unchecked Sendable {
    private let device: MTLDevice
    private let specs: [String: TensorSpec]
    private var pools: [String: [MTLBuffer]]
    private var inUse: [String: Set<ObjectIdentifier>]
    private let lock = NSLock()

    /// Creates a new output buffer pool.
    /// - Parameters:
    ///   - device: Metal device for buffer allocation.
    ///   - outputSpecs: Specifications for each output tensor.
    ///   - poolSize: Number of buffers to pre-allocate per output.
    public init(device: MTLDevice, outputSpecs: [String: TensorSpec], poolSize: Int = 3) {
        self.device = device
        self.specs = outputSpecs
        self.pools = [:]
        self.inUse = [:]

        // Pre-allocate buffers for each output
        for (name, spec) in outputSpecs {
            var buffers: [MTLBuffer] = []
            for i in 0..<poolSize {
                if let buffer = device.makeBuffer(length: spec.byteSize, options: .storageModeShared) {
                    buffer.label = "pooled_output_\(name)_\(i)"
                    buffers.append(buffer)
                }
            }
            pools[name] = buffers
            inUse[name] = []
        }
    }

    /// Acquires an output buffer for the given output name.
    /// Returns nil if the pool is exhausted and allocation fails.
    public func acquire(_ name: String) -> MTLBuffer? {
        lock.lock()
        defer { lock.unlock() }

        guard var available = pools[name], !available.isEmpty else {
            // Pool exhausted - try to allocate new buffer
            guard let spec = specs[name] else { return nil }
            return device.makeBuffer(length: spec.byteSize, options: .storageModeShared)
        }

        let buffer = available.removeLast()
        pools[name] = available
        inUse[name]?.insert(ObjectIdentifier(buffer))
        return buffer
    }

    /// Releases a buffer back to the pool.
    public func release(_ buffer: MTLBuffer, name: String) {
        lock.lock()
        defer { lock.unlock() }

        let id = ObjectIdentifier(buffer)
        guard inUse[name]?.contains(id) == true else { return }

        inUse[name]?.remove(id)
        pools[name]?.append(buffer)
    }

    /// Releases all buffers from a result dictionary back to the pool.
    public func releaseAll(_ outputs: [String: MTLBuffer]) {
        for (name, buffer) in outputs {
            release(buffer, name: name)
        }
    }

    /// Returns the total number of buffers in the pool (available + in use).
    public var totalBufferCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pools.values.reduce(0) { $0 + $1.count } + inUse.values.reduce(0) { $0 + $1.count }
    }

    /// Returns the number of currently available buffers.
    public var availableBufferCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pools.values.reduce(0) { $0 + $1.count }
    }
}

// MARK: - Batch Executor

/// Executor optimized for batch inference.
public final class BatchExecutor: @unchecked Sendable {

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let executable: CompiledExecutable
    private var unifiedBuffers: [MTLBuffer]
    private let config: Config

    public struct Config: Sendable {
        /// Number of buffers for double/triple buffering.
        public var bufferCount: Int

        /// Maximum batch size.
        public var maxBatchSize: Int

        public init(bufferCount: Int = 3, maxBatchSize: Int = 32) {
            self.bufferCount = bufferCount
            self.maxBatchSize = maxBatchSize
        }
    }

    /// Creates a batch executor.
    /// - Throws: `IntegratedExecutorError.commandQueueCreationFailed` or `IntegratedExecutorError.bufferAllocationFailed`
    public init(device: MTLDevice, executable: CompiledExecutable, config: Config = Config()) throws {
        self.device = device

        guard let commandQueue = device.makeCommandQueue() else {
            throw IntegratedExecutorError.commandQueueCreationFailed
        }
        self.commandQueue = commandQueue

        self.executable = executable
        self.config = config

        // Create multiple unified buffers for overlapped execution
        let bufferSize = max(executable.memoryPlan.totalBytes, 256)
        var buffers: [MTLBuffer] = []
        for i in 0..<config.bufferCount {
            guard let buffer = device.makeBuffer(length: bufferSize, options: .storageModeShared) else {
                throw IntegratedExecutorError.bufferAllocationFailed(size: bufferSize)
            }
            buffer.label = "unified_buffer_\(i)"
            buffers.append(buffer)
        }
        self.unifiedBuffers = buffers
    }

    /// Executes multiple batches with overlapped execution.
    public func executeBatches(
        batches: [[String: MTLBuffer]],
        completion: @escaping ([Result<ExecutionResult, Error>]) -> Void
    ) {
        var results: [Result<ExecutionResult, Error>?] = Array(repeating: nil, count: batches.count)
        let group = DispatchGroup()

        for (index, inputs) in batches.enumerated() {
            group.enter()

            let bufferIndex = index % config.bufferCount
            let unifiedBuffer = unifiedBuffers[bufferIndex]

            executeSingleBatch(
                inputs: inputs,
                unifiedBuffer: unifiedBuffer,
                completion: { result in
                    results[index] = result
                    group.leave()
                }
            )
        }

        group.notify(queue: .main) {
            completion(results.compactMap { $0 })
        }
    }

    private func executeSingleBatch(
        inputs: [String: MTLBuffer],
        unifiedBuffer: MTLBuffer,
        completion: @escaping (Result<ExecutionResult, Error>) -> Void
    ) {
        let startTime = DispatchTime.now()

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            completion(.failure(IntegratedExecutorError.commandBufferCreationFailed))
            return
        }

        // Encode operations (simplified - full implementation would mirror IntegratedExecutor)
        for opID in executable.executionOrder {
            guard let pipeline = executable.pipelines[opID],
                  let dispatch = executable.dispatches[opID] else {
                continue
            }

            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                continue
            }

            encoder.setComputePipelineState(pipeline)
            // Buffer bindings would go here
            encoder.dispatchThreadgroups(dispatch.gridSize, threadsPerThreadgroup: dispatch.threadgroupSize)
            encoder.endEncoding()
        }

        commandBuffer.addCompletedHandler { buffer in
            if let error = buffer.error {
                completion(.failure(IntegratedExecutorError.executionFailed(error.localizedDescription)))
                return
            }

            let executionTimeMs = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000

            let result = ExecutionResult(
                outputs: [:],  // Would extract from unified buffer
                executionTimeMs: executionTimeMs,
                kernelTimings: nil
            )

            completion(.success(result))
        }

        commandBuffer.commit()
    }
}
