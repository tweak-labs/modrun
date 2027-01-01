import Foundation
import Metal

public enum SchedulerError: Error, CustomStringConvertible {
    case queueFull
    case schedulerStopped
    case invalidPrompt(String)

    public var description: String {
        switch self {
        case .queueFull: return "Server busy: request queue is full"
        case .schedulerStopped: return "Scheduler has stopped"
        case .invalidPrompt(let msg): return msg
        }
    }
}

public struct SchedulerStatus: Sendable {
    public let maxSlots: Int
    public let activeSlots: Int
    public let queuedRequests: Int
    public let soloMTPEnabled: Bool
}

public final class BatchRequest: @unchecked Sendable {
    public let id: String
    public let promptTokens: [Int32]
    public let maxTokens: Int
    public let sampling: SamplingParams
    /// Return `false` if client disconnected / cancelled to immediately free the GPU slot.
    public let onToken: @Sendable (Int32, String) -> Bool
    public let onFinish: @Sendable (Result<GenerationStats, Error>) -> Void

    public init(
        id: String = UUID().uuidString,
        promptTokens: [Int32],
        maxTokens: Int,
        sampling: SamplingParams,
        onToken: @escaping @Sendable (Int32, String) -> Bool,
        onFinish: @escaping @Sendable (Result<GenerationStats, Error>) -> Void
    ) {
        self.id = id
        self.promptTokens = promptTokens
        self.maxTokens = maxTokens
        self.sampling = sampling
        self.onToken = onToken
        self.onFinish = onFinish
    }
}

/// Adaptive Iteration-Level Continuous Batching Scheduler for modrun (supports both Qwen4 and Muse Glimmer 1.5).
/// - **Qwen4 Solo mode:** Automatically runs lossless All-GPU Chained Q8-MTP speculative decoding when MTP weights are loaded.
/// - **Multi-request mode (Qwen4 & Muse Glimmer 1.5):** Seamlessly runs continuous batching via `forwardBatch` across active slots,
///   interleaving chunked prefills (`prefillChunkSize`) and prefix prompt caching so streaming clients never stall.
public final class ContinuousBatchScheduler: @unchecked Sendable {
    public let modrunModel: ModrunModel
    public let tokenizer: Qwen4Tokenizer
    public let maxSlots: Int
    public let maxSeqLen: Int
    public let maxQueueDepth: Int
    public let prefillChunkSize: Int
    public let useSoloMTP: Bool
    public let usePrefixCache: Bool
    public let mtpDraftCount: Int

    public var modelFamily: ModelFamily { modrunModel.family }

    private let condition = NSCondition()
    private var pendingQueue: [BatchRequest] = []
    private var activeCount: Int = 0
    private var stopped: Bool = false
    private var workerThread: Thread?

    private enum BackendState {
        case qwen4(
            model: Qwen4Model,
            caches: [Qwen4Cache],
            prefixCaches: [Qwen4PrefixEntry],
            scratch: Qwen4Scratchpad,
            drafter: MTPDrafter?,
            verifyCapture: Qwen4VerifyStateCapture?,
            dflashDraft: DFlash2Model?,
            dflashCaches: [DFlash2Cache],
            dflashScratch: DFlash2Scratchpad?,
            dflashBlockSize: Int
        )
        case museGlimmer(
            model: MuseGlimmerModel,
            caches: [MuseGlimmerCache],
            prefixCaches: [MuseGlimmerPrefixEntry],
            scratch: MuseGlimmerScratchpad,
            draft: DFlash2Model?,
            draftCaches: [DFlash2Cache],
            draftScratch: DFlash2Scratchpad?,
            draftBlockSize: Int
        )
    }

    // Owned exclusively by workerThread
    private let backend: BackendState

    private enum SlotPhase {
        case prefilling(offset: Int)
        case decoding(nextToken: Int32)
    }

    private final class ActiveSlot {
        let slotIndex: Int
        let request: BatchRequest
        let sampler: Sampler
        var utf8 = StreamingUTF8Decoder()
        var phase: SlotPhase = .prefilling(offset: 0)
        var generated: [Int32] = []
        var prefillStartNs: UInt64 = 0
        var prefillSec: Double = 0
        var decodeStartNs: UInt64 = 0
        var mtpDrafted: Int = 0
        var mtpAccepted: Int = 0
        var mtpSyncedPos: Int = -1
        var dflashSyncedPos: Int = -1
        var dflashPendingCtx: Int = 0
        var adaptiveMTP = AdaptiveMTPController()

        init(slotIndex: Int, request: BatchRequest) {
            self.slotIndex = slotIndex
            self.request = request
            self.sampler = Sampler(seed: request.sampling.seed)
            self.generated.reserveCapacity(min(request.maxTokens, 4096))
        }
    }

    public convenience init(
        model: Qwen4Model,
        tokenizer: Qwen4Tokenizer,
        maxSlots: Int = 4,
        maxSeqLen: Int = 8192,
        maxQueueDepth: Int = 64,
        prefillChunkSize: Int = 512,
        useSoloMTP: Bool = true,
        usePrefixCache: Bool = true,
        mtpDraftCount: Int = 3
    ) throws {
        try self.init(
            modrunModel: .qwen4(model),
            tokenizer: tokenizer,
            maxSlots: maxSlots,
            maxSeqLen: maxSeqLen,
            maxQueueDepth: maxQueueDepth,
            prefillChunkSize: prefillChunkSize,
            useSoloMTP: useSoloMTP,
            usePrefixCache: usePrefixCache,
            mtpDraftCount: mtpDraftCount
        )
    }

    public init(
        modrunModel: ModrunModel,
        tokenizer: Qwen4Tokenizer,
        maxSlots: Int = 4,
        maxSeqLen: Int = 8192,
        maxQueueDepth: Int = 64,
        prefillChunkSize: Int = 512,
        useSoloMTP: Bool = true,
        usePrefixCache: Bool = true,
        mtpDraftCount: Int = 3,
        dflashDraft: DFlash2Model? = nil,
        dflashBlockSize: Int = 8
    ) throws {
        let clampedSlots = max(1, min(maxSlots, 8))
        let chunk = max(64, prefillChunkSize)
        self.modrunModel = modrunModel
        self.tokenizer = tokenizer
        self.maxSlots = clampedSlots
        self.maxSeqLen = maxSeqLen
        self.maxQueueDepth = maxQueueDepth
        self.prefillChunkSize = chunk
        self.usePrefixCache = usePrefixCache
        self.mtpDraftCount = max(1, min(mtpDraftCount, 4))

        switch modrunModel {
        case .qwen4(let model):
            if let d = dflashDraft {
                try d.validateCompatibility(with: model)
            }
            let soloDFlash = useSoloMTP && (dflashDraft != nil)
            let soloMTP = useSoloMTP && !soloDFlash && (model.mtpWeights != nil)
            self.useSoloMTP = soloDFlash || soloMTP
            let bs = max(2, min(dflashBlockSize, 16))
            var slotCaches: [Qwen4Cache] = []
            var prefixCaches: [Qwen4PrefixEntry] = []
            var dCaches: [DFlash2Cache] = []
            slotCaches.reserveCapacity(clampedSlots)
            prefixCaches.reserveCapacity(clampedSlots)
            for _ in 0..<clampedSlots {
                slotCaches.append(try Qwen4Cache(ctx: model.ctx, config: model.config, maxSeqLen: maxSeqLen))
                prefixCaches.append(try Qwen4PrefixEntry(ctx: model.ctx, config: model.config))
                if let d = dflashDraft, soloDFlash {
                    dCaches.append(try DFlash2Cache(ctx: model.ctx, config: d.config, maxSeqLen: maxSeqLen))
                }
            }
            let scratch = try Qwen4Scratchpad(
                ctx: model.ctx,
                config: model.config,
                maxBatch: max(chunk, max(clampedSlots, bs)),
                maxSeqLen: maxSeqLen
            )
            let drafter: MTPDrafter?
            let verifyCapture: Qwen4VerifyStateCapture?
            let dScratch: DFlash2Scratchpad?
            if soloDFlash, let d = dflashDraft {
                drafter = nil
                verifyCapture = try Qwen4VerifyStateCapture(ctx: model.ctx, config: model.config, maxSteps: bs + 1)
                dScratch = try DFlash2Scratchpad(ctx: model.ctx, config: d.config, maxBlock: bs, maxCtxChunk: chunk)
            } else if soloMTP {
                drafter = try MTPDrafter(model: model, maxPrefillBatch: chunk)
                verifyCapture = try Qwen4VerifyStateCapture(ctx: model.ctx, config: model.config, maxSteps: 5)
                dScratch = nil
            } else {
                drafter = nil
                verifyCapture = nil
                dScratch = nil
            }
            self.backend = .qwen4(
                model: model,
                caches: slotCaches,
                prefixCaches: prefixCaches,
                scratch: scratch,
                drafter: drafter,
                verifyCapture: verifyCapture,
                dflashDraft: soloDFlash ? dflashDraft : nil,
                dflashCaches: dCaches,
                dflashScratch: dScratch,
                dflashBlockSize: bs
            )
        case .museGlimmer(let model):
            if let d = dflashDraft {
                try d.validateCompatibility(with: model)
            }
            let soloDFlash = useSoloMTP && (dflashDraft != nil)
            self.useSoloMTP = soloDFlash
            let bs = max(2, min(dflashBlockSize, 16))
            var slotCaches: [MuseGlimmerCache] = []
            var prefixCaches: [MuseGlimmerPrefixEntry] = []
            var dCaches: [DFlash2Cache] = []
            slotCaches.reserveCapacity(clampedSlots)
            prefixCaches.reserveCapacity(clampedSlots)
            for _ in 0..<clampedSlots {
                slotCaches.append(try MuseGlimmerCache(ctx: model.ctx, config: model.config, maxSeqLen: maxSeqLen, prefillMargin: max(chunk, bs)))
                prefixCaches.append(MuseGlimmerPrefixEntry(ctx: model.ctx, config: model.config))
                if let d = dflashDraft, soloDFlash {
                    dCaches.append(try DFlash2Cache(ctx: model.ctx, config: d.config, maxSeqLen: maxSeqLen))
                }
            }
            let scratch = try MuseGlimmerScratchpad(
                ctx: model.ctx,
                config: model.config,
                maxBatch: max(chunk, max(clampedSlots, bs)),
                maxLogitsBatch: max(16, max(clampedSlots, bs))
            )
            let dScratch: DFlash2Scratchpad? = (soloDFlash && dflashDraft != nil)
                ? try DFlash2Scratchpad(ctx: model.ctx, config: dflashDraft!.config, maxBlock: bs, maxCtxChunk: chunk)
                : nil
            self.backend = .museGlimmer(
                model: model,
                caches: slotCaches,
                prefixCaches: prefixCaches,
                scratch: scratch,
                draft: soloDFlash ? dflashDraft : nil,
                draftCaches: dCaches,
                draftScratch: dScratch,
                draftBlockSize: bs
            )
        }

        let thread = Thread { [weak self] in
            self?.runLoop()
        }
        thread.name = "modrun.scheduler.gpu"
        thread.qualityOfService = .userInitiated
        self.workerThread = thread
        thread.start()
    }

    public func status() -> SchedulerStatus {
        condition.lock()
        defer { condition.unlock() }
        return SchedulerStatus(
            maxSlots: maxSlots,
            activeSlots: activeCount,
            queuedRequests: pendingQueue.count,
            soloMTPEnabled: useSoloMTP
        )
    }

    public func submit(_ request: BatchRequest) throws {
        guard !request.promptTokens.isEmpty else {
            throw SchedulerError.invalidPrompt("Prompt cannot be empty")
        }
        guard request.maxTokens > 0 else {
            throw SchedulerError.invalidPrompt("maxTokens must be > 0")
        }
        guard request.promptTokens.count < maxSeqLen else {
            throw SchedulerError.invalidPrompt("Prompt length (\(request.promptTokens.count)) exceeds max context (\(maxSeqLen))")
        }
        let vocab = Int32(modrunModel.vocabSize)
        guard request.promptTokens.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
            throw SchedulerError.invalidPrompt("Prompt contains out-of-range token ID")
        }

        condition.lock()
        defer { condition.unlock() }
        guard !stopped else { throw SchedulerError.schedulerStopped }
        guard pendingQueue.count < maxQueueDepth else { throw SchedulerError.queueFull }
        pendingQueue.append(request)
        condition.signal()
    }

    public func shutdown() {
        condition.lock()
        stopped = true
        let dropped = pendingQueue
        pendingQueue.removeAll()
        condition.broadcast()
        condition.unlock()

        for req in dropped {
            req.onFinish(.failure(SchedulerError.schedulerStopped))
        }
    }

    // MARK: - Dedicated GPU Iteration Loop

    private func runLoop() {
        switch backend {
        case .qwen4(let model, let caches, let slotPrefixCaches, let scratch, let drafter, let verifyCapture, let dflashDraft, let dflashCaches, let dflashScratch, let dflashBlockSize):
            runQwen4Loop(
                model: model,
                caches: caches,
                slotPrefixCaches: slotPrefixCaches,
                scratch: scratch,
                drafter: drafter,
                verifyCapture: verifyCapture,
                dflashDraft: dflashDraft,
                dflashCaches: dflashCaches,
                dflashScratch: dflashScratch,
                dflashBlockSize: dflashBlockSize
            )
        case .museGlimmer(let model, let caches, let slotPrefixCaches, let scratch, let draft, let draftCaches, let draftScratch, let draftBlockSize):
            runMuseGlimmerLoop(
                model: model,
                caches: caches,
                slotPrefixCaches: slotPrefixCaches,
                scratch: scratch,
                draft: draft,
                draftCaches: draftCaches,
                draftScratch: draftScratch,
                draftBlockSize: draftBlockSize
            )
        }
    }

    private func runQwen4Loop(
        model: Qwen4Model,
        caches: [Qwen4Cache],
        slotPrefixCaches: [Qwen4PrefixEntry],
        scratch: Qwen4Scratchpad,
        drafter: MTPDrafter?,
        verifyCapture: Qwen4VerifyStateCapture?,
        dflashDraft: DFlash2Model?,
        dflashCaches: [DFlash2Cache],
        dflashScratch: DFlash2Scratchpad?,
        dflashBlockSize: Int
    ) {
        var freeSlotIndices: [Int] = Array((0..<maxSlots).reversed())
        var activeSlots: [ActiveSlot] = []
        let V = model.config.vocabSize
        let HCD = model.config.hcHiddenSize
        let targetEmbed = LinearWeight.quantized(model.embedTokens)
        let targetLMHead = LinearWeight.quantized(model.lmHead)
        let dflashTapLayers = dflashDraft?.qwen4AttnMixTapLayers

        func finishSlot(_ slot: ActiveSlot, error: Error? = nil) {
            let tail = slot.utf8.flush()
            if !tail.isEmpty && error == nil {
                _ = slot.request.onToken(-1, tail)
            }
            let now = DispatchTime.now().uptimeNanoseconds
            let decodeSec = slot.decodeStartNs > 0 ? Double(now - slot.decodeStartNs) / 1e9 : 0
            if let err = error {
                slot.request.onFinish(.failure(err))
            } else {
                let stats = GenerationStats(
                    promptTokens: slot.request.promptTokens.count,
                    generatedTokens: slot.generated.count,
                    prefillSeconds: slot.prefillSec,
                    decodeSeconds: decodeSec,
                    mtpDrafted: slot.mtpDrafted,
                    mtpAccepted: slot.mtpAccepted
                )
                slot.request.onFinish(.success(stats))
            }
            if error != nil || !usePrefixCache {
                slotPrefixCaches[slot.slotIndex].tokens = []
                caches[slot.slotIndex].reset()
            }
            freeSlotIndices.append(slot.slotIndex)
        }

        func emitToken(_ tok: Int32, for slot: ActiveSlot) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            slot.generated.append(tok)
            let piece = slot.utf8.decode(tok, using: tokenizer)
            let keepGoing = piece.isEmpty ? true : slot.request.onToken(tok, piece)
            return keepGoing && slot.generated.count < slot.request.maxTokens
        }

        while true {
            condition.lock()
            while activeSlots.isEmpty && pendingQueue.isEmpty && !stopped {
                condition.wait()
            }
            if stopped && activeSlots.isEmpty {
                condition.unlock()
                return
            }
            while !freeSlotIndices.isEmpty && !pendingQueue.isEmpty {
                let req = pendingQueue.removeFirst()
                let idx: Int
                var startOffset = 0
                if dflashDraft == nil, usePrefixCache,
                   let matchPos = freeSlotIndices.firstIndex(where: { slotPrefixCaches[$0].matchesPrefix(of: req.promptTokens) }) {
                    idx = freeSlotIndices.remove(at: matchPos)
                    let dstHidden = activeSlots.isEmpty ? drafter?.hiddenBuf.contents() : nil
                    slotPrefixCaches[idx].restore(into: caches[idx], dstResPtr: dstHidden, commandQueue: model.ctx.commandQueue)
                    startOffset = slotPrefixCaches[idx].tokens.count
                    if activeSlots.isEmpty, let d = drafter, d.qMTP != nil, startOffset > 0 {
                        try? d.prefillKV(nextTokens: [req.promptTokens[startOffset]], resStreamsIn: d.hiddenBuf, startPos: startOffset - 1, cache: caches[idx], scratch: scratch)
                    }
                } else {
                    idx = freeSlotIndices.removeLast()
                    slotPrefixCaches[idx].tokens = []
                    caches[idx].reset()
                    if idx < dflashCaches.count {
                        let P = req.promptTokens.count
                        let keepTail = dflashCaches[idx].isRing ? dflashCaches[idx].capacity : P
                        dflashCaches[idx].reset(startOffset: max(0, P - keepTail))
                    }
                }
                let slot = ActiveSlot(slotIndex: idx, request: req)
                slot.phase = .prefilling(offset: startOffset)
                slot.prefillStartNs = DispatchTime.now().uptimeNanoseconds
                activeSlots.append(slot)
            }
            let queueEmpty = pendingQueue.isEmpty
            activeCount = activeSlots.count
            condition.unlock()

            if let prefillIdx = activeSlots.firstIndex(where: {
                if case .prefilling = $0.phase { return true } else { return false }
            }) {
                let slot = activeSlots[prefillIdx]
                if case .prefilling(let offset) = slot.phase {
                    let prompt = slot.request.promptTokens
                    let end = min(offset + prefillChunkSize, prompt.count)
                    let chunk = Array(prompt[offset..<end])
                    let cache = caches[slot.slotIndex]
                    do {
                        // Only write shared dflashScratch.tapBuffer when solo so concurrent clients never cross-contaminate taps.
                        let shouldTap: Bool
                        if activeSlots.count == 1,
                           let d = dflashDraft, let dScratch = dflashScratch, slot.slotIndex < dflashCaches.count {
                            let dc = dflashCaches[slot.slotIndex]
                            shouldTap = (end > dc.ctxStartPos) && (dc.offset == max(offset, dc.ctxStartPos))
                            if shouldTap {
                                try model.forward(
                                    tokens: chunk,
                                    cache: cache,
                                    scratch: scratch,
                                    allLogits: false,
                                    tapLayerIds: dflashTapLayers,
                                    tapOut: dScratch.tapBuffer
                                )
                                let keepStart = max(offset, dc.ctxStartPos)
                                let skip = keepStart - offset
                                let tapRowBytes = d.config.targetLayerIds.count * d.config.hiddenSize * 2
                                try d.ingestContext(
                                    tapBuffer: dScratch.tapBuffer,
                                    tapOffsetBytes: skip * tapRowBytes,
                                    count: end - keepStart,
                                    cache: dc,
                                    scratch: dScratch
                                )
                            } else {
                                try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)
                            }
                        } else {
                            shouldTap = false
                            try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)
                        }
                        _ = shouldTap
                        if end < prompt.count {
                            slot.phase = .prefilling(offset: end)
                        } else {
                            let now = DispatchTime.now().uptimeNanoseconds
                            slot.prefillSec = Double(now - slot.prefillStartNs) / 1e9
                            slot.decodeStartNs = now
                            var didCopyHiddenToDrafter = false
                            if let d = drafter, d.qMTP != nil, activeSlots.count == 1,
                               let resCopy = try? model.ctx.makeBuffer(length: chunk.count * HCD * 2) {
                                memcpy(resCopy.contents(), scratch.resStreams.contents(), chunk.count * HCD * 2)
                                memcpy(d.hiddenBuf.contents(), resCopy.contents().advanced(by: (chunk.count - 1) * HCD * 2), HCD * 2)
                                didCopyHiddenToDrafter = true
                                let mtpCount = min(end, prompt.count - 1) - offset
                                if mtpCount > 0 {
                                    let shifted = Array(prompt[(offset + 1)..<(offset + 1 + mtpCount)])
                                    try? d.prefillKV(nextTokens: shifted, resStreamsIn: resCopy, startPos: offset, cache: cache, scratch: scratch)
                                }
                                slot.mtpSyncedPos = cache.position - 1
                            }
                            if activeSlots.count == 1, dflashDraft != nil, slot.slotIndex < dflashCaches.count,
                               dflashCaches[slot.slotIndex].offset == cache.position {
                                slot.dflashSyncedPos = cache.position
                                slot.dflashPendingCtx = 0
                            } else {
                                slot.dflashSyncedPos = -1
                                slot.dflashPendingCtx = 0
                            }
                            if dflashDraft == nil && usePrefixCache && prompt.count >= 8 {
                                let lastResPtr = didCopyHiddenToDrafter
                                    ? UnsafeRawPointer(drafter!.hiddenBuf.contents())
                                    : UnsafeRawPointer(scratch.resStreams.contents().advanced(by: max(0, chunk.count - 1) * HCD * 2))
                                slotPrefixCaches[slot.slotIndex].save(tokens: prompt, from: cache, lastResPtr: lastResPtr, commandQueue: model.ctx.commandQueue)
                            }
                            let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                            let firstTok = slot.sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)

                            if !emitToken(firstTok, for: slot) || cache.position + 1 >= maxSeqLen {
                                activeSlots.remove(at: prefillIdx)
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: firstTok)
                            }
                        }
                    } catch {
                        activeSlots.remove(at: prefillIdx)
                        finishSlot(slot, error: error)
                    }
                }
            }

            if activeSlots.count == 1,
               queueEmpty,
               case .decoding(let anchor) = activeSlots[0].phase,
               let d = dflashDraft,
               let dScratch = dflashScratch,
               let capture = verifyCapture,
               activeSlots[0].slotIndex < dflashCaches.count,
               activeSlots[0].dflashSyncedPos == caches[activeSlots[0].slotIndex].position,
               caches[activeSlots[0].slotIndex].position + dflashBlockSize + 2 < maxSeqLen {

                let slot = activeSlots[0]
                let cache = caches[slot.slotIndex]
                let dc = dflashCaches[slot.slotIndex]
                let sampling = slot.request.sampling
                let bs = min(dflashBlockSize, slot.request.maxTokens - slot.generated.count + 1)

                do {
                    if bs <= 1 {
                        try model.forward(tokens: [anchor], cache: cache, scratch: scratch, allLogits: false)
                        let lp = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                        let nextEmit = slot.sampler.sample(logitsPtr: lp, vocabSize: V, params: sampling, recentTokens: slot.generated)
                        slot.dflashSyncedPos = -1
                        slot.dflashPendingCtx = 0
                        if !emitToken(nextEmit, for: slot) || cache.position + 1 >= maxSeqLen {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: nextEmit)
                        }
                    } else {
                        let proposal = try d.propose(
                            anchorToken: anchor,
                            blockSize: bs,
                            pendingTapBuffer: slot.dflashPendingCtx > 0 ? dScratch.tapBuffer : nil,
                            pendingCtxCount: slot.dflashPendingCtx,
                            targetEmbed: targetEmbed,
                            targetLMHead: targetLMHead,
                            cache: dc,
                            scratch: dScratch,
                            temperature: sampling.temperature,
                            sampler: slot.sampler
                        )
                        slot.mtpDrafted += proposal.draftTokens.count

                        let startPos = cache.position
                        let prePLEHist = cache.pleTokenHistory
                        let verifyBatch = [anchor] + proposal.draftTokens
                        try model.forward(
                            tokens: verifyBatch,
                            cache: cache,
                            scratch: scratch,
                            allLogits: true,
                            verifyCapture: capture,
                            tapLayerIds: dflashTapLayers,
                            tapOut: dScratch.tapBuffer
                        )

                        let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: verifyBatch.count * V)
                        let (accepted, bonus) = DFlash2Verify.verify(
                            proposal: proposal,
                            targetLogitsPtr: allLogits,
                            vocabSize: V,
                            sampling: sampling,
                            recentTokens: slot.generated,
                            sampler: slot.sampler
                        )
                        slot.mtpAccepted += accepted
                        capture.commitAcceptedStep(
                            stepIdx: accepted,
                            startPos: startPos,
                            initialPLEHistory: prePLEHist,
                            verifyBatch: verifyBatch,
                            into: cache,
                            commandQueue: model.ctx.commandQueue
                        )
                        slot.dflashSyncedPos = cache.position
                        slot.dflashPendingCtx = accepted + 1

                        var doneSlot = false
                        for j in 0..<accepted {
                            if !emitToken(proposal.draftTokens[j], for: slot) { doneSlot = true; break }
                        }
                        if doneSlot {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else if !emitToken(bonus, for: slot) || cache.position + 1 >= maxSeqLen {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: bonus)
                        }
                    }
                } catch {
                    activeSlots.remove(at: 0)
                    finishSlot(slot, error: error)
                }
            } else if activeSlots.count == 1,
               queueEmpty,
               case .decoding(let nextTok) = activeSlots[0].phase,
               let d = drafter, d.qMTP != nil,
               let capture = verifyCapture,
               activeSlots[0].mtpSyncedPos == caches[activeSlots[0].slotIndex].position - 1,
               caches[activeSlots[0].slotIndex].position + mtpDraftCount + 2 < maxSeqLen {

                let slot = activeSlots[0]
                let cache = caches[slot.slotIndex]
                let sampling = slot.request.sampling
                let isGreedy = (sampling.temperature <= 1e-5 || sampling.topK == 1)
                let kDraft = slot.adaptiveMTP.nextDraftCount(maxK: mtpDraftCount)

                do {
                    if kDraft == 0 {
                        try model.forward(tokens: [nextTok], cache: cache, scratch: scratch, allLogits: false)
                        memcpy(d.hiddenBuf.contents(), scratch.resStreams.contents(), HCD * 2)
                        slot.mtpSyncedPos = cache.position - 1
                        let nextEmit: Int32
                        if isGreedy {
                            nextEmit = try d.gpuArgmaxBatch(logits: scratch.logits, M: 1, vocabSize: V)[0]
                        } else {
                            let lp = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                            nextEmit = slot.sampler.sample(logitsPtr: lp, vocabSize: V, params: sampling, recentTokens: slot.generated)
                        }
                        if !emitToken(nextEmit, for: slot) || cache.position + 1 >= maxSeqLen {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: nextEmit)
                        }
                    } else {
                        var drafts: [Int32] = []
                        var draftProbs: [Float] = []
                        if isGreedy {
                            drafts = try d.draftChainGreedy(
                                firstToken: nextTok,
                                kDraft: kDraft,
                                startMtpPos: max(0, cache.position - 1),
                                cache: cache,
                                scratch: scratch
                            )
                            draftProbs = Array(repeating: 1.0, count: drafts.count)
                        } else {
                            var curTok = nextTok
                            var curMtpPos = cache.position - 1
                            for _ in 0..<kDraft {
                                _ = try d.step(tokenId: curTok, hiddenIn: d.hiddenBuf, mtpPos: max(0, curMtpPos), cache: cache, scratch: scratch, runGPUArgmax: false)
                                let dLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                                let dTok = slot.sampler.sample(logitsPtr: dLogits, vocabSize: V, params: sampling, recentTokens: slot.generated + drafts)
                                let qProb = slot.sampler.tokenProbability(logitsPtr: dLogits, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                                drafts.append(dTok)
                                draftProbs.append(qProb)
                                curTok = dTok
                                curMtpPos += 1
                            }
                        }
                        slot.mtpDrafted += drafts.count

                        let startPos = cache.position
                        let prePLEHist = cache.pleTokenHistory
                        let verifyBatch = [nextTok] + drafts
                        try model.forward(tokens: verifyBatch, cache: cache, scratch: scratch, allLogits: true, verifyCapture: capture)

                        var accepted = 0
                        var correctionTok: Int32 = -1
                        var doneSlot = false

                        if isGreedy {
                            let vArg = try d.gpuArgmaxBatch(logits: scratch.logits, M: verifyBatch.count, vocabSize: V)
                            for j in 0..<drafts.count {
                                if vArg[j] == drafts[j] {
                                    accepted += 1; slot.mtpAccepted += 1
                                    if !emitToken(drafts[j], for: slot) { doneSlot = true; break }
                                } else {
                                    correctionTok = vArg[j]; break
                                }
                            }
                            if !doneSlot && accepted == drafts.count { correctionTok = vArg[drafts.count] }
                        } else {
                            let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: verifyBatch.count * V)
                            for j in 0..<drafts.count {
                                let rowPtr = allLogits.advanced(by: j * V)
                                let dTok = drafts[j]
                                let pProb = slot.sampler.tokenProbability(logitsPtr: rowPtr, vocabSize: V, tokenId: dTok, temperature: sampling.temperature)
                                let qProb = max(draftProbs[j], 1e-9)
                                if slot.sampler.nextUniform() <= min(1.0, pProb / qProb) {
                                    accepted += 1; slot.mtpAccepted += 1
                                    if !emitToken(dTok, for: slot) { doneSlot = true; break }
                                } else {
                                    correctionTok = slot.sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: sampling, recentTokens: slot.generated)
                                    break
                                }
                            }
                            if !doneSlot && accepted == drafts.count {
                                let bonusPtr = allLogits.advanced(by: drafts.count * V)
                                correctionTok = slot.sampler.sample(logitsPtr: bonusPtr, vocabSize: V, params: sampling, recentTokens: slot.generated)
                            }
                        }

                        slot.adaptiveMTP.record(accepted: accepted, drafted: drafts.count)
                        capture.commitAcceptedStep(
                            stepIdx: accepted, startPos: startPos, initialPLEHistory: prePLEHist,
                            verifyBatch: verifyBatch, into: cache, commandQueue: model.ctx.commandQueue
                        )
                        if doneSlot {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            memcpy(d.hiddenBuf.contents(), scratch.resStreams.contents().advanced(by: accepted * HCD * 2), HCD * 2)
                            slot.mtpSyncedPos = cache.position - 1
                            if !emitToken(correctionTok, for: slot) || cache.position + 1 >= maxSeqLen {
                                activeSlots.remove(at: 0)
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: correctionTok)
                            }
                        }
                    }
                } catch {
                    activeSlots.remove(at: 0)
                    finishSlot(slot, error: error)
                }
            } else {
                var decodeSlots: [ActiveSlot] = []
                var batchItems: [(token: Int32, cache: Qwen4Cache)] = []
                for slot in activeSlots {
                    if case .decoding(let tok) = slot.phase {
                        slot.dflashSyncedPos = -1
                        slot.dflashPendingCtx = 0
                        decodeSlots.append(slot)
                        batchItems.append((token: tok, cache: caches[slot.slotIndex]))
                    }
                }

                if !decodeSlots.isEmpty {
                    do {
                        try model.forwardBatch(items: batchItems, scratch: scratch)
                        let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: decodeSlots.count * V)

                        var finishedIds = Set<ObjectIdentifier>()
                        for (bIdx, slot) in decodeSlots.enumerated() {
                            let rowPtr = allLogits.advanced(by: bIdx * V)
                            let nextTok = slot.sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)

                            if !emitToken(nextTok, for: slot) || caches[slot.slotIndex].position + 1 >= maxSeqLen {
                                finishedIds.insert(ObjectIdentifier(slot))
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: nextTok)
                            }
                        }
                        if !finishedIds.isEmpty {
                            activeSlots.removeAll { finishedIds.contains(ObjectIdentifier($0)) }
                        }
                    } catch {
                        for slot in decodeSlots { finishSlot(slot, error: error) }
                        let failedIds = Set(decodeSlots.map { ObjectIdentifier($0) })
                        activeSlots.removeAll { failedIds.contains(ObjectIdentifier($0)) }
                    }
                }
            }

            condition.lock()
            activeCount = activeSlots.count
            condition.unlock()
        }
    }

    private func runMuseGlimmerLoop(
        model: MuseGlimmerModel,
        caches: [MuseGlimmerCache],
        slotPrefixCaches: [MuseGlimmerPrefixEntry],
        scratch: MuseGlimmerScratchpad,
        draft: DFlash2Model?,
        draftCaches: [DFlash2Cache],
        draftScratch: DFlash2Scratchpad?,
        draftBlockSize: Int
    ) {
        var freeSlotIndices: [Int] = Array((0..<maxSlots).reversed())
        var activeSlots: [ActiveSlot] = []
        let V = model.config.vocabSize
        let D = model.config.hiddenSize

        func finishSlot(_ slot: ActiveSlot, error: Error? = nil) {
            let tail = slot.utf8.flush()
            if !tail.isEmpty && error == nil {
                _ = slot.request.onToken(-1, tail)
            }
            let now = DispatchTime.now().uptimeNanoseconds
            let decodeSec = slot.decodeStartNs > 0 ? Double(now - slot.decodeStartNs) / 1e9 : 0
            if let err = error {
                slot.request.onFinish(.failure(err))
            } else {
                let stats = GenerationStats(
                    promptTokens: slot.request.promptTokens.count,
                    generatedTokens: slot.generated.count,
                    prefillSeconds: slot.prefillSec,
                    decodeSeconds: decodeSec,
                    mtpDrafted: slot.mtpDrafted,
                    mtpAccepted: slot.mtpAccepted
                )
                slot.request.onFinish(.success(stats))
            }
            if error != nil || !usePrefixCache {
                slotPrefixCaches[slot.slotIndex].tokens = []
                caches[slot.slotIndex].reset()
            }
            freeSlotIndices.append(slot.slotIndex)
        }

        func emitToken(_ tok: Int32, for slot: ActiveSlot) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            slot.generated.append(tok)
            let piece = slot.utf8.decode(tok, using: tokenizer)
            let keepGoing = piece.isEmpty ? true : slot.request.onToken(tok, piece)
            return keepGoing && slot.generated.count < slot.request.maxTokens
        }

        while true {
            condition.lock()
            while activeSlots.isEmpty && pendingQueue.isEmpty && !stopped {
                condition.wait()
            }
            if stopped && activeSlots.isEmpty {
                condition.unlock()
                return
            }
            while !freeSlotIndices.isEmpty && !pendingQueue.isEmpty {
                let req = pendingQueue.removeFirst()
                let idx: Int
                var startOffset = 0
                if draft == nil, usePrefixCache,
                   let matchPos = freeSlotIndices.firstIndex(where: { slotPrefixCaches[$0].matchesPrefix(of: req.promptTokens) }) {
                    idx = freeSlotIndices.remove(at: matchPos)
                    slotPrefixCaches[idx].restore(into: caches[idx], commandQueue: model.ctx.commandQueue)
                    startOffset = slotPrefixCaches[idx].tokens.count
                } else {
                    idx = freeSlotIndices.removeLast()
                    slotPrefixCaches[idx].tokens = []
                    caches[idx].reset()
                    if idx < draftCaches.count {
                        let P = req.promptTokens.count
                        let keepTail = draftCaches[idx].isRing ? draftCaches[idx].capacity : P
                        draftCaches[idx].reset(startOffset: max(0, P - keepTail))
                    }
                }
                let slot = ActiveSlot(slotIndex: idx, request: req)
                slot.phase = .prefilling(offset: startOffset)
                slot.prefillStartNs = DispatchTime.now().uptimeNanoseconds
                activeSlots.append(slot)
            }
            let queueEmpty = pendingQueue.isEmpty
            activeCount = activeSlots.count
            condition.unlock()

            // Chunked Prefill (with optional DFlash-2 tail tap ingestion)
            if let prefillIdx = activeSlots.firstIndex(where: {
                if case .prefilling = $0.phase { return true } else { return false }
            }) {
                let slot = activeSlots[prefillIdx]
                if case .prefilling(let offset) = slot.phase {
                    let prompt = slot.request.promptTokens
                    let end = min(offset + prefillChunkSize, prompt.count)
                    let chunk = Array(prompt[offset..<end])
                    let cache = caches[slot.slotIndex]
                    do {
                        var tapped = false
                        var tapStart = prompt.count
                        // Only write into the shared `dScratch.tapBuffer` when this slot is the sole active request,
                        // preventing any concurrent client's prefill from contaminating another client's deferred DFlash-2 taps.
                        if activeSlots.count == 1,
                           let d = draft, let dScratch = draftScratch, slot.slotIndex < draftCaches.count {
                            let dc = draftCaches[slot.slotIndex]
                            let keepTail = dc.isRing ? dc.capacity : prompt.count
                            tapStart = max(0, prompt.count - keepTail)
                            let expectedOffset = max(offset, tapStart)
                            let contiguous = (dc.offset == expectedOffset)
                            tapped = contiguous && (end > tapStart)
                            try model.forward(
                                tokens: chunk,
                                cache: cache,
                                scratch: scratch,
                                allLogits: false,
                                tapLayerIds: tapped ? d.config.targetLayerIds : nil,
                                tapOut: tapped ? dScratch.tapBuffer : nil
                            )
                            if tapped {
                                let tapRowBytes = d.config.targetLayerIds.count * D * 2
                                let sliceStart = max(0, tapStart - offset)
                                let sliceCount = chunk.count - sliceStart
                                try d.ingestContext(
                                    tapBuffer: dScratch.tapBuffer,
                                    tapOffsetBytes: sliceStart * tapRowBytes,
                                    count: sliceCount,
                                    cache: dc,
                                    scratch: dScratch
                                )
                            }
                        } else {
                            try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)
                        }

                        if end < prompt.count {
                            slot.phase = .prefilling(offset: end)
                        } else {
                            let now = DispatchTime.now().uptimeNanoseconds
                            slot.prefillSec = Double(now - slot.prefillStartNs) / 1e9
                            slot.decodeStartNs = now
                            if activeSlots.count == 1, draft != nil, slot.slotIndex < draftCaches.count,
                               draftCaches[slot.slotIndex].offset == cache.position {
                                slot.dflashSyncedPos = cache.position
                                slot.dflashPendingCtx = 0
                            } else {
                                slot.dflashSyncedPos = -1
                                slot.dflashPendingCtx = 0
                            }
                            if draft == nil && usePrefixCache && prompt.count >= 8 {
                                slotPrefixCaches[slot.slotIndex].save(tokens: prompt, from: cache, commandQueue: model.ctx.commandQueue)
                            }
                            let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
                            let firstTok = slot.sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)
                            if !emitToken(firstTok, for: slot) || cache.position + 1 >= maxSeqLen {
                                activeSlots.remove(at: prefillIdx)
                                finishSlot(slot)
                            } else {
                                slot.phase = .decoding(nextToken: firstTok)
                            }
                        }
                    } catch {
                        activeSlots.remove(at: prefillIdx)
                        finishSlot(slot, error: error)
                    }
                }
            }

            // Solo DFlash-2 speculative decoding when 1 active client + queue empty + draft synced
            if activeSlots.count == 1,
               queueEmpty,
               case .decoding(let anchor) = activeSlots[0].phase,
               let d = draft,
               let dScratch = draftScratch,
               activeSlots[0].slotIndex < draftCaches.count,
               activeSlots[0].dflashSyncedPos == caches[activeSlots[0].slotIndex].position,
               caches[activeSlots[0].slotIndex].position + draftBlockSize + 2 < maxSeqLen {

                let slot = activeSlots[0]
                let cache = caches[slot.slotIndex]
                let dc = draftCaches[slot.slotIndex]
                let bs = min(draftBlockSize, slot.request.maxTokens - slot.generated.count + 1)

                if bs >= 2 {
                    do {
                        let proposal = try d.propose(
                            anchorToken: anchor,
                            blockSize: bs,
                            pendingTapBuffer: slot.dflashPendingCtx > 0 ? dScratch.tapBuffer : nil,
                            pendingCtxCount: slot.dflashPendingCtx,
                            target: model,
                            cache: dc,
                            scratch: dScratch,
                            temperature: slot.request.sampling.temperature,
                            sampler: slot.sampler
                        )
                        slot.mtpDrafted += proposal.draftTokens.count

                        let startPos = cache.position
                        let verifyBatch = [anchor] + proposal.draftTokens
                        try model.forward(
                            tokens: verifyBatch,
                            cache: cache,
                            scratch: scratch,
                            allLogits: true,
                            tapLayerIds: d.config.targetLayerIds,
                            tapOut: dScratch.tapBuffer
                        )
                        let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: bs * V)
                        let (accepted, bonus) = DFlash2Verify.verify(
                            proposal: proposal,
                            targetLogitsPtr: logitsPtr,
                            vocabSize: V,
                            sampling: slot.request.sampling,
                            recentTokens: slot.generated,
                            sampler: slot.sampler
                        )
                        slot.mtpAccepted += accepted
                        cache.position = startPos + accepted + 1
                        slot.dflashSyncedPos = cache.position
                        slot.dflashPendingCtx = accepted + 1

                        var doneSlot = false
                        for j in 0..<accepted {
                            if !emitToken(proposal.draftTokens[j], for: slot) { doneSlot = true; break }
                        }
                        if doneSlot || !emitToken(bonus, for: slot) || cache.position + 1 >= maxSeqLen {
                            activeSlots.remove(at: 0)
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: bonus)
                        }
                    } catch {
                        activeSlots.remove(at: 0)
                        finishSlot(slot, error: error)
                    }
                    condition.lock()
                    activeCount = activeSlots.count
                    condition.unlock()
                    continue
                }
            }

            // Continuous Batched Decode across ALL active decoding slots
            var decodeSlots: [ActiveSlot] = []
            var batchItems: [(token: Int32, cache: MuseGlimmerCache)] = []
            for slot in activeSlots {
                if case .decoding(let tok) = slot.phase {
                    decodeSlots.append(slot)
                    batchItems.append((token: tok, cache: caches[slot.slotIndex]))
                }
            }

            if !decodeSlots.isEmpty {
                do {
                    try model.forwardBatch(items: batchItems, scratch: scratch)
                    let allLogits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: decodeSlots.count * V)

                    var finishedIds = Set<ObjectIdentifier>()
                    for (bIdx, slot) in decodeSlots.enumerated() {
                        let rowPtr = allLogits.advanced(by: bIdx * V)
                        let nextTok = slot.sampler.sample(logitsPtr: rowPtr, vocabSize: V, params: slot.request.sampling, recentTokens: slot.generated)

                        if !emitToken(nextTok, for: slot) || caches[slot.slotIndex].position + 1 >= maxSeqLen {
                            finishedIds.insert(ObjectIdentifier(slot))
                            finishSlot(slot)
                        } else {
                            slot.phase = .decoding(nextToken: nextTok)
                        }
                    }
                    if !finishedIds.isEmpty {
                        activeSlots.removeAll { finishedIds.contains(ObjectIdentifier($0)) }
                    }
                } catch {
                    for slot in decodeSlots { finishSlot(slot, error: error) }
                    let failedIds = Set(decodeSlots.map { ObjectIdentifier($0) })
                    activeSlots.removeAll { failedIds.contains(ObjectIdentifier($0)) }
                }
            }

            condition.lock()
            activeCount = activeSlots.count
            condition.unlock()
        }
    }
}
