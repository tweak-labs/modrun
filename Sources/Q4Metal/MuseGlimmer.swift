import Foundation
import Metal

public enum ModelFamily: String, Sendable {
    case qwen4 = "qwen4"
    case museGlimmer = "muse_glimmer"

    /// Auto-detects the model family from `config.json` in a Hugging Face MLX checkpoint directory.
    public static func detect(directory: URL) throws -> ModelFamily {
        let configURL = directory.appendingPathComponent("config.json")
        let attrs = try FileManager.default.attributesOfItem(atPath: configURL.path)
        let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
        guard size > 0 && size <= 16 * 1024 * 1024 else {
            throw Q4MetalError.invalidModel("Invalid or oversized config.json (\(size) bytes)")
        }
        let data = try Data(contentsOf: configURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Q4MetalError.invalidModel("Malformed config.json")
        }
        let modelType = (root["model_type"] as? String)?.lowercased() ?? ""
        let textType = ((root["text_config"] as? [String: Any])?["model_type"] as? String)?.lowercased() ?? ""
        let archs = (root["architectures"] as? [String]) ?? []

        if modelType.contains("muse_glimmer")
            || textType.contains("muse_glimmer")
            || archs.contains(where: { $0.lowercased().contains("museglimmer") }) {
            return .museGlimmer
        }
        return .qwen4
    }
}

public enum MuseGlimmerLayerType: String, Codable, Sendable {
    case slidingAttention = "sliding_attention"
    case fullAttention = "full_attention"
}

public struct MuseGlimmerConfig: Sendable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let layerTypes: [MuseGlimmerLayerType]
    /// Per-layer RoPE base theta (500,000.0 on sliding layers, 0.0 = NoPE on global layers).
    public let layerRopeTheta: [Float]

    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let slidingWindow: Int
    public let ropeTheta: Float
    public let qkScaleFactor: Float

    public let rmsNormEps: Float
    public let postNormEps: Float
    public let outputMultiplier: Float
    public let finalLogitSoftcapping: Float

    public let bosTokenId: Int
    public let eosTokenIds: [Int]
    public let padTokenId: Int
    public let tieWordEmbeddings: Bool

    public let isBF16: Bool
    public let defaultQuant: QuantizationSpec
    public let layerQuantOverrides: [String: QuantizationSpec]

    public var precisionLabel: String {
        isBF16 ? "BF16" : "\(defaultQuant.bits)-bit MLX"
    }

    public var attentionScale: Float {
        qkScaleFactor / sqrt(Float(headDim))
    }

    public func quantSpec(for tensorPrefix: String) -> QuantizationSpec {
        layerQuantOverrides[tensorPrefix] ?? defaultQuant
    }

    /// Small 4-layer `[sliding, sliding, sliding, full]` synthetic config for fast CPU-vs-GPU self-tests.
    public static func tinyTest(bits: Int = 4, slidingWindow: Int = 4) -> MuseGlimmerConfig {
        let types: [MuseGlimmerLayerType] = [.slidingAttention, .slidingAttention, .slidingAttention, .fullAttention]
        let thetas: [Float] = [500_000.0, 500_000.0, 500_000.0, 0.0]
        return MuseGlimmerConfig(
            vocabSize: 512,
            hiddenSize: 128,
            intermediateSize: 256,
            numHiddenLayers: 4,
            layerTypes: types,
            layerRopeTheta: thetas,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 64,
            slidingWindow: slidingWindow,
            ropeTheta: 500_000.0,
            qkScaleFactor: 3.87,
            rmsNormEps: 1e-5,
            postNormEps: 1e-8,
            outputMultiplier: 0.19611613513818404,
            finalLogitSoftcapping: 20.0,
            bosTokenId: 500,
            eosTokenIds: [501, 502],
            padTokenId: 503,
            tieWordEmbeddings: false,
            isBF16: false,
            defaultQuant: QuantizationSpec(groupSize: 64, bits: bits, mode: "affine"),
            layerQuantOverrides: [:]
        )
    }

    public static func load(from directory: URL) throws -> MuseGlimmerConfig {
        let url = directory.appendingPathComponent("config.json")
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
        guard size > 0 && size <= 16 * 1024 * 1024 else {
            throw Q4MetalError.invalidModel("config.json size (\(size)) invalid or exceeds 16 MB limit")
        }
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Q4MetalError.invalidModel("Malformed config.json")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root

        func intVal(_ key: String, _ def: Int, in dict: [String: Any] = text) -> Int {
            (dict[key] as? NSNumber)?.intValue ?? def
        }
        func floatVal(_ key: String, _ def: Float, in dict: [String: Any] = text) -> Float {
            (dict[key] as? NSNumber)?.floatValue ?? def
        }
        func boolVal(_ key: String, _ def: Bool, in dict: [String: Any] = text) -> Bool {
            (dict[key] as? Bool) ?? def
        }

        let numLayers = intVal("num_hidden_layers", 52)
        guard (1...256).contains(numLayers) else {
            throw Q4MetalError.invalidModel("Invalid Muse Glimmer config.json: num_hidden_layers out of range: \(numLayers)")
        }
        let ropeDict = (text["rope_parameters"] as? [String: Any]) ?? [:]
        let defaultTheta = floatVal("rope_theta", floatVal("rope_theta", 500_000.0, in: text), in: ropeDict)

        var layerTypes: [MuseGlimmerLayerType] = []
        if let rawTypes = text["layer_types"] as? [String], rawTypes.count == numLayers {
            layerTypes.reserveCapacity(numLayers)
            for s in rawTypes {
                guard let lt = MuseGlimmerLayerType(rawValue: s) else {
                    throw Q4MetalError.invalidModel("Invalid Muse Glimmer config.json: unknown layer_type '\(s)'")
                }
                layerTypes.append(lt)
            }
        } else {
            layerTypes.reserveCapacity(numLayers)
            for i in 0..<numLayers {
                layerTypes.append((i + 1) % 4 == 0 ? .fullAttention : .slidingAttention)
            }
        }

        var layerThetas: [Float] = []
        if let rawThetas = text["layer_rope_theta"] as? [NSNumber], rawThetas.count == numLayers {
            layerThetas = rawThetas.map { $0.floatValue }
        } else {
            layerThetas = layerTypes.map { $0 == .slidingAttention ? defaultTheta : 0.0 }
        }

        // Parse quantization policy (ignore boolean `false` entries used by MLX for unquantized norms/vision)
        let qDict = (root["quantization"] as? [String: Any])
            ?? (root["quantization_config"] as? [String: Any])
            ?? [:]
        let isBF16 = qDict.isEmpty
        let defaultQuant = QuantizationSpec(
            groupSize: intVal("group_size", 64, in: qDict),
            bits: intVal("bits", 4, in: qDict),
            mode: (qDict["mode"] as? String) ?? "affine"
        )
        var overrides: [String: QuantizationSpec] = [:]
        for (k, v) in qDict {
            if let sub = v as? [String: Any] {
                overrides[k] = QuantizationSpec(
                    groupSize: intVal("group_size", defaultQuant.groupSize, in: sub),
                    bits: intVal("bits", defaultQuant.bits, in: sub),
                    mode: (sub["mode"] as? String) ?? defaultQuant.mode
                )
            }
        }

        // Merge EOS IDs from config.json and generation_config.json (Muse Glimmer uses [200001, 200008])
        var eosSet: [Int] = []
        func appendEOS(_ raw: Any?) {
            if let arr = raw as? [NSNumber] {
                for n in arr { if !eosSet.contains(n.intValue) { eosSet.append(n.intValue) } }
            } else if let n = raw as? NSNumber {
                if !eosSet.contains(n.intValue) { eosSet.append(n.intValue) }
            }
        }
        appendEOS(text["eos_token_id"])
        appendEOS(root["eos_token_id"])
        let genCfgURL = directory.appendingPathComponent("generation_config.json")
        if FileManager.default.fileExists(atPath: genCfgURL.path),
           let attrs = try? FileManager.default.attributesOfItem(atPath: genCfgURL.path),
           let gSize = (attrs[.size] as? NSNumber)?.intValue,
           gSize > 0 && gSize <= 1024 * 1024,
           let gData = try? Data(contentsOf: genCfgURL),
           let gObj = try? JSONSerialization.jsonObject(with: gData) as? [String: Any] {
            appendEOS(gObj["eos_token_id"])
        }
        if eosSet.isEmpty { eosSet = [200_001, 200_008] }

        let cfg = MuseGlimmerConfig(
            vocabSize: intVal("vocab_size", 202_048),
            hiddenSize: intVal("hidden_size", 6656),
            intermediateSize: intVal("intermediate_size", 19_968),
            numHiddenLayers: numLayers,
            layerTypes: layerTypes,
            layerRopeTheta: layerThetas,
            numAttentionHeads: intVal("num_attention_heads", 32),
            numKeyValueHeads: intVal("num_key_value_heads", 2),
            headDim: intVal("head_dim", 128),
            slidingWindow: intVal("sliding_window", 2048),
            ropeTheta: defaultTheta,
            qkScaleFactor: floatVal("qk_scale_factor", 3.87),
            rmsNormEps: floatVal("rms_norm_eps", 1e-5),
            postNormEps: floatVal("post_norm_eps", 1e-8),
            outputMultiplier: floatVal("output_multiplier", 0.19611613513818404),
            finalLogitSoftcapping: floatVal("final_logit_softcapping", 20.0),
            bosTokenId: intVal("bos_token_id", 200_000),
            eosTokenIds: eosSet,
            padTokenId: intVal("pad_token_id", 200_018),
            tieWordEmbeddings: boolVal("tie_word_embeddings", false),
            isBF16: isBF16,
            defaultQuant: defaultQuant,
            layerQuantOverrides: overrides
        )
        try cfg.validate()
        return cfg
    }

    public func validate() throws {
        func check(_ cond: Bool, _ msg: String) throws {
            if !cond { throw Q4MetalError.invalidModel("Invalid Muse Glimmer config.json: \(msg)") }
        }
        try check((1...1_000_000).contains(vocabSize), "vocab_size out of range: \(vocabSize)")
        try check((64...32768).contains(hiddenSize) && hiddenSize % 64 == 0, "hidden_size must be multiple of 64: \(hiddenSize)")
        try check((64...65536).contains(intermediateSize) && intermediateSize % 64 == 0, "intermediate_size must be multiple of 64: \(intermediateSize)")
        try check((1...256).contains(numHiddenLayers) && layerTypes.count == numHiddenLayers && layerRopeTheta.count == numHiddenLayers, "invalid num_hidden_layers: \(numHiddenLayers)")
        try check((1...256).contains(numAttentionHeads) && (1...256).contains(numKeyValueHeads) && numAttentionHeads % numKeyValueHeads == 0, "invalid GQA head counts")
        try check(headDim == 64 || headDim == 128, "unsupported head_dim: \(headDim)")
        try check((1...1_048_576).contains(slidingWindow), "sliding_window out of range: \(slidingWindow)")
        try check(qkScaleFactor.isFinite && qkScaleFactor > 0, "invalid qk_scale_factor")
        try check(rmsNormEps.isFinite && rmsNormEps > 0 && postNormEps.isFinite && postNormEps > 0, "invalid norm eps")
        try check(outputMultiplier.isFinite && outputMultiplier > 0, "invalid output_multiplier")
        try check(finalLogitSoftcapping.isFinite && finalLogitSoftcapping >= 0, "invalid final_logit_softcapping")
        for theta in layerRopeTheta {
            try check(theta.isFinite && theta >= 0, "invalid layer_rope_theta: \(theta)")
        }
        for spec in [defaultQuant] + Array(layerQuantOverrides.values) {
            try check(spec.bits == 3 || spec.bits == 4 || spec.bits == 6 || spec.bits == 8, "unsupported quantization bits: \(spec.bits)")
            try check(spec.groupSize == 64, "unsupported quantization group_size: \(spec.groupSize)")
        }
    }
}

// MARK: - Weights

/// A linear/embedding weight backed either by MLX affine quantized tensors (4/6/8-bit) or native dense BF16 safetensors.
public enum LinearWeight: @unchecked Sendable {
    case quantized(QuantizedTensor)
    case bf16(TensorView)
}

public struct MuseGlimmerLayerWeights: @unchecked Sendable {
    public let layerIndex: Int
    public let layerType: MuseGlimmerLayerType
    public let ropeTheta: Float

    public let inputLayernorm: TensorView
    public let postAttentionLayernorm: TensorView
    public let preFeedforwardLayernorm: TensorView
    public let postFeedforwardLayernorm: TensorView

    public let qProj: LinearWeight
    public let kProj: LinearWeight
    public let vProj: LinearWeight
    public let gateProj: LinearWeight
    public let oProj: LinearWeight

    public let mlpGateProj: LinearWeight
    public let mlpUpProj: LinearWeight
    public let mlpDownProj: LinearWeight
}

// MARK: - KV Cache & Prefix Cache

/// Persistent KV cache for a single Muse Glimmer sequence.
/// - Sliding-window layers (39/52) use fixed-size ring buffers (`slidingWindow + prefillMargin`),
///   keeping memory constant even at 1M context (~102 MB total across all 39 local layers).
/// - Global NoPE layers (13/52) scale linearly at ~13.3 KB/token per slot.
public final class MuseGlimmerCache: @unchecked Sendable {
    public let config: MuseGlimmerConfig
    public let maxSeqLen: Int
    public let prefillMargin: Int
    public var position: Int = 0

    /// Per-layer KV buffer capacity in tokens (ring buffer capacity for sliding layers, `maxSeqLen` for global layers).
    public let layerCapacities: [Int]
    /// Per-layer ring flag: `> 0` passes ring modulo capacity to Metal kernels, `0` uses linear indexing.
    public let layerRingCapacities: [Int]
    public let kCache: [MTLBuffer]
    public let vCache: [MTLBuffer]

    public init(ctx: MetalContext, config: MuseGlimmerConfig, maxSeqLen: Int = 8192, prefillMargin: Int = 512) throws {
        guard maxSeqLen >= 16 && maxSeqLen <= 1_048_576 else {
            throw Q4MetalError.invalidModel("Invalid maxSeqLen \(maxSeqLen) (expected 16...1048576)")
        }
        self.config = config
        self.maxSeqLen = maxSeqLen
        self.prefillMargin = max(1, prefillMargin)

        let bytesPerTok = config.numKeyValueHeads * config.headDim * 2
        var caps: [Int] = []
        var ringCaps: [Int] = []
        var ks: [MTLBuffer] = []
        var vs: [MTLBuffer] = []
        caps.reserveCapacity(config.numHiddenLayers)
        ringCaps.reserveCapacity(config.numHiddenLayers)
        ks.reserveCapacity(config.numHiddenLayers)
        vs.reserveCapacity(config.numHiddenLayers)

        for l in 0..<config.numHiddenLayers {
            switch config.layerTypes[l] {
            case .slidingAttention:
                let ringTarget = config.slidingWindow + self.prefillMargin
                if maxSeqLen > ringTarget {
                    caps.append(ringTarget)
                    ringCaps.append(ringTarget)
                } else {
                    caps.append(maxSeqLen)
                    ringCaps.append(0)
                }
            case .fullAttention:
                caps.append(maxSeqLen)
                ringCaps.append(0)
            }
            let cap = caps[l]
            ks.append(try ctx.makeBuffer(length: cap * bytesPerTok))
            vs.append(try ctx.makeBuffer(length: cap * bytesPerTok))
        }
        self.layerCapacities = caps
        self.layerRingCapacities = ringCaps
        self.kCache = ks
        self.vCache = vs
    }

    public func reset() {
        position = 0
    }
}

/// Bit-exact prefix cache entry for Muse Glimmer.
/// Global KV layers remain intact in-place up to `tokens.count`; sliding-window layers snapshot
/// the active ring buffer contents so long generations never clobber the cached prompt window.
public final class MuseGlimmerPrefixEntry: @unchecked Sendable {
    public var tokens: [Int32] = []
    private var savedPosition: Int = 0
    private var slidingK: [Int: MTLBuffer] = [:]
    private var slidingV: [Int: MTLBuffer] = [:]
    private let ctx: MetalContext
    private let config: MuseGlimmerConfig

    public init(ctx: MetalContext, config: MuseGlimmerConfig) {
        self.ctx = ctx
        self.config = config
    }

    public func matchesPrefix(of newPrompt: [Int32]) -> Bool {
        guard !tokens.isEmpty, newPrompt.count > tokens.count else { return false }
        for i in 0..<tokens.count {
            if newPrompt[i] != tokens[i] { return false }
        }
        return true
    }

    public func save(tokens: [Int32], from cache: MuseGlimmerCache, commandQueue: MTLCommandQueue) {
        self.tokens = tokens
        self.savedPosition = cache.position

        // Only sliding layers that actually use a ring buffer can ever be overwritten by later generation.
        var ringLayers: [Int] = []
        for l in 0..<config.numHiddenLayers where cache.layerRingCapacities[l] > 0 {
            ringLayers.append(l)
        }
        if ringLayers.isEmpty { return }

        guard let cb = commandQueue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return }
        for l in ringLayers {
            let byteLen = cache.kCache[l].length
            let dstK: MTLBuffer
            let dstV: MTLBuffer
            if let ek = slidingK[l], let ev = slidingV[l], ek.length == byteLen {
                dstK = ek
                dstV = ev
            } else {
                guard let nk = try? ctx.makeBuffer(length: byteLen),
                      let nv = try? ctx.makeBuffer(length: byteLen) else {
                    self.tokens = []
                    blit.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    return
                }
                slidingK[l] = nk
                slidingV[l] = nv
                dstK = nk
                dstV = nv
            }
            blit.copy(from: cache.kCache[l], sourceOffset: 0, to: dstK, destinationOffset: 0, size: byteLen)
            blit.copy(from: cache.vCache[l], sourceOffset: 0, to: dstV, destinationOffset: 0, size: byteLen)
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    public func restore(into cache: MuseGlimmerCache, commandQueue: MTLCommandQueue) {
        cache.position = savedPosition
        guard !slidingK.isEmpty else { return }
        guard let cb = commandQueue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return }
        for (l, srcK) in slidingK {
            guard let srcV = slidingV[l] else { continue }
            blit.copy(from: srcK, sourceOffset: 0, to: cache.kCache[l], destinationOffset: 0, size: srcK.length)
            blit.copy(from: srcV, sourceOffset: 0, to: cache.vCache[l], destinationOffset: 0, size: srcV.length)
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}

// MARK: - Scratchpad

public final class MuseGlimmerScratchpad: @unchecked Sendable {
    public let maxBatch: Int
    public let maxLogitsBatch: Int
    public let tokenIds: MTLBuffer
    public let hidden: MTLBuffer         // [M, D]
    public let hNorm: MTLBuffer          // [M, D]
    public let subOutput: MTLBuffer      // [M, D]
    public let attnQProj: MTLBuffer      // [M, numQ * headDim]
    public let attnKProj: MTLBuffer      // [M, numKV * headDim]
    public let attnVProj: MTLBuffer      // [M, numKV * headDim]
    public let attnQ: MTLBuffer          // [M, numQ * headDim]
    public let attnGate: MTLBuffer       // [M, numQ * headDim]
    public let attnOut: MTLBuffer        // [M, numQ * headDim]
    public let attnPartialOut: MTLBuffer // [8, numQ, 16, headDim] FP32
    public let attnPartialML: MTLBuffer  // [8, numQ, 16, 2] FP32
    public let mlpGate: MTLBuffer        // [M, intermediateSize]
    public let mlpUp: MTLBuffer          // [M, intermediateSize]
    public let logits: MTLBuffer         // [maxLogitsBatch, vocabSize] FP16

    public init(ctx: MetalContext, config: MuseGlimmerConfig, maxBatch: Int = 512, maxLogitsBatch: Int = 16) throws {
        self.maxBatch = maxBatch
        self.maxLogitsBatch = max(1, maxLogitsBatch)
        let M = maxBatch
        let D = config.hiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim

        tokenIds = try ctx.makeBuffer(length: M * 4)
        hidden = try ctx.makeBuffer(length: M * D * 2)
        hNorm = try ctx.makeBuffer(length: M * D * 2)
        subOutput = try ctx.makeBuffer(length: M * D * 2)

        attnQProj = try ctx.makeBuffer(length: M * qDim * 2)
        attnKProj = try ctx.makeBuffer(length: M * kvDim * 2)
        attnVProj = try ctx.makeBuffer(length: M * kvDim * 2)
        attnQ = try ctx.makeBuffer(length: M * qDim * 2)
        attnGate = try ctx.makeBuffer(length: M * qDim * 2)
        attnOut = try ctx.makeBuffer(length: M * qDim * 2)

        let maxSplitM = 8
        let maxSplits = 16
        attnPartialOut = try ctx.makeBuffer(length: maxSplitM * config.numAttentionHeads * maxSplits * config.headDim * 4)
        attnPartialML = try ctx.makeBuffer(length: maxSplitM * config.numAttentionHeads * maxSplits * 2 * 4)

        mlpGate = try ctx.makeBuffer(length: M * config.intermediateSize * 2)
        mlpUp = try ctx.makeBuffer(length: M * config.intermediateSize * 2)
        logits = try ctx.makeBuffer(length: self.maxLogitsBatch * config.vocabSize * 2)
    }
}

// MARK: - Model

public final class MuseGlimmerModel: @unchecked Sendable {
    public let ctx: MetalContext
    public let kernels: Q4Kernels
    public let config: MuseGlimmerConfig
    public let safetensors: ShardedSafetensors?

    public let embedTokens: LinearWeight
    public let layers: [MuseGlimmerLayerWeights]
    public let finalNorm: TensorView
    public let lmHead: LinearWeight

    public init(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: MuseGlimmerConfig,
        safetensors: ShardedSafetensors?,
        embedTokens: LinearWeight,
        layers: [MuseGlimmerLayerWeights],
        finalNorm: TensorView,
        lmHead: LinearWeight
    ) {
        self.ctx = ctx
        self.kernels = kernels
        self.config = config
        self.safetensors = safetensors
        self.embedTokens = embedTokens
        self.layers = layers
        self.finalNorm = finalNorm
        self.lmHead = lmHead
    }

    public static func load(directory: URL, ctx: MetalContext, kernels: Q4Kernels) throws -> MuseGlimmerModel {
        let cfg = try MuseGlimmerConfig.load(from: directory)
        let st = try ShardedSafetensors(directory: directory, device: ctx.device)

        // Auto-detect all three checkpoint key layouts:
        // 1) Official HF BF16: `model.language_model.*` + `lm_head.weight`
        // 2) MLX multimodal:   `language_model.model.*` + `language_model.lm_head.*`
        // 3) Text-only export: `model.*`                + `lm_head.*`
        let modelPrefix: String
        let lmHeadName: String
        if st.tensor("model.language_model.embed_tokens.weight", requireGPUAlignment: false) != nil {
            modelPrefix = "model.language_model."
            lmHeadName = st.tensor("lm_head.weight", requireGPUAlignment: false) != nil ? "lm_head" : "language_model.lm_head"
        } else if st.tensor("language_model.model.embed_tokens.weight", requireGPUAlignment: false) != nil {
            modelPrefix = "language_model.model."
            lmHeadName = st.tensor("language_model.lm_head.weight", requireGPUAlignment: false) != nil ? "language_model.lm_head" : "lm_head"
        } else {
            modelPrefix = "model."
            lmHeadName = "lm_head"
        }

        func checkNorm(_ t: TensorView, len: Int, name: String) throws {
            guard (t.dtype == .bf16 || t.dtype == .f16), t.elementCount == len else {
                throw Q4MetalError.invalidModel("Norm tensor mismatch for \(name): dtype=\(t.dtype.rawValue) count=\(t.elementCount), expected \(len)")
            }
        }
        func loadLinear(_ name: String, out: Int, inF: Int) throws -> LinearWeight {
            if st.tensor("\(name).scales", requireGPUAlignment: false) != nil {
                let t = try st.quantized(name, spec: cfg.quantSpec(for: name))
                guard t.numExperts == 1, t.outFeatures == out, t.inFeatures == inF else {
                    throw Q4MetalError.invalidModel("Quantized weight shape mismatch for \(name): got [\(t.outFeatures), \(t.inFeatures)], expected [\(out), \(inF)]")
                }
                return .quantized(t)
            } else {
                let tv = try st.requireTensor("\(name).weight")
                guard tv.dtype == .bf16, tv.shape.count == 2, tv.shape[0] == out, tv.shape[1] == inF else {
                    throw Q4MetalError.invalidModel("BF16 weight mismatch for \(name).weight: dtype=\(tv.dtype.rawValue) shape=\(tv.shape), expected BF16 [\(out), \(inF)]")
                }
                return .bf16(tv)
            }
        }
        func loadNorm(_ name: String) throws -> TensorView {
            let t = try st.requireTensor(name)
            try checkNorm(t, len: cfg.hiddenSize, name: name)
            return t
        }

        let D = cfg.hiddenSize
        let qDim = cfg.numAttentionHeads * cfg.headDim
        let kvDim = cfg.numKeyValueHeads * cfg.headDim
        let inter = cfg.intermediateSize

        let embed = try loadLinear("\(modelPrefix)embed_tokens", out: cfg.vocabSize, inF: D)
        let finalNorm = try loadNorm("\(modelPrefix)norm.weight")
        let lmHead: LinearWeight
        if st.tensor("\(lmHeadName).weight", requireGPUAlignment: false) != nil {
            lmHead = try loadLinear(lmHeadName, out: cfg.vocabSize, inF: D)
        } else if cfg.tieWordEmbeddings {
            lmHead = embed
        } else {
            throw Q4MetalError.invalidModel("Missing required tensor: \(lmHeadName).weight")
        }

        var loadedLayers: [MuseGlimmerLayerWeights] = []
        loadedLayers.reserveCapacity(cfg.numHiddenLayers)
        for l in 0..<cfg.numHiddenLayers {
            let lp = "\(modelPrefix)layers.\(l)."
            let layer = MuseGlimmerLayerWeights(
                layerIndex: l,
                layerType: cfg.layerTypes[l],
                ropeTheta: cfg.layerRopeTheta[l],
                inputLayernorm: try loadNorm("\(lp)input_layernorm.weight"),
                postAttentionLayernorm: try loadNorm("\(lp)post_attention_layernorm.weight"),
                preFeedforwardLayernorm: try loadNorm("\(lp)pre_feedforward_layernorm.weight"),
                postFeedforwardLayernorm: try loadNorm("\(lp)post_feedforward_layernorm.weight"),
                qProj: try loadLinear("\(lp)self_attn.q_proj", out: qDim, inF: D),
                kProj: try loadLinear("\(lp)self_attn.k_proj", out: kvDim, inF: D),
                vProj: try loadLinear("\(lp)self_attn.v_proj", out: kvDim, inF: D),
                gateProj: try loadLinear("\(lp)self_attn.gate_proj", out: qDim, inF: D),
                oProj: try loadLinear("\(lp)self_attn.o_proj", out: D, inF: qDim),
                mlpGateProj: try loadLinear("\(lp)mlp.gate_proj", out: inter, inF: D),
                mlpUpProj: try loadLinear("\(lp)mlp.up_proj", out: inter, inF: D),
                mlpDownProj: try loadLinear("\(lp)mlp.down_proj", out: D, inF: inter)
            )
            loadedLayers.append(layer)
        }

        return MuseGlimmerModel(
            ctx: ctx,
            kernels: kernels,
            config: cfg,
            safetensors: st,
            embedTokens: embed,
            layers: loadedLayers,
            finalNorm: finalNorm,
            lmHead: lmHead
        )
    }

    /// Runs a single-sequence forward pass (prefill or decode) through all layers in ONE concurrent command encoder.
    /// When `tapLayerIds` and `tapOut` (`[M, tapLayerIds.count * hiddenSize]` FP16) are provided, captures those
    /// 0-based layer outputs in-encoder for DFlash-2 speculative decoding at near-zero overhead.
    public func forward(
        tokens: [Int32],
        cache: MuseGlimmerCache,
        scratch: MuseGlimmerScratchpad,
        allLogits: Bool = false,
        tapLayerIds: [Int]? = nil,
        tapOut: MTLBuffer? = nil
    ) throws {
        let M = tokens.count
        guard M > 0 && M <= scratch.maxBatch else {
            throw Q4MetalError.invalidModel("Token batch size \(M) exceeds scratchpad maxBatch \(scratch.maxBatch)")
        }
        guard !allLogits || M <= scratch.maxLogitsBatch else {
            throw Q4MetalError.invalidModel("allLogits batch \(M) exceeds scratchpad maxLogitsBatch \(scratch.maxLogitsBatch)")
        }
        guard cache.position + M <= cache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Sequence length \(cache.position + M) exceeds cache maxSeqLen \(cache.maxSeqLen)")
        }
        if cache.layerRingCapacities.contains(where: { $0 > 0 }) {
            guard M <= cache.prefillMargin else {
                throw Q4MetalError.invalidModel("Prefill chunk \(M) exceeds sliding-window ring margin \(cache.prefillMargin)")
            }
        }
        if let taps = tapLayerIds, let dst = tapOut, !taps.isEmpty {
            let (rowElems, ov1) = taps.count.multipliedReportingOverflow(by: config.hiddenSize)
            let (totalElems, ov2) = M.multipliedReportingOverflow(by: rowElems)
            let (neededBytes, ov3) = totalElems.multipliedReportingOverflow(by: 2)
            guard !ov1 && !ov2 && !ov3 && dst.length >= neededBytes else {
                throw Q4MetalError.invalidModel("tapOut buffer length (\(dst.length)) smaller than required (\(neededBytes))")
            }
        }
        let V = Int32(config.vocabSize)
        guard tokens.allSatisfy({ $0 >= 0 && $0 < V }) else {
            throw Q4MetalError.invalidModel("Input token ID out of range 0..<\(config.vocabSize)")
        }

        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: M)
        for i in 0..<M { tokPtr[i] = tokens[i] }

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        let D = config.hiddenSize
        let startPos = cache.position
        let attnScale = config.attentionScale

        // 1. Embedding lookup + scaleless embedding RMSNorm
        kernels.encodeEmbedLookupWeight(encoder: enc, tokenIds: scratch.tokenIds, embed: embedTokens, out: scratch.hidden, M: M, hiddenSize: D)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeGlimmerRMSNorm(
            encoder: enc, x: scratch.hidden, weight: nil, y: scratch.hidden,
            M: M, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
        )
        enc.memoryBarrier(scope: .buffers)

        // 2. 52 Dense Decoder Layers
        for l in 0..<config.numHiddenLayers {
            let layer = layers[l]

            // Pre-Attention CenteredRMSNorm: hNorm = norm(hidden) * (1 + w)
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.hidden, weight: layer.inputLayernorm, y: scratch.hNorm,
                M: M, hiddenSize: D, eps: config.rmsNormEps, centered: true, addToResidual: false
            )
            enc.memoryBarrier(scope: .buffers)

            // Concurrent Q, K, V, Gate projections
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.qProj, y: scratch.attnQProj, M: M)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.kProj, y: scratch.attnKProj, M: M)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.vProj, y: scratch.attnVProj, M: M)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.gateProj, y: scratch.attnGate, M: M)
            enc.memoryBarrier(scope: .buffers)

            // Scaleless QK-Norm + RoPE (sliding) / NoPE (global) + ring/linear KV cache update
            let ringCap = cache.layerRingCapacities[l]
            let windowSize = (layer.layerType == .slidingAttention) ? config.slidingWindow : 0
            kernels.encodeGlimmerPrepQKV(
                encoder: enc,
                qProj: scratch.attnQProj,
                kProj: scratch.attnKProj,
                vProj: scratch.attnVProj,
                qOut: scratch.attnQ,
                kCache: cache.kCache[l],
                vCache: cache.vCache[l],
                M: M,
                startPos: startPos,
                numQHeads: config.numAttentionHeads,
                numKVHeads: config.numKeyValueHeads,
                headDim: config.headDim,
                cacheCapacity: ringCap,
                ropeTheta: layer.ropeTheta,
                eps: config.rmsNormEps
            )
            enc.memoryBarrier(scope: .buffers)

            // Gated FlashAttention (sliding or global causal) + Split-KV FlashDecoding on long contexts
            kernels.encodeGlimmerAttention(
                encoder: enc,
                q: scratch.attnQ,
                gate: scratch.attnGate,
                kCache: cache.kCache[l],
                vCache: cache.vCache[l],
                out: scratch.attnOut,
                partialOut: scratch.attnPartialOut,
                partialML: scratch.attnPartialML,
                M: M,
                startPos: startPos,
                numQHeads: config.numAttentionHeads,
                numKVHeads: config.numKeyValueHeads,
                headDim: config.headDim,
                windowSize: windowSize,
                cacheCapacity: ringCap,
                scale: attnScale
            )
            enc.memoryBarrier(scope: .buffers)

            // Output projection + fused post-attention CenteredRMSNorm + residual add
            kernels.encodeLinear(encoder: enc, x: scratch.attnOut, weight: layer.oProj, y: scratch.subOutput, M: M)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.subOutput, weight: layer.postAttentionLayernorm, y: scratch.hidden,
                M: M, hiddenSize: D, eps: config.postNormEps, centered: true, addToResidual: true
            )
            enc.memoryBarrier(scope: .buffers)

            // Pre-Feedforward CenteredRMSNorm
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.hidden, weight: layer.preFeedforwardLayernorm, y: scratch.hNorm,
                M: M, hiddenSize: D, eps: config.rmsNormEps, centered: true, addToResidual: false
            )
            enc.memoryBarrier(scope: .buffers)

            // Dense SwiGLU MLP: gate_proj, up_proj -> silu(gate)*up -> down_proj
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.mlpGateProj, y: scratch.mlpGate, M: M)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.mlpUpProj, y: scratch.mlpUp, M: M)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeSwiGLUMul(encoder: enc, gate: scratch.mlpGate, up: scratch.mlpUp, out: scratch.mlpGate, count: M * config.intermediateSize)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeLinear(encoder: enc, x: scratch.mlpGate, weight: layer.mlpDownProj, y: scratch.subOutput, M: M)
            enc.memoryBarrier(scope: .buffers)

            // Fused post-feedforward CenteredRMSNorm + residual add
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.subOutput, weight: layer.postFeedforwardLayernorm, y: scratch.hidden,
                M: M, hiddenSize: D, eps: config.postNormEps, centered: true, addToResidual: true
            )
            enc.memoryBarrier(scope: .buffers)

            if let taps = tapLayerIds, let dst = tapOut, let tapIdx = taps.firstIndex(of: l) {
                kernels.encodeDFlashCopyTap(
                    encoder: enc,
                    src: scratch.hidden,
                    dst: dst,
                    M: M,
                    hiddenSize: D,
                    tapIdx: tapIdx,
                    numTaps: taps.count
                )
                enc.memoryBarrier(scope: .buffers)
            }
        }

        // 3. Final Standard RMSNorm (with_scale=true, NOT 1+w) + LM Head + Logit Softcap
        let logitsM = allLogits ? M : 1
        let finalSrcOff = allLogits ? 0 : (M - 1) * D * 2
        kernels.encodeGlimmerRMSNorm(
            encoder: enc, x: scratch.hidden, xOffset: finalSrcOff, weight: finalNorm, y: scratch.hNorm, yOffset: 0,
            M: logitsM, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
        )
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: lmHead, y: scratch.logits, M: logitsM)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeGlimmerLogitSoftcap(
            encoder: enc,
            logits: scratch.logits,
            count: logitsM * config.vocabSize,
            multiplier: config.outputMultiplier,
            cap: config.finalLogitSoftcapping
        )

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        cache.position += M
    }

    /// Continuous-batching decode step across `B` independent sequences sharing 1 weight read.
    public func forwardBatch(
        items: [(token: Int32, cache: MuseGlimmerCache)],
        scratch: MuseGlimmerScratchpad
    ) throws {
        let B = items.count
        guard B > 0 && B <= scratch.maxBatch && B <= scratch.maxLogitsBatch else {
            throw Q4MetalError.invalidModel("Continuous batch size \(B) exceeds scratchpad capacity")
        }
        if B == 1 {
            try forward(tokens: [items[0].token], cache: items[0].cache, scratch: scratch, allLogits: true)
            return
        }

        let V = Int32(config.vocabSize)
        for item in items {
            guard item.token >= 0 && item.token < V else {
                throw Q4MetalError.invalidModel("Batch token ID \(item.token) out of range")
            }
            guard item.cache.position + 1 <= item.cache.maxSeqLen else {
                throw Q4MetalError.invalidModel("Batch slot position \(item.cache.position) reached maxSeqLen \(item.cache.maxSeqLen)")
            }
        }

        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: B)
        for b in 0..<B { tokPtr[b] = items[b].token }

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        let D = config.hiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        let attnScale = config.attentionScale

        // 1. Batched embedding + scaleless embed norm
        kernels.encodeEmbedLookupWeight(encoder: enc, tokenIds: scratch.tokenIds, embed: embedTokens, out: scratch.hidden, M: B, hiddenSize: D)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeGlimmerRMSNorm(
            encoder: enc, x: scratch.hidden, weight: nil, y: scratch.hidden,
            M: B, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
        )
        enc.memoryBarrier(scope: .buffers)

        // 2. 52 Layers (shared weight reads across all B slots; per-slot KV attention)
        for l in 0..<config.numHiddenLayers {
            let layer = layers[l]

            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.hidden, weight: layer.inputLayernorm, y: scratch.hNorm,
                M: B, hiddenSize: D, eps: config.rmsNormEps, centered: true, addToResidual: false
            )
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.qProj, y: scratch.attnQProj, M: B)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.kProj, y: scratch.attnKProj, M: B)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.vProj, y: scratch.attnVProj, M: B)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.gateProj, y: scratch.attnGate, M: B)
            enc.memoryBarrier(scope: .buffers)

            let windowSize = (layer.layerType == .slidingAttention) ? config.slidingWindow : 0
            // Per-slot QK-norm/RoPE/KV-store (can run concurrently across slots!)
            for b in 0..<B {
                let c = items[b].cache
                kernels.encodeGlimmerPrepQKV(
                    encoder: enc,
                    qProj: scratch.attnQProj, qProjOffset: b * qDim * 2,
                    kProj: scratch.attnKProj, kProjOffset: b * kvDim * 2,
                    vProj: scratch.attnVProj, vProjOffset: b * kvDim * 2,
                    qOut: scratch.attnQ, qOutOffset: b * qDim * 2,
                    kCache: c.kCache[l],
                    vCache: c.vCache[l],
                    M: 1,
                    startPos: c.position,
                    numQHeads: config.numAttentionHeads,
                    numKVHeads: config.numKeyValueHeads,
                    headDim: config.headDim,
                    cacheCapacity: c.layerRingCapacities[l],
                    ropeTheta: layer.ropeTheta,
                    eps: config.rmsNormEps
                )
            }
            enc.memoryBarrier(scope: .buffers)

            // Per-slot attention (note: serialize split-KV partial buffer per slot when used)
            for b in 0..<B {
                let c = items[b].cache
                kernels.encodeGlimmerAttention(
                    encoder: enc,
                    q: scratch.attnQ, qOffset: b * qDim * 2,
                    gate: scratch.attnGate, gateOffset: b * qDim * 2,
                    kCache: c.kCache[l],
                    vCache: c.vCache[l],
                    out: scratch.attnOut, outOffset: b * qDim * 2,
                    partialOut: scratch.attnPartialOut,
                    partialML: scratch.attnPartialML,
                    M: 1,
                    startPos: c.position,
                    numQHeads: config.numAttentionHeads,
                    numKVHeads: config.numKeyValueHeads,
                    headDim: config.headDim,
                    windowSize: windowSize,
                    cacheCapacity: c.layerRingCapacities[l],
                    scale: attnScale
                )
                if b + 1 < B {
                    enc.memoryBarrier(scope: .buffers)
                }
            }
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeLinear(encoder: enc, x: scratch.attnOut, weight: layer.oProj, y: scratch.subOutput, M: B)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.subOutput, weight: layer.postAttentionLayernorm, y: scratch.hidden,
                M: B, hiddenSize: D, eps: config.postNormEps, centered: true, addToResidual: true
            )
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.hidden, weight: layer.preFeedforwardLayernorm, y: scratch.hNorm,
                M: B, hiddenSize: D, eps: config.rmsNormEps, centered: true, addToResidual: false
            )
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.mlpGateProj, y: scratch.mlpGate, M: B)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.mlpUpProj, y: scratch.mlpUp, M: B)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeSwiGLUMul(encoder: enc, gate: scratch.mlpGate, up: scratch.mlpUp, out: scratch.mlpGate, count: B * config.intermediateSize)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeLinear(encoder: enc, x: scratch.mlpGate, weight: layer.mlpDownProj, y: scratch.subOutput, M: B)
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.subOutput, weight: layer.postFeedforwardLayernorm, y: scratch.hidden,
                M: B, hiddenSize: D, eps: config.postNormEps, centered: true, addToResidual: true
            )
            enc.memoryBarrier(scope: .buffers)
        }

        // 3. Batched final norm + LM head + logit softcap
        kernels.encodeGlimmerRMSNorm(
            encoder: enc, x: scratch.hidden, weight: finalNorm, y: scratch.hNorm,
            M: B, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
        )
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: lmHead, y: scratch.logits, M: B)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeGlimmerLogitSoftcap(
            encoder: enc,
            logits: scratch.logits,
            count: B * config.vocabSize,
            multiplier: config.outputMultiplier,
            cap: config.finalLogitSoftcapping
        )

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        for b in 0..<B { items[b].cache.position += 1 }
    }
}

// MARK: - Synthetic Builder (for CPU-vs-GPU self-tests & benchmarks)

public enum SyntheticMuseGlimmerBuilder {
    public static func build(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: MuseGlimmerConfig,
        fillRandom: Bool = true
    ) throws -> MuseGlimmerModel {
        let bits = config.defaultQuant.bits
        let gs = config.defaultQuant.groupSize
        let D = config.hiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        let inter = config.intermediateSize

        func makeBF16Vec(_ count: Int, val: Float) throws -> TensorView {
            let buf = try ctx.makeBuffer(length: count * 2)
            let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            let raw = UInt16(val.bitPattern >> 16)
            for i in 0..<count { p[i] = raw }
            return TensorView(buffer: buf, offset: 0, shape: [count], dtype: .bf16)
        }

        func makeBF16Rand(_ count: Int, seed: UInt64, scale: Float, center: Float) throws -> TensorView {
            let buf = try ctx.makeBuffer(length: count * 2)
            let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            var s = seed == 0 ? 0x9E3779B97F4A7C15 : seed
            for i in 0..<count {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17
                let u = Float(s & 0xFFFF) / 65535.0 - 0.5
                let v = center + u * scale
                p[i] = UInt16(v.bitPattern >> 16)
            }
            return TensorView(buffer: buf, offset: 0, shape: [count], dtype: .bf16)
        }

        let embed = LinearWeight.quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: config.vocabSize, inFeatures: D, bits: bits, groupSize: gs, seed: 101, fillRandom: fillRandom))
        let lmHead = LinearWeight.quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: config.vocabSize, inFeatures: D, bits: bits, groupSize: gs, seed: 202, fillRandom: fillRandom))
        let finalNorm = fillRandom ? try makeBF16Rand(D, seed: 303, scale: 0.2, center: 1.0) : try makeBF16Vec(D, val: 1.0)

        var layers: [MuseGlimmerLayerWeights] = []
        for l in 0..<config.numHiddenLayers {
            let base = UInt64(1000 + l * 64)
            let inNorm = fillRandom ? try makeBF16Rand(D, seed: base + 1, scale: 0.2, center: 0.0) : try makeBF16Vec(D, val: 0.0)
            let postAttnNorm = fillRandom ? try makeBF16Rand(D, seed: base + 2, scale: 0.2, center: 0.0) : try makeBF16Vec(D, val: 0.0)
            let preFFNorm = fillRandom ? try makeBF16Rand(D, seed: base + 3, scale: 0.2, center: 0.0) : try makeBF16Vec(D, val: 0.0)
            let postFFNorm = fillRandom ? try makeBF16Rand(D, seed: base + 4, scale: 0.2, center: 0.0) : try makeBF16Vec(D, val: 0.0)

            let layer = MuseGlimmerLayerWeights(
                layerIndex: l,
                layerType: config.layerTypes[l],
                ropeTheta: config.layerRopeTheta[l],
                inputLayernorm: inNorm,
                postAttentionLayernorm: postAttnNorm,
                preFeedforwardLayernorm: preFFNorm,
                postFeedforwardLayernorm: postFFNorm,
                qProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: qDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 10, fillRandom: fillRandom)),
                kProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: kvDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 11, fillRandom: fillRandom)),
                vProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: kvDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 12, fillRandom: fillRandom)),
                gateProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: qDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 13, fillRandom: fillRandom)),
                oProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: D, inFeatures: qDim, bits: bits, groupSize: gs, seed: base + 14, fillRandom: fillRandom)),
                mlpGateProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: inter, inFeatures: D, bits: bits, groupSize: gs, seed: base + 20, fillRandom: fillRandom)),
                mlpUpProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: inter, inFeatures: D, bits: bits, groupSize: gs, seed: base + 21, fillRandom: fillRandom)),
                mlpDownProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: D, inFeatures: inter, bits: bits, groupSize: gs, seed: base + 22, fillRandom: fillRandom))
            )
            layers.append(layer)
        }

        return MuseGlimmerModel(
            ctx: ctx,
            kernels: kernels,
            config: config,
            safetensors: nil,
            embedTokens: embed,
            layers: layers,
            finalNorm: finalNorm,
            lmHead: lmHead
        )
    }
}

// MARK: - Single-Request Generator (for `modrun run`)

public final class MuseGlimmerGenerator: @unchecked Sendable {
    public let model: MuseGlimmerModel
    public let tokenizer: Qwen4Tokenizer
    public let cache: MuseGlimmerCache
    public let scratch: MuseGlimmerScratchpad
    private let promptPrefixCache: MuseGlimmerPrefixEntry
    private let convPrefixCache: MuseGlimmerPrefixEntry

    public init(model: MuseGlimmerModel, tokenizer: Qwen4Tokenizer, maxSeqLen: Int = 8192, prefillChunk: Int = 512) throws {
        self.model = model
        self.tokenizer = tokenizer
        self.cache = try MuseGlimmerCache(ctx: model.ctx, config: model.config, maxSeqLen: maxSeqLen, prefillMargin: prefillChunk)
        self.scratch = try MuseGlimmerScratchpad(ctx: model.ctx, config: model.config, maxBatch: prefillChunk, maxLogitsBatch: 4)
        self.promptPrefixCache = MuseGlimmerPrefixEntry(ctx: model.ctx, config: model.config)
        self.convPrefixCache = MuseGlimmerPrefixEntry(ctx: model.ctx, config: model.config)
    }

    public func clearPrefixCache() {
        promptPrefixCache.tokens = []
        convPrefixCache.tokens = []
    }

    @discardableResult
    public func generate(
        promptTokens: [Int32],
        maxTokens: Int = 32_768,
        sampling: SamplingParams = .museGlimmerDefault,
        onToken: (Int32, String) -> Void
    ) throws -> GenerationStats {
        guard !promptTokens.isEmpty else {
            throw Q4MetalError.invalidModel("Prompt cannot be empty")
        }
        guard promptTokens.count < cache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Prompt length \(promptTokens.count) exceeds maxSeqLen \(cache.maxSeqLen)")
        }
        tokenizer.resetStreamState()
        let sampler = Sampler(seed: sampling.seed)
        let V = model.config.vocabSize

        let tPrefill0 = DispatchTime.now().uptimeNanoseconds
        var offset = 0
        if convPrefixCache.matchesPrefix(of: promptTokens) {
            convPrefixCache.restore(into: cache, commandQueue: model.ctx.commandQueue)
            offset = convPrefixCache.tokens.count
        } else if promptPrefixCache.matchesPrefix(of: promptTokens) {
            promptPrefixCache.restore(into: cache, commandQueue: model.ctx.commandQueue)
            offset = promptPrefixCache.tokens.count
        } else {
            cache.reset()
        }

        while offset < promptTokens.count {
            let chunkEnd = min(offset + scratch.maxBatch, promptTokens.count)
            let chunk = Array(promptTokens[offset..<chunkEnd])
            try model.forward(tokens: chunk, cache: cache, scratch: scratch, allLogits: false)
            offset = chunkEnd
        }
        let prefillSec = Double(DispatchTime.now().uptimeNanoseconds - tPrefill0) / 1e9

        if promptTokens.count >= 8 {
            promptPrefixCache.save(tokens: promptTokens, from: cache, commandQueue: model.ctx.commandQueue)
        }

        var generated: [Int32] = []
        generated.reserveCapacity(min(maxTokens, 4096))
        let tDecode0 = DispatchTime.now().uptimeNanoseconds

        let logitsPtr = scratch.logits.contents().bindMemory(to: Float16.self, capacity: V)
        var nextTok = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)

        func emit(_ tok: Int32) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            generated.append(tok)
            let piece = tokenizer.decodeStreaming(tok, skipSpecial: false)
            if !piece.isEmpty { onToken(tok, piece) }
            return generated.count < maxTokens
        }

        if emit(nextTok) {
            while generated.count < maxTokens && cache.position + 1 < cache.maxSeqLen {
                try model.forward(tokens: [nextTok], cache: cache, scratch: scratch, allLogits: false)
                nextTok = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)
                if !emit(nextTok) { break }
            }
        }

        let tail = tokenizer.flushPendingUTF8()
        if !tail.isEmpty { onToken(-1, tail) }

        if generated.count >= 4 {
            convPrefixCache.save(tokens: promptTokens + generated, from: cache, commandQueue: model.ctx.commandQueue)
        }

        let decodeSec = Double(DispatchTime.now().uptimeNanoseconds - tDecode0) / 1e9
        return GenerationStats(
            promptTokens: promptTokens.count,
            generatedTokens: generated.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec,
            mtpDrafted: 0,
            mtpAccepted: 0
        )
    }
}

// MARK: - Unified Model Handle

public enum ModrunModel: @unchecked Sendable {
    case qwen4(Qwen4Model)
    case museGlimmer(MuseGlimmerModel)

    public var family: ModelFamily {
        switch self {
        case .qwen4: return .qwen4
        case .museGlimmer: return .museGlimmer
        }
    }

    public var ctx: MetalContext {
        switch self {
        case .qwen4(let m): return m.ctx
        case .museGlimmer(let m): return m.ctx
        }
    }

    public var vocabSize: Int {
        switch self {
        case .qwen4(let m): return m.config.vocabSize
        case .museGlimmer(let m): return m.config.vocabSize
        }
    }

    public var numHiddenLayers: Int {
        switch self {
        case .qwen4(let m): return m.config.numHiddenLayers
        case .museGlimmer(let m): return m.config.numHiddenLayers
        }
    }

    public var quantBits: Int {
        switch self {
        case .qwen4(let m): return m.config.defaultQuant.bits
        case .museGlimmer(let m): return m.config.defaultQuant.bits
        }
    }

    public var displayName: String {
        switch self {
        case .qwen4: return "Qwen4-35B-A3B"
        case .museGlimmer: return "Muse-Glimmer-1.5"
        }
    }

    public static func load(directory: URL, ctx: MetalContext, kernels: Q4Kernels) throws -> ModrunModel {
        let family = try ModelFamily.detect(directory: directory)
        switch family {
        case .qwen4:
            return .qwen4(try Qwen4Model.load(directory: directory, ctx: ctx, kernels: kernels))
        case .museGlimmer:
            return .museGlimmer(try MuseGlimmerModel.load(directory: directory, ctx: ctx, kernels: kernels))
        }
    }
}
