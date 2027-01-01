import Foundation
import Metal

// MARK: - DFlash-2 Configuration

public struct DFlash2Config: Sendable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let vocabSize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float

    public let blockSize: Int
    public let maskTokenId: Int32
    public let targetLayerIds: [Int]
    public let numTargetLayers: Int

    public let slidingWindow: Int
    public let layerTypes: [MuseGlimmerLayerType]
    public let isCausal: Bool

    public let convKernelSize: Int
    public let convGroupSize: Int
    public let selectorRank: Int
    public let selectorTopK: Int

    public let inputEmbeddingScale: Float
    public let outputMultiplier: Float
    public let finalLogitSoftcapping: Float

    public let isBF16: Bool
    public let defaultQuant: QuantizationSpec
    public let layerQuantOverrides: [String: QuantizationSpec]

    public var precisionLabel: String {
        isBF16 ? "BF16" : "\(defaultQuant.bits)-bit MLX"
    }

    public func quantSpec(for tensorPrefix: String) -> QuantizationSpec {
        layerQuantOverrides[tensorPrefix] ?? defaultQuant
    }

    /// Small synthetic DFlash-2 config matching `MuseGlimmerConfig.tinyTest()` for CPU-vs-GPU self-tests.
    public static func tinyTest(bits: Int = 4, blockSize: Int = 6) -> DFlash2Config {
        DFlash2Config(
            hiddenSize: 128,
            intermediateSize: 256,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 64,
            vocabSize: 512,
            rmsNormEps: 1e-5,
            ropeTheta: 500_000.0,
            blockSize: blockSize,
            maskTokenId: 506,
            targetLayerIds: [0, 2],
            numTargetLayers: 4,
            slidingWindow: 12,
            layerTypes: [.slidingAttention, .slidingAttention],
            isCausal: false,
            convKernelSize: 2,
            convGroupSize: 16,
            selectorRank: 32,
            selectorTopK: 8,
            inputEmbeddingScale: 1.0,
            outputMultiplier: 1.0,
            finalLogitSoftcapping: 0.0,
            isBF16: false,
            defaultQuant: QuantizationSpec(groupSize: 64, bits: bits, mode: "affine"),
            layerQuantOverrides: [:]
        )
    }

    public static func load(from directory: URL) throws -> DFlash2Config {
        let url = directory.appendingPathComponent("config.json")
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
        guard size > 0 && size <= 16 * 1024 * 1024 else {
            throw Q4MetalError.invalidModel("DFlash-2 config.json size (\(size)) invalid")
        }
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Q4MetalError.invalidModel("Malformed DFlash-2 config.json")
        }
        let dflash = (root["dflash_config"] as? [String: Any]) ?? [:]
        let ropeDict = (root["rope_parameters"] as? [String: Any]) ?? [:]

        func intVal(_ key: String, _ def: Int, in dict: [String: Any] = root) -> Int {
            (dict[key] as? NSNumber)?.intValue ?? def
        }
        func floatVal(_ key: String, _ def: Float, in dict: [String: Any] = root) -> Float {
            (dict[key] as? NSNumber)?.floatValue ?? def
        }
        func boolVal(_ key: String, _ def: Bool, in dict: [String: Any] = root) -> Bool {
            (dict[key] as? Bool) ?? def
        }

        let numLayers = intVal("num_hidden_layers", 5)
        guard (1...64).contains(numLayers) else {
            throw Q4MetalError.invalidModel("Invalid DFlash-2 config.json: num_hidden_layers out of range: \(numLayers)")
        }
        let layerTypes: [MuseGlimmerLayerType]
        if let raw = root["layer_types"] as? [String], raw.count == numLayers {
            var parsedTypes: [MuseGlimmerLayerType] = []
            parsedTypes.reserveCapacity(numLayers)
            for s in raw {
                guard let lt = MuseGlimmerLayerType(rawValue: s) else {
                    throw Q4MetalError.invalidModel("Invalid DFlash-2 config.json: unknown layer_type '\(s)'")
                }
                parsedTypes.append(lt)
            }
            layerTypes = parsedTypes
        } else {
            layerTypes = Array(repeating: .slidingAttention, count: numLayers)
        }

        let targetLayerIds: [Int]
        if let rawIds = dflash["target_layer_ids"] as? [NSNumber], !rawIds.isEmpty {
            guard rawIds.count <= 32 else {
                throw Q4MetalError.invalidModel("Invalid DFlash-2 config.json: target_layer_ids count \(rawIds.count) exceeds 32")
            }
            targetLayerIds = rawIds.map { $0.intValue }
        } else {
            targetLayerIds = [1, 13, 25, 37, 49]
        }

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

        let maxTapId = targetLayerIds.max() ?? 0
        let defaultNumTargetLayers = max(40, min(max(maxTapId, 0), 254) + 2)
        let numTargetLayers = intVal("num_target_layers", intVal("num_target_layers", defaultNumTargetLayers, in: dflash), in: root)

        let rawMaskId = intVal("mask_token_id", 201_818, in: dflash)
        guard let maskTokenId = Int32(exactly: rawMaskId) else {
            throw Q4MetalError.invalidModel("Invalid DFlash-2 config.json: mask_token_id out of Int32 range: \(rawMaskId)")
        }
        let ropeTheta = floatVal("rope_theta", floatVal("rope_theta", 500_000.0, in: root), in: ropeDict)
        let cfg = DFlash2Config(
            hiddenSize: intVal("hidden_size", 6656),
            intermediateSize: intVal("intermediate_size", 19_968),
            numHiddenLayers: numLayers,
            numAttentionHeads: intVal("num_attention_heads", 32),
            numKeyValueHeads: intVal("num_key_value_heads", 8),
            headDim: intVal("head_dim", 128),
            vocabSize: intVal("vocab_size", 202_048),
            rmsNormEps: floatVal("rms_norm_eps", 1e-5),
            ropeTheta: ropeTheta,
            blockSize: intVal("block_size", intVal("block_size", 16, in: root), in: dflash),
            maskTokenId: maskTokenId,
            targetLayerIds: targetLayerIds,
            numTargetLayers: numTargetLayers,
            slidingWindow: intVal("sliding_window", 2048),
            layerTypes: layerTypes,
            isCausal: boolVal("is_causal", false),
            convKernelSize: intVal("conv_kernel_size", 2, in: dflash),
            convGroupSize: intVal("conv_group_size", 16, in: dflash),
            selectorRank: intVal("selector_rank", 256, in: dflash),
            selectorTopK: intVal("selector_top_k", 16, in: dflash),
            inputEmbeddingScale: floatVal("input_embedding_scale", 1.0, in: dflash),
            outputMultiplier: floatVal("output_multiplier", 1.0, in: dflash),
            finalLogitSoftcapping: floatVal("final_logit_softcapping", floatVal("final_logit_softcapping", 0.0, in: root), in: dflash),
            isBF16: isBF16,
            defaultQuant: defaultQuant,
            layerQuantOverrides: overrides
        )
        try cfg.validate()
        return cfg
    }

    public func validate() throws {
        func check(_ cond: Bool, _ msg: String) throws {
            if !cond { throw Q4MetalError.invalidModel("Invalid DFlash-2 config.json: \(msg)") }
        }
        try check((1...1_000_000).contains(vocabSize), "vocab_size out of range")
        try check((64...32768).contains(hiddenSize) && hiddenSize % 64 == 0, "hidden_size invalid")
        try check((64...65536).contains(intermediateSize) && intermediateSize % 64 == 0, "intermediate_size invalid")
        try check((1...64).contains(numHiddenLayers) && layerTypes.count == numHiddenLayers, "num_hidden_layers invalid")
        try check((1...256).contains(numAttentionHeads) && (1...256).contains(numKeyValueHeads) && numAttentionHeads % numKeyValueHeads == 0, "invalid GQA heads")
        try check(headDim == 64 || headDim == 128, "unsupported head_dim: \(headDim)")
        try check((2...32).contains(blockSize), "block_size out of range: \(blockSize)")
        try check(Int(maskTokenId) >= 0 && Int(maskTokenId) < vocabSize, "mask_token_id out of range")
        try check(!targetLayerIds.isEmpty && targetLayerIds.count <= 32, "target_layer_ids count out of range")
        try check((1...256).contains(numTargetLayers), "num_target_layers out of range")
        try check(Set(targetLayerIds).count == targetLayerIds.count, "duplicate target_layer_ids")
        for lid in targetLayerIds {
            try check((0..<numTargetLayers).contains(lid), "target_layer_id \(lid) out of range 0..<\(numTargetLayers)")
        }
        try check(convKernelSize >= 1 && convKernelSize <= 8, "conv_kernel_size invalid")
        try check(convGroupSize >= 1 && hiddenSize % convGroupSize == 0, "conv_group_size must divide hidden_size")
        try check((1...2048).contains(selectorRank), "selector_rank invalid")
        try check((1...128).contains(selectorTopK) && selectorTopK <= vocabSize, "selector_top_k invalid")
        try check((2...1_048_576).contains(slidingWindow), "sliding_window invalid")
        try check(rmsNormEps.isFinite && rmsNormEps > 0, "invalid rms_norm_eps")
        try check(ropeTheta.isFinite && ropeTheta > 0, "invalid rope_theta")
        try check(inputEmbeddingScale.isFinite && inputEmbeddingScale > 0, "invalid input_embedding_scale")
        try check(outputMultiplier.isFinite && outputMultiplier > 0, "invalid output_multiplier")
        try check(finalLogitSoftcapping.isFinite && finalLogitSoftcapping >= 0, "invalid final_logit_softcapping")
        if !isBF16 {
            for spec in [defaultQuant] + Array(layerQuantOverrides.values) {
                try check(spec.bits == 3 || spec.bits == 4 || spec.bits == 6 || spec.bits == 8, "unsupported quantization bits: \(spec.bits)")
                try check(spec.groupSize == 64, "unsupported quantization group_size: \(spec.groupSize)")
            }
        }
    }
}

// MARK: - Weights

public struct DFlash2ConvWeights: @unchecked Sendable {
    public let baseKernel: TensorView     // BF16 [2, kernelSize, hiddenSize]
    public let kernelProj: LinearWeight   // [2 * kernelSize * groups, hiddenSize]
}

public struct DFlash2LayerWeights: @unchecked Sendable {
    public let layerIndex: Int
    public let layerType: MuseGlimmerLayerType

    public let inputLayernorm: TensorView
    public let postAttentionLayernorm: TensorView

    public let qProj: LinearWeight
    public let kProj: LinearWeight
    public let vProj: LinearWeight
    public let oProj: LinearWeight
    public let qNorm: TensorView
    public let kNorm: TensorView

    public let mlpGateProj: LinearWeight
    public let mlpUpProj: LinearWeight
    public let mlpDownProj: LinearWeight

    public let attentionConv: DFlash2ConvWeights
    public let mlpConv: DFlash2ConvWeights
}

// MARK: - Cache & Scratchpad

/// 5-layer ring-buffered context KV cache for DFlash-2 (`slidingWindow - 1 = 2047` tokens per layer).
public final class DFlash2Cache: @unchecked Sendable {
    public let config: DFlash2Config
    public let capacity: Int
    public let isRing: Bool
    /// Exclusive end absolute position of verified target context stored in this cache.
    public var offset: Int = 0
    /// Oldest valid absolute position currently present in this cache.
    public var ctxStartPos: Int = 0

    public let kCache: [MTLBuffer]
    public let vCache: [MTLBuffer]

    public init(ctx: MetalContext, config: DFlash2Config, maxSeqLen: Int = 8192) throws {
        self.config = config
        let allSliding = config.layerTypes.allSatisfy { $0 == .slidingAttention }
        let cap: Int
        if allSliding {
            cap = max(2, config.slidingWindow - 1)
            self.isRing = true
        } else {
            cap = maxSeqLen
            self.isRing = false
        }
        self.capacity = cap

        let bytesPerTok = config.numKeyValueHeads * config.headDim * 2
        var ks: [MTLBuffer] = []
        var vs: [MTLBuffer] = []
        ks.reserveCapacity(config.numHiddenLayers)
        vs.reserveCapacity(config.numHiddenLayers)
        for _ in 0..<config.numHiddenLayers {
            ks.append(try ctx.makeBuffer(length: cap * bytesPerTok))
            vs.append(try ctx.makeBuffer(length: cap * bytesPerTok))
        }
        self.kCache = ks
        self.vCache = vs
    }

    public func reset(startOffset: Int = 0) {
        self.offset = startOffset
        self.ctxStartPos = startOffset
    }
}

public final class DFlash2Scratchpad: @unchecked Sendable {
    public let maxBlock: Int
    public let maxCtxChunk: Int
    public let tokenIds: MTLBuffer        // [maxBlock] Int32
    public let hidden: MTLBuffer          // [maxBlock, D] FP32 residual stream (matches BF16 dynamic range)
    public let hNorm: MTLBuffer           // [maxBlock, D] FP16
    public let convDynProj: MTLBuffer     // [maxBlock, 2 * K * groups] FP16
    public let convBuf: MTLBuffer         // [maxBlock, D] FP16
    public let subOut: MTLBuffer          // [maxBlock, D] FP16
    public let hCtx: MTLBuffer            // [maxCtxChunk, D] FP16
    public let ctxKProj: MTLBuffer        // [maxCtxChunk, kvDim] FP16
    public let ctxVProj: MTLBuffer        // [maxCtxChunk, kvDim] FP16
    public let propQProj: MTLBuffer       // [maxBlock, qDim] FP16
    public let propKProj: MTLBuffer       // [maxBlock, kvDim] FP16
    public let propVProj: MTLBuffer       // [maxBlock, kvDim] FP16
    public let propQ: MTLBuffer           // [maxBlock, qDim] FP16
    public let propK: MTLBuffer           // [maxBlock, kvDim] FP16
    public let propV: MTLBuffer           // [maxBlock, kvDim] FP16
    public let attnOut: MTLBuffer         // [maxBlock, qDim] FP16
    public let mlpGate: MTLBuffer         // [maxBlock, inter] FP16
    public let mlpUp: MTLBuffer           // [maxBlock, inter] FP16
    public let logits: MTLBuffer          // [maxBlock, vocabSize] FP16
    public let selectorHidden: MTLBuffer  // [maxBlock, selectorRank] FP16
    public let tapBuffer: MTLBuffer       // [maxCtxChunk, numTaps * D] FP16

    public init(ctx: MetalContext, config: DFlash2Config, maxBlock: Int = 16, maxCtxChunk: Int = 512) throws {
        self.maxBlock = maxBlock
        self.maxCtxChunk = maxCtxChunk
        let L = maxBlock
        let S = maxCtxChunk
        let D = config.hiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        let groups = D / config.convGroupSize
        let convProjDim = 2 * config.convKernelSize * groups

        tokenIds = try ctx.makeBuffer(length: L * 4)
        hidden = try ctx.makeBuffer(length: L * D * 4)
        hNorm = try ctx.makeBuffer(length: L * D * 2)
        convDynProj = try ctx.makeBuffer(length: L * convProjDim * 2)
        convBuf = try ctx.makeBuffer(length: L * D * 2)
        subOut = try ctx.makeBuffer(length: L * D * 2)

        hCtx = try ctx.makeBuffer(length: S * D * 2)
        ctxKProj = try ctx.makeBuffer(length: S * kvDim * 2)
        ctxVProj = try ctx.makeBuffer(length: S * kvDim * 2)

        propQProj = try ctx.makeBuffer(length: L * qDim * 2)
        propKProj = try ctx.makeBuffer(length: L * kvDim * 2)
        propVProj = try ctx.makeBuffer(length: L * kvDim * 2)
        propQ = try ctx.makeBuffer(length: L * qDim * 2)
        propK = try ctx.makeBuffer(length: L * kvDim * 2)
        propV = try ctx.makeBuffer(length: L * kvDim * 2)
        attnOut = try ctx.makeBuffer(length: L * qDim * 2)

        mlpGate = try ctx.makeBuffer(length: L * config.intermediateSize * 2)
        mlpUp = try ctx.makeBuffer(length: L * config.intermediateSize * 2)
        logits = try ctx.makeBuffer(length: L * config.vocabSize * 2)
        selectorHidden = try ctx.makeBuffer(length: L * config.selectorRank * 2)
        tapBuffer = try ctx.makeBuffer(length: S * config.targetLayerIds.count * D * 2)
    }
}

// MARK: - DFlash-2 Model

public final class DFlash2Model: @unchecked Sendable {
    public let ctx: MetalContext
    public let kernels: Q4Kernels
    public let config: DFlash2Config
    public let safetensors: ShardedSafetensors?

    public let fc: LinearWeight
    public let hiddenNorm: TensorView
    public let layers: [DFlash2LayerWeights]
    public let finalNorm: TensorView

    public let selectorHiddenProj: LinearWeight
    public let predecessorCodebook: TensorView // BF16 [vocabSize, selectorRank]
    public let successorCodebook: TensorView   // BF16 [vocabSize, selectorRank]

    public init(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: DFlash2Config,
        safetensors: ShardedSafetensors?,
        fc: LinearWeight,
        hiddenNorm: TensorView,
        layers: [DFlash2LayerWeights],
        finalNorm: TensorView,
        selectorHiddenProj: LinearWeight,
        predecessorCodebook: TensorView,
        successorCodebook: TensorView
    ) {
        self.ctx = ctx
        self.kernels = kernels
        self.config = config
        self.safetensors = safetensors
        self.fc = fc
        self.hiddenNorm = hiddenNorm
        self.layers = layers
        self.finalNorm = finalNorm
        self.selectorHiddenProj = selectorHiddenProj
        self.predecessorCodebook = predecessorCodebook
        self.successorCodebook = successorCodebook
    }

    public static func load(directory: URL, ctx: MetalContext, kernels: Q4Kernels) throws -> DFlash2Model {
        let cfg = try DFlash2Config.load(from: directory)
        let st = try ShardedSafetensors(directory: directory, device: ctx.device)

        func loadLinear(_ name: String, out: Int, inF: Int) throws -> LinearWeight {
            if st.tensor("\(name).scales", requireGPUAlignment: false) != nil {
                let t = try st.quantized(name, spec: cfg.quantSpec(for: name))
                guard t.numExperts == 1, t.outFeatures == out, t.inFeatures == inF else {
                    throw Q4MetalError.invalidModel("DFlash-2 quantized shape mismatch for \(name): got [\(t.outFeatures), \(t.inFeatures)], expected [\(out), \(inF)]")
                }
                return .quantized(t)
            } else {
                let tv = try st.requireTensor("\(name).weight")
                guard tv.dtype == .bf16, tv.shape.count == 2, tv.shape[0] == out, tv.shape[1] == inF else {
                    throw Q4MetalError.invalidModel("DFlash-2 BF16 shape mismatch for \(name).weight: \(tv.dtype.rawValue) \(tv.shape), expected BF16 [\(out), \(inF)]")
                }
                return .bf16(tv)
            }
        }

        func loadNorm(_ name: String, len: Int, requireBF16: Bool = false) throws -> TensorView {
            let t = try st.requireTensor(name)
            let validDtype = requireBF16 ? (t.dtype == .bf16) : (t.dtype == .bf16 || t.dtype == .f16)
            guard validDtype, t.elementCount == len else {
                throw Q4MetalError.invalidModel("DFlash-2 norm mismatch for \(name): \(t.dtype.rawValue) count=\(t.elementCount), expected \(requireBF16 ? "BF16" : "BF16/F16") [\(len)]")
            }
            return t
        }

        func loadCodebook(_ baseName: String) throws -> TensorView {
            let t: TensorView
            if let tv = st.tensor("\(baseName).weight", requireGPUAlignment: true) {
                t = tv
            } else {
                t = try st.requireTensor(baseName, requireGPUAlignment: true)
            }
            guard t.dtype == .bf16, (t.offset & 1) == 0, t.shape.count == 2, t.shape[0] == cfg.vocabSize, t.shape[1] == cfg.selectorRank else {
                throw Q4MetalError.invalidModel("DFlash-2 codebook mismatch for \(baseName): \(t.dtype.rawValue) \(t.shape), expected aligned BF16 [\(cfg.vocabSize), \(cfg.selectorRank)]")
            }
            return t
        }

        let D = cfg.hiddenSize
        let qDim = cfg.numAttentionHeads * cfg.headDim
        let kvDim = cfg.numKeyValueHeads * cfg.headDim
        let inter = cfg.intermediateSize
        let convProjOut = 2 * cfg.convKernelSize * (D / cfg.convGroupSize)

        let fc = try loadLinear("fc", out: D, inF: cfg.targetLayerIds.count * D)
        let hiddenNorm = try loadNorm("hidden_norm.weight", len: D)
        let finalNorm = try loadNorm("norm.weight", len: D)
        let selectorHiddenProj = try loadLinear("candidate_selector.hidden_projection", out: cfg.selectorRank, inF: D)
        let predCB = try loadCodebook("candidate_selector.predecessor_codebook")
        let succCB = try loadCodebook("candidate_selector.successor_codebook")

        var loadedLayers: [DFlash2LayerWeights] = []
        loadedLayers.reserveCapacity(cfg.numHiddenLayers)
        for l in 0..<cfg.numHiddenLayers {
            let lp = "layers.\(l)."
            let attnBase = try st.requireTensor("\(lp)attention_conv.base_kernel")
            guard attnBase.dtype == .bf16, attnBase.elementCount == 2 * cfg.convKernelSize * D else {
                throw Q4MetalError.invalidModel("DFlash-2 attention_conv.base_kernel mismatch at layer \(l)")
            }
            let mlpBase = try st.requireTensor("\(lp)mlp_conv.base_kernel")
            guard mlpBase.dtype == .bf16, mlpBase.elementCount == 2 * cfg.convKernelSize * D else {
                throw Q4MetalError.invalidModel("DFlash-2 mlp_conv.base_kernel mismatch at layer \(l)")
            }

            loadedLayers.append(DFlash2LayerWeights(
                layerIndex: l,
                layerType: cfg.layerTypes[l],
                inputLayernorm: try loadNorm("\(lp)input_layernorm.weight", len: D),
                postAttentionLayernorm: try loadNorm("\(lp)post_attention_layernorm.weight", len: D),
                qProj: try loadLinear("\(lp)self_attn.q_proj", out: qDim, inF: D),
                kProj: try loadLinear("\(lp)self_attn.k_proj", out: kvDim, inF: D),
                vProj: try loadLinear("\(lp)self_attn.v_proj", out: kvDim, inF: D),
                oProj: try loadLinear("\(lp)self_attn.o_proj", out: D, inF: qDim),
                qNorm: try loadNorm("\(lp)self_attn.q_norm.weight", len: cfg.headDim, requireBF16: true),
                kNorm: try loadNorm("\(lp)self_attn.k_norm.weight", len: cfg.headDim, requireBF16: true),
                mlpGateProj: try loadLinear("\(lp)mlp.gate_proj", out: inter, inF: D),
                mlpUpProj: try loadLinear("\(lp)mlp.up_proj", out: inter, inF: D),
                mlpDownProj: try loadLinear("\(lp)mlp.down_proj", out: D, inF: inter),
                attentionConv: DFlash2ConvWeights(
                    baseKernel: attnBase,
                    kernelProj: try loadLinear("\(lp)attention_conv.kernel_projection", out: convProjOut, inF: D)
                ),
                mlpConv: DFlash2ConvWeights(
                    baseKernel: mlpBase,
                    kernelProj: try loadLinear("\(lp)mlp_conv.kernel_projection", out: convProjOut, inF: D)
                )
            ))
        }

        return DFlash2Model(
            ctx: ctx,
            kernels: kernels,
            config: cfg,
            safetensors: st,
            fc: fc,
            hiddenNorm: hiddenNorm,
            layers: loadedLayers,
            finalNorm: finalNorm,
            selectorHiddenProj: selectorHiddenProj,
            predecessorCodebook: predCB,
            successorCodebook: succCB
        )
    }

    /// Strictly validates that this DFlash-2 drafter matches the target Muse Glimmer model dimensions and layer bounds.
    /// Prevents GPU/CPU out-of-bounds access when a mismatched or untrusted `--draft` directory is supplied.
    public func validateCompatibility(with target: MuseGlimmerModel) throws {
        guard config.hiddenSize == target.config.hiddenSize else {
            throw Q4MetalError.invalidModel("DFlash-2 hidden_size (\(config.hiddenSize)) does not match target (\(target.config.hiddenSize))")
        }
        guard config.vocabSize == target.config.vocabSize else {
            throw Q4MetalError.invalidModel("DFlash-2 vocab_size (\(config.vocabSize)) does not match target (\(target.config.vocabSize))")
        }
        for lid in config.targetLayerIds {
            guard lid >= 0 && lid < target.config.numHiddenLayers else {
                throw Q4MetalError.invalidModel("DFlash-2 target_layer_id \(lid) out of bounds for target layers (0..<\(target.config.numHiddenLayers))")
            }
        }
    }

    /// Strictly validates that this DFlash-2 drafter matches a Qwen4 target model (`attn_mix` tapped at layers `id + 1`).
    public func validateCompatibility(with target: Qwen4Model) throws {
        guard config.hiddenSize == target.config.hiddenSize else {
            throw Q4MetalError.invalidModel("DFlash-2 hidden_size (\(config.hiddenSize)) does not match Qwen4 target (\(target.config.hiddenSize))")
        }
        guard config.vocabSize == target.config.vocabSize else {
            throw Q4MetalError.invalidModel("DFlash-2 vocab_size (\(config.vocabSize)) does not match Qwen4 target (\(target.config.vocabSize))")
        }
        for lid in config.targetLayerIds {
            let tapLayer = lid + 1
            guard tapLayer >= 0 && tapLayer < target.config.numHiddenLayers else {
                throw Q4MetalError.invalidModel("DFlash-2 Qwen4 tap layer \(tapLayer) (target_layer_id \(lid) + 1) out of bounds 0..<\(target.config.numHiddenLayers)")
            }
        }
    }

    /// Returns the 0-based Qwen4 decoder layer indices whose `attn_mix` input corresponds to `target_layer_ids` (`id + 1`).
    public var qwen4AttnMixTapLayers: [Int] {
        config.targetLayerIds.map { $0 + 1 }
    }

    /// Ingests `S` verified target context hidden-state slices from `tapBuffer` (`[S, numTaps * D]`) into `cache`.
    public func ingestContext(
        tapBuffer: MTLBuffer,
        tapOffsetBytes: Int = 0,
        count S: Int,
        cache: DFlash2Cache,
        scratch: DFlash2Scratchpad
    ) throws {
        guard S > 0 && S <= scratch.maxCtxChunk else {
            throw Q4MetalError.invalidModel("DFlash-2 ingestContext count \(S) exceeds maxCtxChunk \(scratch.maxCtxChunk)")
        }
        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        let D = config.hiddenSize
        let startPos = cache.offset
        let ringCap = cache.isRing ? cache.capacity : 0

        // h_ctx = hidden_norm(fc(target_hidden))
        kernels.encodeLinear(encoder: enc, x: tapBuffer, xOffset: tapOffsetBytes, weight: fc, y: scratch.hCtx, M: S)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeGlimmerRMSNorm(
            encoder: enc, x: scratch.hCtx, weight: hiddenNorm, y: scratch.hCtx,
            M: S, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
        )
        enc.memoryBarrier(scope: .buffers)

        for l in 0..<config.numHiddenLayers {
            let layer = layers[l]
            kernels.encodeLinear(encoder: enc, x: scratch.hCtx, weight: layer.kProj, y: scratch.ctxKProj, M: S)
            kernels.encodeLinear(encoder: enc, x: scratch.hCtx, weight: layer.vProj, y: scratch.ctxVProj, M: S)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeDFlashPrepCtxKVCache(
                encoder: enc,
                kProj: scratch.ctxKProj,
                vProj: scratch.ctxVProj,
                kNormW: layer.kNorm,
                kCache: cache.kCache[l],
                vCache: cache.vCache[l],
                S: S,
                startPos: startPos,
                numKVHeads: config.numKeyValueHeads,
                headDim: config.headDim,
                cacheCapacity: ringCap,
                ropeTheta: config.ropeTheta,
                eps: config.rmsNormEps
            )
            enc.memoryBarrier(scope: .buffers)
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        cache.offset += S
        if cache.isRing {
            cache.ctxStartPos = max(cache.ctxStartPos, cache.offset - cache.capacity)
        }
    }

    public struct Proposal: Sendable {
        public let draftTokens: [Int32]
        /// Per-position candidate token IDs `[numDrafts][topK]` (used for lossless stochastic rejection sampling).
        public let candidateIds: [[Int32]]
        /// Per-position candidate probabilities `[numDrafts][topK]` (non-empty when `temperature > 0`).
        public let candidateProbs: [[Float]]
    }

    /// Runs ONE parallel 5-layer DFlash-2 forward pass over `[anchorToken, mask, ..., mask]` (length `blockSize`)
    /// plus `CandidateSelector` path walk to propose `blockSize - 1` coherent draft tokens.
    public func propose(
        anchorToken: Int32,
        blockSize: Int,
        pendingTapBuffer: MTLBuffer?,
        pendingCtxCount: Int,
        target: MuseGlimmerModel,
        cache: DFlash2Cache,
        scratch: DFlash2Scratchpad,
        temperature: Float,
        sampler: Sampler
    ) throws -> Proposal {
        try propose(
            anchorToken: anchorToken,
            blockSize: blockSize,
            pendingTapBuffer: pendingTapBuffer,
            pendingCtxCount: pendingCtxCount,
            targetEmbed: target.embedTokens,
            targetLMHead: target.lmHead,
            cache: cache,
            scratch: scratch,
            temperature: temperature,
            sampler: sampler
        )
    }

    public func propose(
        anchorToken: Int32,
        blockSize: Int,
        pendingTapBuffer: MTLBuffer?,
        pendingCtxCount: Int,
        targetEmbed: LinearWeight,
        targetLMHead: LinearWeight,
        cache: DFlash2Cache,
        scratch: DFlash2Scratchpad,
        temperature: Float,
        sampler: Sampler
    ) throws -> Proposal {
        let L = min(blockSize, scratch.maxBlock)
        guard L >= 2 else {
            return Proposal(draftTokens: [], candidateIds: [], candidateProbs: [])
        }
        guard anchorToken >= 0 && Int(anchorToken) < config.vocabSize else {
            throw Q4MetalError.invalidModel("DFlash-2 anchorToken \(anchorToken) out of vocab range 0..<\(config.vocabSize)")
        }
        guard pendingCtxCount >= 0 && pendingCtxCount <= scratch.maxCtxChunk else {
            throw Q4MetalError.invalidModel("DFlash-2 pendingCtxCount \(pendingCtxCount) exceeds maxCtxChunk \(scratch.maxCtxChunk)")
        }
        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }

        let D = config.hiddenSize
        let numDrafts = L - 1
        let ringCap = cache.isRing ? cache.capacity : 0
        let ctxStartBefore = cache.offset

        // 1. Optional inline ingestion of newly verified target hidden states (0 extra command buffers!)
        let hasNewCtx = (pendingCtxCount > 0 && pendingTapBuffer != nil)
        if hasNewCtx, let tapBuf = pendingTapBuffer {
            kernels.encodeLinear(encoder: enc, x: tapBuf, weight: fc, y: scratch.hCtx, M: pendingCtxCount)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGlimmerRMSNorm(
                encoder: enc, x: scratch.hCtx, weight: hiddenNorm, y: scratch.hCtx,
                M: pendingCtxCount, hiddenSize: D, eps: config.rmsNormEps, centered: false, addToResidual: false
            )
            enc.memoryBarrier(scope: .buffers)
        }

        let ctxEndPos = ctxStartBefore + (hasNewCtx ? pendingCtxCount : 0)
        let effectiveCtxStart = cache.isRing ? max(cache.ctxStartPos, ctxEndPos - cache.capacity) : cache.ctxStartPos

        // 2. Embed proposal block `[anchorToken, mask, ..., mask]` using target's UN-NORMED `embed_tokens`!
        let tokPtr = scratch.tokenIds.contents().bindMemory(to: Int32.self, capacity: L)
        tokPtr[0] = anchorToken
        for i in 1..<L { tokPtr[i] = config.maskTokenId }

        kernels.encodeEmbedLookupWeight(encoder: enc, tokenIds: scratch.tokenIds, embed: targetEmbed, out: scratch.hNorm, M: L, hiddenSize: D)
        enc.memoryBarrier(scope: .buffers)
        kernels.encodeDFlashHalfToFloat(encoder: enc, src: scratch.hNorm, dst: scratch.hidden, count: L * D)
        enc.memoryBarrier(scope: .buffers)

        let attnScale = 1.0 / sqrt(Float(config.headDim))

        // 3. Five DFlash-2 Decoder Layers
        for l in 0..<config.numHiddenLayers {
            let layer = layers[l]

            // 3a. Project new context K/V into this layer's ring cache (if any)
            if hasNewCtx {
                kernels.encodeLinear(encoder: enc, x: scratch.hCtx, weight: layer.kProj, y: scratch.ctxKProj, M: pendingCtxCount)
                kernels.encodeLinear(encoder: enc, x: scratch.hCtx, weight: layer.vProj, y: scratch.ctxVProj, M: pendingCtxCount)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeDFlashPrepCtxKVCache(
                    encoder: enc,
                    kProj: scratch.ctxKProj,
                    vProj: scratch.ctxVProj,
                    kNormW: layer.kNorm,
                    kCache: cache.kCache[l],
                    vCache: cache.vCache[l],
                    S: pendingCtxCount,
                    startPos: ctxStartBefore,
                    numKVHeads: config.numKeyValueHeads,
                    headDim: config.headDim,
                    cacheCapacity: ringCap,
                    ropeTheta: config.ropeTheta,
                    eps: config.rmsNormEps
                )
                enc.memoryBarrier(scope: .buffers)
            }

            // 3b. Pre-attention RMSNorm (FP32 residual -> FP16) -> attention_conv.prepare
            kernels.encodeDFlashRMSNormF32ToF16(
                encoder: enc, x: scratch.hidden, weight: layer.inputLayernorm, y: scratch.hNorm,
                M: L, hiddenSize: D, eps: config.rmsNormEps
            )
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.attentionConv.kernelProj, y: scratch.convDynProj, M: L)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeDFlashGroupedDynamicConv(
                encoder: enc, hidden: scratch.hNorm, dynProj: scratch.convDynProj, baseKernel: layer.attentionConv.baseKernel,
                out: scratch.convBuf, L: L, hiddenSize: D,
                kernelSize: config.convKernelSize, groupSize: config.convGroupSize, phase: 0
            )
            enc.memoryBarrier(scope: .buffers)

            // 3c. Proposal Q, K, V projections + QK-Norm/RoPE + cross-block attention
            kernels.encodeLinear(encoder: enc, x: scratch.convBuf, weight: layer.qProj, y: scratch.propQProj, M: L)
            kernels.encodeLinear(encoder: enc, x: scratch.convBuf, weight: layer.kProj, y: scratch.propKProj, M: L)
            kernels.encodeLinear(encoder: enc, x: scratch.convBuf, weight: layer.vProj, y: scratch.propVProj, M: L)
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeDFlashPrepPropQKV(
                encoder: enc,
                qProj: scratch.propQProj, kProj: scratch.propKProj, vProj: scratch.propVProj,
                qNormW: layer.qNorm, kNormW: layer.kNorm,
                qOut: scratch.propQ, propKOut: scratch.propK, propVOut: scratch.propV,
                L: L, startPos: ctxEndPos,
                numQHeads: config.numAttentionHeads, numKVHeads: config.numKeyValueHeads, headDim: config.headDim,
                ropeTheta: config.ropeTheta, eps: config.rmsNormEps
            )
            enc.memoryBarrier(scope: .buffers)

            let win = (layer.layerType == .slidingAttention) ? config.slidingWindow : 0
            kernels.encodeDFlashBlockAttention(
                encoder: enc,
                q: scratch.propQ,
                ctxKCache: cache.kCache[l],
                ctxVCache: cache.vCache[l],
                propK: scratch.propK,
                propV: scratch.propV,
                out: scratch.attnOut,
                L: L,
                ctxStartPos: effectiveCtxStart,
                ctxEndPos: ctxEndPos,
                numQHeads: config.numAttentionHeads,
                numKVHeads: config.numKeyValueHeads,
                headDim: config.headDim,
                windowSize: win,
                cacheCapacity: ringCap,
                isCausal: config.isCausal,
                scale: attnScale
            )
            enc.memoryBarrier(scope: .buffers)

            // 3d. o_proj -> fused attention_conv.finish + FP32 residual add
            kernels.encodeLinear(encoder: enc, x: scratch.attnOut, weight: layer.oProj, y: scratch.subOut, M: L)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeDFlashGroupedDynamicConvAddF32(
                encoder: enc, hidden: scratch.subOut, dynProj: scratch.convDynProj, baseKernel: layer.attentionConv.baseKernel,
                residual: scratch.hidden, L: L, hiddenSize: D,
                kernelSize: config.convKernelSize, groupSize: config.convGroupSize, phase: 1
            )
            enc.memoryBarrier(scope: .buffers)

            // 3e. Post-attention RMSNorm (FP32 residual -> FP16) -> mlp_conv.prepare -> SwiGLU MLP -> fused mlp_conv.finish + FP32 residual add
            kernels.encodeDFlashRMSNormF32ToF16(
                encoder: enc, x: scratch.hidden, weight: layer.postAttentionLayernorm, y: scratch.hNorm,
                M: L, hiddenSize: D, eps: config.rmsNormEps
            )
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: layer.mlpConv.kernelProj, y: scratch.convDynProj, M: L)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeDFlashGroupedDynamicConv(
                encoder: enc, hidden: scratch.hNorm, dynProj: scratch.convDynProj, baseKernel: layer.mlpConv.baseKernel,
                out: scratch.convBuf, L: L, hiddenSize: D,
                kernelSize: config.convKernelSize, groupSize: config.convGroupSize, phase: 0
            )
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeLinear(encoder: enc, x: scratch.convBuf, weight: layer.mlpGateProj, y: scratch.mlpGate, M: L)
            kernels.encodeLinear(encoder: enc, x: scratch.convBuf, weight: layer.mlpUpProj, y: scratch.mlpUp, M: L)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeSwiGLUMul(encoder: enc, gate: scratch.mlpGate, up: scratch.mlpUp, out: scratch.mlpGate, count: L * config.intermediateSize)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeLinear(encoder: enc, x: scratch.mlpGate, weight: layer.mlpDownProj, y: scratch.subOut, M: L)
            enc.memoryBarrier(scope: .buffers)

            kernels.encodeDFlashGroupedDynamicConvAddF32(
                encoder: enc, hidden: scratch.subOut, dynProj: scratch.convDynProj, baseKernel: layer.mlpConv.baseKernel,
                residual: scratch.hidden, L: L, hiddenSize: D,
                kernelSize: config.convKernelSize, groupSize: config.convGroupSize, phase: 1
            )
            enc.memoryBarrier(scope: .buffers)
        }

        // 4. Final RMSNorm on draft positions `1 ..< L` (logits_start = 1, FP32 row stride = D * 4) -> shared target lm_head + selector hidden_projection
        kernels.encodeDFlashRMSNormF32ToF16(
            encoder: enc,
            x: scratch.hidden, xOffset: D * 4,
            weight: finalNorm,
            y: scratch.hNorm, yOffset: 0,
            M: numDrafts, hiddenSize: D, eps: config.rmsNormEps
        )
        enc.memoryBarrier(scope: .buffers)

        kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: targetLMHead, y: scratch.logits, M: numDrafts)
        kernels.encodeLinear(encoder: enc, x: scratch.hNorm, weight: selectorHiddenProj, y: scratch.selectorHidden, M: numDrafts)
        if config.outputMultiplier != 1.0 || config.finalLogitSoftcapping > 0 {
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGlimmerLogitSoftcap(
                encoder: enc,
                logits: scratch.logits,
                count: numDrafts * config.vocabSize,
                multiplier: config.outputMultiplier,
                cap: config.finalLogitSoftcapping
            )
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        cache.offset = ctxEndPos
        cache.ctxStartPos = effectiveCtxStart

        // 5. CandidateSelector: top-K unary extraction + sequential low-rank bigram walk (<0.1 ms on CPU!)
        return runCandidateSelector(
            numDrafts: numDrafts,
            anchorToken: anchorToken,
            logitsPtr: scratch.logits.contents().bindMemory(to: Float16.self, capacity: numDrafts * config.vocabSize),
            selHiddenPtr: scratch.selectorHidden.contents().bindMemory(to: Float16.self, capacity: numDrafts * config.selectorRank),
            temperature: temperature,
            sampler: sampler
        )
    }

    /// Runs the exact DFlash-2 CandidateSelector over `[numDrafts, vocabSize]` unary logits and `[numDrafts, rank]` projected hidden states.
    public func runCandidateSelector(
        numDrafts: Int,
        anchorToken: Int32,
        logitsPtr: UnsafePointer<Float16>,
        selHiddenPtr: UnsafePointer<Float16>,
        temperature: Float,
        sampler: Sampler
    ) -> Proposal {
        let V = config.vocabSize
        let K = min(config.selectorTopK, V)
        let R = config.selectorRank

        let predBase = predecessorCodebook.buffer.contents().advanced(by: predecessorCodebook.offset)
            .bindMemory(to: UInt16.self, capacity: V * R)
        let succBase = successorCodebook.buffer.contents().advanced(by: successorCodebook.offset)
            .bindMemory(to: UInt16.self, capacity: V * R)

        @inline(__always)
        func bf16ToFloat(_ raw: UInt16) -> Float {
            Float(bitPattern: UInt32(raw) << 16)
        }

        var path = [Int32]()
        path.reserveCapacity(numDrafts)
        var allCandidates = [[Int32]]()
        allCandidates.reserveCapacity(numDrafts)
        var allProbs = [[Float]]()
        if temperature > 1e-5 { allProbs.reserveCapacity(numDrafts) }

        var pred = (anchorToken >= 0 && Int(anchorToken) < V) ? anchorToken : 0
        var predTimesH = [Float](repeating: 0, count: R)

        for pos in 0..<numDrafts {
            // Top-K unary logits for this position
            let row = logitsPtr.advanced(by: pos * V)
            var topVals = [Float](repeating: -.infinity, count: K)
            var topIds = [Int32](repeating: 0, count: K)
            var minPos = 0
            var minVal: Float = -.infinity

            for v in 0..<V {
                let x = Float(row[v])
                if x.isFinite && x > minVal {
                    topVals[minPos] = x
                    topIds[minPos] = Int32(v)
                    minVal = topVals[0]
                    minPos = 0
                    for j in 1..<K {
                        if topVals[j] < minVal {
                            minVal = topVals[j]
                            minPos = j
                        }
                    }
                }
            }

            // Compute predecessor_codebook[pred] * h_proj[pos]
            let safePred = (pred >= 0 && Int(pred) < V) ? Int(pred) : 0
            let pOff = safePred * R
            let hOff = pos * R
            for r in 0..<R {
                predTimesH[r] = bf16ToFloat(predBase[pOff + r]) * Float(selHiddenPtr[hOff + r])
            }

            // Score each of K candidates: unary[k] + dot(predTimesH, successor_codebook[cand[k]])
            var scores = [Float](repeating: 0, count: K)
            var bestIdx = 0
            var bestScore: Float = -.infinity
            for k in 0..<K {
                let safeCand = (topIds[k] >= 0 && Int(topIds[k]) < V) ? Int(topIds[k]) : 0
                let cOff = safeCand * R
                var edge: Float = 0
                for r in 0..<R {
                    edge += predTimesH[r] * bf16ToFloat(succBase[cOff + r])
                }
                let sc = topVals[k] + edge
                scores[k] = sc
                if sc > bestScore {
                    bestScore = sc
                    bestIdx = k
                }
            }

            allCandidates.append(topIds)

            if temperature <= 1e-5 {
                pred = topIds[bestIdx]
                path.append(pred)
            } else {
                let invT = 1.0 / temperature
                var probs = [Float](repeating: 0, count: K)
                var sumExp: Float = 0
                for k in 0..<K {
                    let e = exp((scores[k] - bestScore) * invT)
                    probs[k] = e
                    sumExp += e
                }
                let invSum = 1.0 / max(sumExp, 1e-12)
                for k in 0..<K { probs[k] *= invSum }
                allProbs.append(probs)

                let u = sampler.nextUniform()
                var cum: Float = 0
                var chosen = K - 1
                for k in 0..<K {
                    cum += probs[k]
                    if u <= cum { chosen = k; break }
                }
                pred = topIds[chosen]
                path.append(pred)
            }
        }

        return Proposal(draftTokens: path, candidateIds: allCandidates, candidateProbs: allProbs)
    }
}

// MARK: - Synthetic DFlash-2 Builder (for Self-Tests)

public enum SyntheticDFlash2Builder {
    public static func build(
        ctx: MetalContext,
        kernels: Q4Kernels,
        config: DFlash2Config,
        fillRandom: Bool = true
    ) throws -> DFlash2Model {
        let bits = config.defaultQuant.bits
        let gs = config.defaultQuant.groupSize
        let D = config.hiddenSize
        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim
        let inter = config.intermediateSize
        let convProjOut = 2 * config.convKernelSize * (D / config.convGroupSize)

        func makeBF16Rand(_ shape: [Int], seed: UInt64, scale: Float, center: Float) throws -> TensorView {
            let count = shape.reduce(1, *)
            let buf = try ctx.makeBuffer(length: count * 2)
            let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            var s = seed == 0 ? 0x9E3779B97F4A7C15 : seed
            for i in 0..<count {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17
                let u = Float(s & 0xFFFF) / 65535.0 - 0.5
                let v = fillRandom ? (center + u * scale) : center
                p[i] = UInt16(v.bitPattern >> 16)
            }
            return TensorView(buffer: buf, offset: 0, shape: shape, dtype: .bf16)
        }

        let fc = LinearWeight.quantized(try SyntheticQwen4Builder.makeQuantized(
            ctx: ctx, outFeatures: D, inFeatures: config.targetLayerIds.count * D, bits: bits, groupSize: gs, seed: 501, fillRandom: fillRandom
        ))
        let hiddenNorm = try makeBF16Rand([D], seed: 502, scale: 0.2, center: 1.0)
        let finalNorm = try makeBF16Rand([D], seed: 503, scale: 0.2, center: 1.0)
        let selProj = LinearWeight.bf16(try makeBF16Rand([config.selectorRank, D], seed: 504, scale: 0.2, center: 0.0))
        let predCB = try makeBF16Rand([config.vocabSize, config.selectorRank], seed: 505, scale: 0.2, center: 0.0)
        let succCB = try makeBF16Rand([config.vocabSize, config.selectorRank], seed: 506, scale: 0.2, center: 0.0)

        var layers: [DFlash2LayerWeights] = []
        for l in 0..<config.numHiddenLayers {
            let base = UInt64(6000 + l * 64)
            let attnConv = DFlash2ConvWeights(
                baseKernel: try makeBF16Rand([2, config.convKernelSize, D], seed: base + 1, scale: 0.3, center: 0.5),
                kernelProj: .bf16(try makeBF16Rand([convProjOut, D], seed: base + 2, scale: 0.2, center: 0.0))
            )
            let mlpConv = DFlash2ConvWeights(
                baseKernel: try makeBF16Rand([2, config.convKernelSize, D], seed: base + 3, scale: 0.3, center: 0.5),
                kernelProj: .bf16(try makeBF16Rand([convProjOut, D], seed: base + 4, scale: 0.2, center: 0.0))
            )
            layers.append(DFlash2LayerWeights(
                layerIndex: l,
                layerType: config.layerTypes[l],
                inputLayernorm: try makeBF16Rand([D], seed: base + 5, scale: 0.2, center: 1.0),
                postAttentionLayernorm: try makeBF16Rand([D], seed: base + 6, scale: 0.2, center: 1.0),
                qProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: qDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 10, fillRandom: fillRandom)),
                kProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: kvDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 11, fillRandom: fillRandom)),
                vProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: kvDim, inFeatures: D, bits: bits, groupSize: gs, seed: base + 12, fillRandom: fillRandom)),
                oProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: D, inFeatures: qDim, bits: bits, groupSize: gs, seed: base + 13, fillRandom: fillRandom)),
                qNorm: try makeBF16Rand([config.headDim], seed: base + 14, scale: 0.2, center: 1.0),
                kNorm: try makeBF16Rand([config.headDim], seed: base + 15, scale: 0.2, center: 1.0),
                mlpGateProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: inter, inFeatures: D, bits: bits, groupSize: gs, seed: base + 20, fillRandom: fillRandom)),
                mlpUpProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: inter, inFeatures: D, bits: bits, groupSize: gs, seed: base + 21, fillRandom: fillRandom)),
                mlpDownProj: .quantized(try SyntheticQwen4Builder.makeQuantized(ctx: ctx, outFeatures: D, inFeatures: inter, bits: bits, groupSize: gs, seed: base + 22, fillRandom: fillRandom)),
                attentionConv: attnConv,
                mlpConv: mlpConv
            ))
        }

        return DFlash2Model(
            ctx: ctx,
            kernels: kernels,
            config: config,
            safetensors: nil,
            fc: fc,
            hiddenNorm: hiddenNorm,
            layers: layers,
            finalNorm: finalNorm,
            selectorHiddenProj: selProj,
            predecessorCodebook: predCB,
            successorCodebook: succCB
        )
    }
}

// MARK: - Lossless Verification Helper (Greedy + Exact Stochastic Rejection Sampling)

public enum DFlash2Verify {
    /// Verifies `proposal` against `[bs, vocabSize]` target logits.
    /// Returns `(acceptedCount, bonusToken)` preserving 100% exact greedy parity and exact target sampling distribution.
    public static func verify(
        proposal: DFlash2Model.Proposal,
        targetLogitsPtr: UnsafePointer<Float16>,
        vocabSize V: Int,
        sampling: SamplingParams,
        recentTokens: [Int32],
        sampler: Sampler
    ) -> (accepted: Int, bonus: Int32) {
        let gamma = proposal.draftTokens.count
        let isGreedy = (sampling.temperature <= 1e-5 || sampling.topK == 1)

        if isGreedy {
            var accepted = 0
            for j in 0..<gamma {
                let row = targetLogitsPtr.advanced(by: j * V)
                let targetTok = argmaxRow(row, vocabSize: V)
                if targetTok == proposal.draftTokens[j] {
                    accepted += 1
                } else {
                    return (accepted, targetTok)
                }
            }
            let bonus = argmaxRow(targetLogitsPtr.advanced(by: gamma * V), vocabSize: V)
            return (accepted, bonus)
        }

        // Exact lossless rejection sampling against target distribution (temperature + top_k + top_p)
        var accepted = 0
        for j in 0..<gamma {
            let row = targetLogitsPtr.advanced(by: j * V)
            let pDist = targetDistribution(row, vocabSize: V, params: sampling)
            let dTok = proposal.draftTokens[j]
            guard dTok >= 0 && Int(dTok) < V else {
                let bonus = sampler.sample(logitsPtr: row, vocabSize: V, params: sampling, recentTokens: recentTokens)
                return (accepted, bonus)
            }
            let pVal = pDist[Int(dTok)]

            var qVal: Float = 0
            let cands = proposal.candidateIds[j]
            let cProbs = proposal.candidateProbs[j]
            for k in 0..<cands.count where cands[k] == dTok {
                qVal += cProbs[k]
            }

            if qVal <= 0 || sampler.nextUniform() * qVal < pVal {
                accepted += 1
            } else {
                // Residual sampling: max(p - q, 0) normalized
                var residual = pDist
                for k in 0..<cands.count {
                    let id = Int(cands[k])
                    if id >= 0 && id < V {
                        residual[id] = max(0, residual[id] - cProbs[k])
                    }
                }
                var sumRes: Float = 0
                for v in 0..<V { sumRes += residual[v] }
                let bonus: Int32
                if sumRes > 1e-12 {
                    let u = sampler.nextUniform() * sumRes
                    var cum: Float = 0
                    var pick = V - 1
                    for v in 0..<V {
                        cum += residual[v]
                        if u <= cum { pick = v; break }
                    }
                    bonus = Int32(pick)
                } else {
                    bonus = sampler.sample(logitsPtr: row, vocabSize: V, params: sampling, recentTokens: recentTokens)
                }
                return (accepted, bonus)
            }
        }

        let bonusRow = targetLogitsPtr.advanced(by: gamma * V)
        let bonus = sampler.sample(logitsPtr: bonusRow, vocabSize: V, params: sampling, recentTokens: recentTokens)
        return (accepted, bonus)
    }

    @inline(__always)
    private static func argmaxRow(_ row: UnsafePointer<Float16>, vocabSize V: Int) -> Int32 {
        var bestIdx = 0
        var bestVal: Float = -.infinity
        for i in 0..<V {
            let v = Float(row[i])
            if v.isFinite && v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return Int32(bestIdx)
    }

    private static func targetDistribution(_ row: UnsafePointer<Float16>, vocabSize V: Int, params: SamplingParams) -> [Float] {
        let invT = 1.0 / max(params.temperature, 1e-5)
        var dist = [Float](repeating: 0, count: V)
        let k = (params.topK > 0 && params.topK < V) ? params.topK : min(V, 64)

        var topVals = [Float](repeating: -.infinity, count: k)
        var topIds = [Int](repeating: 0, count: k)
        var minPos = 0
        var minVal: Float = -.infinity
        for i in 0..<V {
            let v = Float(row[i])
            if v.isFinite && v > minVal {
                topVals[minPos] = v
                topIds[minPos] = i
                minVal = topVals[0]
                minPos = 0
                for j in 1..<k {
                    if topVals[j] < minVal { minVal = topVals[j]; minPos = j }
                }
            }
        }

        let order = (0..<k).sorted { topVals[$0] > topVals[$1] }
        let maxL = topVals[order[0]]
        var probs = [Float](repeating: 0, count: k)
        var sumExp: Float = 0
        for (rank, idx) in order.enumerated() {
            let e = exp((topVals[idx] - maxL) * invT)
            probs[rank] = e
            sumExp += e
        }
        let invSum = 1.0 / max(sumExp, 1e-12)
        for i in 0..<k { probs[i] *= invSum }

        var cutoff = k
        if params.topP < 1.0 {
            var cum: Float = 0
            for i in 0..<k {
                cum += probs[i]
                if cum >= params.topP { cutoff = i + 1; break }
            }
        }
        var keptSum: Float = 0
        for i in 0..<cutoff { keptSum += probs[i] }
        let norm = 1.0 / max(keptSum, 1e-12)
        for i in 0..<cutoff {
            dist[topIds[order[i]]] = probs[i] * norm
        }
        return dist
    }
}

// MARK: - Muse Glimmer + DFlash-2 Single-Request Generator (for `modrun run --draft`)

public final class MuseGlimmerDFlash2Generator: @unchecked Sendable {
    public let target: MuseGlimmerModel
    public let draft: DFlash2Model
    public let tokenizer: Qwen4Tokenizer
    public let targetCache: MuseGlimmerCache
    public let targetScratch: MuseGlimmerScratchpad
    public let draftCache: DFlash2Cache
    public let draftScratch: DFlash2Scratchpad
    public let blockSize: Int

    public init(
        target: MuseGlimmerModel,
        draft: DFlash2Model,
        tokenizer: Qwen4Tokenizer,
        maxSeqLen: Int = 8192,
        prefillChunk: Int = 512,
        blockSize: Int? = nil
    ) throws {
        try draft.validateCompatibility(with: target)
        let bs = max(2, min(blockSize ?? draft.config.blockSize, 16))
        self.target = target
        self.draft = draft
        self.tokenizer = tokenizer
        self.blockSize = bs
        self.targetCache = try MuseGlimmerCache(ctx: target.ctx, config: target.config, maxSeqLen: maxSeqLen, prefillMargin: max(prefillChunk, bs))
        self.targetScratch = try MuseGlimmerScratchpad(ctx: target.ctx, config: target.config, maxBatch: max(prefillChunk, bs), maxLogitsBatch: max(16, bs))
        self.draftCache = try DFlash2Cache(ctx: target.ctx, config: draft.config, maxSeqLen: maxSeqLen)
        self.draftScratch = try DFlash2Scratchpad(ctx: target.ctx, config: draft.config, maxBlock: bs, maxCtxChunk: max(prefillChunk, bs))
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
        guard promptTokens.count + blockSize + 2 < targetCache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Prompt length \(promptTokens.count) exceeds maxSeqLen \(targetCache.maxSeqLen)")
        }

        tokenizer.resetStreamState()
        targetCache.reset()
        let P = promptTokens.count
        let keepTail = draftCache.isRing ? draftCache.capacity : P
        let tapStart = max(0, P - keepTail)
        draftCache.reset(startOffset: tapStart)

        let sampler = Sampler(seed: sampling.seed)
        let V = target.config.vocabSize
        let D = target.config.hiddenSize
        let tapRowBytes = draft.config.targetLayerIds.count * D * 2

        // 1. Chunked Target Prefill + ingest tail hidden states into DFlash-2 context cache
        let tPrefill0 = DispatchTime.now().uptimeNanoseconds
        var offset = 0
        while offset < P {
            let chunkEnd = min(offset + targetScratch.maxBatch, P)
            let chunk = Array(promptTokens[offset..<chunkEnd])
            let needTaps = (chunkEnd > tapStart)
            try target.forward(
                tokens: chunk,
                cache: targetCache,
                scratch: targetScratch,
                allLogits: false,
                tapLayerIds: needTaps ? draft.config.targetLayerIds : nil,
                tapOut: needTaps ? draftScratch.tapBuffer : nil
            )
            if needTaps {
                let sliceStartInChunk = max(0, tapStart - offset)
                let sliceCount = chunk.count - sliceStartInChunk
                try draft.ingestContext(
                    tapBuffer: draftScratch.tapBuffer,
                    tapOffsetBytes: sliceStartInChunk * tapRowBytes,
                    count: sliceCount,
                    cache: draftCache,
                    scratch: draftScratch
                )
            }
            offset = chunkEnd
        }
        let prefillSec = Double(DispatchTime.now().uptimeNanoseconds - tPrefill0) / 1e9

        // Sample first token from prompt's final logits
        var generated = [Int32]()
        generated.reserveCapacity(min(maxTokens, 4096))
        let tDecode0 = DispatchTime.now().uptimeNanoseconds

        let logitsPtr = targetScratch.logits.contents().bindMemory(to: Float16.self, capacity: blockSize * V)
        var anchor = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)

        func emit(_ tok: Int32) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            generated.append(tok)
            let piece = tokenizer.decodeStreaming(tok, skipSpecial: false)
            if !piece.isEmpty { onToken(tok, piece) }
            return generated.count < maxTokens
        }

        var totalDrafted = 0
        var totalAccepted = 0
        var pendingCtxCount = 0

        if emit(anchor) {
            while generated.count < maxTokens && targetCache.position + blockSize + 2 < targetCache.maxSeqLen {
                let bs = min(blockSize, maxTokens - generated.count + 1)
                if bs <= 1 {
                    try target.forward(tokens: [anchor], cache: targetCache, scratch: targetScratch, allLogits: false)
                    anchor = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)
                    _ = emit(anchor)
                    break
                }

                // 2. Draft bs - 1 tokens in ONE parallel 5-layer DFlash-2 pass
                let proposal = try draft.propose(
                    anchorToken: anchor,
                    blockSize: bs,
                    pendingTapBuffer: pendingCtxCount > 0 ? draftScratch.tapBuffer : nil,
                    pendingCtxCount: pendingCtxCount,
                    target: target,
                    cache: draftCache,
                    scratch: draftScratch,
                    temperature: sampling.temperature,
                    sampler: sampler
                )
                totalDrafted += proposal.draftTokens.count

                // 3. Verify all `bs` tokens in ONE TM=16 Metal 4 NAX target pass!
                let startPos = targetCache.position
                let verifyBatch = [anchor] + proposal.draftTokens
                try target.forward(
                    tokens: verifyBatch,
                    cache: targetCache,
                    scratch: targetScratch,
                    allLogits: true,
                    tapLayerIds: draft.config.targetLayerIds,
                    tapOut: draftScratch.tapBuffer
                )

                let (accepted, bonus) = DFlash2Verify.verify(
                    proposal: proposal,
                    targetLogitsPtr: logitsPtr,
                    vocabSize: V,
                    sampling: sampling,
                    recentTokens: generated,
                    sampler: sampler
                )
                totalAccepted += accepted

                // Zero-cost KV rollback: simply rewind targetCache.position!
                targetCache.position = startPos + accepted + 1
                pendingCtxCount = accepted + 1

                var stopped = false
                for j in 0..<accepted {
                    if !emit(proposal.draftTokens[j]) {
                        stopped = true
                        break
                    }
                }
                if stopped { break }
                if !emit(bonus) { break }
                anchor = bonus
            }
        }

        let tail = tokenizer.flushPendingUTF8()
        if !tail.isEmpty { onToken(-1, tail) }

        let decodeSec = Double(DispatchTime.now().uptimeNanoseconds - tDecode0) / 1e9
        return GenerationStats(
            promptTokens: P,
            generatedTokens: generated.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec,
            mtpDrafted: totalDrafted,
            mtpAccepted: totalAccepted
        )
    }
}

// MARK: - Qwen4 + DFlash-2 Single-Request Generator (Zero-Replay GDN/Conv/PLE Blit Rollback!)

public final class Qwen4DFlash2Generator: @unchecked Sendable {
    public let target: Qwen4Model
    public let draft: DFlash2Model
    public let tokenizer: Qwen4Tokenizer
    public let targetCache: Qwen4Cache
    public let targetScratch: Qwen4Scratchpad
    public let verifyCapture: Qwen4VerifyStateCapture
    public let draftCache: DFlash2Cache
    public let draftScratch: DFlash2Scratchpad
    public let blockSize: Int

    public init(
        target: Qwen4Model,
        draft: DFlash2Model,
        tokenizer: Qwen4Tokenizer,
        maxSeqLen: Int = 8192,
        prefillChunk: Int = 512,
        blockSize: Int? = nil
    ) throws {
        try draft.validateCompatibility(with: target)
        let bs = max(2, min(blockSize ?? draft.config.blockSize, 16))
        self.target = target
        self.draft = draft
        self.tokenizer = tokenizer
        self.blockSize = bs
        self.targetCache = try Qwen4Cache(ctx: target.ctx, config: target.config, maxSeqLen: maxSeqLen)
        self.targetScratch = try Qwen4Scratchpad(ctx: target.ctx, config: target.config, maxBatch: max(prefillChunk, bs), maxSeqLen: maxSeqLen)
        self.verifyCapture = try Qwen4VerifyStateCapture(ctx: target.ctx, config: target.config, maxSteps: max(8, bs))
        self.draftCache = try DFlash2Cache(ctx: target.ctx, config: draft.config, maxSeqLen: maxSeqLen)
        self.draftScratch = try DFlash2Scratchpad(ctx: target.ctx, config: draft.config, maxBlock: bs, maxCtxChunk: max(prefillChunk, bs))
    }

    @discardableResult
    public func generate(
        promptTokens: [Int32],
        maxTokens: Int = 32_768,
        sampling: SamplingParams = .qwen4Default,
        onToken: (Int32, String) -> Void
    ) throws -> GenerationStats {
        guard !promptTokens.isEmpty else {
            throw Q4MetalError.invalidModel("Prompt cannot be empty")
        }
        guard promptTokens.count + blockSize + 2 < targetCache.maxSeqLen else {
            throw Q4MetalError.invalidModel("Prompt length \(promptTokens.count) exceeds maxSeqLen \(targetCache.maxSeqLen)")
        }

        tokenizer.resetStreamState()
        targetCache.reset()
        let P = promptTokens.count
        let keepTail = draftCache.isRing ? draftCache.capacity : P
        let tapStart = max(0, P - keepTail)
        draftCache.reset(startOffset: tapStart)

        let sampler = Sampler(seed: sampling.seed)
        let V = target.config.vocabSize
        let D = target.config.hiddenSize
        let tapLayers = draft.qwen4AttnMixTapLayers
        let tapRowBytes = tapLayers.count * D * 2
        let targetEmbed = LinearWeight.quantized(target.embedTokens)
        let targetLMHead = LinearWeight.quantized(target.lmHead)

        // 1. Chunked Target Prefill + ingest tail `attn_mix` taps into DFlash-2 context cache
        let tPrefill0 = DispatchTime.now().uptimeNanoseconds
        var offset = 0
        while offset < P {
            let chunkEnd = min(offset + targetScratch.maxBatch, P)
            let chunk = Array(promptTokens[offset..<chunkEnd])
            let needTaps = (chunkEnd > tapStart)
            try target.forward(
                tokens: chunk,
                cache: targetCache,
                scratch: targetScratch,
                allLogits: false,
                tapLayerIds: needTaps ? tapLayers : nil,
                tapOut: needTaps ? draftScratch.tapBuffer : nil
            )
            if needTaps {
                let sliceStartInChunk = max(0, tapStart - offset)
                let sliceCount = chunk.count - sliceStartInChunk
                try draft.ingestContext(
                    tapBuffer: draftScratch.tapBuffer,
                    tapOffsetBytes: sliceStartInChunk * tapRowBytes,
                    count: sliceCount,
                    cache: draftCache,
                    scratch: draftScratch
                )
            }
            offset = chunkEnd
        }
        let prefillSec = Double(DispatchTime.now().uptimeNanoseconds - tPrefill0) / 1e9

        var generated = [Int32]()
        generated.reserveCapacity(min(maxTokens, 4096))
        let tDecode0 = DispatchTime.now().uptimeNanoseconds

        let logitsPtr = targetScratch.logits.contents().bindMemory(to: Float16.self, capacity: blockSize * V)
        var anchor = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)

        func emit(_ tok: Int32) -> Bool {
            if tokenizer.eosTokenIds.contains(tok) { return false }
            generated.append(tok)
            let piece = tokenizer.decodeStreaming(tok, skipSpecial: false)
            if !piece.isEmpty { onToken(tok, piece) }
            return generated.count < maxTokens
        }

        var totalDrafted = 0
        var totalAccepted = 0
        var pendingCtxCount = 0

        if emit(anchor) {
            while generated.count < maxTokens && targetCache.position + blockSize + 2 < targetCache.maxSeqLen {
                let bs = min(blockSize, maxTokens - generated.count + 1)
                if bs <= 1 {
                    try target.forward(tokens: [anchor], cache: targetCache, scratch: targetScratch, allLogits: false)
                    anchor = sampler.sample(logitsPtr: logitsPtr, vocabSize: V, params: sampling, recentTokens: generated)
                    _ = emit(anchor)
                    break
                }

                // 2. Parallel 5-layer DFlash-2 draft pass
                let proposal = try draft.propose(
                    anchorToken: anchor,
                    blockSize: bs,
                    pendingTapBuffer: pendingCtxCount > 0 ? draftScratch.tapBuffer : nil,
                    pendingCtxCount: pendingCtxCount,
                    targetEmbed: targetEmbed,
                    targetLMHead: targetLMHead,
                    cache: draftCache,
                    scratch: draftScratch,
                    temperature: sampling.temperature,
                    sampler: sampler
                )
                totalDrafted += proposal.draftTokens.count

                // 3. Single batched Qwen4 verify pass with per-step GDN/conv/PLE state capture -> ZERO REPLAY!
                let startPos = targetCache.position
                let prePLEHist = targetCache.pleTokenHistory
                let verifyBatch = [anchor] + proposal.draftTokens
                try target.forward(
                    tokens: verifyBatch,
                    cache: targetCache,
                    scratch: targetScratch,
                    allLogits: true,
                    verifyCapture: verifyCapture,
                    tapLayerIds: tapLayers,
                    tapOut: draftScratch.tapBuffer
                )

                let (accepted, bonus) = DFlash2Verify.verify(
                    proposal: proposal,
                    targetLogitsPtr: logitsPtr,
                    vocabSize: V,
                    sampling: sampling,
                    recentTokens: generated,
                    sampler: sampler
                )
                totalAccepted += accepted

                // Zero-replay GPU blit commit of exact accepted GDN/conv/PLE state (<0.1 ms!)
                verifyCapture.commitAcceptedStep(
                    stepIdx: accepted,
                    startPos: startPos,
                    initialPLEHistory: prePLEHist,
                    verifyBatch: verifyBatch,
                    into: targetCache,
                    commandQueue: target.ctx.commandQueue
                )
                pendingCtxCount = accepted + 1

                var stopped = false
                for j in 0..<accepted {
                    if !emit(proposal.draftTokens[j]) {
                        stopped = true
                        break
                    }
                }
                if stopped { break }
                if !emit(bonus) { break }
                anchor = bonus
            }
        }

        let tail = tokenizer.flushPendingUTF8()
        if !tail.isEmpty { onToken(-1, tail) }

        let decodeSec = Double(DispatchTime.now().uptimeNanoseconds - tDecode0) / 1e9
        return GenerationStats(
            promptTokens: P,
            generatedTokens: generated.count,
            prefillSeconds: prefillSec,
            decodeSeconds: decodeSec,
            mtpDrafted: totalDrafted,
            mtpAccepted: totalAccepted
        )
    }
}
