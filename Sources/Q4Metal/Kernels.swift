import Foundation
import Metal

public struct QLinearParams {
    public var M: UInt32
    public var N: UInt32
    public var K: UInt32
    public var flags: UInt32
    public var scaleOut: Float
}

public struct NormParams {
    public var numGroups: UInt32
    public var groupSize: UInt32
    public var weightStride: UInt32
    public var groupsPerToken: UInt32
    public var eps: Float
}

public struct Conv1dParams {
    public var M: UInt32
    public var channels: UInt32
    public var kernelSize: UInt32
    public var dilation: UInt32
    public var saveSteps: UInt32
}

public struct GDNParams {
    public var M: UInt32
    public var numKHeads: UInt32
    public var numVHeads: UInt32
    public var headKDim: UInt32
    public var headVDim: UInt32
    public var eps: Float
    public var saveSteps: UInt32
}

public struct AttnPrepParams {
    public var M: UInt32
    public var startPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var rotaryDim: UInt32
    public var ropeTheta: Float
    public var eps: Float
}

public struct FlashAttnParams {
    public var M: UInt32
    public var startPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var useTopK: UInt32
    public var topkCount: UInt32
    public var numSplits: UInt32
    public var scale: Float
}

public struct RouterParams {
    public var M: UInt32
    public var numExperts: UInt32
    public var topK: UInt32
    public var normTopK: UInt32
}

public struct MoEParams {
    public var M: UInt32
    public var hiddenSize: UInt32
    public var intermediateSize: UInt32
    public var topK: UInt32
    public var numExperts: UInt32
    public var scalesAreBF16: UInt32
}

public struct QSAIndexerParams {
    public var M: UInt32
    public var startPos: UInt32
    public var nHeads: UInt32
    public var headDim: UInt32
    public var rotaryDim: UInt32
    public var compressRatio: UInt32
    public var budget: UInt32
    public var numBlocks: UInt32
    public var ropeTheta: Float
    public var eps: Float
}

public struct GDNChunkParams {
    public var numChunks: UInt32
    public var numKHeads: UInt32
    public var numVHeads: UInt32
    public var headKDim: UInt32
    public var headVDim: UInt32
    public var eps: Float
}

public struct GlimmerNormParams {
    public var numRows: UInt32
    public var hiddenSize: UInt32
    public var flags: UInt32
    public var eps: Float
}

public struct GlimmerAttnPrepParams {
    public var M: UInt32
    public var startPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var cacheCapacity: UInt32
    public var ropeTheta: Float
    public var eps: Float
}

public struct GlimmerFlashAttnParams {
    public var M: UInt32
    public var startPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var windowSize: UInt32
    public var cacheCapacity: UInt32
    public var numSplits: UInt32
    public var scale: Float
}

public struct GlimmerSoftcapParams {
    public var count: UInt32
    public var multiplier: Float
    public var cap: Float
}

public struct DFlashTapCopyParams {
    public var M: UInt32
    public var D: UInt32
    public var tapIdx: UInt32
    public var numTaps: UInt32
}

public struct DFlashConvParams {
    public var L: UInt32
    public var D: UInt32
    public var kernelSize: UInt32
    public var groupSize: UInt32
    public var phase: UInt32
}

public struct DFlashPrepParams {
    public var M: UInt32
    public var startPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var cacheCapacity: UInt32
    public var ropeTheta: Float
    public var eps: Float
}

public struct DFlashAttnParams {
    public var L: UInt32
    public var ctxStartPos: UInt32
    public var ctxEndPos: UInt32
    public var numQHeads: UInt32
    public var numKVHeads: UInt32
    public var headDim: UInt32
    public var windowSize: UInt32
    public var cacheCapacity: UInt32
    public var isCausal: UInt32
    public var scale: Float
}

/// Pair of compile-time specialized pipelines (one for native F16 scales, one for native BF16 scales).
public struct ScaleSpecializedPipeline: @unchecked Sendable {
    public let f16: MTLComputePipelineState
    public let bf16: MTLComputePipelineState

    public init(ctx: MetalContext, name: String) throws {
        self.f16 = try ctx.pipeline(named: name, scalesAreBF16: false)
        self.bf16 = try ctx.pipeline(named: name, scalesAreBF16: true)
    }

    @inline(__always)
    public func select(dtype: TensorDType) -> MTLComputePipelineState {
        dtype == .bf16 ? bf16 : f16
    }
}

public final class Q4Kernels: @unchecked Sendable {
    public let ctx: MetalContext

    public let q8GemvM1: ScaleSpecializedPipeline
    public let q8GemvM1_4Row: ScaleSpecializedPipeline
    public let q8GemvM1SmallN: ScaleSpecializedPipeline
    public let q8GemmM4: ScaleSpecializedPipeline
    public let q4GemvM1: ScaleSpecializedPipeline
    public let q4GemvM1_4Row: ScaleSpecializedPipeline
    public let q4GemmM4: ScaleSpecializedPipeline
    public let q6GemmM4: ScaleSpecializedPipeline
    public let q3GemmM4: ScaleSpecializedPipeline
    public let q8NAXPrefill: ScaleSpecializedPipeline?
    public let q8NAXInt8Prefill: ScaleSpecializedPipeline?
    public let q4NAXPrefill: ScaleSpecializedPipeline?
    public let q6NAXPrefill: ScaleSpecializedPipeline?
    public let q3NAXPrefill: ScaleSpecializedPipeline?
    public let f16NAXMatmul: MTLComputePipelineState?
    public let i8NAXMatmul: MTLComputePipelineState?
    public let quantizeF16ToI8: MTLComputePipelineState?

    public let rmsNorm1PlusW: MTLComputePipelineState
    public let hcMixCombine: MTLComputePipelineState
    public let q8HCUpMixM1: ScaleSpecializedPipeline
    public let hcResidualInject: MTLComputePipelineState
    public let hcRepeatEmbed: MTLComputePipelineState

    public let causalConv1dSilu: MTLComputePipelineState
    public let gdnRecurrentStep: MTLComputePipelineState
    public let gdnRmsNormGatedSigmoid: MTLComputePipelineState
    public let gdnChunk64PrepUT: MTLComputePipelineState
    public let gdnChunk64NAXScan: MTLComputePipelineState?

    public let qsaPrepQKV: MTLComputePipelineState
    public let qsaFlashAttnGated: MTLComputePipelineState
    public let qsaFlashDecodeSplit: MTLComputePipelineState
    public let qsaFlashDecodeReduce: MTLComputePipelineState
    public let qsaIndexerPrep: MTLComputePipelineState
    public let qsaIndexerCompress: MTLComputePipelineState
    public let qsaIndexerScore: MTLComputePipelineState
    public let qsaIndexerSelectTopK: MTLComputePipelineState

    public let moeRouterTopK: MTLComputePipelineState
    public let moeSwitchGateUpQ8: ScaleSpecializedPipeline
    public let moeSwitchDownCombineQ8: ScaleSpecializedPipeline
    public let moeSwitchGateUpQ4: ScaleSpecializedPipeline
    public let moeSwitchDownCombineQ4: ScaleSpecializedPipeline
    public let moeSwitchGateUpQ6: ScaleSpecializedPipeline
    public let moeSwitchDownCombineQ6: ScaleSpecializedPipeline
    public let moeBuildBuckets: MTLComputePipelineState
    public let moeBatchedGateUpQ8: ScaleSpecializedPipeline
    public let moeBatchedDownQ8: ScaleSpecializedPipeline
    public let moeBatchedGateUpNAXQ8: ScaleSpecializedPipeline?
    public let moeBatchedDownNAXQ8: ScaleSpecializedPipeline?
    public let moeBatchedGateUpNAX32Q8: ScaleSpecializedPipeline?
    public let moeBatchedDownNAX32Q8: ScaleSpecializedPipeline?
    public let moeReduceCombine: MTLComputePipelineState
    public let swigluMul: MTLComputePipelineState

    public let embedLookupQ8: ScaleSpecializedPipeline
    public let embedLookupQ4: ScaleSpecializedPipeline
    public let embedLookupQ6: ScaleSpecializedPipeline
    public let embedLookupQ3: ScaleSpecializedPipeline
    public let pleSignedSqrtGate: MTLComputePipelineState
    public let add3Inplace: MTLComputePipelineState

    // BF16 dense, GPU quantizer, MTP stream add, and GPU argmax kernels
    public let bf16GemvM1: MTLComputePipelineState
    public let add2Out: MTLComputePipelineState
    public let bf16MoeGateUp: MTLComputePipelineState
    public let bf16MoeDownCombine: MTLComputePipelineState
    public let gpuArgmaxStage1: MTLComputePipelineState
    public let gpuArgmaxStage2: MTLComputePipelineState
    public let quantizeBF16ToQ8: MTLComputePipelineState
    public let requantizeQ8ToQ4: ScaleSpecializedPipeline
    public let mtpAddEmbedStreams: MTLComputePipelineState
    public let copyHalfBuf: MTLComputePipelineState

    // Muse Glimmer 1.5 kernels
    public let glimmerRMSNorm: MTLComputePipelineState
    public let glimmerPrepQKV: MTLComputePipelineState
    public let glimmerFlashAttnGated: MTLComputePipelineState
    public let glimmerFlashDecodeSplit: MTLComputePipelineState
    public let glimmerFlashDecodeReduce: MTLComputePipelineState
    public let glimmerLogitSoftcap: MTLComputePipelineState

    // Native BF16 kernels
    public let embedLookupBF16: MTLComputePipelineState
    public let bf16GemmM4: MTLComputePipelineState
    public let bf16NAXPrefill: MTLComputePipelineState?

    // Dedicated TM=16 Metal 4 NAX Verify kernels (M=5..31)
    public let bf16NAXM16: MTLComputePipelineState?
    public let q8NAXM16: ScaleSpecializedPipeline?
    public let q6NAXM16: ScaleSpecializedPipeline?
    public let q4NAXM16: ScaleSpecializedPipeline?
    public let q3NAXM16: ScaleSpecializedPipeline?

    // DFlash-2 speculative drafter kernels
    public let dflashCopyTap: MTLComputePipelineState
    public let dflashGroupedDynamicConv: MTLComputePipelineState
    public let dflashHalfToFloat: MTLComputePipelineState
    public let dflashGroupedDynamicConvAddF32: MTLComputePipelineState
    public let dflashRMSNormF32ToF16: MTLComputePipelineState
    public let dflashPrepCtxKVCache: MTLComputePipelineState
    public let dflashPrepPropQKV: MTLComputePipelineState
    public let dflashBlockAttn: MTLComputePipelineState

    public init(ctx: MetalContext) throws {
        self.ctx = ctx
        self.q8GemvM1 = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_gemv_m1")
        self.q8GemvM1_4Row = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_gemv_m1_4row")
        self.q8GemvM1SmallN = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_gemv_m1_small_n")
        self.q8GemmM4 = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_gemm_m4")
        self.q4GemvM1 = try ScaleSpecializedPipeline(ctx: ctx, name: "q4_gemv_m1")
        self.q4GemvM1_4Row = try ScaleSpecializedPipeline(ctx: ctx, name: "q4_gemv_m1_4row")
        self.q4GemmM4 = try ScaleSpecializedPipeline(ctx: ctx, name: "q4_gemm_m4")
        self.q6GemmM4 = try ScaleSpecializedPipeline(ctx: ctx, name: "q6_gemm_m4")
        self.q3GemmM4 = try ScaleSpecializedPipeline(ctx: ctx, name: "q3_gemm_m4")
        if ctx.capabilities.supportsMetal4 {
            self.q8NAXPrefill = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_linear_nax_prefill")
            self.q8NAXInt8Prefill = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_linear_nax_int8_prefill")
            self.q4NAXPrefill = try ScaleSpecializedPipeline(ctx: ctx, name: "q4_linear_nax_prefill")
            self.q6NAXPrefill = try ScaleSpecializedPipeline(ctx: ctx, name: "q6_linear_nax_prefill")
            self.q3NAXPrefill = try ScaleSpecializedPipeline(ctx: ctx, name: "q3_linear_nax_prefill")
            self.f16NAXMatmul = try ctx.pipeline(named: "f16_matmul_nax")
            self.i8NAXMatmul = try ctx.pipeline(named: "i8_matmul_nax")
            self.quantizeF16ToI8 = try ctx.pipeline(named: "quantize_f16_to_i8_g64")
        } else {
            self.q8NAXPrefill = nil
            self.q8NAXInt8Prefill = nil
            self.q4NAXPrefill = nil
            self.q6NAXPrefill = nil
            self.q3NAXPrefill = nil
            self.f16NAXMatmul = nil
            self.i8NAXMatmul = nil
            self.quantizeF16ToI8 = nil
        }

        self.rmsNorm1PlusW = try ctx.pipeline(named: "qwen4_rmsnorm_1plusw")
        self.hcMixCombine = try ctx.pipeline(named: "hc_mix_combine")
        self.q8HCUpMixM1 = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_hc_up_mix_m1")
        self.hcResidualInject = try ctx.pipeline(named: "hc_residual_inject")
        self.hcRepeatEmbed = try ctx.pipeline(named: "hc_repeat_embed")

        self.causalConv1dSilu = try ctx.pipeline(named: "causal_conv1d_silu")
        self.gdnRecurrentStep = try ctx.pipeline(named: "gdn_recurrent_step")
        self.gdnRmsNormGatedSigmoid = try ctx.pipeline(named: "gdn_rmsnorm_gated_sigmoid")
        self.gdnChunk64PrepUT = try ctx.pipeline(named: "gdn_chunk64_prep_ut")
        if ctx.capabilities.supportsMetal4 {
            self.gdnChunk64NAXScan = try ctx.pipeline(named: "gdn_chunk64_nax_scan")
        } else {
            self.gdnChunk64NAXScan = nil
        }

        self.qsaPrepQKV = try ctx.pipeline(named: "qsa_prep_qkv_rope_cache")
        self.qsaFlashAttnGated = try ctx.pipeline(named: "qsa_flash_attention_gated")
        self.qsaFlashDecodeSplit = try ctx.pipeline(named: "qsa_flash_decode_split")
        self.qsaFlashDecodeReduce = try ctx.pipeline(named: "qsa_flash_decode_reduce")
        self.qsaIndexerPrep = try ctx.pipeline(named: "qsa_indexer_prep_q_and_store_k")
        self.qsaIndexerCompress = try ctx.pipeline(named: "qsa_indexer_compress_blocks")
        self.qsaIndexerScore = try ctx.pipeline(named: "qsa_indexer_score_blocks")
        self.qsaIndexerSelectTopK = try ctx.pipeline(named: "qsa_indexer_select_topk")

        self.moeRouterTopK = try ctx.pipeline(named: "moe_router_topk")
        self.moeSwitchGateUpQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_gate_up_swiglu_q8")
        self.moeSwitchDownCombineQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_down_combine_q8")
        self.moeSwitchGateUpQ4 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_gate_up_swiglu_q4")
        self.moeSwitchDownCombineQ4 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_down_combine_q4")
        self.moeSwitchGateUpQ6 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_gate_up_swiglu_q6")
        self.moeSwitchDownCombineQ6 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_switch_down_combine_q6")
        self.moeBuildBuckets = try ctx.pipeline(named: "moe_build_expert_buckets")
        self.moeBatchedGateUpQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_gate_up_swiglu_q8")
        self.moeBatchedDownQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_down_q8")
        if ctx.capabilities.supportsMetal4 {
            self.moeBatchedGateUpNAXQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_gate_up_nax_q8")
            self.moeBatchedDownNAXQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_down_nax_q8")
            self.moeBatchedGateUpNAX32Q8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_gate_up_nax32_q8")
            self.moeBatchedDownNAX32Q8 = try ScaleSpecializedPipeline(ctx: ctx, name: "moe_batched_down_nax32_q8")
        } else {
            self.moeBatchedGateUpNAXQ8 = nil
            self.moeBatchedDownNAXQ8 = nil
            self.moeBatchedGateUpNAX32Q8 = nil
            self.moeBatchedDownNAX32Q8 = nil
        }
        self.moeReduceCombine = try ctx.pipeline(named: "moe_reduce_combine")
        self.swigluMul = try ctx.pipeline(named: "swiglu_mul")

        self.embedLookupQ8 = try ScaleSpecializedPipeline(ctx: ctx, name: "embed_lookup_q8")
        self.embedLookupQ4 = try ScaleSpecializedPipeline(ctx: ctx, name: "embed_lookup_q4")
        self.embedLookupQ6 = try ScaleSpecializedPipeline(ctx: ctx, name: "embed_lookup_q6")
        self.embedLookupQ3 = try ScaleSpecializedPipeline(ctx: ctx, name: "embed_lookup_q3")
        self.pleSignedSqrtGate = try ctx.pipeline(named: "ple_signed_sqrt_gate")
        self.add3Inplace = try ctx.pipeline(named: "add3_inplace")

        self.bf16GemvM1 = try ctx.pipeline(named: "bf16_gemv_m1")
        self.add2Out = try ctx.pipeline(named: "add2_out")
        self.bf16MoeGateUp = try ctx.pipeline(named: "bf16_moe_gate_up_swiglu")
        self.bf16MoeDownCombine = try ctx.pipeline(named: "bf16_moe_down_combine")
        self.gpuArgmaxStage1 = try ctx.pipeline(named: "gpu_argmax_stage1")
        self.gpuArgmaxStage2 = try ctx.pipeline(named: "gpu_argmax_stage2")
        self.quantizeBF16ToQ8 = try ctx.pipeline(named: "quantize_bf16_to_q8_g64")
        self.requantizeQ8ToQ4 = try ScaleSpecializedPipeline(ctx: ctx, name: "requantize_q8_to_q4_g64")
        self.mtpAddEmbedStreams = try ctx.pipeline(named: "mtp_add_embed_streams")
        self.copyHalfBuf = try ctx.pipeline(named: "copy_half_buf")

        self.glimmerRMSNorm = try ctx.pipeline(named: "glimmer_rmsnorm")
        self.glimmerPrepQKV = try ctx.pipeline(named: "glimmer_prep_qkv_rope_cache")
        self.glimmerFlashAttnGated = try ctx.pipeline(named: "glimmer_flash_attention_gated")
        self.glimmerFlashDecodeSplit = try ctx.pipeline(named: "glimmer_flash_decode_split")
        self.glimmerFlashDecodeReduce = try ctx.pipeline(named: "glimmer_flash_decode_reduce")
        self.glimmerLogitSoftcap = try ctx.pipeline(named: "glimmer_logit_softcap")

        self.embedLookupBF16 = try ctx.pipeline(named: "embed_lookup_bf16")
        self.bf16GemmM4 = try ctx.pipeline(named: "bf16_gemm_m4")
        if ctx.capabilities.supportsMetal4 {
            self.bf16NAXPrefill = try ctx.pipeline(named: "bf16_linear_nax_prefill")
            self.bf16NAXM16 = try ctx.pipeline(named: "bf16_linear_nax_m16")
            self.q8NAXM16 = try ScaleSpecializedPipeline(ctx: ctx, name: "q8_linear_nax_m16")
            self.q6NAXM16 = try ScaleSpecializedPipeline(ctx: ctx, name: "q6_linear_nax_m16")
            self.q4NAXM16 = try ScaleSpecializedPipeline(ctx: ctx, name: "q4_linear_nax_m16")
            self.q3NAXM16 = try ScaleSpecializedPipeline(ctx: ctx, name: "q3_linear_nax_m16")
        } else {
            self.bf16NAXPrefill = nil
            self.bf16NAXM16 = nil
            self.q8NAXM16 = nil
            self.q6NAXM16 = nil
            self.q4NAXM16 = nil
            self.q3NAXM16 = nil
        }

        self.dflashCopyTap = try ctx.pipeline(named: "dflash_copy_tap")
        self.dflashGroupedDynamicConv = try ctx.pipeline(named: "dflash_grouped_dynamic_conv")
        self.dflashHalfToFloat = try ctx.pipeline(named: "dflash_half_to_float")
        self.dflashGroupedDynamicConvAddF32 = try ctx.pipeline(named: "dflash_grouped_dynamic_conv_add_f32")
        self.dflashRMSNormF32ToF16 = try ctx.pipeline(named: "dflash_rmsnorm_f32_to_f16")
        self.dflashPrepCtxKVCache = try ctx.pipeline(named: "dflash_prep_ctx_kv_cache")
        self.dflashPrepPropQKV = try ctx.pipeline(named: "dflash_prep_prop_qkv")
        self.dflashBlockAttn = try ctx.pipeline(named: "dflash_block_attention")
    }

    /// Quantizes a dense BF16 `[rows, K]` weight tensor into a fast F16-scale Q8 `QuantizedTensor` on GPU (<1 ms/tensor!).
    public func quantizeBF16TensorToQ8(
        _ src: TensorView,
        outFeatures: Int,
        inFeatures: Int,
        numExperts: Int = 1,
        rowOffset: Int = 0,
        rowStride: Int? = nil
    ) throws -> QuantizedTensor {
        let totalRows = numExperts * outFeatures
        let packedIn = inFeatures / 4
        let numGroups = inFeatures / 64
        guard outFeatures > 0, inFeatures > 0, inFeatures % 64 == 0, numExperts >= 1, rowOffset >= 0 else {
            throw Q4MetalError.invalidModel("Invalid BF16->Q8 quantization dimensions")
        }
        // Verify source tensor has sufficient bytes before GPU quantization (prevents GPU OOB reads on crafted MTP shards)
        let requiredSrcRows: Int
        if let stride = rowStride, numExperts > 1 {
            guard stride >= rowOffset + outFeatures else {
                throw Q4MetalError.invalidModel("Invalid rowStride \(stride) for rowOffset \(rowOffset) + outFeatures \(outFeatures)")
            }
            requiredSrcRows = numExperts * stride
        } else {
            requiredSrcRows = totalRows
        }
        guard src.dtype == .bf16, src.byteLength >= requiredSrcRows * inFeatures * 2 else {
            throw Q4MetalError.invalidModel("MTP BF16 tensor too small (\(src.byteLength) bytes, need \(requiredSrcRows * inFeatures * 2))")
        }
        let wBuf = try ctx.makeBuffer(length: totalRows * packedIn * 4)
        let sBuf = try ctx.makeBuffer(length: totalRows * numGroups * 2)
        let bBuf = try ctx.makeBuffer(length: totalRows * numGroups * 2)

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        enc.setComputePipelineState(quantizeBF16ToQ8)

        if let stride = rowStride, numExperts > 1 {
            // Split interleaved [E, stride, K] (e.g. gate_up_proj [E, 2*inter, K]) per expert
            var dims = SIMD2<UInt32>(UInt32(outFeatures), UInt32(inFeatures))
            for e in 0..<numExperts {
                let srcOff = src.offset + (e * stride + rowOffset) * inFeatures * 2
                let wOff = e * outFeatures * packedIn * 4
                let sbOff = e * outFeatures * numGroups * 2
                enc.setBuffer(src.buffer, offset: srcOff, index: 0)
                enc.setBuffer(wBuf, offset: wOff, index: 1)
                enc.setBuffer(sBuf, offset: sbOff, index: 2)
                enc.setBuffer(bBuf, offset: sbOff, index: 3)
                enc.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: outFeatures, height: numGroups, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        } else {
            var dims = SIMD2<UInt32>(UInt32(totalRows), UInt32(inFeatures))
            enc.setBuffer(src.buffer, offset: src.offset, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(sBuf, offset: 0, index: 2)
            enc.setBuffer(bBuf, offset: 0, index: 3)
            enc.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: totalRows, height: numGroups, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let wShape = numExperts > 1 ? [numExperts, outFeatures, packedIn] : [outFeatures, packedIn]
        let gShape = numExperts > 1 ? [numExperts, outFeatures, numGroups] : [outFeatures, numGroups]
        return QuantizedTensor(
            weight: TensorView(buffer: wBuf, offset: 0, shape: wShape, dtype: .u32),
            scales: TensorView(buffer: sBuf, offset: 0, shape: gShape, dtype: .f16),
            biases: TensorView(buffer: bBuf, offset: 0, shape: gShape, dtype: .f16),
            bits: 8,
            groupSize: 64,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            numExperts: numExperts
        )
    }

    /// Runs the 122-TOPS INT8 x INT8 Metal 4 NAX prefill GEMM (dynamically quantizing X to int8_t per group-64 first).
    public func encodeQuantizedLinearNAXInt8(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xI8Buf: MTLBuffer,
        xScaleBuf: MTLBuffer,
        xSumBuf: MTLBuffer,
        weight: QuantizedTensor,
        y: MTLBuffer,
        M: Int,
        scaleOut: Float = 1.0,
        applySiLU: Bool = false
    ) {
        guard weight.bits == 8, weight.groupSize == 64, M > 0, weight.outFeatures > 0, weight.inFeatures > 0, weight.inFeatures % 64 == 0,
              let qPipe = quantizeF16ToI8, let i8Pipe = q8NAXInt8Prefill?.select(dtype: weight.scales.dtype) else {
            encodeQuantizedLinear(encoder: encoder, x: x, weight: weight, y: y, M: M, scaleOut: scaleOut, applySiLU: applySiLU)
            return
        }
        let N = weight.outFeatures
        let K = weight.inFeatures
        var qDims = SIMD2<UInt32>(UInt32(M), UInt32(K))
        encoder.setComputePipelineState(qPipe)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(xI8Buf, offset: 0, index: 1)
        encoder.setBuffer(xScaleBuf, offset: 0, index: 2)
        encoder.setBuffer(xSumBuf, offset: 0, index: 3)
        encoder.setBytes(&qDims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: M, height: K / 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)

        var params = QLinearParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), flags: applySiLU ? 1 : 0, scaleOut: scaleOut)
        encoder.setComputePipelineState(i8Pipe)
        encoder.setBuffer(xI8Buf, offset: 0, index: 0)
        encoder.setBuffer(xScaleBuf, offset: 0, index: 1)
        encoder.setBuffer(xSumBuf, offset: 0, index: 2)
        encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 3)
        encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 4)
        encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 5)
        encoder.setBuffer(y, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: (N + 127) / 128, height: (M + 63) / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public func encodeQuantizedLinear(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: QuantizedTensor,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        scaleOut: Float = 1.0,
        applySiLU: Bool = false
    ) {
        let N = weight.outFeatures
        let K = weight.inFeatures
        precondition(M > 0 && N > 0 && K > 0 && K % 64 == 0 && weight.groupSize == 64, "Invalid quantized linear dims M=\(M) N=\(N) K=\(K) gs=\(weight.groupSize)")
        precondition(weight.bits == 3 || weight.bits == 4 || weight.bits == 6 || weight.bits == 8, "Unsupported quantized linear bits=\(weight.bits)")
        let flags: UInt32 = applySiLU ? 1 : 0
        let sDtype = weight.scales.dtype

        // Path 1: Metal 4 M5 Max Neural Accelerator Prefill (M >= 32, 64x128 tiles!)
        if M >= 32 {
            let naxPair: ScaleSpecializedPipeline? = switch weight.bits {
            case 8: q8NAXPrefill
            case 6: q6NAXPrefill
            case 4: q4NAXPrefill
            case 3: q3NAXPrefill
            default: nil
            }
            if let nax = naxPair?.select(dtype: sDtype) {
                var params = QLinearParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
                encoder.setComputePipelineState(nax)
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (N + 127) / 128, height: (M + 63) / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
        }

        // Path 1b: Dedicated TM=16 Metal 4 NAX Verify GEMM (M = 6..31, N >= 4096 so >=32 TGs saturate M5 Max!)
        if M >= 6 && M < 32 && N >= 4096 {
            let nax16Pair: ScaleSpecializedPipeline? = switch weight.bits {
            case 8: q8NAXM16
            case 6: q6NAXM16
            case 4: q4NAXM16
            case 3: q3NAXM16
            default: nil
            }
            if let nax16 = nax16Pair?.select(dtype: sDtype) {
                var params = QLinearParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
                encoder.setComputePipelineState(nax16)
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (N + 127) / 128, height: (M + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
        }

        // Path 2: Dedicated M=1 Decode GEMV (compile-time F16/BF16 specialized!)
        if M == 1 {
            var params = QLinearParams(M: 1, N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
            if weight.bits == 8 && N <= 512 {
                encoder.setComputePipelineState(q8GemvM1SmallN.select(dtype: sDtype))
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if weight.bits == 8 && N >= 2048 {
                // High-ILP 4-row/SG kernel for large matrices (qkv, q_proj, o_proj, 248k lm_head)
                encoder.setComputePipelineState(q8GemvM1_4Row.select(dtype: sDtype))
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if weight.bits == 4 && N >= 2048 {
                encoder.setComputePipelineState(q4GemvM1_4Row.select(dtype: sDtype))
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                let pipe: MTLComputePipelineState = switch weight.bits {
                case 3: q3GemmM4.select(dtype: sDtype)
                case 4: q4GemvM1.select(dtype: sDtype)
                case 6: q6GemmM4.select(dtype: sDtype)
                case 8: q8GemvM1.select(dtype: sDtype)
                default: preconditionFailure("Unsupported quantized M=1 bit-width: \(weight.bits)")
                }
                encoder.setComputePipelineState(pipe)
                encoder.setBuffer(x, offset: xOffset, index: 0)
                encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
                encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
                encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)
                encoder.setBuffer(y, offset: yOffset, index: 4)
                encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
                encoder.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            return
        }

        // Path 3: Compile-time unrolled M=2..5 GEMM (handles K=4 MTP verify in 1 pass; keeps yOffset 4-byte aligned for odd N like N=1!)
        let maxChunk = (weight.bits == 8 && (M <= 5 || (N & 1) == 0)) ? 5 : 4
        let smallPipe: MTLComputePipelineState = switch weight.bits {
        case 3: q3GemmM4.select(dtype: sDtype)
        case 4: q4GemmM4.select(dtype: sDtype)
        case 6: q6GemmM4.select(dtype: sDtype)
        case 8: q8GemmM4.select(dtype: sDtype)
        default: preconditionFailure("Unsupported quantized GEMM bit-width: \(weight.bits)")
        }
        encoder.setComputePipelineState(smallPipe)
        encoder.setBuffer(weight.weight.buffer, offset: weight.weight.offset, index: 1)
        encoder.setBuffer(weight.scales.buffer, offset: weight.scales.offset, index: 2)
        encoder.setBuffer(weight.biases.buffer, offset: weight.biases.offset, index: 3)

        var mOffset = 0
        let groupsX = (N + 7) / 8
        while mOffset < M {
            let chunk = min(maxChunk, M - mOffset)
            var params = QLinearParams(M: UInt32(chunk), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
            encoder.setBuffer(x, offset: xOffset + mOffset * K * 2, index: 0)
            encoder.setBuffer(y, offset: yOffset + mOffset * N * 2, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 5)
            encoder.dispatchThreadgroups(MTLSize(width: groupsX, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            mOffset += chunk
        }
    }

    /// Requantizes an 8-bit QuantizedTensor (e.g. lm_head) into a 4-bit shadow copy on GPU (<15 ms!) for 2x faster MTP drafting.
    public func requantizeQ8TensorToQ4(_ src: QuantizedTensor) throws -> QuantizedTensor {
        guard src.bits == 8, src.numExperts == 1, src.inFeatures % 64 == 0, src.outFeatures > 0 else {
            return src
        }
        let N = src.outFeatures
        let K = src.inFeatures
        let packedIn = K / 8
        let numGroups = K / 64
        let wBuf = try ctx.makeBuffer(length: N * packedIn * 4)
        let sBuf = try ctx.makeBuffer(length: N * numGroups * 2)
        let bBuf = try ctx.makeBuffer(length: N * numGroups * 2)

        guard let cb = ctx.commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw Q4MetalError.commandQueueCreationFailed
        }
        var dims = SIMD2<UInt32>(UInt32(N), UInt32(K))
        enc.setComputePipelineState(requantizeQ8ToQ4.select(dtype: src.scales.dtype))
        enc.setBuffer(src.weight.buffer, offset: src.weight.offset, index: 0)
        enc.setBuffer(src.scales.buffer, offset: src.scales.offset, index: 1)
        enc.setBuffer(src.biases.buffer, offset: src.biases.offset, index: 2)
        enc.setBuffer(wBuf, offset: 0, index: 3)
        enc.setBuffer(sBuf, offset: 0, index: 4)
        enc.setBuffer(bBuf, offset: 0, index: 5)
        enc.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: N, height: numGroups, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        return QuantizedTensor(
            weight: TensorView(buffer: wBuf, offset: 0, shape: [N, packedIn], dtype: .u32),
            scales: TensorView(buffer: sBuf, offset: 0, shape: [N, numGroups], dtype: .f16),
            biases: TensorView(buffer: bBuf, offset: 0, shape: [N, numGroups], dtype: .f16),
            bits: 4, groupSize: 64, outFeatures: N, inFeatures: K, numExperts: 1
        )
    }

    public func encodeGPUArgmax(
        encoder: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        blockVals: MTLBuffer,
        blockIds: MTLBuffer,
        outIds: MTLBuffer,
        outOffset: Int = 0,
        M: Int,
        vocabSize: Int
    ) {
        var dims = SIMD2<UInt32>(UInt32(M), UInt32(vocabSize))
        encoder.setComputePipelineState(gpuArgmaxStage1)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(blockVals, offset: 0, index: 1)
        encoder.setBuffer(blockIds, offset: 0, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: 256, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)

        var mVal = UInt32(M)
        encoder.setComputePipelineState(gpuArgmaxStage2)
        encoder.setBuffer(blockVals, offset: 0, index: 0)
        encoder.setBuffer(blockIds, offset: 0, index: 1)
        encoder.setBuffer(outIds, offset: outOffset, index: 2)
        encoder.setBytes(&mVal, length: 4, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeEmbedLookup(
        encoder: MTLComputeCommandEncoder,
        tokenIds: MTLBuffer,
        tokenIdsOffset: Int = 0,
        embed: QuantizedTensor,
        out: MTLBuffer,
        M: Int,
        hiddenSize: Int
    ) {
        precondition(M > 0 && hiddenSize > 0 && hiddenSize % 64 == 0 && embed.groupSize == 64, "Invalid quantized embed dims M=\(M) D=\(hiddenSize) gs=\(embed.groupSize)")
        var embDims = SIMD3<UInt32>(UInt32(M), UInt32(hiddenSize), embed.scales.dtype == .bf16 ? 1 : 0)
        let pipe: MTLComputePipelineState = switch embed.bits {
        case 3: embedLookupQ3.select(dtype: embed.scales.dtype)
        case 4: embedLookupQ4.select(dtype: embed.scales.dtype)
        case 6: embedLookupQ6.select(dtype: embed.scales.dtype)
        case 8: embedLookupQ8.select(dtype: embed.scales.dtype)
        default: preconditionFailure("Unsupported quantized embed bit-width: \(embed.bits)")
        }
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(tokenIds, offset: tokenIdsOffset, index: 0)
        encoder.setBuffer(embed.weight.buffer, offset: embed.weight.offset, index: 1)
        encoder.setBuffer(embed.scales.buffer, offset: embed.scales.offset, index: 2)
        encoder.setBuffer(embed.biases.buffer, offset: embed.biases.offset, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&embDims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: (M * hiddenSize + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeRMSNorm1PlusW(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        weight: TensorView,
        y: MTLBuffer,
        M: Int,
        totalDim: Int,
        groupSize: Int,
        eps: Float
    ) {
        let groupsPerTok = totalDim / groupSize
        let totalGroups = M * groupsPerTok
        var params = NormParams(
            numGroups: UInt32(totalGroups),
            groupSize: UInt32(groupSize),
            weightStride: UInt32(totalDim),
            groupsPerToken: UInt32(groupsPerTok),
            eps: eps
        )
        encoder.setComputePipelineState(rmsNorm1PlusW)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        encoder.setBuffer(y, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<NormParams>.size, index: 3)
        let tg = min(256, max(32, groupSize))
        encoder.dispatchThreadgroups(MTLSize(width: totalGroups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// Fused M=1 Q8 hc.up + sigmoid hyper-connection stream mix (eliminates hcGate buffer traffic + 81 barriers/tok!).
    public func encodeQ8HCUpMixM1(
        encoder: MTLComputeCommandEncoder,
        xLowRank: MTLBuffer,
        upWeight: QuantizedTensor,
        xNorm: MTLBuffer,
        out: MTLBuffer,
        hiddenSize: Int,
        hcCount: Int
    ) {
        precondition(upWeight.bits == 8 && upWeight.groupSize == 64 && hiddenSize > 0 && upWeight.inFeatures > 0 && upWeight.inFeatures % 64 == 0, "encodeQ8HCUpMixM1 requires Q8 gs=64 K%64==0")
        var dims = SIMD3<UInt32>(UInt32(hiddenSize), UInt32(upWeight.inFeatures), UInt32(hcCount))
        encoder.setComputePipelineState(q8HCUpMixM1.select(dtype: upWeight.scales.dtype))
        encoder.setBuffer(xLowRank, offset: 0, index: 0)
        encoder.setBuffer(upWeight.weight.buffer, offset: upWeight.weight.offset, index: 1)
        encoder.setBuffer(upWeight.scales.buffer, offset: upWeight.scales.offset, index: 2)
        encoder.setBuffer(upWeight.biases.buffer, offset: upWeight.biases.offset, index: 3)
        encoder.setBuffer(xNorm, offset: 0, index: 4)
        encoder.setBuffer(out, offset: 0, index: 5)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: (hiddenSize + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    public func encodeHCMixCombine(
        encoder: MTLComputeCommandEncoder,
        xNorm: MTLBuffer,
        gate: MTLBuffer,
        out: MTLBuffer,
        M: Int,
        hiddenSize: Int,
        hcCount: Int
    ) {
        var dims = SIMD3<UInt32>(UInt32(M), UInt32(hiddenSize), UInt32(hcCount))
        encoder.setComputePipelineState(hcMixCombine)
        encoder.setBuffer(xNorm, offset: 0, index: 0)
        encoder.setBuffer(gate, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (M * hiddenSize + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeHCResidualInject(
        encoder: MTLComputeCommandEncoder,
        res: MTLBuffer,
        subOut: MTLBuffer,
        injRaw: MTLBuffer,
        M: Int,
        hiddenSize: Int,
        hcCount: Int
    ) {
        var dims = SIMD3<UInt32>(UInt32(M), UInt32(hiddenSize), UInt32(hcCount))
        let total = M * hcCount * hiddenSize
        encoder.setComputePipelineState(hcResidualInject)
        encoder.setBuffer(res, offset: 0, index: 0)
        encoder.setBuffer(subOut, offset: 0, index: 1)
        encoder.setBuffer(injRaw, offset: 0, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (total + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeHCRepeatEmbed(
        encoder: MTLComputeCommandEncoder,
        embed: MTLBuffer,
        res: MTLBuffer,
        M: Int,
        hiddenSize: Int,
        hcCount: Int
    ) {
        var dims = SIMD3<UInt32>(UInt32(M), UInt32(hiddenSize), UInt32(hcCount))
        let total = M * hcCount * hiddenSize
        encoder.setComputePipelineState(hcRepeatEmbed)
        encoder.setBuffer(embed, offset: 0, index: 0)
        encoder.setBuffer(res, offset: 0, index: 1)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: (total + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeCausalConv1dSiLU(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        state: MTLBuffer,
        weight: TensorView,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        channels: Int,
        kernelSize: Int,
        dilation: Int,
        stepStates: MTLBuffer? = nil
    ) {
        var params = Conv1dParams(
            M: UInt32(M), channels: UInt32(channels), kernelSize: UInt32(kernelSize),
            dilation: UInt32(dilation), saveSteps: stepStates != nil ? 1 : 0
        )
        encoder.setComputePipelineState(causalConv1dSilu)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(state, offset: 0, index: 1)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 2)
        encoder.setBuffer(y, offset: yOffset, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Conv1dParams>.size, index: 4)
        encoder.setBuffer(stepStates ?? state, offset: 0, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: (channels + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeGDNRecurrent(
        encoder: MTLComputeCommandEncoder,
        qkv: MTLBuffer,
        qkvOffset: Int = 0,
        aProj: MTLBuffer,
        aOffset: Int = 0,
        bProj: MTLBuffer,
        bOffset: Int = 0,
        aLog: TensorView,
        dtBias: TensorView,
        state: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        M: Int,
        config: Qwen4Config,
        stepStates: MTLBuffer? = nil
    ) {
        var params = GDNParams(
            M: UInt32(M),
            numKHeads: UInt32(config.linearNumKeyHeads),
            numVHeads: UInt32(config.linearNumValueHeads),
            headKDim: UInt32(config.linearKeyHeadDim),
            headVDim: UInt32(config.linearValueHeadDim),
            eps: config.rmsNormEps,
            saveSteps: stepStates != nil ? 1 : 0
        )
        encoder.setComputePipelineState(gdnRecurrentStep)
        encoder.setBuffer(qkv, offset: qkvOffset, index: 0)
        encoder.setBuffer(aProj, offset: aOffset, index: 1)
        encoder.setBuffer(bProj, offset: bOffset, index: 2)
        encoder.setBuffer(aLog.buffer, offset: aLog.offset, index: 3)
        encoder.setBuffer(dtBias.buffer, offset: dtBias.offset, index: 4)
        encoder.setBuffer(state, offset: 0, index: 5)
        encoder.setBuffer(out, offset: outOffset, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<GDNParams>.size, index: 7)
        encoder.setBuffer(stepStates ?? state, offset: 0, index: 8)
        encoder.dispatchThreadgroups(MTLSize(width: config.linearNumValueHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: config.linearValueHeadDim, height: 4, depth: 1))
    }

    public func encodeGDNChunkedNAX(
        encoder: MTLComputeCommandEncoder,
        qkv: MTLBuffer,
        aProj: MTLBuffer,
        bProj: MTLBuffer,
        aLog: TensorView,
        dtBias: TensorView,
        state: MTLBuffer,
        out: MTLBuffer,
        newValues: MTLBuffer,
        kCumDecay: MTLBuffer,
        intraAttn: MTLBuffer,
        qDecayed: MTLBuffer,
        kDecayed: MTLBuffer,
        chunkDecay: MTLBuffer,
        M: Int,
        config: Qwen4Config
    ) {
        let numChunks = M / 64
        let neededBytes = numChunks * config.linearNumValueHeads * 64 * 128 * 2
        guard numChunks > 0, neededBytes <= newValues.length, let naxScan = gdnChunk64NAXScan else {
            encodeGDNRecurrent(encoder: encoder, qkv: qkv, aProj: aProj, bProj: bProj, aLog: aLog, dtBias: dtBias, state: state, out: out, M: M, config: config)
            return
        }
        var cp = GDNChunkParams(
            numChunks: UInt32(numChunks),
            numKHeads: UInt32(config.linearNumKeyHeads),
            numVHeads: UInt32(config.linearNumValueHeads),
            headKDim: UInt32(config.linearKeyHeadDim),
            headVDim: UInt32(config.linearValueHeadDim),
            eps: config.rmsNormEps
        )
        // Stage 1: Parallel Intra-Chunk Prep + UT Triangular Solve across all (heads x chunks)
        encoder.setComputePipelineState(gdnChunk64PrepUT)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(aProj, offset: 0, index: 1)
        encoder.setBuffer(bProj, offset: 0, index: 2)
        encoder.setBuffer(aLog.buffer, offset: aLog.offset, index: 3)
        encoder.setBuffer(dtBias.buffer, offset: dtBias.offset, index: 4)
        encoder.setBuffer(newValues, offset: 0, index: 5)
        encoder.setBuffer(kCumDecay, offset: 0, index: 6)
        encoder.setBuffer(intraAttn, offset: 0, index: 7)
        encoder.setBuffer(qDecayed, offset: 0, index: 8)
        encoder.setBuffer(kDecayed, offset: 0, index: 9)
        encoder.setBuffer(chunkDecay, offset: 0, index: 10)
        encoder.setBytes(&cp, length: MemoryLayout<GDNChunkParams>.size, index: 11)
        encoder.dispatchThreadgroups(
            MTLSize(width: config.linearNumValueHeads, height: numChunks, depth: 1),
            threadsPerThreadgroup: MTLSize(width: config.linearValueHeadDim, height: 1, depth: 1)
        )
        encoder.memoryBarrier(scope: .buffers)

        // Stage 2: Metal 4 M5 Max Neural Accelerator Inter-Chunk Scan
        encoder.setComputePipelineState(naxScan)
        encoder.setBuffer(newValues, offset: 0, index: 0)
        encoder.setBuffer(kCumDecay, offset: 0, index: 1)
        encoder.setBuffer(intraAttn, offset: 0, index: 2)
        encoder.setBuffer(qDecayed, offset: 0, index: 3)
        encoder.setBuffer(kDecayed, offset: 0, index: 4)
        encoder.setBuffer(chunkDecay, offset: 0, index: 5)
        encoder.setBuffer(state, offset: 0, index: 6)
        encoder.setBuffer(out, offset: 0, index: 7)
        encoder.setBytes(&cp, length: MemoryLayout<GDNChunkParams>.size, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: config.linearNumValueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // Handle any trailing remainder tokens (M % 64) via register-resident recurrent step
        let rem = M - numChunks * 64
        if rem > 0 {
            encoder.memoryBarrier(scope: .buffers)
            let doneToks = numChunks * 64
            encodeGDNRecurrent(
                encoder: encoder,
                qkv: qkv, qkvOffset: doneToks * config.linearConvDim * 2,
                aProj: aProj, aOffset: doneToks * config.linearNumValueHeads * 2,
                bProj: bProj, bOffset: doneToks * config.linearNumValueHeads * 2,
                aLog: aLog, dtBias: dtBias,
                state: state,
                out: out, outOffset: doneToks * config.linearValueDim * 2,
                M: rem, config: config
            )
        }
    }

    public func encodeGDNRMSNormGated(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        gate: MTLBuffer,
        weight: TensorView,
        M: Int,
        numVHeads: Int,
        headVDim: Int,
        eps: Float
    ) {
        var dims = SIMD2<UInt32>(UInt32(M * numVHeads), UInt32(headVDim))
        var epsVal = eps
        encoder.setComputePipelineState(gdnRmsNormGatedSigmoid)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(gate, offset: 0, index: 1)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        encoder.setBytes(&epsVal, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: M * numVHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: headVDim, height: 1, depth: 1))
    }

    public func encodeMoERouterTopK(
        encoder: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        topKIdx: MTLBuffer,
        topKWeights: MTLBuffer,
        M: Int,
        config: Qwen4Config
    ) {
        var params = RouterParams(M: UInt32(M), numExperts: UInt32(config.numExperts), topK: UInt32(config.numExpertsPerTok), normTopK: config.normTopkProb ? 1 : 0)
        encoder.setComputePipelineState(moeRouterTopK)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(topKIdx, offset: 0, index: 1)
        encoder.setBuffer(topKWeights, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<RouterParams>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    public func encodeMoESwitchGateUp(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        topKIdx: MTLBuffer,
        gateW: QuantizedTensor,
        upW: QuantizedTensor,
        mid: MTLBuffer,
        M: Int,
        config: Qwen4Config
    ) {
        precondition(M > 0 && config.hiddenSize % 64 == 0 && gateW.groupSize == 64 && upW.groupSize == 64, "Invalid MoE switch gate/up dims")
        precondition(gateW.bits == upW.bits && gateW.scales.dtype == upW.scales.dtype, "Mismatched MoE switch gate/up quant specs")
        var params = MoEParams(
            M: UInt32(M), hiddenSize: UInt32(config.hiddenSize), intermediateSize: UInt32(config.moeIntermediateSize),
            topK: UInt32(config.numExpertsPerTok), numExperts: UInt32(config.numExperts),
            scalesAreBF16: gateW.scales.dtype == .bf16 ? 1 : 0
        )
        let pipe: MTLComputePipelineState = switch gateW.bits {
        case 4: moeSwitchGateUpQ4.select(dtype: gateW.scales.dtype)
        case 6: moeSwitchGateUpQ6.select(dtype: gateW.scales.dtype)
        case 8: moeSwitchGateUpQ8.select(dtype: gateW.scales.dtype)
        default: preconditionFailure("Unsupported MoE switch gate/up bit-width: \(gateW.bits)")
        }
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(topKIdx, offset: 0, index: 1)
        encoder.setBuffer(gateW.weight.buffer, offset: gateW.weight.offset, index: 2)
        encoder.setBuffer(gateW.scales.buffer, offset: gateW.scales.offset, index: 3)
        encoder.setBuffer(gateW.biases.buffer, offset: gateW.biases.offset, index: 4)
        encoder.setBuffer(upW.weight.buffer, offset: upW.weight.offset, index: 5)
        encoder.setBuffer(upW.scales.buffer, offset: upW.scales.offset, index: 6)
        encoder.setBuffer(upW.biases.buffer, offset: upW.biases.offset, index: 7)
        encoder.setBuffer(mid, offset: 0, index: 8)
        encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: (config.moeIntermediateSize + 7) / 8, height: config.numExpertsPerTok, depth: M),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public func encodeMoESwitchDownCombine(
        encoder: MTLComputeCommandEncoder,
        mid: MTLBuffer,
        topKIdx: MTLBuffer,
        topKWeights: MTLBuffer,
        downW: QuantizedTensor,
        sharedOut: MTLBuffer,
        sharedGate: MTLBuffer,
        out: MTLBuffer,
        M: Int,
        config: Qwen4Config
    ) {
        precondition(M > 0 && config.moeIntermediateSize % 64 == 0 && downW.groupSize == 64, "Invalid MoE switch down dims")
        var params = MoEParams(
            M: UInt32(M), hiddenSize: UInt32(config.hiddenSize), intermediateSize: UInt32(config.moeIntermediateSize),
            topK: UInt32(config.numExpertsPerTok), numExperts: UInt32(config.numExperts),
            scalesAreBF16: downW.scales.dtype == .bf16 ? 1 : 0
        )
        let pipe: MTLComputePipelineState = switch downW.bits {
        case 4: moeSwitchDownCombineQ4.select(dtype: downW.scales.dtype)
        case 6: moeSwitchDownCombineQ6.select(dtype: downW.scales.dtype)
        case 8: moeSwitchDownCombineQ8.select(dtype: downW.scales.dtype)
        default: preconditionFailure("Unsupported MoE switch down bit-width: \(downW.bits)")
        }
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(mid, offset: 0, index: 0)
        encoder.setBuffer(topKIdx, offset: 0, index: 1)
        encoder.setBuffer(topKWeights, offset: 0, index: 2)
        encoder.setBuffer(downW.weight.buffer, offset: downW.weight.offset, index: 3)
        encoder.setBuffer(downW.scales.buffer, offset: downW.scales.offset, index: 4)
        encoder.setBuffer(downW.biases.buffer, offset: downW.biases.offset, index: 5)
        encoder.setBuffer(sharedOut, offset: 0, index: 6)
        encoder.setBuffer(sharedGate, offset: 0, index: 7)
        encoder.setBuffer(out, offset: 0, index: 8)
        encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: (config.hiddenSize + 7) / 8, height: M, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public func encodeMoEBatchedPrefill(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        topKIdx: MTLBuffer,
        topKWeights: MTLBuffer,
        expertCounts: MTLBuffer,
        expertHits: MTLBuffer,
        gateW: QuantizedTensor,
        upW: QuantizedTensor,
        downW: QuantizedTensor,
        mid: MTLBuffer,
        midDown: MTLBuffer,
        sharedOut: MTLBuffer,
        sharedGate: MTLBuffer,
        out: MTLBuffer,
        M: Int,
        config: Qwen4Config
    ) {
        precondition(M > 0 && config.hiddenSize % 64 == 0 && config.moeIntermediateSize % 64 == 0 && gateW.bits == 8 && upW.bits == 8 && downW.bits == 8 && gateW.groupSize == 64 && upW.groupSize == 64 && downW.groupSize == 64, "encodeMoEBatchedPrefill requires Q8 gs=64 on gate, up, and down")
        precondition(gateW.scales.dtype == upW.scales.dtype, "encodeMoEBatchedPrefill requires matching gate/up scale dtypes")
        var params = MoEParams(
            M: UInt32(M), hiddenSize: UInt32(config.hiddenSize), intermediateSize: UInt32(config.moeIntermediateSize),
            topK: UInt32(config.numExpertsPerTok), numExperts: UInt32(config.numExperts),
            scalesAreBF16: gateW.scales.dtype == .bf16 ? 1 : 0
        )

        encoder.setComputePipelineState(moeBuildBuckets)
        encoder.setBuffer(topKIdx, offset: 0, index: 0)
        encoder.setBuffer(expertCounts, offset: 0, index: 1)
        encoder.setBuffer(expertHits, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (config.numExperts + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)

        let avgHits = (M * config.numExpertsPerTok) / max(config.numExperts, 1)
        let useTile32 = (avgHits <= 32)
        let naxGUPair = useTile32 ? (moeBatchedGateUpNAX32Q8 ?? moeBatchedGateUpNAXQ8) : moeBatchedGateUpNAXQ8
        let naxDownPair = useTile32 ? (moeBatchedDownNAX32Q8 ?? moeBatchedDownNAXQ8) : moeBatchedDownNAXQ8
        if M >= 32,
           let naxGU = naxGUPair?.select(dtype: gateW.scales.dtype),
           let naxDown = naxDownPair?.select(dtype: downW.scales.dtype) {
            encoder.setComputePipelineState(naxGU)
            encoder.setBuffer(x, offset: 0, index: 0)
            encoder.setBuffer(expertCounts, offset: 0, index: 1)
            encoder.setBuffer(expertHits, offset: 0, index: 2)
            encoder.setBuffer(gateW.weight.buffer, offset: gateW.weight.offset, index: 3)
            encoder.setBuffer(gateW.scales.buffer, offset: gateW.scales.offset, index: 4)
            encoder.setBuffer(gateW.biases.buffer, offset: gateW.biases.offset, index: 5)
            encoder.setBuffer(upW.weight.buffer, offset: upW.weight.offset, index: 6)
            encoder.setBuffer(upW.scales.buffer, offset: upW.scales.offset, index: 7)
            encoder.setBuffer(upW.biases.buffer, offset: upW.biases.offset, index: 8)
            encoder.setBuffer(mid, offset: 0, index: 9)
            encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 10)
            encoder.dispatchThreadgroups(MTLSize(width: (config.moeIntermediateSize + 63) / 64, height: config.numExperts, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)

            encoder.setComputePipelineState(naxDown)
            encoder.setBuffer(mid, offset: 0, index: 0)
            encoder.setBuffer(expertCounts, offset: 0, index: 1)
            encoder.setBuffer(expertHits, offset: 0, index: 2)
            encoder.setBuffer(downW.weight.buffer, offset: downW.weight.offset, index: 3)
            encoder.setBuffer(downW.scales.buffer, offset: downW.scales.offset, index: 4)
            encoder.setBuffer(downW.biases.buffer, offset: downW.biases.offset, index: 5)
            encoder.setBuffer(midDown, offset: 0, index: 6)
            encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 7)
            encoder.dispatchThreadgroups(MTLSize(width: (config.hiddenSize + 63) / 64, height: config.numExperts, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        } else {
            encoder.setComputePipelineState(moeBatchedGateUpQ8.select(dtype: gateW.scales.dtype))
            encoder.setBuffer(x, offset: 0, index: 0)
            encoder.setBuffer(expertCounts, offset: 0, index: 1)
            encoder.setBuffer(expertHits, offset: 0, index: 2)
            encoder.setBuffer(gateW.weight.buffer, offset: gateW.weight.offset, index: 3)
            encoder.setBuffer(gateW.scales.buffer, offset: gateW.scales.offset, index: 4)
            encoder.setBuffer(gateW.biases.buffer, offset: gateW.biases.offset, index: 5)
            encoder.setBuffer(upW.weight.buffer, offset: upW.weight.offset, index: 6)
            encoder.setBuffer(upW.scales.buffer, offset: upW.scales.offset, index: 7)
            encoder.setBuffer(upW.biases.buffer, offset: upW.biases.offset, index: 8)
            encoder.setBuffer(mid, offset: 0, index: 9)
            encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 10)
            encoder.dispatchThreadgroups(MTLSize(width: (config.moeIntermediateSize + 3) / 4, height: config.numExperts, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)

            encoder.setComputePipelineState(moeBatchedDownQ8.select(dtype: downW.scales.dtype))
            encoder.setBuffer(mid, offset: 0, index: 0)
            encoder.setBuffer(expertCounts, offset: 0, index: 1)
            encoder.setBuffer(expertHits, offset: 0, index: 2)
            encoder.setBuffer(downW.weight.buffer, offset: downW.weight.offset, index: 3)
            encoder.setBuffer(downW.scales.buffer, offset: downW.scales.offset, index: 4)
            encoder.setBuffer(downW.biases.buffer, offset: downW.biases.offset, index: 5)
            encoder.setBuffer(midDown, offset: 0, index: 6)
            encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 7)
            encoder.dispatchThreadgroups(MTLSize(width: (config.hiddenSize + 7) / 8, height: config.numExperts, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        }

        encoder.setComputePipelineState(moeReduceCombine)
        encoder.setBuffer(midDown, offset: 0, index: 0)
        encoder.setBuffer(topKWeights, offset: 0, index: 1)
        encoder.setBuffer(sharedOut, offset: 0, index: 2)
        encoder.setBuffer(sharedGate, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<MoEParams>.size, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: (M * config.hiddenSize + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeSwiGLUMul(encoder: MTLComputeCommandEncoder, gate: MTLBuffer, up: MTLBuffer, out: MTLBuffer, count: Int) {
        var c = UInt32(count)
        encoder.setComputePipelineState(swigluMul)
        encoder.setBuffer(gate, offset: 0, index: 0)
        encoder.setBuffer(up, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&c, length: 4, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeBF16LinearM1(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: TensorView,
        y: MTLBuffer,
        yOffset: Int = 0,
        N: Int,
        K: Int,
        scaleOut: Float = 1.0,
        applySiLU: Bool = false
    ) {
        var params = QLinearParams(M: 1, N: UInt32(N), K: UInt32(K), flags: applySiLU ? 1 : 0, scaleOut: scaleOut)
        encoder.setComputePipelineState(bf16GemvM1)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    // MARK: - Muse Glimmer 1.5 Kernel Helpers

    public func encodeGlimmerRMSNorm(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: TensorView?,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        hiddenSize: Int,
        eps: Float,
        centered: Bool,
        addToResidual: Bool = false
    ) {
        var flags: UInt32 = 0
        if let w = weight {
            flags |= 1
            if centered { flags |= 2 }
            if w.dtype == .f16 { flags |= 4 }
        }
        if addToResidual { flags |= 8 }
        var params = GlimmerNormParams(
            numRows: UInt32(M),
            hiddenSize: UInt32(hiddenSize),
            flags: flags,
            eps: eps
        )
        encoder.setComputePipelineState(glimmerRMSNorm)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        if let w = weight {
            encoder.setBuffer(w.buffer, offset: w.offset, index: 1)
        } else {
            encoder.setBuffer(x, offset: xOffset, index: 1)
        }
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<GlimmerNormParams>.size, index: 3)
        let tg = min(256, max(32, hiddenSize))
        encoder.dispatchThreadgroups(
            MTLSize(width: M, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1)
        )
    }

    public func encodeGlimmerPrepQKV(
        encoder: MTLComputeCommandEncoder,
        qProj: MTLBuffer,
        qProjOffset: Int = 0,
        kProj: MTLBuffer,
        kProjOffset: Int = 0,
        vProj: MTLBuffer,
        vProjOffset: Int = 0,
        qOut: MTLBuffer,
        qOutOffset: Int = 0,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        M: Int,
        startPos: Int,
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        cacheCapacity: Int,
        ropeTheta: Float,
        eps: Float
    ) {
        var params = GlimmerAttnPrepParams(
            M: UInt32(M),
            startPos: UInt32(startPos),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            cacheCapacity: UInt32(cacheCapacity),
            ropeTheta: ropeTheta,
            eps: eps
        )
        encoder.setComputePipelineState(glimmerPrepQKV)
        encoder.setBuffer(qProj, offset: qProjOffset, index: 0)
        encoder.setBuffer(kProj, offset: kProjOffset, index: 1)
        encoder.setBuffer(vProj, offset: vProjOffset, index: 2)
        encoder.setBuffer(qOut, offset: qOutOffset, index: 3)
        encoder.setBuffer(kCache, offset: 0, index: 4)
        encoder.setBuffer(vCache, offset: 0, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<GlimmerAttnPrepParams>.size, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: M * (numQHeads + numKVHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headDim, height: 1, depth: 1)
        )
    }

    public func encodeGlimmerAttention(
        encoder: MTLComputeCommandEncoder,
        q: MTLBuffer,
        qOffset: Int = 0,
        gate: MTLBuffer,
        gateOffset: Int = 0,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        partialOut: MTLBuffer,
        partialML: MTLBuffer,
        M: Int,
        startPos: Int,
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        windowSize: Int,
        cacheCapacity: Int,
        scale: Float
    ) {
        let endPos = startPos + M - 1
        let effLen = (windowSize > 0) ? min(endPos + 1, windowSize) : (endPos + 1)

        if headDim == 128 && M <= 8 && effLen >= 128 {
            let numSplits = min(16, max(4, effLen / 64))
            var params = GlimmerFlashAttnParams(
                M: UInt32(M),
                startPos: UInt32(startPos),
                numQHeads: UInt32(numQHeads),
                numKVHeads: UInt32(numKVHeads),
                headDim: UInt32(headDim),
                windowSize: UInt32(windowSize),
                cacheCapacity: UInt32(cacheCapacity),
                numSplits: UInt32(numSplits),
                scale: scale
            )
            encoder.setComputePipelineState(glimmerFlashDecodeSplit)
            encoder.setBuffer(q, offset: qOffset, index: 0)
            encoder.setBuffer(kCache, offset: 0, index: 1)
            encoder.setBuffer(vCache, offset: 0, index: 2)
            encoder.setBuffer(partialOut, offset: 0, index: 3)
            encoder.setBuffer(partialML, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<GlimmerFlashAttnParams>.size, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: numQHeads, height: numSplits, depth: M),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encoder.memoryBarrier(scope: .buffers)

            encoder.setComputePipelineState(glimmerFlashDecodeReduce)
            encoder.setBuffer(partialOut, offset: 0, index: 0)
            encoder.setBuffer(partialML, offset: 0, index: 1)
            encoder.setBuffer(gate, offset: gateOffset, index: 2)
            encoder.setBuffer(out, offset: outOffset, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<GlimmerFlashAttnParams>.size, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: numQHeads, height: M, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            var params = GlimmerFlashAttnParams(
                M: UInt32(M),
                startPos: UInt32(startPos),
                numQHeads: UInt32(numQHeads),
                numKVHeads: UInt32(numKVHeads),
                headDim: UInt32(headDim),
                windowSize: UInt32(windowSize),
                cacheCapacity: UInt32(cacheCapacity),
                numSplits: 1,
                scale: scale
            )
            encoder.setComputePipelineState(glimmerFlashAttnGated)
            encoder.setBuffer(q, offset: qOffset, index: 0)
            encoder.setBuffer(gate, offset: gateOffset, index: 1)
            encoder.setBuffer(kCache, offset: 0, index: 2)
            encoder.setBuffer(vCache, offset: 0, index: 3)
            encoder.setBuffer(out, offset: outOffset, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<GlimmerFlashAttnParams>.size, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: numQHeads, height: (M + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    public func encodeGlimmerLogitSoftcap(
        encoder: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        count: Int,
        multiplier: Float,
        cap: Float
    ) {
        var params = GlimmerSoftcapParams(
            count: UInt32(count),
            multiplier: multiplier,
            cap: cap
        )
        encoder.setComputePipelineState(glimmerLogitSoftcap)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<GlimmerSoftcapParams>.size, index: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    // MARK: - Native BF16 & Unified LinearWeight Dispatch

    public func encodeEmbedLookupWeight(
        encoder: MTLComputeCommandEncoder,
        tokenIds: MTLBuffer,
        tokenIdsOffset: Int = 0,
        embed: LinearWeight,
        out: MTLBuffer,
        M: Int,
        hiddenSize: Int
    ) {
        switch embed {
        case .quantized(let q):
            encodeEmbedLookup(encoder: encoder, tokenIds: tokenIds, tokenIdsOffset: tokenIdsOffset, embed: q, out: out, M: M, hiddenSize: hiddenSize)
        case .bf16(let tv):
            var dims = SIMD2<UInt32>(UInt32(M), UInt32(hiddenSize))
            encoder.setComputePipelineState(embedLookupBF16)
            encoder.setBuffer(tokenIds, offset: tokenIdsOffset, index: 0)
            encoder.setBuffer(tv.buffer, offset: tv.offset, index: 1)
            encoder.setBuffer(out, offset: 0, index: 2)
            encoder.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M * hiddenSize + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }
    }

    public func encodeLinear(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: LinearWeight,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        scaleOut: Float = 1.0,
        applySiLU: Bool = false
    ) {
        switch weight {
        case .quantized(let q):
            encodeQuantizedLinear(encoder: encoder, x: x, xOffset: xOffset, weight: q, y: y, yOffset: yOffset, M: M, scaleOut: scaleOut, applySiLU: applySiLU)
        case .bf16(let tv):
            encodeBF16Linear(encoder: encoder, x: x, xOffset: xOffset, weight: tv, y: y, yOffset: yOffset, M: M, scaleOut: scaleOut, applySiLU: applySiLU)
        }
    }

    public func encodeBF16Linear(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: TensorView,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        scaleOut: Float = 1.0,
        applySiLU: Bool = false
    ) {
        let N = weight.shape[0]
        let K = weight.shape[1]
        let flags: UInt32 = applySiLU ? 1 : 0

        if M >= 32, K % 64 == 0, let nax = bf16NAXPrefill {
            var params = QLinearParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
            encoder.setComputePipelineState(nax)
            encoder.setBuffer(x, offset: xOffset, index: 0)
            encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: (N + 127) / 128, height: (M + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }

        if M >= 5 && M < 32 && N >= 4096, K % 64 == 0, let nax16 = bf16NAXM16 {
            var params = QLinearParams(M: UInt32(M), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
            encoder.setComputePipelineState(nax16)
            encoder.setBuffer(x, offset: xOffset, index: 0)
            encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: (N + 127) / 128, height: (M + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }

        if M == 1 {
            encodeBF16LinearM1(encoder: encoder, x: x, xOffset: xOffset, weight: weight, y: y, yOffset: yOffset, N: N, K: K, scaleOut: scaleOut, applySiLU: applySiLU)
            return
        }

        encoder.setComputePipelineState(bf16GemmM4)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        var mOffset = 0
        let groupsX = (N + 7) / 8
        while mOffset < M {
            let chunk = min(4, M - mOffset)
            var params = QLinearParams(M: UInt32(chunk), N: UInt32(N), K: UInt32(K), flags: flags, scaleOut: scaleOut)
            encoder.setBuffer(x, offset: xOffset + mOffset * K * 2, index: 0)
            encoder.setBuffer(y, offset: yOffset + mOffset * N * 2, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<QLinearParams>.size, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: groupsX, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            mOffset += chunk
        }
    }

    // MARK: - DFlash-2 Kernel Helpers

    public func encodeAdd2Out(
        encoder: MTLComputeCommandEncoder,
        a: MTLBuffer,
        b: MTLBuffer,
        out: MTLBuffer,
        count: Int
    ) {
        var c = UInt32(count)
        encoder.setComputePipelineState(add2Out)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&c, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashCopyTap(
        encoder: MTLComputeCommandEncoder,
        src: MTLBuffer,
        dst: MTLBuffer,
        M: Int,
        hiddenSize: Int,
        tapIdx: Int,
        numTaps: Int
    ) {
        var params = DFlashTapCopyParams(
            M: UInt32(M),
            D: UInt32(hiddenSize),
            tapIdx: UInt32(tapIdx),
            numTaps: UInt32(numTaps)
        )
        encoder.setComputePipelineState(dflashCopyTap)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<DFlashTapCopyParams>.size, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (M * hiddenSize + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashGroupedDynamicConv(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        dynProj: MTLBuffer,
        baseKernel: TensorView,
        out: MTLBuffer,
        L: Int,
        hiddenSize: Int,
        kernelSize: Int,
        groupSize: Int,
        phase: Int
    ) {
        var params = DFlashConvParams(
            L: UInt32(L),
            D: UInt32(hiddenSize),
            kernelSize: UInt32(kernelSize),
            groupSize: UInt32(groupSize),
            phase: UInt32(phase)
        )
        encoder.setComputePipelineState(dflashGroupedDynamicConv)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(dynProj, offset: 0, index: 1)
        encoder.setBuffer(baseKernel.buffer, offset: baseKernel.offset, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<DFlashConvParams>.size, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (L * hiddenSize + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashHalfToFloat(
        encoder: MTLComputeCommandEncoder,
        src: MTLBuffer,
        dst: MTLBuffer,
        count: Int
    ) {
        var c = UInt32(count)
        encoder.setComputePipelineState(dflashHalfToFloat)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBytes(&c, length: MemoryLayout<UInt32>.size, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashGroupedDynamicConvAddF32(
        encoder: MTLComputeCommandEncoder,
        hidden: MTLBuffer,
        dynProj: MTLBuffer,
        baseKernel: TensorView,
        residual: MTLBuffer,
        L: Int,
        hiddenSize: Int,
        kernelSize: Int,
        groupSize: Int,
        phase: Int
    ) {
        var params = DFlashConvParams(
            L: UInt32(L),
            D: UInt32(hiddenSize),
            kernelSize: UInt32(kernelSize),
            groupSize: UInt32(groupSize),
            phase: UInt32(phase)
        )
        encoder.setComputePipelineState(dflashGroupedDynamicConvAddF32)
        encoder.setBuffer(hidden, offset: 0, index: 0)
        encoder.setBuffer(dynProj, offset: 0, index: 1)
        encoder.setBuffer(baseKernel.buffer, offset: baseKernel.offset, index: 2)
        encoder.setBuffer(residual, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<DFlashConvParams>.size, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (L * hiddenSize + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashRMSNormF32ToF16(
        encoder: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        weight: TensorView,
        y: MTLBuffer,
        yOffset: Int = 0,
        M: Int,
        hiddenSize: Int,
        eps: Float
    ) {
        var flags: UInt32 = 1 // with_scale
        if weight.dtype == .f16 { flags |= 4 }
        var params = GlimmerNormParams(
            numRows: UInt32(M),
            hiddenSize: UInt32(hiddenSize),
            flags: flags,
            eps: eps
        )
        encoder.setComputePipelineState(dflashRMSNormF32ToF16)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<GlimmerNormParams>.size, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: M, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public func encodeDFlashPrepCtxKVCache(
        encoder: MTLComputeCommandEncoder,
        kProj: MTLBuffer,
        vProj: MTLBuffer,
        kNormW: TensorView,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        S: Int,
        startPos: Int,
        numKVHeads: Int,
        headDim: Int,
        cacheCapacity: Int,
        ropeTheta: Float,
        eps: Float
    ) {
        var params = DFlashPrepParams(
            M: UInt32(S),
            startPos: UInt32(startPos),
            numQHeads: 0,
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            cacheCapacity: UInt32(cacheCapacity),
            ropeTheta: ropeTheta,
            eps: eps
        )
        encoder.setComputePipelineState(dflashPrepCtxKVCache)
        encoder.setBuffer(kProj, offset: 0, index: 0)
        encoder.setBuffer(vProj, offset: 0, index: 1)
        encoder.setBuffer(kNormW.buffer, offset: kNormW.offset, index: 2)
        encoder.setBuffer(kCache, offset: 0, index: 3)
        encoder.setBuffer(vCache, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<DFlashPrepParams>.size, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: S * numKVHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headDim, height: 1, depth: 1)
        )
    }

    public func encodeDFlashPrepPropQKV(
        encoder: MTLComputeCommandEncoder,
        qProj: MTLBuffer,
        kProj: MTLBuffer,
        vProj: MTLBuffer,
        qNormW: TensorView,
        kNormW: TensorView,
        qOut: MTLBuffer,
        propKOut: MTLBuffer,
        propVOut: MTLBuffer,
        L: Int,
        startPos: Int,
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        ropeTheta: Float,
        eps: Float
    ) {
        var params = DFlashPrepParams(
            M: UInt32(L),
            startPos: UInt32(startPos),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            cacheCapacity: 0,
            ropeTheta: ropeTheta,
            eps: eps
        )
        encoder.setComputePipelineState(dflashPrepPropQKV)
        encoder.setBuffer(qProj, offset: 0, index: 0)
        encoder.setBuffer(kProj, offset: 0, index: 1)
        encoder.setBuffer(vProj, offset: 0, index: 2)
        encoder.setBuffer(qNormW.buffer, offset: qNormW.offset, index: 3)
        encoder.setBuffer(kNormW.buffer, offset: kNormW.offset, index: 4)
        encoder.setBuffer(qOut, offset: 0, index: 5)
        encoder.setBuffer(propKOut, offset: 0, index: 6)
        encoder.setBuffer(propVOut, offset: 0, index: 7)
        encoder.setBytes(&params, length: MemoryLayout<DFlashPrepParams>.size, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: L * (numQHeads + numKVHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headDim, height: 1, depth: 1)
        )
    }

    public func encodeDFlashBlockAttention(
        encoder: MTLComputeCommandEncoder,
        q: MTLBuffer,
        ctxKCache: MTLBuffer,
        ctxVCache: MTLBuffer,
        propK: MTLBuffer,
        propV: MTLBuffer,
        out: MTLBuffer,
        L: Int,
        ctxStartPos: Int,
        ctxEndPos: Int,
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        windowSize: Int,
        cacheCapacity: Int,
        isCausal: Bool,
        scale: Float
    ) {
        var params = DFlashAttnParams(
            L: UInt32(L),
            ctxStartPos: UInt32(ctxStartPos),
            ctxEndPos: UInt32(ctxEndPos),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            windowSize: UInt32(windowSize),
            cacheCapacity: UInt32(cacheCapacity),
            isCausal: isCausal ? 1 : 0,
            scale: scale
        )
        encoder.setComputePipelineState(dflashBlockAttn)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(ctxKCache, offset: 0, index: 1)
        encoder.setBuffer(ctxVCache, offset: 0, index: 2)
        encoder.setBuffer(propK, offset: 0, index: 3)
        encoder.setBuffer(propV, offset: 0, index: 4)
        encoder.setBuffer(out, offset: 0, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<DFlashAttnParams>.size, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: numQHeads, height: (L + 3) / 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }
}
