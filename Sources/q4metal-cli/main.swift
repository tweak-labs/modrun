import Foundation
import Metal
import Q4Metal

@main
struct Q4MetalCLI {
    static let version = "0.3.0"

    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        let command = args.first ?? "help"

        switch command {
        case "-v", "--version", "version":
            print("modrun \(version)")
            return
        case "-h", "--help", "help":
            printUsage()
            return
        default:
            break
        }

        do {
            let ctx = try MetalContext()
            let caps = ctx.capabilities
            let ramGB = Double(caps.recommendedMaxWorkingSetSize) / (1024 * 1024 * 1024)
            print("modrun \(version) — \(caps.name) | GPU Max Working Set: \(String(format: "%.1f GB", ramGB)) | Metal 4 NAX: \(caps.supportsMetal4)\n")

            let kernels = try Q4Kernels(ctx: ctx)

            switch command {
            case "test":
                try Q4BenchmarkAndVerify.runSelfTests(ctx: ctx, kernels: kernels)
            case "bench":
                try Q4BenchmarkAndVerify.runM5MaxBenchmarks(ctx: ctx, kernels: kernels)
            case "all":
                try Q4BenchmarkAndVerify.runSelfTests(ctx: ctx, kernels: kernels)
                try Q4BenchmarkAndVerify.runM5MaxBenchmarks(ctx: ctx, kernels: kernels)
            case "inspect":
                guard args.count >= 2 else { printUsage(); exit(1) }
                let dir = URL(fileURLWithPath: args[1])
                let t0 = DispatchTime.now().uptimeNanoseconds
                let modrunModel = try ModrunModel.load(directory: dir, ctx: ctx, kernels: kernels)
                let sec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                switch modrunModel {
                case .qwen4(let model):
                    print(String(format: "Loaded %d-layer Qwen4 (%d-bit MLX) via zero-copy mmap in %.3fs! (MTP head: %@)",
                                 model.config.numHiddenLayers,
                                 model.config.defaultQuant.bits,
                                 sec,
                                 model.mtpWeights != nil ? "available" : "not found"))
                case .museGlimmer(let model):
                    let slidingCount = model.config.layerTypes.filter { $0 == .slidingAttention }.count
                    let globalCount = model.config.numHiddenLayers - slidingCount
                    print(String(format: "Loaded %d-layer Muse Glimmer 1.5 (%@, %d sliding/%d global) via zero-copy mmap in %.3fs!",
                                 model.config.numHiddenLayers,
                                 model.config.precisionLabel,
                                 slidingCount,
                                 globalCount,
                                 sec))
                }
            case "trace":
                guard args.count >= 2 else { printUsage(); exit(1) }
                try handleTrace(dirPath: args[1], ctx: ctx, kernels: kernels)
            case "run":
                try handleRun(args: Array(args.dropFirst()), ctx: ctx, kernels: kernels)
            case "serve":
                try handleServe(args: Array(args.dropFirst()), ctx: ctx, kernels: kernels)
            default:
                printUsage()
            }
        } catch {
            fputs("Error: \(error)\n", stderr)
            exit(1)
        }
    }

    private static func defaultContextLength(caps: GPUCapabilities, slots: Int) -> Int {
        let gpuGB = Double(caps.recommendedMaxWorkingSetSize) / (1024 * 1024 * 1024)
        if gpuGB >= 90 {
            return slots <= 2 ? 262_144 : 131_072
        } else if gpuGB >= 50 {
            return slots <= 1 ? 131_072 : 65_536
        } else {
            return slots <= 1 ? 65_536 : 32_768
        }
    }

    private static func handleRun(args: [String], ctx: MetalContext, kernels: Q4Kernels) throws {
        guard let dirPath = args.first else { printUsage(); exit(1) }
        var prompt: String? = nil
        var effort = "xhigh"
        var maxTokens = 32_768
        var maxCtx = defaultContextLength(caps: ctx.capabilities, slots: 1)
        var tempOverride: Float? = nil
        var topPOverride: Float? = nil
        var topKOverride: Int? = nil
        var useMTP = true
        var systemPrompt: String? = nil
        var draftDirPath: String? = nil
        var draftBlockSize: Int? = nil

        var i = 1
        while i < args.count {
            switch args[i] {
            case "-p", "--prompt":
                if i + 1 < args.count { prompt = args[i + 1]; i += 1 }
            case "--system":
                if i + 1 < args.count { systemPrompt = args[i + 1]; i += 1 }
            case "--draft":
                if i + 1 < args.count { draftDirPath = args[i + 1]; i += 1 }
            case "--draft-block-size":
                if i + 1 < args.count, let v = Int(args[i + 1]) { draftBlockSize = max(2, min(v, 16)); i += 1 }
            case "--effort":
                if i + 1 < args.count {
                    let cand = args[i + 1]
                    if ["xhigh", "high", "medium", "low", "off"].contains(cand) { effort = cand }
                    i += 1
                }
            case "--max-tokens":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxTokens = max(1, min(v, 1_048_576)); i += 1 }
            case "--ctx":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxCtx = max(128, min(v, 1_048_576)); i += 1 }
            case "--temp":
                if i + 1 < args.count, let v = Float(args[i + 1]), v.isFinite { tempOverride = max(0.0, min(v, 5.0)); i += 1 }
            case "--top-p":
                if i + 1 < args.count, let v = Float(args[i + 1]), v.isFinite { topPOverride = max(0.01, min(v, 1.0)); i += 1 }
            case "--top-k":
                if i + 1 < args.count, let v = Int(args[i + 1]) { topKOverride = max(1, min(v, 256)); i += 1 }
            case "--no-mtp":
                useMTP = false
            default:
                break
            }
            i += 1
        }

        let dir = URL(fileURLWithPath: dirPath)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let modrunModel = try ModrunModel.load(directory: dir, ctx: ctx, kernels: kernels)
        let tokenizer = try Qwen4Tokenizer(directory: dir, family: modrunModel.family)
        var sampling = SamplingParams.defaultParams(for: modrunModel.family)
        if let t = tempOverride { sampling.temperature = t }
        if let p = topPOverride { sampling.topP = p }
        if let k = topKOverride { sampling.topK = k }

        switch modrunModel {
        case .qwen4(let model):
            let draftModel: DFlash2Model? = try draftDirPath.map {
                try DFlash2Model.load(directory: URL(fileURLWithPath: $0), ctx: ctx, kernels: kernels)
            }
            let dflashGen: Qwen4DFlash2Generator? = try draftModel.map {
                try Qwen4DFlash2Generator(target: model, draft: $0, tokenizer: tokenizer, maxSeqLen: maxCtx, blockSize: draftBlockSize ?? $0.config.blockSize)
            }
            let gen: Qwen4Generator? = (dflashGen == nil)
                ? try Qwen4Generator(model: model, tokenizer: tokenizer, maxSeqLen: maxCtx)
                : nil
            let loadSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            if let df = dflashGen {
                print(String(format: "Loaded %d-bit Qwen4-35B-A3B + %@ DFlash-2 (block=%d) in %.2fs | Ctx: %d | reasoning_effort: %@\n",
                             model.config.defaultQuant.bits, df.draft.config.precisionLabel, df.blockSize, loadSec, maxCtx, effort))
            } else {
                print(String(format: "Loaded %d-bit Qwen4-35B-A3B in %.2fs | Ctx: %d | MTP: %@ | reasoning_effort: %@\n",
                             model.config.defaultQuant.bits, loadSec, maxCtx,
                             (useMTP && model.mtpWeights != nil) ? "on" : "off", effort))
            }

            func runTurn(messages: [ChatMessage]) throws {
                let promptIds = tokenizer.encodeChatPrompt(messages: messages, reasoningEffort: effort)
                let stats: GenerationStats
                if let df = dflashGen {
                    stats = try df.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling) { _, piece in
                        print(piece, terminator: "")
                        fflush(stdout)
                    }
                } else {
                    stats = try gen!.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, useMTP: useMTP) { _, piece in
                        print(piece, terminator: "")
                        fflush(stdout)
                    }
                }
                print("\n")
                var summary = String(format: "[prefill: %d tok @ %.1f tok/s | decode: %d tok @ %.1f tok/s",
                                     stats.promptTokens, stats.prefillTokPerSec,
                                     stats.generatedTokens, stats.decodeTokPerSec)
                if stats.mtpDrafted > 0 {
                    let label = (dflashGen != nil) ? "DFlash-2 accept" : "MTP accept"
                    summary += String(format: " | %@: %.1f%% (%d/%d)",
                                      label, stats.mtpAcceptRate * 100.0, stats.mtpAccepted, stats.mtpDrafted)
                }
                summary += "]"
                print(summary)
            }

            if let p = prompt {
                var msgs: [ChatMessage] = []
                if let sys = systemPrompt { msgs.append(ChatMessage(role: "system", content: sys)) }
                msgs.append(ChatMessage(role: "user", content: p))
                try runTurn(messages: msgs)
            } else {
                var history: [ChatMessage] = []
                if let sys = systemPrompt { history.append(ChatMessage(role: "system", content: sys)) }
                print("Interactive mode (type 'exit' or Ctrl-D to quit, '/clear' to reset):\n")
                while true {
                    print("\n> ", terminator: "")
                    fflush(stdout)
                    guard let line = readLine() else { break }
                    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed == "exit" || trimmed == "quit" { break }
                    if trimmed == "/clear" { history.removeAll(); gen?.clearPrefixCache(); print("[cleared]"); continue }
                    if trimmed.isEmpty { continue }

                    history.append(ChatMessage(role: "user", content: trimmed))
                    var reply = ""
                    let promptIds = tokenizer.encodeChatPrompt(messages: history, reasoningEffort: effort)
                    let stats: GenerationStats
                    if let df = dflashGen {
                        stats = try df.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling) { tok, piece in
                            print(piece, terminator: "")
                            fflush(stdout)
                            if tok != tokenizer.thinkStartId && tok != tokenizer.thinkEndId { reply += piece }
                        }
                    } else {
                        stats = try gen!.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, useMTP: useMTP) { tok, piece in
                            print(piece, terminator: "")
                            fflush(stdout)
                            if tok != tokenizer.thinkStartId && tok != tokenizer.thinkEndId { reply += piece }
                        }
                    }
                    history.append(ChatMessage(role: "assistant", content: reply))
                    print(String(format: "\n[%.1f tok/s | %d tokens]", stats.decodeTokPerSec, stats.generatedTokens))
                }
            }

        case .museGlimmer(let model):
            let draftModel: DFlash2Model? = try draftDirPath.map {
                try DFlash2Model.load(directory: URL(fileURLWithPath: $0), ctx: ctx, kernels: kernels)
            }
            let dflashGen: MuseGlimmerDFlash2Generator? = try draftModel.map {
                try MuseGlimmerDFlash2Generator(target: model, draft: $0, tokenizer: tokenizer, maxSeqLen: maxCtx, blockSize: draftBlockSize ?? 8)
            }
            let plainGen: MuseGlimmerGenerator? = (dflashGen == nil)
                ? try MuseGlimmerGenerator(model: model, tokenizer: tokenizer, maxSeqLen: maxCtx)
                : nil
            let loadSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            if let df = dflashGen {
                print(String(format: "Loaded %@ Muse Glimmer 1.5 (%d layers) + %@ DFlash-2 (block=%d) in %.2fs | Ctx: %d | reasoning_effort: %@\n",
                             model.config.precisionLabel, model.config.numHiddenLayers,
                             df.draft.config.precisionLabel, df.blockSize, loadSec, maxCtx, effort))
            } else {
                print(String(format: "Loaded %@ Muse Glimmer 1.5 (%d layers) in %.2fs | Ctx: %d | reasoning_effort: %@\n",
                             model.config.precisionLabel, model.config.numHiddenLayers, loadSec, maxCtx, effort))
            }

            func runTurn(messages: [ChatMessage]) throws -> (reply: String, reasoning: String, stats: GenerationStats) {
                let promptIds = tokenizer.encodeChatPrompt(messages: messages, reasoningEffort: effort)
                var parser = MuseGlimmerOutputParser(initialRecipient: effort == "off" ? "user" : nil)
                var reply = ""
                var reasoning = ""
                var printedThinkHeader = false
                var printedAnswerHeader = false

                let handlePiece: (Int32, String) -> Void = { tok, piece in
                    let events = parser.push(token: tok, text: piece, tokenizer: tokenizer)
                    for ev in events {
                        switch ev {
                        case .reasoning(let r):
                            if !printedThinkHeader {
                                print("<think>\n", terminator: "")
                                printedThinkHeader = true
                            }
                            reasoning += r
                            print(r, terminator: "")
                            fflush(stdout)
                        case .content(let c):
                            if printedThinkHeader && !printedAnswerHeader {
                                print("\n</think>\n\n", terminator: "")
                                printedAnswerHeader = true
                            }
                            reply += c
                            print(c, terminator: "")
                            fflush(stdout)
                        }
                    }
                }

                let stats: GenerationStats
                if let df = dflashGen {
                    stats = try df.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, onToken: handlePiece)
                } else {
                    stats = try plainGen!.generate(promptTokens: promptIds, maxTokens: maxTokens, sampling: sampling, onToken: handlePiece)
                }
                if printedThinkHeader && !printedAnswerHeader {
                    print("\n</think>", terminator: "")
                }
                return (reply, reasoning, stats)
            }

            if let p = prompt {
                var msgs: [ChatMessage] = []
                if let sys = systemPrompt { msgs.append(ChatMessage(role: "system", content: sys)) }
                msgs.append(ChatMessage(role: "user", content: p))
                let (_, _, stats) = try runTurn(messages: msgs)
                print("\n")
                var summary = String(format: "[prefill: %d tok @ %.1f tok/s | decode: %d tok @ %.1f tok/s",
                                     stats.promptTokens, stats.prefillTokPerSec,
                                     stats.generatedTokens, stats.decodeTokPerSec)
                if stats.mtpDrafted > 0 {
                    summary += String(format: " | DFlash-2 accept: %.1f%% (%d/%d)",
                                      stats.mtpAcceptRate * 100.0, stats.mtpAccepted, stats.mtpDrafted)
                }
                summary += "]"
                print(summary)
            } else {
                var history: [ChatMessage] = []
                if let sys = systemPrompt { history.append(ChatMessage(role: "system", content: sys)) }
                print("Interactive mode (type 'exit' or Ctrl-D to quit, '/clear' to reset):\n")
                while true {
                    print("\n> ", terminator: "")
                    fflush(stdout)
                    guard let line = readLine() else { break }
                    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                    if trimmed == "exit" || trimmed == "quit" { break }
                    if trimmed == "/clear" { history.removeAll(); plainGen?.clearPrefixCache(); print("[cleared]"); continue }
                    if trimmed.isEmpty { continue }

                    history.append(ChatMessage(role: "user", content: trimmed))
                    let (reply, reasoning, stats) = try runTurn(messages: history)
                    history.append(ChatMessage(role: "assistant", content: reply, reasoningContent: reasoning.isEmpty ? nil : reasoning))
                    print(String(format: "\n[%.1f tok/s | %d tokens]", stats.decodeTokPerSec, stats.generatedTokens))
                }
            }
        }
    }

    private static func handleServe(args: [String], ctx: MetalContext, kernels: Q4Kernels) throws {
        guard let dirPath = args.first else { printUsage(); exit(1) }
        var host = "127.0.0.1"
        var port: UInt16 = 8080
        var effort = "xhigh"
        var maxCtxOverride: Int? = nil
        var maxSlots = 4
        var useMTP = true
        var usePrefixCache = true
        var corsOrigin: String? = nil
        var draftDirPath: String? = nil
        var draftBlockSize = 8

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--host":
                if i + 1 < args.count { host = args[i + 1]; i += 1 }
            case "--port":
                if i + 1 < args.count, let v = UInt16(args[i + 1]) { port = v; i += 1 }
            case "--effort":
                if i + 1 < args.count {
                    let cand = args[i + 1]
                    if ["xhigh", "high", "medium", "low", "off"].contains(cand) { effort = cand }
                    i += 1
                }
            case "--ctx":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxCtxOverride = max(128, min(v, 1_048_576)); i += 1 }
            case "--max-slots":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxSlots = max(1, min(v, 8)); i += 1 }
            case "--cors-origin":
                if i + 1 < args.count { corsOrigin = args[i + 1]; i += 1 }
            case "--draft":
                if i + 1 < args.count { draftDirPath = args[i + 1]; i += 1 }
            case "--draft-block-size":
                if i + 1 < args.count, let v = Int(args[i + 1]) { draftBlockSize = max(2, min(v, 16)); i += 1 }
            case "--no-mtp":
                useMTP = false
            case "--no-prefix-cache":
                usePrefixCache = false
            default:
                break
            }
            i += 1
        }

        let maxCtx = maxCtxOverride ?? defaultContextLength(caps: ctx.capabilities, slots: maxSlots)

        let dir = URL(fileURLWithPath: dirPath)
        let modrunModel = try ModrunModel.load(directory: dir, ctx: ctx, kernels: kernels)
        let tokenizer = try Qwen4Tokenizer(directory: dir, family: modrunModel.family)
        let dflashDraft: DFlash2Model? = try draftDirPath.map {
            try DFlash2Model.load(directory: URL(fileURLWithPath: $0), ctx: ctx, kernels: kernels)
        }
        let scheduler = try ContinuousBatchScheduler(
            modrunModel: modrunModel,
            tokenizer: tokenizer,
            maxSlots: maxSlots,
            maxSeqLen: maxCtx,
            useSoloMTP: useMTP,
            usePrefixCache: usePrefixCache,
            dflashDraft: dflashDraft,
            dflashBlockSize: draftBlockSize
        )
        let server = Q4OpenAIServer(
            scheduler: scheduler,
            modelName: dir.lastPathComponent,
            host: host,
            port: port,
            defaultEffort: effort,
            allowCORSOrigin: corsOrigin
        )
        try server.start()
    }

    private static func handleTrace(dirPath: String, ctx: MetalContext, kernels: Q4Kernels) throws {
        let dir = URL(fileURLWithPath: dirPath)
        let modrunModel = try ModrunModel.load(directory: dir, ctx: ctx, kernels: kernels)
        switch modrunModel {
        case .qwen4(let model):
            let cache = try Qwen4Cache(ctx: ctx, config: model.config, maxSeqLen: 128)
            let scratch = try Qwen4Scratchpad(ctx: ctx, config: model.config, maxBatch: 8, maxSeqLen: 128)
            try model.debugTraceSingleToken(token: 9707, cache: cache, scratch: scratch)
        case .museGlimmer(let model):
            let cache = try MuseGlimmerCache(ctx: ctx, config: model.config, maxSeqLen: 128, prefillMargin: 16)
            let scratch = try MuseGlimmerScratchpad(ctx: ctx, config: model.config, maxBatch: 8, maxLogitsBatch: 4)
            try model.forward(tokens: [Int32(model.config.bosTokenId)], cache: cache, scratch: scratch, allLogits: true)
            let logits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: model.config.vocabSize)
            var topIdx = 0
            var topVal: Float = -.infinity
            for v in 0..<model.config.vocabSize {
                let x = Float(logits[v])
                if x.isFinite && x > topVal { topVal = x; topIdx = v }
            }
            print(String(format: "Muse Glimmer trace BOS=%d -> top1 token=%d logit=%.4f", model.config.bosTokenId, topIdx, topVal))
        }
    }

    private static func printUsage() {
        print("""
        modrun \(version) — Metal 4 inference engine by TweakLabs (Qwen4 + Muse Glimmer 1.5)

        Usage: modrun <command> [options]

        Commands:
          version                    Print modrun version (--version, -v)
          all                        Run all CPU-vs-GPU self-tests + M5 Max 40-layer benchmark
          test                       Run numerical verification tests (Qwen4 + Muse Glimmer 1.5)
          bench                      Run M5 Max microbenchmarks + 40-layer Qwen4-35B-A3B benchmark
          inspect <model-dir>        Verify zero-copy mmap loading of a Hugging Face MLX checkpoint
          run <model-dir> [opts]     Run interactive chat or single-shot generation
              -p, --prompt <text>      Single prompt (omit for interactive REPL)
              --system <text>          Optional system prompt
              --effort <level>         xhigh | high | medium | low | off (default: xhigh)
              --max-tokens <n>         Max tokens to generate (default: 32768)
              --ctx <n>                Max context length (default: auto, 262144 on 128GB Macs)
              --temp <f>               Temperature (default: 1.0)
              --top-p <f>              Top-p nucleus sampling (default: 0.95)
              --top-k <n>              Top-k sampling (default: 20 Qwen4 / 64 Muse Glimmer)
              --draft <dflash2-dir>    Optional DFlash-2 drafter directory (Muse Glimmer 1.5)
              --draft-block-size <n>   DFlash-2 draft block size 2..16 (default: 8)
              --no-mtp                 Disable MTP speculative decoding (Qwen4)
          serve <model-dir> [opts]   Start multi-client OpenAI HTTP/SSE server (continuous batching!)
              --host <ip>              IPv4 bind address (default: 127.0.0.1, localhost-only)
              --port <n>               Port to listen on (default: 8080)
              --max-slots <n>          Concurrent continuous-batch slots 1..8 (default: 4)
              --effort <level>         Default reasoning_effort (default: xhigh)
              --ctx <n>                Max context length per slot (default: auto, 131072/slot on 128GB)
              --cors-origin <origin>   Optional CORS Access-Control-Allow-Origin header
              --draft <dflash2-dir>    Optional DFlash-2 drafter directory (Solo-DFlash2 on Muse Glimmer)
              --draft-block-size <n>   DFlash-2 draft block size 2..16 (default: 8)
              --no-mtp                 Disable automatic Solo-MTP / Solo-DFlash2 speculative decoding
              --no-prefix-cache        Disable cross-request prefix caching (recommended for multi-user servers)
        """)
    }
}
