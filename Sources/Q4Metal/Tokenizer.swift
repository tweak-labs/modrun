import Foundation

/// Per-request thread-safe UTF-8 stream decoder (allows concurrent requests to share one immutable Qwen4Tokenizer!).
public struct StreamingUTF8Decoder: Sendable {
    private var pending: Data = Data()

    public init() {}

    public mutating func decode(_ token: Int32, using tokenizer: Qwen4Tokenizer, skipSpecial: Bool = false) -> String {
        if skipSpecial, tokenizer.idToSpecial[token] != nil { return "" }
        if let sp = tokenizer.idToSpecial[token] {
            let flushed = flush()
            return flushed + sp
        }
        guard let d = tokenizer.decoder[token] else { return "" }
        pending.append(d)

        var validLen = pending.count
        while validLen > 0 {
            let slice = pending.prefix(validLen)
            if let str = String(data: slice, encoding: .utf8) {
                pending.removeFirst(validLen)
                return str
            }
            if pending.count - validLen >= 4 {
                let fallback = String(decoding: pending, as: UTF8.self)
                pending.removeAll(keepingCapacity: true)
                return fallback
            }
            validLen -= 1
        }
        return ""
    }

    public mutating func flush() -> String {
        guard !pending.isEmpty else { return "" }
        let s = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return s
    }
}

public struct ChatMessage: Codable, Sendable {
    public let role: String
    public let content: String
    public let toolCalls: [ChatToolCall]
    public let toolCallId: String?
    public let reasoningContent: String?

    public init(
        role: String,
        content: String,
        toolCalls: [ChatToolCall] = [],
        toolCallId: String? = nil,
        reasoningContent: String? = nil
    ) {
        self.role = role
        self.content = content
        self.toolCalls = toolCalls
        self.toolCallId = toolCallId
        self.reasoningContent = reasoningContent
    }

    enum CodingKeys: String, CodingKey {
        case role, content
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
        case reasoningContent = "reasoning_content"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decode(String.self, forKey: .role)
        content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        toolCalls = try c.decodeIfPresent([ChatToolCall].self, forKey: .toolCalls) ?? []
        toolCallId = try c.decodeIfPresent(String.self, forKey: .toolCallId)
        reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
    }
}

/// Zero-dependency pure-Swift Byte-Level BPE Tokenizer supporting both:
/// - **Qwen4** (`tiktoken.model` + `tokenizer_config.json`, or `tokenizer-compat/tokenizer.json`)
/// - **Muse Glimmer 1.5** (`tokenizer.json` with HuggingFace BPE `merges` + `pre_tokenizer` regex + Muse Spark Open template)
public final class Qwen4Tokenizer: @unchecked Sendable {
    public let family: ModelFamily
    public let encoder: [Data: Int32]
    public let decoder: [Int32: Data]
    public let specialToId: [String: Int32]
    public let idToSpecial: [Int32: String]
    public let eosTokenIds: Set<Int32>

    // Qwen4 special tokens
    public let imStartId: Int32
    public let imEndId: Int32
    public let thinkStartId: Int32
    public let thinkEndId: Int32
    public let toolCallStartId: Int32
    public let toolCallEndId: Int32

    // Muse Glimmer (Muse Spark Open) special tokens
    public let bosTokenId: Int32
    public let startTokenId: Int32
    public let messageTokenId: Int32
    public let eomTokenId: Int32
    public let eotTokenId: Int32

    /// Optional HF `tokenizer.json` BPE merge table: key = `(idA << 32) | idB`, value = `(rank << 32) | mergedId`.
    private let mergeRanks: [UInt64: UInt64]
    private let byteToId: [Int32]
    private let pretokenizeRegex: NSRegularExpression
    private let specialRegex: NSRegularExpression?
    private var utf8Pending: Data = Data()

    public init(directory: URL, family: ModelFamily? = nil) throws {
        let resolvedFamily: ModelFamily
        if let f = family {
            resolvedFamily = f
        } else if FileManager.default.fileExists(atPath: directory.appendingPathComponent("config.json").path) {
            resolvedFamily = (try? ModelFamily.detect(directory: directory)) ?? .qwen4
        } else {
            resolvedFamily = .qwen4
        }
        self.family = resolvedFamily

        let tiktokenURL = directory.appendingPathComponent("tiktoken.model")
        let tokConfigURL = directory.appendingPathComponent("tokenizer_config.json")
        let compatTokJSON = directory.appendingPathComponent("tokenizer-compat/tokenizer.json")
        let rootTokJSON = directory.appendingPathComponent("tokenizer.json")

        var enc: [Data: Int32] = [:]
        var dec: [Int32: Data] = [:]
        var specToId: [String: Int32] = [:]
        var idToSpec: [Int32: String] = [:]
        var mRanks: [UInt64: UInt64] = [:]
        var pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        var hasCustomConfigPattern = false

        let maxTokFileBytes = 64 * 1024 * 1024 // 64 MB cap against crafted oversized tokenizer files
        func readBounded(_ url: URL) throws -> Data {
            let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
            guard size > 0 && size <= maxTokFileBytes else {
                throw Q4MetalError.invalidModel("Tokenizer file \(url.lastPathComponent) size (\(size)) exceeds 64 MB limit")
            }
            return try Data(contentsOf: url)
        }

        // 1. Parse tokenizer_config.json for added/special tokens and pretokenize regex
        if FileManager.default.fileExists(atPath: tokConfigURL.path),
           let cfgData = try? readBounded(tokConfigURL),
           let cfg = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
            if let rx = cfg["pretokenize_regex"] as? String, !rx.isEmpty, rx.count <= 512 {
                pattern = rx
                hasCustomConfigPattern = true
            }
            if let added = cfg["added_tokens_decoder"] as? [String: Any] {
                for (idStr, val) in added {
                    if let id = Int32(idStr), id >= 0,
                       let info = val as? [String: Any],
                       let content = info["content"] as? String {
                        specToId[content] = id
                        idToSpec[id] = content
                        if let d = content.data(using: .utf8) {
                            dec[id] = d
                        }
                    }
                }
            }
        }

        // 2. Load base BPE ranks from tiktoken.model (preferred for Qwen4) or tokenizer.json (HuggingFace BPE)
        if FileManager.default.fileExists(atPath: tiktokenURL.path) {
            let rawData = try readBounded(tiktokenURL)
            enc.reserveCapacity(250_000)
            dec.reserveCapacity(250_000)
            for rawLine in rawData.split(separator: 0x0A, omittingEmptySubsequences: true) {
                var lineSlice = rawLine
                if lineSlice.last == 0x0D { lineSlice = lineSlice.dropLast() }
                guard let spaceIdx = lineSlice.firstIndex(of: 0x20) else { continue }
                let b64Data = Data(lineSlice[..<spaceIdx])
                let rankStr = String(decoding: lineSlice[lineSlice.index(after: spaceIdx)...], as: UTF8.self)
                if let rank = Int32(rankStr), rank >= 0, let bytes = Data(base64Encoded: b64Data) {
                    enc[bytes] = rank
                    dec[rank] = bytes
                }
            }
        } else {
            let jsonURL = FileManager.default.fileExists(atPath: rootTokJSON.path) ? rootTokJSON : compatTokJSON
            guard FileManager.default.fileExists(atPath: jsonURL.path) else {
                throw Q4MetalError.invalidModel("Neither tiktoken.model nor tokenizer.json found in \(directory.lastPathComponent)")
            }
            let data = try readBounded(jsonURL)
            guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let model = root["model"] as? [String: Any],
                  let vocab = model["vocab"] as? [String: Int] else {
                throw Q4MetalError.invalidModel("Malformed tokenizer.json")
            }

            // Extract Split pre-tokenizer regex from tokenizer.json if tokenizer_config.json didn't specify one
            if !hasCustomConfigPattern, let extracted = Self.extractSplitRegex(from: root["pre_tokenizer"]),
               extracted.count <= 1024,
               (try? NSRegularExpression(pattern: extracted, options: [])) != nil {
                pattern = extracted
            }

            let byteMap = Self.gpt2UnicodeToByte()
            enc.reserveCapacity(vocab.count)
            dec.reserveCapacity(vocab.count)
            for (tokStr, idInt) in vocab where idInt >= 0 && idInt <= Int(Int32.max) {
                let id = Int32(idInt)
                var raw = Data()
                raw.reserveCapacity(tokStr.count)
                for scalar in tokStr.unicodeScalars {
                    if let b = byteMap[scalar] {
                        raw.append(b)
                    } else {
                        raw.append(contentsOf: String(scalar).utf8)
                    }
                }
                enc[raw] = id
                dec[id] = raw
            }

            // Build exact HF BPE merge rank table when `merges` are present
            if let mergesAny = model["merges"] as? [Any], !mergesAny.isEmpty {
                let cappedMerges = mergesAny.prefix(2_000_000)
                mRanks.reserveCapacity(cappedMerges.count)
                for (rankIdx, entry) in cappedMerges.enumerated() {
                    let aStr: String
                    let bStr: String
                    if let pair = entry as? [String], pair.count == 2 {
                        aStr = pair[0]
                        bStr = pair[1]
                    } else if let line = entry as? String, let sp = line.firstIndex(of: " ") {
                        aStr = String(line[..<sp])
                        bStr = String(line[line.index(after: sp)...])
                    } else {
                        continue
                    }
                    if let idA = vocab[aStr], let idB = vocab[bStr], let merged = vocab[aStr + bStr],
                       idA >= 0, idB >= 0, merged >= 0,
                       idA < 1_000_000, idB < 1_000_000, merged < 1_000_000 {
                        let key = (UInt64(UInt32(idA)) << 32) | UInt64(UInt32(idB))
                        let val = (UInt64(UInt32(rankIdx)) << 32) | UInt64(UInt32(merged))
                        if mRanks[key] == nil {
                            mRanks[key] = val
                        }
                    }
                }
            }

            if let addedList = root["added_tokens"] as? [[String: Any]] {
                for item in addedList {
                    if let idInt = item["id"] as? Int, idInt >= 0 && idInt <= Int(Int32.max),
                       let content = item["content"] as? String {
                        let id = Int32(idInt)
                        specToId[content] = id
                        idToSpec[id] = content
                        if let d = content.data(using: .utf8) { dec[id] = d }
                    }
                }
            }
        }

        var b2id = Array(repeating: Int32(-1), count: 256)
        for b in 0..<256 {
            if let id = enc[Data([UInt8(b)])] {
                b2id[b] = id
            }
        }

        self.encoder = enc
        self.decoder = dec
        self.specialToId = specToId
        self.idToSpecial = idToSpec
        self.mergeRanks = mRanks
        self.byteToId = b2id

        self.imStartId = specToId["<|im_start|>"] ?? 248_045
        self.imEndId = specToId["<|im_end|>"] ?? 248_046
        self.thinkStartId = specToId["<think>"] ?? 248_068
        self.thinkEndId = specToId["</think>"] ?? 248_069
        self.toolCallStartId = specToId["<tool_call>"] ?? 248_058
        self.toolCallEndId = specToId["</tool_call>"] ?? 248_059

        self.bosTokenId = specToId["<|begin_of_text|>"] ?? 200_000
        self.startTokenId = specToId["<|start|>"] ?? 200_022
        self.messageTokenId = specToId["<|message|>"] ?? 200_023
        self.eomTokenId = specToId["<|eom|>"] ?? 200_007
        self.eotTokenId = specToId["<|eot|>"] ?? 200_008

        switch resolvedFamily {
        case .qwen4:
            self.eosTokenIds = Set([
                specToId["<|im_end|>"] ?? 248_046,
                specToId["<|endoftext|>"] ?? 248_044
            ])
        case .museGlimmer:
            self.eosTokenIds = Set([
                specToId["<|end_of_text|>"] ?? 200_001,
                specToId["<|eot|>"] ?? 200_008
            ])
        }

        self.pretokenizeRegex = try NSRegularExpression(pattern: pattern, options: [])

        // Exclude placeholder `<|reserved_special_token_*|>` entries from the special alternation regex
        // so compiling specialRegex stays sub-millisecond even with 2,048 added tokens.
        let activeSpecials = specToId.keys.filter { !$0.hasPrefix("<|reserved_special_token_") }
        if !activeSpecials.isEmpty {
            let escaped = activeSpecials.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
            self.specialRegex = try? NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
        } else {
            self.specialRegex = nil
        }
    }

    /// Creates a minimal synthetic tokenizer for unit testing without model files on disk.
    public init(syntheticVocab: [String], family: ModelFamily = .qwen4) {
        self.family = family
        var enc: [Data: Int32] = [:]
        var dec: [Int32: Data] = [:]
        var b2id = Array(repeating: Int32(-1), count: 256)
        for b in 0..<256 {
            let d = Data([UInt8(b)])
            enc[d] = Int32(b)
            dec[Int32(b)] = d
            b2id[b] = Int32(b)
        }
        var nextId: Int32 = 256
        for s in syntheticVocab {
            let d = Data(s.utf8)
            if enc[d] == nil {
                enc[d] = nextId
                dec[nextId] = d
                nextId += 1
            }
        }
        self.encoder = enc
        self.mergeRanks = [:]
        self.byteToId = b2id

        let specToId: [String: Int32]
        switch family {
        case .qwen4:
            specToId = [
                "<|endoftext|>": 500, "<|im_start|>": 501, "<|im_end|>": 502,
                "<think>": 503, "</think>": 504, "<tool_call>": 505, "</tool_call>": 506
            ]
        case .museGlimmer:
            specToId = [
                "<|begin_of_text|>": 500, "<|end_of_text|>": 501, "<|eot|>": 502,
                "<|eom|>": 503, "<|start|>": 504, "<|message|>": 505
            ]
        }
        var idToSpec: [Int32: String] = [:]
        for (s, id) in specToId {
            idToSpec[id] = s
            dec[id] = Data(s.utf8)
        }
        self.decoder = dec
        self.specialToId = specToId
        self.idToSpecial = idToSpec
        self.imStartId = specToId["<|im_start|>"] ?? 501
        self.imEndId = specToId["<|im_end|>"] ?? 502
        self.thinkStartId = specToId["<think>"] ?? 503
        self.thinkEndId = specToId["</think>"] ?? 504
        self.toolCallStartId = specToId["<tool_call>"] ?? 505
        self.toolCallEndId = specToId["</tool_call>"] ?? 506

        self.bosTokenId = specToId["<|begin_of_text|>"] ?? 500
        self.startTokenId = specToId["<|start|>"] ?? 504
        self.messageTokenId = specToId["<|message|>"] ?? 505
        self.eomTokenId = specToId["<|eom|>"] ?? 503
        self.eotTokenId = specToId["<|eot|>"] ?? 502

        switch family {
        case .qwen4:
            self.eosTokenIds = [500, 502]
        case .museGlimmer:
            self.eosTokenIds = [501, 502]
        }

        self.pretokenizeRegex = try! NSRegularExpression(pattern: #"\S+|\s+"#, options: [])
        let escaped = specToId.keys.sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
        self.specialRegex = try? NSRegularExpression(pattern: escaped.joined(separator: "|"), options: [])
    }

    // MARK: - Byte-Pair Encoding

    public func encode(_ text: String, allowSpecial: Bool = false) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if !allowSpecial || specialRegex == nil {
            return encodeOrdinary(text)
        }

        var result: [Int32] = []
        let ns = text as NSString
        let matches = specialRegex!.matches(in: text, range: NSRange(location: 0, length: ns.length))
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let slice = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                result.append(contentsOf: encodeOrdinary(slice))
            }
            let spStr = ns.substring(with: m.range)
            if let sid = specialToId[spStr] {
                result.append(sid)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            result.append(contentsOf: encodeOrdinary(ns.substring(from: cursor)))
        }
        return result
    }

    private func encodeOrdinary(_ text: String) -> [Int32] {
        var ids: [Int32] = []
        let ns = text as NSString
        let matches = pretokenizeRegex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            let bytes = Data(piece.utf8)
            if let direct = encoder[bytes] {
                ids.append(direct)
            } else {
                ids.append(contentsOf: bpeMerge(bytes))
            }
        }
        return ids
    }

    private func bpeMerge(_ piece: Data) -> [Int32] {
        let n = piece.count
        if n == 0 { return [] }
        if n == 1 {
            if let id = encoder[piece] { return [id] }
            return []
        }

        // Cap single-piece BPE merge length to prevent O(n^2) CPU DoS on adversarial unbroken strings
        let maxChunkBytes = 256
        if n > maxChunkBytes {
            var allOut: [Int32] = []
            var pos = 0
            while pos < n {
                let end = min(pos + maxChunkBytes, n)
                allOut.append(contentsOf: bpeMerge(piece.subdata(in: pos..<end)))
                pos = end
            }
            return allOut
        }

        // Fast exact HF BPE merge path when `merges` table was loaded from tokenizer.json
        if !mergeRanks.isEmpty {
            var ids: [Int32] = []
            ids.reserveCapacity(n)
            for b in piece {
                let tid = byteToId[Int(b)]
                if tid >= 0 { ids.append(tid) }
            }
            while ids.count > 1 {
                var bestRank: UInt32 = .max
                var bestIdx = -1
                var bestMerged: Int32 = -1
                for i in 0..<(ids.count - 1) {
                    let key = (UInt64(UInt32(bitPattern: ids[i])) << 32) | UInt64(UInt32(bitPattern: ids[i + 1]))
                    if let packed = mergeRanks[key] {
                        let r = UInt32(packed >> 32)
                        if r < bestRank {
                            bestRank = r
                            bestIdx = i
                            bestMerged = Int32(bitPattern: UInt32(packed & 0xFFFF_FFFF))
                        }
                    }
                }
                if bestIdx < 0 { break }
                ids[bestIdx] = bestMerged
                ids.remove(at: bestIdx + 1)
            }
            return ids
        }

        // Standard tiktoken rank-ordered BPE merge
        var parts: [(start: Int, end: Int)] = (0..<n).map { ($0, $0 + 1) }

        while parts.count > 1 {
            var bestRank = Int32.max
            var bestIdx = -1
            for i in 0..<(parts.count - 1) {
                let sub = piece.subdata(in: parts[i].start..<parts[i + 1].end)
                if let r = encoder[sub], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            parts[bestIdx] = (parts[bestIdx].start, parts[bestIdx + 1].end)
            parts.remove(at: bestIdx + 1)
        }

        var out: [Int32] = []
        out.reserveCapacity(parts.count)
        for p in parts {
            let sub = piece.subdata(in: p.start..<p.end)
            if let id = encoder[sub] {
                out.append(id)
            }
        }
        return out
    }

    // MARK: - Decoding (with Streaming UTF-8 Reassembly)

    public func decode(_ tokens: [Int32], skipSpecial: Bool = false) -> String {
        var bytes = Data()
        for t in tokens {
            if skipSpecial, idToSpecial[t] != nil { continue }
            if let d = decoder[t] {
                bytes.append(d)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Decodes a single streamed token, buffering incomplete multi-byte UTF-8 sequences until complete.
    public func decodeStreaming(_ token: Int32, skipSpecial: Bool = false) -> String {
        if skipSpecial, idToSpecial[token] != nil { return "" }
        if let sp = idToSpecial[token] {
            let flushed = flushPendingUTF8()
            return flushed + sp
        }
        guard let d = decoder[token] else { return "" }
        utf8Pending.append(d)

        var validLen = utf8Pending.count
        while validLen > 0 {
            let slice = utf8Pending.prefix(validLen)
            if let str = String(data: slice, encoding: .utf8) {
                utf8Pending.removeFirst(validLen)
                return str
            }
            if utf8Pending.count - validLen >= 4 {
                let fallback = String(decoding: utf8Pending, as: UTF8.self)
                utf8Pending.removeAll(keepingCapacity: true)
                return fallback
            }
            validLen -= 1
        }
        return ""
    }

    public func flushPendingUTF8() -> String {
        guard !utf8Pending.isEmpty else { return "" }
        let s = String(decoding: utf8Pending, as: UTF8.self)
        utf8Pending.removeAll(keepingCapacity: true)
        return s
    }

    public func resetStreamState() {
        utf8Pending.removeAll(keepingCapacity: true)
    }

    // MARK: - Chat Templates (Anti-Injection: User Text Tokenized with allowSpecial=false!)

    public func encodeChatPrompt(
        messages: [ChatMessage],
        reasoningEffort: String = "xhigh",
        addGenerationPrompt: Bool = true,
        tools: [ChatTool] = []
    ) -> [Int32] {
        switch family {
        case .qwen4:
            return encodeQwen4ChatPrompt(
                messages: messages,
                reasoningEffort: reasoningEffort,
                addGenerationPrompt: addGenerationPrompt,
                tools: tools
            )
        case .museGlimmer:
            return encodeMuseGlimmerChatPrompt(
                messages: messages,
                reasoningEffort: reasoningEffort,
                addGenerationPrompt: addGenerationPrompt,
                tools: tools
            )
        }
    }

    private func encodeQwen4ChatPrompt(
        messages: [ChatMessage],
        reasoningEffort: String,
        addGenerationPrompt: Bool,
        tools: [ChatTool]
    ) -> [Int32] {
        var ids: [Int32] = []
        let nl = encodeOrdinary("\n")

        let allowedRoles: Set<String> = ["system", "user", "assistant", "tool"]
        let mappedEffort = (reasoningEffort == "medium") ? "high" : reasoningEffort
        let safeEffort: String = ["xhigh", "high", "low", "off"].contains(mappedEffort) ? mappedEffort : "xhigh"
        let ordered = ToolCalling.reorderToolResults(messages)

        ids.append(imStartId)
        ids.append(contentsOf: encodeOrdinary("system\nReasoning effort is set to \(safeEffort)."))
        if !tools.isEmpty {
            ids.append(contentsOf: encodeOrdinary("\n\n"))
            ids.append(contentsOf: encodeOrdinary(ToolCalling.toolsPromptPrefix()))
            for tool in tools {
                ids.append(contentsOf: encode(tool.jsonLine, allowSpecial: false))
                ids.append(contentsOf: nl)
            }
            ids.append(contentsOf: encode(ToolCalling.toolsPromptSuffix(), allowSpecial: true))
        }
        ids.append(imEndId)
        ids.append(contentsOf: nl)

        for msg in ordered {
            let mapped = (msg.role == "developer") ? "system" : msg.role
            let role = allowedRoles.contains(mapped) ? mapped : "user"
            ids.append(imStartId)
            ids.append(contentsOf: encodeOrdinary("\(role)\n"))
            if role == "assistant" {
                ids.append(thinkStartId)
                if let reasoning = msg.reasoningContent, !reasoning.isEmpty {
                    ids.append(contentsOf: encode(reasoning, allowSpecial: false))
                }
                ids.append(thinkEndId)
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
                if !msg.toolCalls.isEmpty {
                    ids.append(contentsOf: ToolCalling.encodeHistoryToolCalls(msg.toolCalls, tokenizer: self))
                }
            } else if role == "tool" {
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
                ids.append(contentsOf: nl)
            } else {
                ids.append(contentsOf: encode(msg.content, allowSpecial: false))
            }
            ids.append(imEndId)
            ids.append(contentsOf: nl)
        }

        if addGenerationPrompt {
            ids.append(imStartId)
            ids.append(contentsOf: encodeOrdinary("assistant\n"))
            ids.append(thinkStartId)
            if safeEffort == "off" {
                ids.append(thinkEndId)
            }
        }
        return ids
    }

    /// Exact Muse Spark Open chat template matching `meta-models/Muse-Glimmer-1.5-30B` `chat_template.jinja`.
    private func encodeMuseGlimmerChatPrompt(
        messages: [ChatMessage],
        reasoningEffort: String,
        addGenerationPrompt: Bool,
        tools: [ChatTool]
    ) -> [Int32] {
        var ids: [Int32] = [bosTokenId]
        let ordered = ToolCalling.reorderToolResults(messages)

        let effortStrength: Int
        switch reasoningEffort {
        case "off", "low": effortStrength = 8
        case "medium": effortStrength = 32
        case "high": effortStrength = 256
        default: effortStrength = 512
        }

        var instructions: String? = nil
        var rest = ordered
        if let first = ordered.first, first.role == "system" || first.role == "developer" {
            let escaped = ToolCalling.museEscapeText(first.content)
                .replacingOccurrences(of: "Reasoning effort", with: "Reasoning strength")
                .replacingOccurrences(of: "Reasoning Effort", with: "Reasoning Strength")
                .replacingOccurrences(of: "reasoning effort", with: "reasoning strength")
                .replacingOccurrences(of: "REASONING EFFORT", with: "REASONING STRENGTH")
            if !escaped.isEmpty { instructions = escaped }
            rest = Array(ordered.dropFirst())
        }

        var sysParts: [String] = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28."
        ]
        if let inst = instructions {
            sysParts.append(inst)
        }
        if !tools.isEmpty {
            sysParts.append(ToolCalling.museToolDefsPrompt(tools))
        }
        if !(instructions?.lowercased().contains("reasoning strength:") ?? false) {
            sysParts.append("Reasoning strength: \(effortStrength).")
        }

        var recipients: [String] = ["\"self\"", "\"commentary\""]
        var recipientBlock = """
        Use the appropriate recipient for each message:

        - "self": private reasoning and tool planning.
        - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        """
        if let firstTool = tools.first {
            let rec = "[func_name] (e.g., \(firstTool.name))"
            recipients.append("\"\(ToolCalling.museEscapeHeader(rec))\"")
            recipientBlock += "\n- \"tool\" or \"[tool name]\": the name of the tool to call."
        }
        recipients.append("\"user\"")
        recipientBlock += "\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses."
        recipientBlock += "\n\n# Valid recipients: \(recipients.joined(separator: ", "))."
        sysParts.append(recipientBlock)

        ids.append(startTokenId)
        ids.append(contentsOf: encodeOrdinary("system"))
        ids.append(messageTokenId)
        ids.append(contentsOf: encode(sysParts.joined(separator: "\n\n"), allowSpecial: false))
        ids.append(eotTokenId)

        // Build callId -> toolName map for tool result messages
        var callIdToName: [String: String] = [:]
        for m in ordered where m.role == "assistant" {
            for tc in m.toolCalls {
                callIdToName[tc.id] = tc.name
            }
        }

        for (idx, msg) in rest.enumerated() {
            let role = msg.role
            let sameNextRole = (idx + 1 < rest.count) && (rest[idx + 1].role == role)
            let endTok = sameNextRole ? eomTokenId : eotTokenId

            if role == "system" || role == "developer" {
                ids.append(startTokenId)
                ids.append(contentsOf: encodeOrdinary(role))
                ids.append(messageTokenId)
                ids.append(contentsOf: encode(ToolCalling.museEscapeText(msg.content), allowSpecial: false))
                ids.append(eotTokenId)
            } else if role == "user" {
                ids.append(startTokenId)
                ids.append(contentsOf: encodeOrdinary("user"))
                ids.append(messageTokenId)
                ids.append(contentsOf: encode(ToolCalling.museEscapeText(msg.content), allowSpecial: false))
                ids.append(eotTokenId)
            } else if role == "tool" {
                let rawName = String((msg.toolCallId.flatMap { callIdToName[$0] } ?? msg.toolCallId ?? "tool").prefix(ToolCalling.maxNameLength))
                let tname = ToolCalling.museEscapeHeader(rawName)
                ids.append(startTokenId)
                ids.append(contentsOf: encodeOrdinary("tool \(tname)"))
                ids.append(messageTokenId)
                let body = "<tool_output name=\"\(ToolCalling.museEscapeAttr(rawName))\">\n\(ToolCalling.museEscapeText(msg.content))\n</tool_output>"
                ids.append(contentsOf: encode(body, allowSpecial: false))
                ids.append(eotTokenId)
            } else if role == "assistant" {
                if let reasoning = msg.reasoningContent, !reasoning.isEmpty {
                    ids.append(startTokenId)
                    ids.append(contentsOf: encodeOrdinary("assistant to=self"))
                    ids.append(messageTokenId)
                    ids.append(contentsOf: encode(ToolCalling.museEscapeText(reasoning), allowSpecial: false))
                    ids.append(eomTokenId)
                }
                let body = ToolCalling.museEscapeText(msg.content)
                if !msg.toolCalls.isEmpty {
                    if !body.isEmpty {
                        ids.append(startTokenId)
                        ids.append(contentsOf: encodeOrdinary("assistant to=commentary"))
                        ids.append(messageTokenId)
                        ids.append(contentsOf: encode(body, allowSpecial: false))
                        ids.append(eomTokenId)
                    }
                    for (tcIdx, tc) in msg.toolCalls.enumerated() {
                        ids.append(startTokenId)
                        ids.append(contentsOf: encodeOrdinary("assistant to=\(ToolCalling.museEscapeHeader(tc.name))"))
                        ids.append(messageTokenId)
                        ids.append(contentsOf: encode(ToolCalling.museRenderAtemCall(tc), allowSpecial: false))
                        ids.append(tcIdx == msg.toolCalls.count - 1 ? endTok : eomTokenId)
                    }
                } else {
                    ids.append(startTokenId)
                    ids.append(contentsOf: encodeOrdinary("assistant to=user"))
                    ids.append(messageTokenId)
                    ids.append(contentsOf: encode(body, allowSpecial: false))
                    ids.append(eotTokenId)
                }
            }
        }

        if addGenerationPrompt {
            ids.append(startTokenId)
            if reasoningEffort == "off" {
                // Skip private `to=self` reasoning and emit the direct user answer immediately
                ids.append(contentsOf: encodeOrdinary("assistant to=user"))
                ids.append(messageTokenId)
            } else {
                ids.append(contentsOf: encodeOrdinary("assistant"))
            }
        }
        return ids
    }

    private static func extractSplitRegex(from rawPreTokenizer: Any?) -> String? {
        guard let dict = rawPreTokenizer as? [String: Any] else { return nil }
        let type = dict["type"] as? String
        if type == "Split",
           let pat = dict["pattern"] as? [String: Any],
           let rx = pat["Regex"] as? String, !rx.isEmpty {
            return rx
        }
        if type == "Sequence", let list = dict["pretokenizers"] as? [Any] {
            for item in list {
                if let found = extractSplitRegex(from: item) { return found }
            }
        }
        return nil
    }

    private static func gpt2UnicodeToByte() -> [UnicodeScalar: UInt8] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var map: [UnicodeScalar: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            if let sc = UnicodeScalar(c) {
                map[sc] = UInt8(b)
            }
        }
        return map
    }
}
