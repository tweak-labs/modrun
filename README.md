# modrun

Zero-dependency Swift 6 + Metal 4 inference engine for Apple Silicon (optimized for M5 Max Neural Accelerators), created by [TweakLabs](https://tweaklabs.org) ([Hugging Face](https://huggingface.co/modrun)). *(Formerly named `river` prior to `v0.3.0`.)*

Built natively for two Apple Silicon model families:
- **Swift-Qwen4-35B-A3B** MLX checkpoints (8-bit, 6-bit, and 4-bit) with All-GPU Chained Q8-MTP **and DFlash-2** (`--draft`) speculative decoding, Chunk-64 UT-Transform Gated DeltaNet, expert-bucketed MoE verify, and lazy `mmap` PLE shards
- **Muse Glimmer 1.5 30B** (raw Meta BF16 safetensors and 8-bit / 6-bit / 4-bit / 3-bit mixed-precision MLX + DWQ checkpoints) with **DFlash-2** block-diffusion speculative decoding (`--draft`), `TM=16` Metal 4 NAX verify kernels (`BF16`/`Q8`/`Q6`/`Q4`/`Q3`), sliding-window ring KV cache (`39` local + `13` global NoPE layers), and Muse Spark Open reasoning + `<atem:function_calls>` tool calling

Core capabilities:
- **Metal 4 Neural Accelerators (NAX):** BF16/FP16/Q8/Q6/Q4/Q3 `matmul2d` prefill (`TM=64`) and dedicated `TM=16` verify GEMM kernels (verifying 8–16 DFlash-2 draft tokens in one weight read)
- **Zero-copy `mmap` safetensors loading:** 31.7 GB 8-bit Muse Glimmer loads in `0.090 s` (16-byte aligned); 61.6 GB 8-bit Swift-Qwen4 loads in `2.50 s`
- **Continuous Batching + Prefix Prompt Caching:** Multi-client OpenAI-compatible HTTP/1.1 + SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `reasoning_content` separation and `tools` / `tool_calls`)
- **Zero external dependencies:** Pure Swift 6 + MSL 4.0 + built-in byte-level BPE tokenizer (`tiktoken.model` and Hugging Face `tokenizer.json` with BPE merges)

## Requirements

- Apple Silicon Mac (M1–M5; **M5 / macOS 26+** enables Metal 4 Neural Accelerators)
- macOS 15+ and Swift 6.0+
- Sufficient unified memory for your checkpoint (e.g., 16–24 GB for 3/4-bit DWQ Muse Glimmer 1.5, 48–64 GB for 8-bit Muse Glimmer 1.5, 96–128 GB for raw BF16 Muse Glimmer 1.5 or 8-bit Swift-Qwen4-35B-A3B at 256K context)

## Install

### Option A: Download prebuilt Apple Silicon binary

From Hugging Face ([`modrun/modrun`](https://huggingface.co/modrun/modrun)):

```bash
hf download modrun/modrun --local-dir ./modrun-v0.3.0
cd modrun-v0.3.0
# Verify checksum (optional)
shasum -a 256 -c modrun-v0.3.0-macos-arm64.tar.gz.sha256
tar -xzf modrun-v0.3.0-macos-arm64.tar.gz
# Remove macOS Gatekeeper quarantine flag on unsigned binaries
xattr -d com.apple.quarantine modrun
# Install to PATH (optional)
mv modrun /usr/local/bin/modrun
```

Or download `modrun-v0.3.0-macos-arm64.tar.gz` (and its `.sha256` checksum) from the [Releases](https://github.com/tweak-labs/modrun/releases) page and run the same checksum, extract, and quarantine steps.

> **Note:** macOS Gatekeeper flags browser-downloaded unsigned binaries until you run `xattr -d com.apple.quarantine modrun` (or build locally from source below).

### Option B: Build from source

```bash
swift build -c release
```

The compiled binary is at `.build/release/modrun`. Optionally install it onto your `PATH`:

```bash
cp .build/release/modrun /usr/local/bin/modrun
```

## Quickstart

### 1. Run self-tests & benchmarks

```bash
modrun test    # 37 CPU-vs-GPU numerical (Q3/Q4/Q6/Q8/BF16), DFlash-2, tool-calling, concurrency, & security self-tests
modrun bench   # Microbenchmarks + full 40-layer Qwen4-35B-A3B benchmark
```

### 2. Run Swift-Qwen4-35B-A3B (8-bit MLX)

```bash
hf download ukisai/Swift-Qwen4-35B-A3B-MLX-8bit \
  --local-dir ./models/Swift-Qwen4-35B-A3B-MLX-8bit

# Interactive REPL (auto-sizes context up to 262,144 on 128 GB Macs)
modrun run ./models/Swift-Qwen4-35B-A3B-MLX-8bit

# Single prompt with reasoning effort control (xhigh | high | low | off)
modrun run ./models/Swift-Qwen4-35B-A3B-MLX-8bit \
  --prompt "Explain Apple Silicon unified memory bandwidth." \
  --effort low \
  --max-tokens 1024

# Optional: pair with 8-bit MLX DFlash-2 drafter (193 tok/s JSON, 134 tok/s @ 64K+)
hf download modrun/Qwen4-35B-A3B-Dflash2-MLX-8bit \
  --local-dir ./models/Qwen4-35B-A3B-Dflash2-MLX-8bit
modrun run ./models/Swift-Qwen4-35B-A3B-MLX-8bit \
  --draft ./models/Qwen4-35B-A3B-Dflash2-MLX-8bit \
  --prompt "Write a Python LRU cache class." \
  --effort off
```

### 3. Run Muse Glimmer 1.5 30B (8-bit/4-bit/3-bit DWQ MLX or Raw BF16) + DFlash-2

`modrun` auto-detects Muse Glimmer 1.5 from `config.json` and runs raw Meta BF16 safetensors (`meta-models/Muse-Glimmer-1.5-30B`) or 8-bit/6-bit/4-bit/3-bit MLX & DWQ checkpoints directly. Pair with `--draft` for lossless DFlash-2 speculative decoding:

```bash
hf download modrun/Muse-Glimmer-1.5-30B-MLX-8bit \
  --local-dir ./models/Muse-Glimmer-1.5-30B-MLX-8bit
hf download modrun/Muse-Glimmer-1.5-30B-assistant-MLX-4bit \
  --local-dir ./models/Muse-Glimmer-1.5-30B-assistant-MLX-4bit

# Interactive chat or single prompt with DFlash-2 (block size 8 or 16)
modrun run ./models/Muse-Glimmer-1.5-30B-MLX-8bit \
  --draft ./models/Muse-Glimmer-1.5-30B-assistant-MLX-4bit \
  --draft-block-size 16 \
  --prompt "Write a clean Python function is_valid_bst(root)." \
  --effort low

# OpenAI-compatible server with Solo-DFlash2 + 4-slot continuous batching
modrun serve ./models/Muse-Glimmer-1.5-30B-MLX-8bit \
  --draft ./models/Muse-Glimmer-1.5-30B-assistant-MLX-4bit \
  --draft-block-size 16 \
  --port 8080 --max-slots 4
```

### 4. OpenAI-compatible HTTP/SSE server & tool calling

```bash
modrun serve ./models/Swift-Qwen4-35B-A3B-MLX-8bit --port 8080 --max-slots 4
```

Send a streaming chat completion request:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-MLX-8bit",
    "messages": [{"role": "user", "content": "Write a Swift 6 actor ring buffer."}],
    "reasoning_effort": "low",
    "stream": true
  }'
```

`modrun serve` also accepts OpenAI-style `tools` on both Qwen4 (`<tool_call>`) and Muse Glimmer 1.5 (`<atem:function_calls>`). The server renders the model's native tool prompt, returns structured `tool_calls`, and leaves function execution to the client. `tool_choice` is `auto` (default) or `none`. Streaming responses hide raw tool markup and emit a `tool_calls` delta at the end of the turn.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-MLX-8bit",
    "reasoning_effort": "low",
    "temperature": 0,
    "messages": [{"role": "user", "content": "What is 17 * 19? Use the multiply tool."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
          "type": "object",
          "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
          },
          "required": ["a", "b"]
        }
      }
    }]
  }'
```

A tool turn returns `finish_reason: "tool_calls"` with `function.arguments` as a JSON string. Run the function, then send the assistant `tool_calls` plus a `role: "tool"` result:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-MLX-8bit",
    "reasoning_effort": "low",
    "temperature": 0,
    "messages": [
      {"role": "user", "content": "What is 17 * 19? Use the multiply tool."},
      {"role": "assistant", "content": null, "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "multiply", "arguments": "{\"a\":17,\"b\":19}"}}]},
      {"role": "tool", "tool_call_id": "call_123", "content": "323"}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
          "type": "object",
          "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
          },
          "required": ["a", "b"]
        }
      }
    }]
  }'
```

## Configuration & Tuning Guide

### Changing Context Length (`--ctx`)

`modrun` automatically sizes context based on your GPU's recommended working set (`262,144` for `run` and `131,072` per slot for `serve` on 128 GB Macs), and supports overrides from `128` up to **`1,048,576` (1M tokens)**:

```bash
# Increase context to 512K tokens for long-document coding or reasoning
modrun run ./models/Swift-Qwen4-35B-A3B-MLX-8bit --ctx 524288

# Up to 1M context on high-memory Apple Silicon Macs
modrun run ./models/Muse-Glimmer-1.5-30B-MLX-8bit --ctx 1048576

# Lower context per slot to save unified memory or run more concurrent slots
modrun serve ./models/Swift-Qwen4-35B-A3B-MLX-8bit --ctx 32768 --max-slots 8
```

**KV cache memory footprint:**
- **Qwen4-35B-A3B** (30 constant-memory Gated DeltaNet + 10 full attention + 1 MTP): **`~25.1 KB / token`** per slot (`~0.8 GB` @ 32K · `~1.6 GB` @ 64K · `~3.3 GB` @ 128K · `~6.6 GB` @ 256K · `~13.2 GB` @ 512K · `~26.4 GB` @ 1M).
- **Muse Glimmer 1.5 30B** (39 sliding-window `2048` ring buffers + 13 global NoPE layers): fixed **`~102 MB`** for all 39 local layers plus **`~13.3 KB / token`** for the 13 global layers (`~0.5 GB` @ 32K · `~1.0 GB` @ 64K · `~1.8 GB` @ 128K · `~3.5 GB` @ 256K · `~7.0 GB` @ 512K · `~14.0 GB` @ 1M).

> **Tip for `modrun serve`:** Total KV memory is `slots × per-slot KV`. If you want very large context (e.g., `--ctx 524288`), pair it with `--max-slots 1` or `--max-slots 2`.

### Key CLI Options

- **`--max-tokens <n>`** (default: `32768`, max `1048576`): Maximum output tokens per turn.
- **`--effort <xhigh|high|medium|low|off>`** (default: `xhigh`): Controls reasoning depth. Use `off` for instant non-reasoning replies or `low`/`medium`/`high`/`xhigh` for complex coding and math. In `modrun serve`, clients can override `reasoning_effort` per request.
- **`--temp <f>` / `--top-p <f>` / `--top-k <n>`** (defaults: `1.0` / `0.95` / `20` Qwen4 or `64` Muse Glimmer): Sampling parameters. Set `--temp 0` for deterministic greedy decoding.
- **`--draft <dflash2-dir>` / `--draft-block-size <2..16>`** (Muse Glimmer 1.5 and Swift-Qwen4-35B-A3B; defaults to the drafter's `config.json` `block_size` — `8` on Qwen4, `8`/`16` on Muse Glimmer): Enables lossless DFlash-2 speculative decoding in both `modrun run` and `modrun serve` (solo-client mode).
- **`--system <text>`** (`run` only): Sets a system prompt for single-shot or interactive REPL sessions. Type `/clear` inside the REPL to reset conversation history and prefix cache, or `exit` to quit.
- **`--max-slots <1..8>`** (`serve` only, default: `4`): Number of concurrent continuous-batching GPU slots. When 1 request is active, `modrun` runs Solo-DFlash2 (if `--draft` is set) or Solo-MTP (Qwen4); when 2+ requests arrive, it switches seamlessly to batched decoding sharing one weight read.
- **`--no-mtp`**: Disables speculative decoding (`Q8-MTP` on Qwen4 or `Solo-DFlash2` on Muse Glimmer).
- **`--no-prefix-cache`** (`serve` only): Disables cross-request prefix prompt caching and immediately zeroes KV/GDN state after every request (recommended for multi-tenant servers).
- **`--host <ip>` / `--port <n>` / `--cors-origin <origin>`** (`serve` only): Configure bind address (default `127.0.0.1`), port (default `8080`), and optional single-origin CORS header for browser UIs.

## Measured Performance (Apple M5 Max, 128 GB)

### Muse Glimmer 1.5 30B (Dense 52-Layer)

All Muse Glimmer 1.5 numbers below were measured locally on Apple M5 Max (128 GB, Metal 4 NAX) using official Meta BF16 weights (`meta-models/Muse-Glimmer-1.5-30B`) and our 16-byte-aligned MLX / DWQ / DFlash-2 conversions derived directly from them.

![modrun Muse Glimmer 1.5 + DFlash-2 Benchmarks on Apple M5 Max](assets/modrun_muse_glimmer_benchmarks.png)

| Configuration | Weights | JSON (greedy) | Python (greedy) | Math (`low`) | vs. Plain Baseline |
|---|---|---:|---:|---:|---|
| **modrun 8-bit MLX + 4-bit DFlash-2 (`block=16`)** | 8-bit MLX | **101.0 tok/s** | **74.5 tok/s** | **44.5 tok/s** | **6.6× JSON · 4.7× code** |
| **modrun 8-bit MLX + 8-bit DFlash-2 (`block=16`)** | 8-bit MLX | 75.2 tok/s e2e | **67.7 tok/s** | 36.1 tok/s e2e | **4.9× JSON · 4.3× code** |
| **modrun 8-bit MLX + 8-bit DFlash-2 (`block=8`)** | 8-bit MLX | 49.1 tok/s e2e | 47.5 tok/s | 32.2 tok/s e2e | **3.2× JSON · 3.0× code** |
| **modrun Raw BF16 + 8-bit DFlash-2 (`block=16`)** | Raw BF16 | 53.7 tok/s e2e | 38.5 tok/s e2e | 23.2 tok/s e2e | **5.6× vs. plain BF16** |
| **modrun 8-bit MLX (4-stream batching)** | 8-bit MLX | **45.4 agg tok/s** | `11.3 / stream` | 4 clients | **3.0× solo 8-bit** |
| **modrun 8-bit MLX (plain `M=1`)** | 8-bit MLX | 15.2 tok/s | 15.9 tok/s | 15.5 tok/s | **1.6× vs. plain BF16** |
| **modrun Raw BF16 (plain `M=1`)** | Raw BF16 | 9.5 tok/s | 9.5 tok/s | 9.6 tok/s | ~98% M5 Max DRAM peak |

- **Zero-copy `mmap` load:** **`0.090 s`** for 31.7 GB 8-bit MLX (`1.23–1.27 s` with DFlash-2 drafter); `3.91 s` for 59 GB raw BF16.
- **Warm Metal 4 NAX prefill (8-bit MLX):** **`606.2 tok/s`** at ~1K (`1,105` tok) · **`437.3 tok/s`** at ~4K (`3,985` tok); raw BF16 warm prefill **`558.9 tok/s`** at `1,405` tok.
- **4-bit MLX + 4-bit DFlash-2 (`block=16`, `--effort off`, greedy):** **`131.6 tok/s`** JSON (`81.7%` accept) · **`43.5 tok/s`** at `4K` context (`2.02×` vs `21.5 tok/s` plain) · **`37.9 tok/s`** at `16K` context (`1.97×` vs `19.2 tok/s` plain).
- **Teacher-distilled DWQ & RCO `3/4/6/8-bit` mixed-precision MLX (distilled against Meta BF16 teacher):**
  - [`modrun/Muse-Glimmer-1.5-30B-MLX-4bit-DWQ`](https://huggingface.co/modrun/Muse-Glimmer-1.5-30B-MLX-4bit-DWQ) (`15.67 GB`, text-only): cuts validation KL vs BF16 by **45%** (`0.100 → 0.055`), lowers unseen Swift code PPL (`1.8716 → 1.8673`), runs **`28.9 tok/s`** plain and **`115.2 tok/s`** JSON / **`60.4 tok/s`** Math with 4-bit DFlash-2.
  - [`modrun/Muse-Glimmer-1.5-30B-MLX-3bit-RCO-DWQ`](https://huggingface.co/modrun/Muse-Glimmer-1.5-30B-MLX-3bit-RCO-DWQ) (`14.45 GB`, `3/4/6/8-bit` using ISTA-DASLab's RCO layer sensitivity map): cuts validation KL vs BF16 by **70.6%** (`0.286 → 0.084`, beating uniform 4-bit RTN's `0.100` KL while `2.45 GB` smaller!), cuts unseen Swift code KL by **24.4%**, and runs **`32.2 tok/s`** plain (**+11.4%** faster than 4-bit) and **`113.7 tok/s`** JSON with 4-bit DFlash-2.

### Swift-Qwen4-35B-A3B + DFlash-2 & Long-Context Scaling (8-Bit MLX)

Measured locally on Apple M5 Max (128 GB, Metal 4 NAX, `--temp 0` greedy) on `ukisai/Swift-Qwen4-35B-A3B-MLX-8bit` paired with `RadixArk/Qwen4-35B-A3B-Dflash2` (`block=8`, Apache 2.0) and 16-byte-aligned 8-bit (`524 MiB`) / 4-bit (`402 MiB`) MLX conversions (FP32 residual stream + fused dynamic-conv add + `M >= 4` expert-bucketed MoE):

**Short-context workloads (512 output tokens, greedy):**

| Workload | Plain (`M=1`) | Built-in Q8-MTP (`K=4`) | DFlash-2 BF16 (`754 MiB`) | DFlash-2 **8-bit MLX (`524 MiB`)** | DFlash-2 **4-bit MLX (`402 MiB`)** |
|---|---:|---:|---:|---:|---:|
| **JSON** (`--effort off`) | `90.7 tok/s` | `177.9 tok/s` (`84.8%`) | `177.9 tok/s` (`81.5%`) | **`193.2 tok/s`** (`81.5%`) | **`194.6 tok/s`** (`81.5%`) |
| **Python LRU** (`--effort off`) | `85.6 tok/s` | `88.5 tok/s` (`43.9%`) | `106.9 tok/s` (`42.7%`) | **`124.2 tok/s`** (`42.7%`) | `119.8 tok/s` (`42.7%`) |
| **Math** (`--effort low`) | `90.6 tok/s` | **`156.8 tok/s`** (`74.2%`) | `137.4 tok/s` (`57.0%`) | `151.5 tok/s` (`57.0%`) | `143.6 tok/s` (`54.1%`) |

**Realistic long-context codebase prompts (`4K → 128K+`, real Swift source files, `--temp 0 --effort off`, 256 output tokens):**

| Prompt Context & Task | Plain (`M=1`) | Built-in Q8-MTP (`K=4`) | DFlash-2 **8-bit MLX** (`block=8`) | Prefill (`Q8-MTP` vs `DF2-Q8`) |
|---|---:|---:|---:|---:|
| **4K** (`3,979 tok`, distant recall @ pos ~20) | `48.0 tok/s` | **`109.3 tok/s`** (`70.4%`) | `61.9 tok/s` (`25.6%`) | `1,470` vs `1,459 tok/s` |
| **16K** (`15,209 tok`, distant recall @ pos ~20) | `49.3 tok/s` | **`74.5 tok/s`** (`62.6%`) | `71.4 tok/s` (`31.5%`) | `1,575` vs `1,533 tok/s` |
| **16K** (`14,694 tok`, recent-2K code summary) | `47.6 tok/s` | **`106.3 tok/s`** (`75.8%`) | `93.6 tok/s` (`50.9%`, **1.97×** plain) | `1,353` vs `1,343 tok/s` |
| **32K** (`29,913 tok`, distant recall @ pos ~20) | `48.5 tok/s` | **`105.1 tok/s`** (`71.9%`) | `84.0 tok/s` (`40.6%`, **1.73×** plain) | `1,444` vs `1,438 tok/s` |
| **64K+** (`68,422 tok`, recent-2K code summary) | `47.6 tok/s` | `122.3 tok/s` (`92.2%`) | **`133.6 tok/s`** (`77.4%`, **2.81×** plain) | `1,348` vs `1,350 tok/s` |
| **128K+** (`134,025 tok`, recent-2K code summary) | `42.0 tok/s` | `47.3 tok/s` (`62.0%`) | **`62.5 tok/s`** (`34.4%`, **1.49×** plain) | `890` vs `944 tok/s` |

- **Takeaway for Qwen4-35B-A3B:** **DFlash-2 (`8-bit MLX`)** preserves 100% of BF16's acceptance counts at 30% lower memory, adds `< 1–2.6%` prefill overhead via tail-only `tapStart` slicing, and wins on short/medium coding & JSON (**`193.2 tok/s`** JSON, **`124.2 tok/s`** Python) as well as very long **`64K+` (`133.6 tok/s`)** and **`128K+` (`62.5 tok/s`)** recent-file coding contexts where its constant `10 MiB` `2,048`-token ring cache avoids scanning `134K` draft KV entries. **Built-in Q8-MTP** wins on distant-recall prompts whose answer sits far outside DFlash-2's `2,048`-token sliding window (`4K–32K` distant recall: **`105–109 tok/s`**).

### Swift-Qwen4-35B-A3B (8-Bit MLX Baseline)

All numbers below are from `ukisai/Swift-Qwen4-35B-A3B-MLX-8bit`, measured locally on Apple M5 Max.

![modrun 8-Bit vs. Competitor Setups on Apple M5 Max](assets/modrun_8bit_vs_competitors.png)

![modrun Apple Silicon Engine Comparison](assets/modrun_m5max_benchmarks.png)

![modrun vs oMLX on the same Swift-Qwen4-35B-A3B-MLX-8bit checkpoint](assets/modrun_vs_omlx_swift_8bit.png)

- **Model load (61.6 GB 8-bit):** `2.50 s`
- **Pure real 8-bit decode (`--no-mtp`):** `89.3 tok/s`
- **Real 8-bit decode (All-GPU Q8-MTP, lossless):** `139.9 tok/s` code · `168.1 tok/s` math prefix
- **Continuous batching (4 concurrent streams):** `285.5 agg tok/s` (`71.4 tok/s` per stream)
- **Real 8-bit prefill (warm):** `1,026` at ~1K · `1,563` at ~4K · `1,687` at ~8K · `1,474` at 32K · `1,481` at 64K · `1,270` at 128K · `1,084` at 256K
- **Decode after long prefill (pure / Q8-MTP):** `41.2 / 47.1` at 32K · `45.2 / 62.7` at 64K · `43.8 / 59.7` at 128K · `42.4 / 43.3` at 256K
- **256K prompt:** `255,474` tokens under `--ctx 262144`. Timed through streamed `modrun serve` `/v1/chat/completions`, because a 256K prompt is larger than the command-line argument limit for `modrun run --prompt`.
- **Same-file oMLX comparison:** oMLX leads only ~1K prefill (`1,348` vs `1,026`). modrun leads 4K–64K prefill and decode. oMLX’s published same-file table stops at 64K.
- **Synthetic 40-layer M=1 decode:** `98.7 tok/s` (`10.14 ms/tok`)
- **512-token NAX prefill (synthetic 16-expert kernel bench):** `2,477 tok/s` (`207 ms`)

## Security & Deployment Notes

- `modrun serve` binds to **`127.0.0.1`** by default with no wildcard CORS. It does not implement built-in TLS or authentication — keep it localhost-only or place it behind a TLS/auth reverse proxy (Caddy/nginx) if exposing it on a network.
- Pass `--no-prefix-cache` when serving mutually untrusted users on the same `modrun serve` instance to disable cross-request prefix reuse and scrub slot KV/GDN state immediately upon request completion.
- Checkpoints and `--draft` drafters are strictly validated at load time (`config.json` bounds, target-vs-draft compatibility, safetensors path traversal/offsets/dtypes/alignment, `group_size == 64`, overflow-safe packed widths, and cross-file tensor dimensions).

## License

modrun is Apache 2.0. See [LICENSE](LICENSE).

Weights are not bundled with modrun. Download checkpoints from Hugging Face. The Swift/Qwen and Muse Glimmer weights are Apache 2.0.
