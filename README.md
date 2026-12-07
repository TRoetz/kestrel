<div align="center">

<br />

<img src="assets/kestrel-icon.svg" width="84" height="84" alt="kestrel" />

<h1>kestrel</h1>

<p><strong>Run Qwen4-35B-A3B at real speeds on everyday 10–16 GB Intel Arc GPUs.</strong><br />
<sub>Bare-metal Windows engine in Zig · Intel Level Zero · AOT OpenCL C 3.0 + XMX · Zero SYCL/oneAPI install</sub></p>

<p>
  <a href="https://github.com/orphytype/kestrel/releases/latest"><img src="https://img.shields.io/github/v/release/orphytype/kestrel?style=for-the-badge&color=3B6CF5&labelColor=18181B&label=release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?style=for-the-badge&logo=zig&logoColor=white&labelColor=18181B" alt="Zig 0.17.1" />
  <img src="https://img.shields.io/badge/Intel%20Arc-10–16%20GB-0071C5?style=for-the-badge&logo=intel&logoColor=white&labelColor=18181B" alt="Intel Arc 10-16 GB" />
  <img src="https://img.shields.io/badge/Windows-x64-3B6CF5?style=for-the-badge&labelColor=18181B" alt="Windows x64" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/MIT-License-52525B?style=for-the-badge&labelColor=18181B" alt="MIT License" /></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#command-examples">Commands</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#which-card-is-this-for">GPU Guide</a> &nbsp;·&nbsp;
  <a href="#whats-under-the-hood">Architecture</a> &nbsp;·&nbsp;
  <a href="#build-from-source">Build</a>
</p>

<br />

<img src="assets/benchmark.png" alt="kestrel vs llama.cpp benchmark on Intel Arc B580 (12 GB)" width="900" />

</div>

<br />

Most local setups assume you own a 24–32 GB workstation card. If you're on an **Arc B570 (10 GB)**, **Arc B580 (12 GB)**, or **Arc A770 (16 GB)** under Windows, generic runtimes push cold experts through `mmap`, wreck your NVMe, and make you wait three and a half minutes for a single coding prompt.

**kestrel** is built specifically for cards that don't have enough VRAM to hold the model. It talks straight to `ze_loader.dll` (Intel Level Zero), streams 4K-aligned experts from an exclusive L1 VRAM + pinned L2 RAM hierarchy with zero-copy PCIe DMA, compresses KV cache with **SealKV** (2–4 bit CPTC trellis coding), runs missing decode experts concurrently on your CPU's AVX2 threads, and encodes `768×768` images on XMX FP16 hardware in about a second.

> [!IMPORTANT]
> **Have a 24–32 GB card (Arc Pro B60 / B65 / B70)? Use [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) instead.**
> `kestrel` is built for consumer **10–16 GB** cards that need hybrid VRAM+RAM caching to stay fast. While `kestrel` does support 24–32 GB cards (with a full-VRAM zero-sync path), `b-line` is purpose-built for full-VRAM workstation Arc cards and will give you higher throughput there.

---

## Quick Start

No Zig compiler, no Intel oneAPI, and no runtime shader JIT stalls. You only need current Intel Arc Windows drivers.

**1. Download the pre-built zip for your GPU from [Releases](https://github.com/orphytype/kestrel/releases/latest):**

| Zip Archive | Target GPUs | Focus |
| :--- | :--- | :--- |
| **`kestrel-v0.3.0-win-x64-bmg_g21.zip`** | **Arc B570 (10 GB)**, **Arc B580 (12 GB)**, **Arc Pro B50 (16 GB)** | Primary (Battlemage Xe2) |
| **`kestrel-v0.3.0-win-x64-acm_g10.zip`** | **Arc A770 (16 GB)** | Primary (Alchemist `SG8` XMX) |
| **`kestrel-v0.3.0-win-x64-bmg_g31.zip`** | Arc Pro B65 / B70 (32 GB) | Secondary *(see [b-line](https://github.com/nxtlvlyt/b-line) first)* |

**2. Pull the pre-packed weights and start the server:**

```powershell
.\kestrel.exe pull
.\kestrel.exe serve
```

`kestrel pull` downloads three files into `.\models\` (~41.3 GiB total, resumable via built-in `curl.exe`):
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel` ([Hugging Face](https://huggingface.co/orphytype/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-kestrel) — universal Alchemist/Xe2 repack of [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) `IQ3_XXS` with [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) v3.1 baked into `output.weight`)
- `Qwen4-35B-A3B-ngram-Q8_0.gguf` (Q8_0 PLE n-gram shard from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF))
- `mmproj-Qwen4-35B-A3B-BF16.gguf` (`768×768` BF16 vision encoder from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF); pass `--no-vision` to skip)

`kestrel serve` listens on `http://127.0.0.1:8080/v1` with OpenAI-compatible SSE streaming, live incremental tool-call streaming, `768×768` GPU vision, and **SealKV (`K4V2` / `K2V2` / `K4V4`)** CPTC trellis-coded KV cache (`192K` context on 12+ GB, auto `128K` on 10 GB; raise with `--ctx`). Point **pi**, **OpenCode**, **dsh**, or any OpenAI-compatible client straight at it.

---

## Command Examples

All commands auto-detect weights inside `.\models\` after `kestrel pull` (no `--model` / `--ple` / `--mmproj` flags needed).

### Download weights (`pull`)

```powershell
# Download packed model + Q8_0 PLE shard + Vision encoder into .\models\ (~41.3 GiB, resumable)
.\kestrel.exe pull

# Skip the 0.84 GB Vision encoder (text-only setup)
.\kestrel.exe pull --no-vision

# Download into a custom directory
.\kestrel.exe pull --dir D:\models
```

### Run the OpenAI-compatible server (`serve`)

```powershell
# Default server on http://127.0.0.1:8080/v1 (SealKV K4V4 + Vision + 0.9/0.6 thinking temp)
.\kestrel.exe serve

# 10 GB Arc B570: free KV VRAM for more L1 experts (or raise the context explicitly)
.\kestrel.exe serve --kv k2v2 --ctx 196608

# Custom port, thinking token cap, and explicit sampling overrides
.\kestrel.exe serve --port 11434 --think-budget 4096 --think-temp 0.9 --temp 0.6

# Cap L2 RAM usage (e.g. if other apps need RAM) or context window
.\kestrel.exe serve --ctx 65536 --l2-ram-gb 10

# Select a specific Intel GPU on multi-GPU / iGPU+dGPU machines
.\kestrel.exe probe
.\kestrel.exe serve --gpu 1

# Load weights from a custom folder outside .\models\
.\kestrel.exe serve `
  --model D:\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel `
  --ple   D:\models\Qwen4-35B-A3B-ngram-Q8_0.gguf `
  --mmproj D:\models\mmproj-Qwen4-35B-A3B-BF16.gguf
```

Send a quick request to the running server:

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Write a short quicksort in Zig."}],"reasoning_effort":"high","thinking_token_budget":2048}'
```

### Single-shot CLI generation (`run`)

```powershell
# Fast non-thinking reply in the terminal
.\kestrel.exe run --tokens 256 --prompt "Explain Intel Xe2 XMX DPAS in 4 bullet points."

# Reasoning mode with <think>...</think> (uses 0.9 temp while thinking, 0.6 on final answer)
.\kestrel.exe run --thinking --tokens 1024 --prompt "What is 17 * 23 + 11? Show steps briefly."

# Deterministic greedy decode with lossless SealKV K4V4
.\kestrel.exe run --kv k4v4 --temp 0 --tokens 256 --prompt "List the first 10 prime numbers."
```

### Benchmark, profile & verify (`bench`, `verify`, `probe`)

```powershell
# Default 16K prompt + 512 decode benchmark (appends a row to BENCHMARKS.md)
.\kestrel.exe bench

# Benchmark SealKV K2V2 or a realistic 64K coding-agent prompt
.\kestrel.exe bench --kv k2v2
.\kestrel.exe bench --prompt-tokens 65536 --tokens 128

# Print per-op GPU/CPU timings for prefill and decode
.\kestrel.exe bench --profile

# Verify GPU hybrid / batch / macro math parity against single-token reference
.\kestrel.exe verify

# List detected Intel Level Zero GPUs and VRAM sizes
.\kestrel.exe probe
```

---

## Benchmarks

Same machine (**Intel Arc B580 12 GB, Ryzen 5 5600, 32 GB DDR4-3200, Windows 11**, `ctx=262144`): **SealKV `K4V2`** on `kestrel v0.2.0` (**GSQ-RCO `IQ3_XXS` + `Q8_0` n-gram + Multilingual-Fix v3.1**) across realistic **64K coding-agent**, **32K**, and **4K** contexts vs `llama.cpp b13023` Vulkan (`-fa on -ctk q4_0 -ctv q4_0 -ncmoe 30`) at 4K:

| Engine / Context | Prefill | Decode (`tg128`) | Expert Cache / Disk I/O |
| :--- | :--- | :--- | :--- |
| **kestrel v0.2.0 — 64K context** *(realistic coding agent)* | **550.0 tok/s** *(119.2 s · zero 10K stalls)* | **34.1 tok/s** *(58.0% L1 hit)* | **100% experts in VRAM+RAM** *(3,001 L1 + 7,239 pinned L2 = 11.93 GiB)* |
| **kestrel v0.2.0 — 32K context** | **833.1 tok/s** *(39.3 s)* | **38.9 tok/s** *(61.1% L1 hit)* | **100% experts in VRAM+RAM** *(3,001 L1 + 7,239 pinned L2 = 11.93 GiB)* |
| **kestrel v0.2.0 — 4K context** | **1,243.5 tok/s** *(3.3 s)* | **47.7 tok/s** *(70.8% L1 hit)* | **100% experts in VRAM+RAM** *(3,001 L1 + 7,239 pinned L2 = 11.93 GiB)* |
| llama.cpp Vulkan (`b13023`, 4K ref) | 158.0 tok/s | 23.0 tok/s | Windows page-cache `mmap` |
| **Speedup (kestrel 4K vs llama.cpp 4K)** | **7.9× faster** | **2.1× faster** | — |

Additional measurements on the same Arc B580:
- **Vision (`768×768` PNG -> 576 tokens, 27-layer ViT):** **`1.08 s`** on GPU XMX FP16 (`~109 MiB` temporary VRAM, freed right after encoding).
- **Startup & zero-copy memory:** `1.4 s` dense weight load + partial L1 VRAM warmup (`preloadL1Partial`) + pinned L2 RAM preload, `0%` SSD reads for experts during inference (only cold PLE lookups touch disk), `0 s` shader JIT.

Own an **Arc B570 (10 GB)**, **Arc A770 (16 GB)**, or **Arc Pro B50 (16 GB)**? Run the built-in 15-second test and post your row to [BENCHMARKS.md](BENCHMARKS.md):

```powershell
.\kestrel.exe bench
```

---

## Which Card Is This For?

`kestrel` auto-selects your largest discrete Intel GPU via Level Zero (skipping Intel iGPUs on hybrid Intel CPU rigs; override with `--gpu <index>`) and adjusts context and cache sizing automatically:

| VRAM | Cards | How `kestrel` Runs It | Auto Context | System RAM |
| :--- | :--- | :--- | :--- | :--- |
| **10 GB** | **Arc B570** | Hybrid L1 VRAM (76% cap, ~2.5K experts) + pinned L2 RAM (16 GiB target) + AVX2 workers | `128K` *(raise with `--ctx`)* | 32 GB *(low SSD I/O)* |
| **12 GB** | **Arc B580** *(tested)* | Hybrid L1 VRAM (75% cap, ~3.0K experts) + ~11.9 GiB pinned L2 RAM + AVX2 workers | `192K` | 32 GB *(low SSD I/O)* |
| **16 GB** | **Arc A770**, **Arc Pro B50** | High-hit Hybrid L1 (~6.0K experts in VRAM, ~59%) + ~7.0 GiB pinned L2 RAM | `192K` | 32 GB *(low SSD I/O)* |
| **24-32 GB** | Arc Pro B60 / B65 / B70 | Supported (100% GPU-resident zero-sync mode), **but prefer [b-line](https://github.com/nxtlvlyt/b-line)** | `192K` | 16 GB+ |

**Minimum requirements:** Windows 10/11 (`x86_64`), **10 GB VRAM** discrete Intel Arc GPU (8 GB A750 won't fit), any Intel or AMD CPU with **AVX2 + FMA + F16C**, and Windows pagefile set to *System Managed* so WDDM commit limits don't cap the L2 pool.

---

## What's Under the Hood

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Hybrid L1 VRAM + Pinned L2 RAM</h3>
      Hot experts live in an associative L1 VRAM cache (partially preloaded at startup) while cold experts sit in an exclusive chunked pinned <code>zeMemAllocHost</code> L2 RAM pool loaded via overlapped Windows Direct I/O (<code>FILE_FLAG_NO_BUFFERING</code>). Both prefill bursts and decode L1 promotions DMA directly from pinned RAM with zero CPU staging memcpy, orchestrated by a GPU-only 18-event pipeline and two-stage L1 warmup swap. On decode misses, a coherent Host USM mailbox runs missing experts on AVX2 CPU threads (up to 16 workers) in parallel with GPU hits.
    </td>
    <td width="50%" valign="top">
      <h3>Hardware XMX on Xe2 &amp; Alchemist</h3>
      All prefill GEMM (<code>M64</code>/<code>M32</code> split), F32 router (<code>gemm_f32_xmx_sg16</code>), batched fused-Q8 MoE super-kernels (<code>moe_gu_q4xe2_batch_q8_sg16</code> + <code>moe_dn_q4xe2_batch_sg16</code> with native FP32 atomics), QSA FP16 FlashAttention-2, and FP16 Vision kernels compile ahead of time via <code>ocloc</code> into systolic <code>dpas.8x8</code> instructions: <code>SG16</code> on Battlemage and <code>SG8</code> on Alchemist A770. Zero runtime shader JIT stalls.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>GPU-Accelerated 768px Vision</h3>
      The full 27-layer ViT runs on Arc GPU cores using XMX FP16 DPAS, fused LayerNorm/GELU/2D-RoPE, and online-softmax FlashAttention — <strong>1.08 s</strong> per <code>768×768</code> image on an Arc B580. Temporary scratch (~109 MiB) is freed immediately after encoding, with automatic CPU fallback if VRAM is tight.
    </td>
    <td width="50%" valign="top">
      <h3>SealKV 2–4 Bit KV &amp; Dual-Temp Thinking</h3>
      <code>kestrel pack</code> uses MSE least-squares scale refinement for <code>Q4_0_XE2</code> (plus <code>--experts q8</code> and <code>--experts keep</code>). The KV cache runs <strong>SealKV</strong> (arXiv:2612.02036: CPTC <code>L=10</code> trellis coding + RHT + 16-token INT4 Block-Mean Subtraction + FP16 128-sink / 256-recent ring; <code>--kv k4v4|k4v2|k2v2</code>) with 64-thread Viterbi and XMX FP16 FlashAttention-2. Thinking uses dual-phase temperature (<code>0.9</code> inside <code>&lt;think&gt;</code> to prevent loops, dropping to <code>0.6</code> after <code>&lt;/think&gt;</code> for crisp final output; override with <code>--think-temp</code> / <code>--temp</code>), per-request <code>thinking_token_budget</code>, and an automatic N-gram loop breaker.
    </td>
  </tr>
</table>

For the module map and binary layout, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Build from Source

Requires **Zig 0.17.1** and Intel **`ocloc`** (from Intel oneAPI or Graphics Compiler):

```powershell
zig build -Doptimize=ReleaseFast `
  "-Docloc=C:\Program Files (x86)\Intel\oneAPI\ocloc\2025.1\bin\ocloc.exe"
```

Target other Arc architectures with `-Darch=acm_g10` (Arc A770, native `SG8` XMX) or `-Darch=bmg_g31` (auto-mapped to Intel IP `20.2.0`). Run the hardware + unit test suite with `zig build test`.

---

<details>
<summary><strong>Manual Packing from GGUF (optional)</strong></summary>

<br />

If you'd rather pack directly from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (supports `IQ1_M` / `IQ2_*` / `IQ3_*` / `IQ4_*` / `Q*_K` / `Q8_0` / `BF16`, with optional `--lora` baking):

```powershell
.\kestrel.exe pack `
  .\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
  .\models\Qwen4-35B-A3B-ngram-Q8_0.gguf `
  .\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.kestrel `
  --experts q4 `
  --lora .\models\qwen4-35b-a3b-multilingual-fix.gguf
```

Or merge a GGUF LoRA cleanly into an existing `.kestrel` file in ~2 seconds with `.\kestrel.exe apply-lora <trunk.gguf> <pack.kestrel> <lora.gguf>[:scale]`. Packing temporarily needs ~56 GiB free disk space; delete `00001-of-00002.gguf` afterward (~41.3 GiB steady state).

</details>

<details>
<summary><strong>All CLI Flags &amp; Per-Request JSON Options</strong></summary>

<br />

Clients can pass `temperature`, `think_temperature` (`thinking_temperature`), `top_p`, `top_k`, `min_p`, `presence_penalty`, `cjk_guard` (`auto` / `on` / `off`), `reasoning_effort` (`off` / `low` / `high` / `xhigh`), and `thinking_token_budget` in `/v1/chat/completions`; CLI flags override per-request values.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <path>` | `.\models\...` | Packed `.kestrel` file (auto-detected after `kestrel pull`) |
| `--ple <path>` | `.\models\...` | PLE n-gram shard (`00002-of-00002.gguf`) |
| `--mmproj <path>` | `.\models\...` | GPU-accelerated `768×768` Vision encoder (`mmproj-Qwen4-35B-A3B-BF16.gguf`) |
| `--ctx <tokens>` | auto | Context window (`131072` auto on 10 GB B570, `196608` on 12+ GB, `262144` with `--kv k2v2`) |
| `--kv <mode>` | `k4v4` | SealKV CPTC KV cache mode: `k4v4` (default, ~4.3 b/v, lossless), `k4v2` (~3.3 b/v, balanced), `k2v2` (~2.3 b/v, max VRAM/RAM savings) |
| `--gpu <index>` | auto | Select Intel GPU index from `kestrel probe` |
| `--vram-cap-mb <MiB>` | `0` (auto) | WDDM VRAM cap (`0` = auto-scaled by VRAM tier) |
| `--l2-ram-gb <GiB>` | auto | L2 RAM cache cap (`16` on 10 GB, `14` on 12–16 GB, `0` on 24–32 GB) |
| `--think-budget <tokens>` | `0` | Cleanly close `</think>` at token cap (also per-request `thinking_token_budget`) |
| `--dflash <path>` | none | Optional DFlash2 speculative draft model |
| `--port <port>` | `8080` | HTTP listen port |
| `--profile` | `false` | Print per-op decode and prefill timings |
| `--temp` / `--think-temp` / `--top-p` / `--top-k` / `--min-p` / `--presence-penalty` | `0.9` think / `0.6` out | Override dual-phase thinking &amp; output sampling (`--think-temp -1` disables split) |
| `--cjk-guard <auto\|on\|off>` | `auto` | Hard sampler-side Hanzi/CJK script-bleed guard (`auto` bans CJK tokens unless user/system requests CJK; `--no-cjk-guard` = `off`) |

</details>

---

## Credits & License

- [SealKV (arXiv:2612.02036)](https://arxiv.org/abs/2612.02036) for 2- to 4-bit Computed Permutation Trellis Coding (CPTC) KV cache quantization.
- [@raspy135](https://x.com/raspy135/status/2129447779777015836) for the Qwen4-35B-A3B dual-phase thinking temperature split (`0.9` in `<think>` / `0.6` on final output).
- [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) for pushing Intel Arc Pro 32 GB performance and sharing Qwen4 anti-loop sampling findings with `r/IntelArc`.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) for GSQ-RCO non-uniform quantizations (100.2% BF16 recovery at `IQ3_XXS`), `Q8_0` n-gram table, and `BF16` vision projector.
- [LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) for the Rank-37 Multilingual-Fix LoRA v3.1 (eliminates cross-script Hanzi and stray English leaks across 60+ languages with zero speed or capability loss).
- Qwen Team for Qwen4-35B-A3B.

MIT License ([LICENSE](LICENSE)). See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
