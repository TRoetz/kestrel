# kestrel Architecture

`kestrel` is a native Windows inference engine written in Zig for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + QSA attention + Per-Layer Embeddings + 256-expert MoE + Vision) targeting **Intel Arc (Level Zero / Xe2)** GPUs paired with **AVX2** CPUs.

## Design Goals

1. **Zero external runtime dependencies:** Loads Intel's `ze_loader.dll` directly and embeds ahead-of-time compiled GPU binaries produced by `ocloc` during `zig build` (no runtime JIT compilation).
2. **Zero-mmap Direct I/O & Pinned L2 DMA:** Reads model weights and PLE tables via `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (Windows Direct I/O) into an explicit L1 (VRAM) + chunked pinned `zeMemAllocHost` L2 (RAM) exclusive victim cache (512 MiB chunks with `VirtualAlloc` fallback), enabling zero-copy PCIe DMA for both prefill expert bursts and decode L1 promotions while avoiding OS page-cache thrashing and SSD wear.
3. **Hybrid GPU + CPU MoE execution:** Startup partially preloads hot L1 VRAM slots (`preloadL1Partial`), prefill streams missing experts over a GPU-only 18-event pipeline with batched fused-Q8 XMX super-kernels and a two-stage L1 VRAM warmup swap, and decode misses execute in parallel on AVX2 CPU worker threads via a coherent Host USM mailbox without WDDM pipeline stalls.
4. **SealKV 2–4 bit KV Cache (`arXiv:2612.02036`):** Replaces legacy `Q4_0` GPU KV cache with Computed Permutation Trellis Coding (`L=10`, RHT `H_256 diag(s)`, 16-token INT4 Block-Mean Subtraction, FP16 128-sink / 256-recent ring; `--kv k4v2|k2v2|k4v4`), paired with 64-thread Viterbi and Xe2 XMX FP16 FlashAttention-2.

---

## Repository Layout

### Core Engine (`src/`)

| File | Responsibility |
| :--- | :--- |
| `main.zig` | CLI entry point (`pull`, `serve`, `run`, `pack`, `verify`, `bench`, `probe`, `syncbench`). |
| `engine.zig` | `Engine` state, weight loading, VRAM/L2 budget planning, startup partial L1 VRAM preload (`preloadL1Partial`), zero-copy pinned L2 decode `promote`, and single-token decode pipeline. |
| `prefill.zig` | Batched (`forwardPrefillBatch`) and layer-first BF16 macro prefill (`forwardPrefillMacro`) with GPU-only 18-event MoE streaming, shared 8 MiB macro FP16 K/V buffer, burst-0 overlap, and two-stage L1 VRAM warmup swap. |
| `context_pool.zig` | 3-slot LRU RAM KV/GDN context pool for multi-agent prefix reuse, prefill checkpoints, and vision prefix hashing. |
| `speculative.zig` | Block verification (`verifyBlock`, `commitVerify`) for speculative / DFlash2 decoding. |
| `profiler.zig` | Per-token decode timing and MoE cache activity profiler (`DecodeProfile`). |
| `bench.zig` | Standardized `4096 prompt + 128 decode` hardware benchmark with CPUID/VRAM/RAM detection and `BENCHMARKS.md` PR row formatter. |
| `gpu.zig` | High-level GPU kernel dispatch wrappers, command list recording, and buffer bindings. |
| `ze_driver.zig` | Direct FFI bindings to Intel Level Zero (`ze_loader.dll`), device/host USM allocators, immediate command lists, and GPU-only event pools (`DeviceEvent`). |
| `sealkv.zig` | SealKV (arXiv:2612.02036) CPTC `L=10` codebook, RHT signs, BMS layout (`k4v2`/`k2v2`/`k4v4`), and CPU reference codec. |
| `kvq.zig` | Legacy sparse >256K fallback KV helpers (`Q8Row`, packet layouts). |
| `qsa.zig` | Sparse/QSA attention helpers and CPU parity reference paths. |
| `cpu_moe.zig` | Multi-threaded AVX2 worker pool for MoE cache misses, parallel staging copies, and HC scatter. |
| `quant_cpu.zig` | AVX2 `Q4_0_XE2` / `Q8_0_XE2` / `ActQ8_32` dot products and quantization kernels. |
| `expert_cache.zig` | Per-layer associative L1 VRAM expert cache tracker with LFU/LRU eviction. |
| `direct_io.zig` | Overlapped Windows Direct I/O (`QD=8..64`), chunked pinned `zeMemAllocHost` exclusive L2 RAM victim cache (512 MiB chunks w/ `VirtualAlloc` fallback), and PLE shard reader. |
| `pack.zig` | One-time GGUF-to-`.kestrel` repacker (dense -> `Q8_0_XE2`, MoE experts -> 4K-aligned `Q4_0_XE2`). |
| `gguf.zig` | Zero-mmap header-only GGUF parser. |
| `geometry.zig` | Qwen4-35B-A3B model dimensions, layer layout (30 GDN + 10 QSA), and tensor validation. |
| `tokenizer.zig` | BPE tokenizer and pre-tokenizer (`unicode_classes.zig`). |
| `chat.zig` | Official Qwen4 GGUF chat template encoder (`<|im_start|>tool`, per-line `<tools>`, `tool_call_id` reordering, `preserve_thinking`, `reasoning_effort`). |
| `stream_parser.zig` | Unified streaming & batch FSM parser for `<think>`, visible content, and live incremental schema-aware XML/JSON `<tool_call>` arguments with lossless UTF-8 streaming. |
| `generate.zig` | Sampling loop with dual-phase thinking temperature (`0.9` inside `<think>` -> `0.6` final output; `--think-temp` / `--temp`), thinking & output loop guards (`detectThinkingLoop` / `detectOutputLoop`), runaway recent-repeat damping, and prefix-cache integration. |
| `server.zig` | Multi-threaded OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`) with strict OpenAI SSE chunks, live tool-call argument deltas, cancellation, and `: queued` heartbeats. |
| `vision.zig` | `768×768` (`48×48` patch grid) ViT encoder for `mmproj-F16.gguf` (GPU XMX FP16 path w/ automatic CPU fallback and 8-slot URI cache). |
| `dflash.zig` | DFlash2 5-layer speculative draft model loader and tree-walk selector. |

### OpenCL C 3.0 GPU Kernels (`kernels/`)

`kernels/dp4a.cl` is the compilation entry point that includes modular `.cl` units (compiled AOT via `ocloc` in `build.zig`):

| File | Responsibility |
| :--- | :--- |
| `common.cl` | Extensions, `ActQ8_32` / `Matrix` / `Expert` structs, quantized dot helpers, and SLM LUT helpers. |
| `decode_ops.cl` | Single-token HC norm/prepare/reduce, GDN conv/gates, zero-sync MoE routing, 2-row-per-SG16 GEMV, PLE post-op, QSA prep. |
| `prefill_ops.cl` | Batched GEMM, XMX F32 router (`gemm_f32_xmx_sg16`), skinny F32 GEMM (`gemm_f32_skinny_sg16`), SLM-quantized HC norm (`quant32_from_slm`), coalesced 32-token `gdn_state_chunked`, batched QSA, and split-K=4 decode. |
| `xmx_q4.cl` | `Q4_0_XE2` decode (`m1`, SLM `m2`, `splitk4`), 16-token prefill, Xe2 XMX DPAS systolic GEMM, and batched fused-Q8 MoE super-kernels (`moe_gu_q4xe2_batch_q8_sg16`, `moe_dn_q4xe2_batch_sg16` using native FP32 `atomic_fetch_add`). |
| `qsa_flash.cl` | Split-K=16 dp4a FlashDecoding (decode), GQA-shared SLM causal attention (prefill), 2-token MTP MoE, BF16 pack/unpack. |
| `xmx_dense_moe.cl` | Zero-branch superblock XMX dense GEMM (`Q6_K`), SLM-grid XMX MoE (`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`Q4_K`), and `Q8_0_XE2` GEMV/GEMM (`M_tile=64` for `N>=512`, `M_tile=32` for `N<512`). |
| `hybrid_route.cl` | GPU-side hybrid routing (`HybridRoutePkt`) and masked VRAM expert kernels. |
| `dflash.cl` | DFlash2 speculative decoding kernels. |
| `decode_fused.cl` | Batch-1 fused decode kernels (HC down + inject, HC prepare + up, fused 2/3/4-matrix GEMV). |
| `vision.cl` | GPU-accelerated 27-layer ViT kernels (XMX FP16 DPAS GEMM, fused LayerNorm/GELU/2D-RoPE, online-softmax FlashAttention). |
| `sealkv.cl` | SealKV GPU kernels: RHT prep/append, BMS INT4 mean records, 64-thread tail-biting CPTC `L=10` Viterbi (`b=2,4`), Xe2 XMX FP16 FlashAttention-2 (`sealkv_causal_prefill_sg16`) using shared macro FP16 K/V, cooperative Split-K decode, and inverse-RHT LSE merge+gate. |
| `q4_lite.cl` | Standalone `Q4_0` weight parity kernels. |

---

## Memory Hierarchy

```text
+-------------------------------------------------------------------+
| L1: Intel Arc VRAM (auto-capped at ~75% WDDM budget)              |
|   - Permanent dense weights (Q8_0_XE2), GDN states, SealKV KV     |
|   - Hot MoE expert slots (Q4_0_XE2, partial startup preload +     |
|     associative LFU/LRU, two-stage prefill warmup swap)           |
+-------------------------------^-----------------------------------+
                                | Zero-copy PCIe DMA (GPU-only events)
+-------------------------------v-----------------------------------+
| L2: Pinned System RAM (chunked zeMemAllocHost, exclusive pool)    |
|   - Holds all remaining cold MoE experts (zero duplicate copies)  |
|   - Direct DMA to VRAM on prefill bursts & decode promotions      |
|   - Read directly by AVX2 CPU workers on decode misses            |
|   - 256 MiB direct-mapped PLE row cache                           |
+-------------------------------^-----------------------------------+
                                | Direct I/O (QD=8..64, 4K-aligned)
+-------------------------------v-----------------------------------+
| Storage: .kestrel packed weights + 00002-of-00002 PLE shard       |
|   - 0% SSD reads once L1 + L2 covers 100% of experts              |
+-------------------------------------------------------------------+
```

## Multi-GPU (Pipeline Parallel)

`--gpus 0,1` builds one `Engine` *stage* per card, linked through `Engine.next_stage`. Each stage owns layers `[layer_lo, layer_hi)` (default even split, `--split` to override) and only loads/allocates what those layers need: experts, QSA KV (`qsa_kv[qsa_lo..qsa_hi]`, still indexed by global QSA state), and the L1/L2 budgets, which are scaled by the owned-layer fraction. Stage 0 additionally holds the embedding and the PLE path (layer 1). The last stage holds the output head. All stages share one `logits` buffer.

- **Decode:** `forward` runs stage 0's layers, reads back `dev.x` (the 4×2048 f32 residual stream, 32 KiB), and uploads it into the next stage. Only the last stage runs the head.
- **Prefill:** each stage runs its layers for a chunk, copies the `m × residual` activations into a double-buffered host hand-off (`pf_handoff`), and hands the chunk to the next stage on a worker thread. The first card can then start the next chunk while the second is still busy. Every other entry point (`forward`, `reset`, checkpoints, side state) calls `drainPipeline` first.
- **Locking:** every `gpu.Gpu` has a reentrant spin lock (`acquire`/`release`). It is held for one stage pass, so lanes and pipeline workers that share a card serialize on its command lists and shared scratch buffers.
- **Lanes:** `createLanes(n)` clones the stage chain n-1 times. Weights, expert caches and scratch are shared, while tokens, GDN state, conv history and QSA KV are per-lane. `serve` picks the first free lane per request, so two requests overlap across the two cards. Lanes require every stage to be fully VRAM-resident (no L2 / CPU-miss path), DFlash off and context ≤ 262144.
- **Not supported with `--gpus`:** DFlash speculative decoding (tap layers span both cards).
- **Not owned-aware yet:** long-context sparse QSA (> 262144).

```text
 token ──► [GPU0: embed, L0..L19] ──32 KiB──► [GPU1: L20..L39, head] ──► logits
 prefill:  chunk k+1 on GPU0  ‖  chunk k on GPU1
```

## Verification

Before submitting changes to kernels, quantization, or prefill/decode paths, run the built-in parity check:

```powershell
.\zig-out\bin\kestrel.exe verify
```

This compares pure-GPU single-token reference logits against hybrid decode, `forwardPrefillBatch`, and `forwardPrefillMacro` (requiring cosine similarity > `0.999` and exact top-1 token match).
