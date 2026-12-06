# Contributing to kestrel

Pull requests, benchmarks on other Intel Arc GPUs / CPUs, and kernel optimizations are welcome.

## Codebase Map

- `kernels/dp4a.cl` — OpenCL C 3.0 Xe2/Alchemist kernel entry point (XMX `M64`/`M32` prefill GEMM, XMX F32 router, batched fused-Q8 MoE super-kernels, fused `Q8_0_XE2` decode projections, coalesced 32-token GDN recurrence, SealKV CPTC + XMX FP16 FlashAttention-2, GPU-side hybrid MoE routing, 27-layer GPU Vision).
- `src/ze_driver.zig` — Direct Level Zero (`ze_loader.dll`) driver, cached `zeKernelSetGroupSize`, chunked pinned Host USM, GPU-only event pools, and async CopyQueue.
- `src/engine.zig` & `src/prefill.zig` — Model loader, VRAM guard, startup partial L1 VRAM preload, Exclusive L1+L2 MoE scheduler, 3-slot LRU subagent KV/GDN pool, GPU-only 18-event macro prefill, zero-copy pinned L2 decode promotions, and zero-sync hybrid decode.
- `src/sealkv.zig` & `kernels/sealkv.cl` — SealKV (`arXiv:2612.02036`) 2–4 bit CPTC `L=10` KV cache (`k4v2`/`k2v2`/`k4v4`), 64-thread Viterbi, and XMX FP16 FlashAttention-2.
- `src/cpu_moe.zig` & `src/quant_cpu.zig` — Dynamic multi-core AVX2+FMA `Q4_0_XE2` worker pool for L2 MoE misses.
- `src/vision.zig` & `kernels/vision.cl` — GPU-accelerated `768×768` native ViT encoder (`mmproj-F16.gguf`) via Windows GDI+ with automatic CPU fallback.
- `src/direct_io.zig` — Zero-mmap Windows Direct I/O (`FILE_FLAG_NO_BUFFERING`) + chunked pinned `zeMemAllocHost` L2 RAM pool (w/ `VirtualAlloc` fallback) + QD=64 PLE cache.
- `src/server.zig`, `src/chat.zig` & `src/generate.zig` — Multi-threaded OpenAI `/v1/chat/completions` SSE server with `: queued` heartbeats, Qwen4 chat template, universal XML tool-call parser, and dual-phase thinking temperature (`0.9` in `<think>` / `0.6` final output).

## Development Workflow

1. **Build:** `zig build -Doptimize=ReleaseFast "-Docloc=<path-to-ocloc.exe>"`
2. **Verify math parity** (must keep cosine > 0.999 and top-1 match):
   ```powershell
   .\zig-out\bin\kestrel.exe verify --model <model.kestrel> --ple <ple.gguf>
   ```
3. **Profile before optimizing:** run with `--profile` and optimize the actual top bottleneck in `[decode-prof]` or `[macro-diag]`. Always include before/after `--profile` numbers in performance PRs.

## High-Impact Open Areas

- **Linux support:** POSIX `pread`/`io_uring` + `libze_loader.so` backend in `direct_io.zig` and `ze_driver.zig`.
- **Alchemist (`acm_g10`) tuning:** Validate subgroup/SLM tile sizes and SealKV XMX/FlashAttention-2 kernels on Arc A770.
- **AVX-512 / Zen 4-5 fast path** in `src/quant_cpu.zig` for even faster L2 MoE misses on newer CPUs.
- **Long-context (>32K) prefill tuning:** Benchmark and tune macro prefill chunking at 32K–262K context with SealKV `k4v2`/`k2v2`.
