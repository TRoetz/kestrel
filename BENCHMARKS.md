# Community Benchmarks & Hardware Compatibility

Standardized results for **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS.kestrel` / `UD-IQ3_S.kestrel`)** using the built-in `4096 prompt + 128 decode` benchmark (**SealKV `K4V2`** default KV cache; auto `128K` context on 10 GB B570 or `262K` with `--kv k2v2`, `262K` on 12+ GB).

> [!NOTE]
> **Built for 10–16 GB Intel Arc GPUs** (`Arc B570 10 GB`, `Arc B580 12 GB`, `Arc A770 16 GB`, `Arc Pro B50 16 GB`). On **24–32 GB cards** (`Arc Pro B60 / B65 / B70`) where the entire model fits in VRAM, use [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) instead.

## Results

| GPU | CPU | RAM | In-Memory | Prefill | Decode (128) | L1 VRAM Hit | Version |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1126.0 tok/s | 42.7 tok/s | 68.3% | v0.1.0 (UD-IQ3_S, SealKV-K4V2, 4K) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1058.2 tok/s | 39.4 tok/s | 69.6% | v0.1.0 (UD-IQ3_S, SealKV-K2V2, 4K) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1243.5 tok/s | 47.7 tok/s | 70.8% | v0.2.0 (GSQ-RCO-IQ3_XXS + Q8_0 PLE, 4K) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 833.1 tok/s | 38.9 tok/s | 61.1% | v0.2.0 (GSQ-RCO-IQ3_XXS + Q8_0 PLE, 32K) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 550.0 tok/s | 34.1 tok/s | 58.0% | v0.2.0 (GSQ-RCO-IQ3_XXS + Q8_0 PLE, 64K) |

*Note: Arc B580 `SealKV-K4V2` holds `3,001` L1 VRAM + `7,239` L2 RAM (`11.93 GiB`, `100.0%` in memory) at `262,144` max context.*

*Community results wanted for: Intel Arc B570 (10 GB), Arc A770 (16 GB), Arc Pro B50 (16 GB).*

## How to Submit Your Hardware

1. Grab the zip for your card from [Releases](https://github.com/orphytype/kestrel/releases/latest) and pull the packed weights:
   ```powershell
   .\kestrel.exe pull
   ```
2. Run the 15-second benchmark:
   ```powershell
   .\kestrel.exe bench
   ```
3. Paste the printed markdown row into a [**Benchmark Issue**](https://github.com/orphytype/kestrel/issues/new?template=benchmark.yml).
