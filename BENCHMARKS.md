# Community Benchmarks & Hardware Compatibility

Standardized results for **Qwen4-35B-A3B (`UD-IQ3_S.kestrel`)** using the built-in `4096 prompt + 128 decode` benchmark (**SealKV `K4V2`** default KV cache; auto `128K` context on 10 GB B570 or `262K` with `--kv k2v2`, `262K` on 12+ GB).

> [!NOTE]
> **Built for 10–16 GB Intel Arc GPUs** (`Arc B570 10 GB`, `Arc B580 12 GB`, `Arc A770 16 GB`, `Arc Pro B50 16 GB`). On **24–32 GB cards** (`Arc Pro B60 / B65 / B70`) where the entire model fits in VRAM, use [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) instead.

## Results

| GPU | CPU | RAM | In-Memory | Prefill (4096) | Decode (128) | L1 VRAM Hit | Version |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1126.0 tok/s | 42.7 tok/s | 68.3% | v0.1.0 (SealKV-K4V2) |
| Intel(R) Arc(TM) B580 Graphics (12 GB) | AMD Ryzen 5 5600 6-Core Processor | 32 GB DDR4-3200 | 100.0% | 1058.2 tok/s | 39.4 tok/s | 69.6% | v0.1.0 (SealKV-K2V2) |

*Note: Arc B580 `SealKV-K4V2` reports the median of 3 clean runs (prefill peak `1130.1 tok/s`, decode peak `44.1 tok/s` at `71.2%` L1 hit; `2,992` L1 VRAM + `7,248` pinned L2 RAM = `11.94 GiB`). `SealKV-K2V2` holds `3,181` L1 VRAM + `7,059` pinned L2 RAM (`11.63 GiB`).*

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
