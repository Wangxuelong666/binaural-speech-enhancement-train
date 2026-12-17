# BSEtrain — Binaural Speech Enhancement Training Framework

Lightweight, causal, pure-PyTorch binaural speech enhancement (BSE) framework evolved from `SEtrain` (`GTCRN_Half` with `LearnableFilterBank` + `HalfDecoder`), designed for multi-direction single-target speech in diffuse noise with spatial cue preservation (ILD / IPD).

## Project Structure

- `models/`:
  - `gtcrn_half_binaural.py`: Binaural `GTCRN_Half` supporting dual-ear CRM (`crm`, 4-ch) and 2×2 cross-ear complex filtering (`cross`, 8-ch), plus optional explicit spatial cue inputs (`cos(IPD), sin(IPD), ILD`).
  - `gtcrn_half_binaural_v3.py`: **Exp #3 `GTCRN_Half_Binaural_V3`** (92.16K, 79.65 MMACs/s, strictly causal) with Duplex Spatial-Spectral Gated Fusion (`DuplexFusionEncoder`) and scale-relaxed 2×2 cross-ear complex filtering.
  - `baselines/`: Unified-interface comparison baselines (`bcctn.py`, `lbccn.py`, `bitasnet.py` verbatim SpeechBrain port, `dbsenh.py` ICASSP 2019 re-implementation).
- `dataloader.py`: Stereo `(2, T)` `BinauralDataset` with strict filename pairing, length slicing/padding, and per-epoch subsampling.
- `loss_factory.py`:
  - `BinauralHybridLoss`: Compressed RI + Mag loss + scale-preserving joint binaural SNR + numerically safe speech-masked ILD + wrap-safe cosine IPD (+ optional NegSTOI).
  - `BCCTNFixedBinauralLoss`: Fixed BCCTN-style loss (SNR + STOI + safe ILD + wrap-safe IPD) for fair ablation.
- `metrics.py`: Binaural PESQ, STOI, joint SNR, masked $\Delta$ILD (dB), and wrapped $\Delta$IPD (rad), plus optional MBSTOI integration.
- `prepare_datasets/`:
  - `download_binaural_subset.py`: Crash-resumable official downloader (HUTUBS `.sofa`, SPIB `.mat`, and `aria2c`/HTTP-Range VCTK 0.92 `mic2`).
  - `gen_binaural_dataset.py`: Crash-resumable deterministic binaural synthesis strictly following the VCTK + HUTUBS + 36-direction SPIB diffuse noise protocol.
- `train.py`: Single-CPU / Single-GPU / Multi-GPU DDP training with crash-safe `auto_resume`, validation metrics (`PESQ`, `STOI`, `SNR`, `ΔILD`, `ΔIPD`), and stereo sample export.
- `infer.py`: Resumable stereo inference and stratified test evaluation (by noise type, SNR, and azimuth if `*_meta.csv` is available).
- `tools/benchmark_efficiency.py`: Reproducible benchmark for Params, accurate MMACs/s (Conv/Linear/RNN/Attn/FilterBank), strict causality (`past_diff`), and CPU/GPU RTF.
- `docs/`:
  - [Baseline1_从单耳到双耳改造详解.md](./docs/Baseline1_从单耳到双耳改造详解.md): Mono-to-binaural guide & 3-generation evolution (Baseline #1 → Exp #2 → Exp #3).
  - [Benchmark_7模型横评与效率报告.md](./docs/Benchmark_7模型横评与效率报告.md): Full 7-model benchmark & efficiency report on `full_v1/test` (5,000 samples), with archived JSON snapshots in `docs/results/`.

## Quick Start

```bash
# 1. Run local smoke test on small_v1 dataset
python train.py -C configs/cfg_train_small.yaml -D cpu

# 2. Single-GPU or Multi-GPU DDP training on server
python train.py -C configs/cfg_train_full.yaml -D 0
python train.py -C configs/cfg_train_full.yaml -D 0,1

# 3. Inference & binaural evaluation
python infer.py -C configs/cfg_infer.yaml -D 0
```
