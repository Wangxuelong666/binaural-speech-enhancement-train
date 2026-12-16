"""
Resumable, parallelized binaural inference and objective evaluation script.
Saves stereo enhanced wav files atomically (skipping existing valid wavs on restart)
and computes overall + stratified metrics (by noise type & SNR) in parallel.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from joblib import Parallel, delayed
from omegaconf import OmegaConf
from tqdm import tqdm

from metrics import compute_binaural_metrics
from models import build_model


def summarize_records(records):
    keys = ["pesq", "stoi", "snr", "delta_ild", "delta_ipd"]
    if any(r.get("mbstoi") is not None for r in records):
        keys.append("mbstoi")
    summary = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None]
        summary[k] = round(float(np.mean(vals)), 4) if vals else None
    summary["count"] = len(records)
    return summary


def _eval_pair(noisy_path: str, clean_path: str, enh_path: str, with_mbstoi: bool):
    noisy, sr = sf.read(noisy_path, dtype="float32", always_2d=True)
    clean, _ = sf.read(clean_path, dtype="float32", always_2d=True)
    enh, _ = sf.read(enh_path, dtype="float32", always_2d=True)
    m_noisy = compute_binaural_metrics(clean.T, noisy.T, sr=sr, with_mbstoi=with_mbstoi)
    m_enh = compute_binaural_metrics(clean.T, enh.T, sr=sr, with_mbstoi=with_mbstoi)
    m_enh["file_name"] = Path(noisy_path).name
    return m_noisy, m_enh


def main():
    parser = argparse.ArgumentParser(description="Resumable binaural inference & evaluation")
    parser.add_argument("-C", "--config", default="configs/cfg_infer.yaml")
    parser.add_argument("-D", "--device", default="cpu", help="GPU index e.g. '0' or 'cpu'")
    parser.add_argument("--n_jobs", type=int, default=8, help="Parallel CPU workers for metrics")
    parser.add_argument("--force", action="store_true", help="Re-run even if eval_report.json exists")
    args = parser.parse_args()

    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)

    noisy_dir = Path(cfg_infer.test_dataset.noisy_dir)
    clean_dir = Path(cfg_infer.test_dataset.clean_dir)
    meta_csv = cfg_infer.test_dataset.get("meta_csv", None)
    enh_dir = Path(cfg_infer.network.enh_folder)
    enh_dir.mkdir(parents=True, exist_ok=True)
    report_path = enh_dir / "eval_report.json"

    if report_path.exists() and not args.force:
        print(f"Evaluation report already exists ({report_path}), skipping (pass --force to recompute).")
        print(report_path.read_text(encoding="utf-8"))
        return

    with_mbstoi = bool(cfg_infer.get("with_mbstoi", False))
    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = (
        torch.device("cpu")
        if (args.device.lower() == "cpu" or not torch.cuda.is_available())
        else torch.device("cuda:0")
    )

    net_cfg = OmegaConf.to_container(cfg_network["network_config"], resolve=True)
    model_name = net_cfg.pop("name", "GTCRN_Half_Binaural")
    model = build_model(model_name, **net_cfg).to(device)
    try:
        checkpoint = torch.load(cfg_infer.network.checkpoint, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(cfg_infer.network.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Step 1: GPU inference (skip already-written valid enhanced wavs)
    noisy_wavs = sorted(noisy_dir.glob("*.wav"))
    skipped = 0
    for nf in tqdm(noisy_wavs, desc="Infer (GPU)"):
        enh_path = enh_dir / nf.name
        if enh_path.exists() and enh_path.stat().st_size > 1000:
            try:
                info_n = sf.info(str(nf))
                info_e = sf.info(str(enh_path))
                if info_e.frames == info_n.frames and info_e.channels == 2:
                    skipped += 1
                    continue
            except Exception:
                pass

        noisy, sr = sf.read(str(nf), dtype="float32", always_2d=True)
        inp = torch.from_numpy(np.ascontiguousarray(noisy.T)).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(inp).squeeze(0).cpu().numpy()
        tmp = enh_path.with_suffix(".tmp.wav")
        sf.write(str(tmp), out.T, sr, subtype="PCM_16")
        os.replace(tmp, enh_path)

    print(f"Inference done ({len(noisy_wavs)} total, {skipped} resumed from disk). Computing metrics...")

    # Step 2: Parallel CPU objective metrics
    n_jobs = max(1, int(args.n_jobs))
    pairs = [(str(nf), str(clean_dir / nf.name), str(enh_dir / nf.name)) for nf in noisy_wavs]
    if n_jobs > 1:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_eval_pair)(n, c, e, with_mbstoi) for n, c, e in tqdm(pairs, desc="Eval (CPU)")
        )
    else:
        results = [_eval_pair(n, c, e, with_mbstoi) for n, c, e in tqdm(pairs, desc="Eval (CPU)")]

    meta_map = {}
    if meta_csv and Path(meta_csv).exists():
        with open(meta_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_map[row["file_name"]] = row

    noisy_records, enh_records = [], []
    by_noise = defaultdict(list)
    by_snr = defaultdict(list)

    for m_noisy, m_enh in results:
        noisy_records.append(m_noisy)
        enh_records.append(m_enh)
        fn = m_enh["file_name"]
        if fn in meta_map:
            by_noise[meta_map[fn]["noise_type"]].append(m_enh)
            if "target_snr_db" in meta_map[fn]:
                snr_key = str(int(round(float(meta_map[fn]["target_snr_db"]))))
                by_snr[snr_key].append(m_enh)

    report = {
        "noisy_baseline": summarize_records(noisy_records),
        "enhanced": summarize_records(enh_records),
        "by_noise_type": {k: summarize_records(v) for k, v in sorted(by_noise.items())},
        "by_snr_db": {k: summarize_records(v) for k, v in sorted(by_snr.items(), key=lambda kv: int(kv[0]))},
    }
    tmp_rep = report_path.with_suffix(".json.tmp")
    with open(tmp_rep, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(tmp_rep, report_path)

    print("\n=== Binaural Evaluation Summary ===")
    print("Noisy   :", report["noisy_baseline"])
    print("Enhanced:", report["enhanced"])
    if report["by_noise_type"]:
        print("\nBy Noise Type (Enhanced):")
        for k, v in report["by_noise_type"].items():
            print(f"  {k:10s}: {v}")
    if report["by_snr_db"]:
        print("\nBy SNR dB (Enhanced):")
        for k, v in report["by_snr_db"].items():
            print(f"  {k:>4s} dB   : {v}")
    print(f"\nDetailed report saved to: {report_path}")


if __name__ == "__main__":
    main()
