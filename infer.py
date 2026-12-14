"""
Binaural inference and objective evaluation script.
Saves stereo enhanced wav files and reports overall + stratified metrics
(noisy baseline vs enhanced: PESQ, STOI, optional MBSTOI, SNR, Delta-ILD, Delta-IPD).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from metrics import compute_binaural_metrics
from models.gtcrn_half_binaural import GTCRN_Half_Binaural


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


def main():
    parser = argparse.ArgumentParser(description="Binaural inference & evaluation")
    parser.add_argument("-C", "--config", default="configs/cfg_infer.yaml")
    parser.add_argument("-D", "--device", default="cpu", help="GPU index e.g. '0' or 'cpu'")
    args = parser.parse_args()

    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)

    noisy_dir = Path(cfg_infer.test_dataset.noisy_dir)
    clean_dir = Path(cfg_infer.test_dataset.clean_dir)
    meta_csv = cfg_infer.test_dataset.get("meta_csv", None)
    enh_dir = Path(cfg_infer.network.enh_folder)
    enh_dir.mkdir(parents=True, exist_ok=True)
    with_mbstoi = bool(cfg_infer.get("with_mbstoi", False))

    if args.device.lower() == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")

    model = GTCRN_Half_Binaural(**cfg_network["network_config"]).to(device)
    checkpoint = torch.load(cfg_infer.network.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    meta_map = {}
    if meta_csv and Path(meta_csv).exists():
        with open(meta_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_map[row["file_name"]] = row

    noisy_wavs = sorted(noisy_dir.glob("*.wav"))
    noisy_records = []
    enh_records = []
    by_noise = defaultdict(list)

    for nf in tqdm(noisy_wavs, desc="Infer & Eval"):
        cf = clean_dir / nf.name
        noisy, sr = sf.read(str(nf), dtype="float32", always_2d=True)
        clean, _ = sf.read(str(cf), dtype="float32", always_2d=True)
        assert noisy.shape[1] == 2 and clean.shape[1] == 2

        inp = torch.from_numpy(np.ascontiguousarray(noisy.T)).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(inp).squeeze(0).cpu().numpy()  # (2, L)

        sf.write(str(enh_dir / nf.name), out.T, sr, subtype="PCM_16")

        clean_lr = clean.T
        noisy_lr = noisy.T
        m_noisy = compute_binaural_metrics(clean_lr, noisy_lr, sr=sr, with_mbstoi=with_mbstoi)
        m_enh = compute_binaural_metrics(clean_lr, out, sr=sr, with_mbstoi=with_mbstoi)
        m_enh["file_name"] = nf.name
        noisy_records.append(m_noisy)
        enh_records.append(m_enh)

        if nf.name in meta_map:
            by_noise[meta_map[nf.name]["noise_type"]].append(m_enh)

    report = {
        "noisy_baseline": summarize_records(noisy_records),
        "enhanced": summarize_records(enh_records),
        "by_noise_type": {k: summarize_records(v) for k, v in sorted(by_noise.items())},
    }
    report_path = enh_dir / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== Binaural Evaluation Summary ===")
    print("Noisy   :", report["noisy_baseline"])
    print("Enhanced:", report["enhanced"])
    if report["by_noise_type"]:
        print("\nBy Noise Type (Enhanced):")
        for k, v in report["by_noise_type"].items():
            print(f"  {k:10s}: {v}")
    print(f"\nDetailed report saved to: {report_path}")


if __name__ == "__main__":
    main()
