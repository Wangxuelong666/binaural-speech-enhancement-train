"""
Binaural speech enhancement dataset synthesis script strictly following
`双耳实验_数据集与开源代码来源.md`:
  - Clean speech: VCTK 0.92 mic2 (resampled to 16 kHz)
  - HRIR: HUTUBS measured horizontal-plane HRIRs (excluding duplicate subjects 88 & 96)
  - Diffuse noise: SPIB NOISE-ROM-0 (white, pink, factory1, babble, volvo), split by
    original time [0,78)s / [78,156)s / [156,234)s BEFORE resampling from 19,980 Hz to 16 kHz,
    convolved across all 36 horizontal directions (0..350 deg, step 10 deg)
  - Target azimuths: -90..90 deg, step 10 deg (19 directions)
  - SNR: computed from joint left+right power; train/val in [-7, 16] dB,
    test stratified over {-6, -3, 0, 3, 6, 9, 12, 15} dB
  - Shared peak scaling across left/right ears (no per-channel normalization)
  - Disjoint speakers and disjoint HRIR subjects across train / val / test
"""

import argparse
import csv
import json
import re
from math import gcd
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


TARGET_SR = 16000
CLIP_SEC = 2.0
CLIP_SAMPLES = int(TARGET_SR * CLIP_SEC)  # 32000
SPIB_ORIG_SR = 19980
SPIB_TIME_SPLITS = {
    "train": (0, 78),
    "val": (78, 156),
    "test": (156, 234),
}
NOISE_TYPES_SEEN = ["white", "pink", "factory1", "babble"]
NOISE_TYPES_TEST = ["white", "pink", "factory1", "babble", "volvo"]
TARGET_AZIMUTHS = list(range(-90, 91, 10))  # 19 directions
DIFFUSE_AZIMUTHS = list(range(0, 360, 10))  # 36 horizontal directions
TEST_SNRS = [-6, -3, 0, 3, 6, 9, 12, 15]
EXCLUDED_HUTUBS = {88, 96}


def resample_signal(x: np.ndarray, orig_sr: int, target_sr: int, axis: int = -1) -> np.ndarray:
    if orig_sr == target_sr:
        return x.astype(np.float64, copy=False)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(x.astype(np.float64), up, down, axis=axis)


def load_spib_noises(spib_dir: Path) -> dict:
    """
    Load SPIB .mat noises, split by original time segments BEFORE resampling
    to avoid filter leakage across split boundaries.
    Returns: dict[split][noise_name] -> 1D float64 array at 16 kHz.
    """
    out = {"train": {}, "val": {}, "test": {}}
    for name in NOISE_TYPES_TEST:
        mat_path = spib_dir / f"{name}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing SPIB noise file: {mat_path}")
        mat = scipy.io.loadmat(str(mat_path))
        data_keys = [k for k in mat.keys() if not k.startswith("__")]
        raw = np.asarray(mat[data_keys[0]]).squeeze().astype(np.float64)
        # Normalize int16-scale PCM to [-1, 1]
        if np.max(np.abs(raw)) > 1.5:
            raw = raw / 32768.0

        for split, (t0, t1) in SPIB_TIME_SPLITS.items():
            if split != "test" and name not in NOISE_TYPES_SEEN:
                continue
            s0 = int(t0 * SPIB_ORIG_SR)
            s1 = int(t1 * SPIB_ORIG_SR)
            seg = raw[s0:s1]
            if len(seg) < int(70 * SPIB_ORIG_SR):
                raise ValueError(f"Noise {name} split {split} too short: {len(seg)} samples")
            out[split][name] = resample_signal(seg, SPIB_ORIG_SR, TARGET_SR)
    return out


def parse_hutubs_id(path: Path) -> int:
    m = re.search(r"pp(\d+)", path.name)
    if not m:
        raise ValueError(f"Cannot parse HUTUBS subject id from {path.name}")
    return int(m.group(1))


def load_hutubs_horizontal(sofa_path: Path, n_fft: int) -> dict:
    """
    Load horizontal-plane (elevation ~ 0 deg) measured HRIRs for all 36 azimuths
    (0..350 step 10), resampled to 16 kHz, plus precomputed rFFT for fast convolution.
    """
    with h5py.File(str(sofa_path), "r") as f:
        sr = int(round(float(f["Data.SamplingRate"][0])))
        ir_all = np.asarray(f["Data.IR"][:], dtype=np.float64)  # (M, 2, N)
        pos = np.asarray(f["SourcePosition"][:], dtype=np.float64)  # (M, 3)

    horiz_mask = np.isclose(pos[:, 1], 0.0, atol=0.5)
    horiz_idx = np.where(horiz_mask)[0]
    horiz_az = np.mod(np.round(pos[horiz_idx, 0]).astype(int), 360)

    hrirs = []
    for az in DIFFUSE_AZIMUTHS:
        matches = horiz_idx[horiz_az == az]
        if len(matches) == 0:
            raise ValueError(f"Missing horizontal azimuth {az} deg in {sofa_path.name}")
        ir_lr = ir_all[matches[0]]  # (2, N_orig)
        ir_16k = resample_signal(ir_lr, sr, TARGET_SR, axis=-1)
        hrirs.append(ir_16k)

    hrirs = np.stack(hrirs, axis=0)  # (36, 2, N_16k)
    hrirs_fft = np.fft.rfft(hrirs, n=n_fft, axis=-1)  # (36, 2, F)
    return {
        "subject": f"pp{parse_hutubs_id(sofa_path)}",
        "hrirs": hrirs,
        "hrirs_fft": hrirs_fft,
    }


def collect_vctk_speakers(vctk_dir: Path) -> dict:
    """Collect valid mic2 utterances grouped by speaker, excluding clips < 2.0 s."""
    spk_files = {}
    for spk_dir in sorted(p for p in vctk_dir.iterdir() if p.is_dir()):
        valid = []
        for audio_path in sorted(spk_dir.glob("*_mic2.*")):
            if audio_path.suffix.lower() not in (".flac", ".wav"):
                continue
            info = sf.info(str(audio_path))
            dur = info.frames / float(info.samplerate)
            if dur >= CLIP_SEC:
                valid.append(audio_path)
        if valid:
            spk_files[spk_dir.name] = valid
    return spk_files


def split_disjoint_items(items: list, ratios=(8, 2, 2), exact_counts=None) -> dict:
    n = len(items)
    if exact_counts is not None and sum(exact_counts) <= n:
        n_tr, n_va, n_te = exact_counts
    else:
        total_r = sum(ratios)
        n_va = max(1, int(round(n * ratios[1] / total_r)))
        n_te = max(1, int(round(n * ratios[2] / total_r)))
        n_tr = n - n_va - n_te
        if n_tr < 1:
            raise ValueError(f"Not enough items ({n}) to make disjoint train/val/test splits")
    return {
        "train": items[:n_tr],
        "val": items[n_tr : n_tr + n_va],
        "test": items[n_tr + n_va : n_tr + n_va + n_te],
    }


def load_speech_segment(
    audio_path: Path, rng: np.random.Generator, cache: dict, min_rms: float = 1e-3
) -> np.ndarray:
    """Load 16 kHz mono speech from cache and crop an active 2.0s segment."""
    if audio_path not in cache:
        wav, sr = sf.read(str(audio_path), dtype="float64")
        if wav.ndim > 1:
            wav = wav[:, 0]
        wav = resample_signal(wav, sr, TARGET_SR).astype(np.float32)
        cache[audio_path] = wav
    wav = cache[audio_path].astype(np.float64)
    if len(wav) < CLIP_SAMPLES:
        return None

    # Try up to 8 random crops to avoid pure-silence segments
    max_start = len(wav) - CLIP_SAMPLES
    best_seg = None
    best_rms = -1.0
    for _ in range(8):
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        seg = wav[start : start + CLIP_SAMPLES]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms >= min_rms:
            return seg
        if rms > best_rms:
            best_rms = rms
            best_seg = seg
    return best_seg if best_rms > 1e-5 else None


def synthesize_sample(
    speech_mono: np.ndarray,
    hrir_entry: dict,
    azimuth_deg: int,
    noise_buf: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    n_fft: int,
    target_peak: float = 0.9,
) -> tuple:
    """
    Generate (noisy_lr, clean_lr, scale, achieved_snr_db), both shape (2, CLIP_SAMPLES).
    """
    # 1. Clean binaural speech via target-direction HRIR
    az_idx = (azimuth_deg % 360) // 10
    speech_fft = np.fft.rfft(speech_mono, n=n_fft)  # (F,)
    clean_fft = speech_fft[None, :] * hrir_entry["hrirs_fft"][az_idx]  # (2, F)
    clean_lr = np.fft.irfft(clean_fft, n=n_fft, axis=-1)[:, :CLIP_SAMPLES]

    # 2. Diffuse binaural noise across all 36 horizontal directions
    max_n_start = len(noise_buf) - CLIP_SAMPLES
    starts = rng.integers(0, max_n_start + 1, size=len(DIFFUSE_AZIMUTHS))
    noise_segs = np.stack([noise_buf[s : s + CLIP_SAMPLES] for s in starts], axis=0)  # (36, N)
    noise_segs_fft = np.fft.rfft(noise_segs, n=n_fft, axis=-1)  # (36, F)
    diffuse_fft = np.einsum("df,def->ef", noise_segs_fft, hrir_entry["hrirs_fft"])  # (2, F)
    noise_lr = np.fft.irfft(diffuse_fft, n=n_fft, axis=-1)[:, :CLIP_SAMPLES]

    # 3. Mix using joint left+right power SNR
    eps = 1e-12
    p_clean = float(np.mean(clean_lr ** 2))
    p_noise = float(np.mean(noise_lr ** 2))
    gain = np.sqrt(p_clean / ((p_noise + eps) * (10.0 ** (snr_db / 10.0))))
    noise_scaled = noise_lr * gain
    noisy_lr = clean_lr + noise_scaled

    # 4. Shared peak scaling across both ears (preserves ILD, IPD, and SNR exactly)
    peak = max(float(np.max(np.abs(noisy_lr))), float(np.max(np.abs(clean_lr))), eps)
    scale = target_peak / peak
    clean_lr = (clean_lr * scale).astype(np.float32)
    noisy_lr = (noisy_lr * scale).astype(np.float32)

    # Verify achieved joint SNR
    p_c_out = float(np.mean(clean_lr.astype(np.float64) ** 2))
    p_n_out = float(np.mean((noisy_lr - clean_lr).astype(np.float64) ** 2))
    achieved_snr = 10.0 * np.log10((p_c_out + eps) / (p_n_out + eps))
    return noisy_lr, clean_lr, scale, achieved_snr


def generate_split(
    split: str,
    num_samples: int,
    spk_list: list,
    spk_files: dict,
    hrir_entries: list,
    noise_dict: dict,
    out_root: Path,
    seed: int,
    n_fft: int,
) -> None:
    rng = np.random.default_rng(seed)
    noisy_dir = out_root / f"{split}_noisy"
    clean_dir = out_root / f"{split}_clean"
    noisy_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    noise_names = NOISE_TYPES_TEST if split == "test" else NOISE_TYPES_SEEN
    speech_cache = {}
    meta_rows = []
    nfill = max(5, len(str(num_samples)))

    # Stratified schedule for test set (balanced across noise types and SNRs)
    if split == "test":
        noise_schedule = [noise_names[i % len(noise_names)] for i in range(num_samples)]
        snr_schedule = [TEST_SNRS[i % len(TEST_SNRS)] for i in range(num_samples)]
        rng.shuffle(noise_schedule)
        rng.shuffle(snr_schedule)
    else:
        noise_schedule = None
        snr_schedule = None

    for idx in tqdm(range(num_samples), desc=f"Synthesizing {split}"):
        # Pick valid active speech clip
        speech_mono = None
        for _ in range(30):
            spk = str(rng.choice(spk_list))
            utt_path = spk_files[spk][int(rng.integers(0, len(spk_files[spk])))]
            speech_mono = load_speech_segment(utt_path, rng, speech_cache)
            if speech_mono is not None:
                break
        if speech_mono is None:
            raise RuntimeError(f"Could not find valid >=2s speech clip for split {split}")

        hrir_entry = hrir_entries[int(rng.integers(0, len(hrir_entries)))]
        az_deg = int(TARGET_AZIMUTHS[int(rng.integers(0, len(TARGET_AZIMUTHS)))])

        if split == "test":
            noise_type = noise_schedule[idx]
            snr_db = float(snr_schedule[idx])
        else:
            noise_type = str(rng.choice(noise_names))
            snr_db = float(rng.uniform(-7.0, 16.0))

        noisy_lr, clean_lr, scale, achieved_snr = synthesize_sample(
            speech_mono=speech_mono,
            hrir_entry=hrir_entry,
            azimuth_deg=az_deg,
            noise_buf=noise_dict[noise_type],
            snr_db=snr_db,
            rng=rng,
            n_fft=n_fft,
        )

        fname = f"{split}_{str(idx).zfill(nfill)}.wav"
        # soundfile expects (T, C)
        sf.write(str(noisy_dir / fname), noisy_lr.T, TARGET_SR, subtype="PCM_16")
        sf.write(str(clean_dir / fname), clean_lr.T, TARGET_SR, subtype="PCM_16")

        meta_rows.append(
            {
                "file_name": fname,
                "split": split,
                "speaker": spk,
                "utterance": utt_path.name,
                "hrir_subject": hrir_entry["subject"],
                "azimuth_deg": az_deg,
                "noise_type": noise_type,
                "target_snr_db": round(snr_db, 4),
                "achieved_snr_db": round(achieved_snr, 4),
                "scale_factor": round(scale, 6),
            }
        )

    meta_path = out_root / f"{split}_meta.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)


def main():
    parser = argparse.ArgumentParser(description="Synthesize binaural speech enhancement dataset.")
    parser.add_argument("--raw_root", type=str, default=r"D:\project\dalunwen\binaural_data\raw")
    parser.add_argument("--out_root", type=str, default=r"D:\project\dalunwen\binaural_data\small_v1")
    parser.add_argument("--num_train", type=int, default=200)
    parser.add_argument("--num_val", type=int, default=50)
    parser.add_argument("--num_test", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Discover & split VCTK speakers (disjoint across splits)
    spk_files = collect_vctk_speakers(raw_root / "vctk_mic2")
    all_spks = sorted(spk_files.keys())
    if len(all_spks) < 3:
        raise RuntimeError(f"Need at least 3 VCTK speakers, found {len(all_spks)} in {raw_root / 'vctk_mic2'}")
    exact_spk = (88, 10, 10) if len(all_spks) >= 108 else None
    spk_splits = split_disjoint_items(all_spks, ratios=(8, 2, 2), exact_counts=exact_spk)

    # 2. Discover & split HUTUBS measured HRIRs (exclude 88 & 96, disjoint across splits)
    sofa_paths = sorted(
        [
            p
            for p in (raw_root / "hutubs_hrir").glob("*_HRIRs_measured.sofa")
            if parse_hutubs_id(p) not in EXCLUDED_HUTUBS
        ],
        key=parse_hutubs_id,
    )
    if len(sofa_paths) < 3:
        raise RuntimeError(f"Need at least 3 HUTUBS .sofa files, found {len(sofa_paths)}")
    exact_hrir = (74, 10, 10) if len(sofa_paths) >= 94 else None
    hrir_path_splits = split_disjoint_items(sofa_paths, ratios=(8, 2, 2), exact_counts=exact_hrir)

    # FFT length >= CLIP_SAMPLES + HRIR_16k_len (~93) - 1
    n_fft = 32768
    print("Loading HUTUBS measured HRIRs...")
    hrir_splits = {
        sp: [load_hutubs_horizontal(p, n_fft=n_fft) for p in paths]
        for sp, paths in hrir_path_splits.items()
    }

    # 3. Load SPIB noises (split BEFORE resampling)
    print("Loading & splitting SPIB NOISE-ROM-0 noises...")
    noise_splits = load_spib_noises(raw_root / "spib_noise")

    # 4. Synthesize each split
    counts = {"train": args.num_train, "val": args.num_val, "test": args.num_test}
    for i, split in enumerate(["train", "val", "test"]):
        generate_split(
            split=split,
            num_samples=counts[split],
            spk_list=spk_splits[split],
            spk_files=spk_files,
            hrir_entries=hrir_splits[split],
            noise_dict=noise_splits[split],
            out_root=out_root,
            seed=args.seed + i * 1000,
            n_fft=n_fft,
        )

    # 5. Write protocol summary
    summary = {
        "sample_rate": TARGET_SR,
        "clip_seconds": CLIP_SEC,
        "target_azimuths_deg": TARGET_AZIMUTHS,
        "diffuse_directions": len(DIFFUSE_AZIMUTHS),
        "counts": counts,
        "speaker_splits": spk_splits,
        "hrir_splits": {
            sp: [e["subject"] for e in entries] for sp, entries in hrir_splits.items()
        },
        "noise_splits": {
            "train": NOISE_TYPES_SEEN,
            "val": NOISE_TYPES_SEEN,
            "test": NOISE_TYPES_TEST,
        },
        "excluded_hutubs_ids": sorted(EXCLUDED_HUTUBS),
    }
    with open(out_root / "protocol_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Binaural dataset saved to: {out_root}")
    print(f"  train={counts['train']}, val={counts['val']}, test={counts['test']}")


if __name__ == "__main__":
    main()
