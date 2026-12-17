"""
Unified Efficiency, Complexity & Causality Benchmark for all BSEtrain models.

Measures for each model config:
  1. Exact parameter count (Params)
  2. Accurate GMACs/s (1-second stereo 16 kHz input) via recursive call-accumulating hooks
     covering Conv1d/2d, ConvTranspose1d/2d, Linear, LearnableFilterBank(F.linear),
     GRU, LSTM, and MultiheadAttention (handling repeated calls in complex modules accurately).
  3. Strict causality verification (`past_diff` when perturbing future samples t >= 1.0s).
  4. Real-Time Factor (RTF = inference_time / audio_duration) on:
       - Single-thread CPU (`torch.set_num_threads(1)`)
       - GPU (if CUDA available, with `torch.cuda.synchronize()`)

Usage:
  python tools/benchmark_efficiency.py --out benchmark_efficiency.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models import build_model
from models.gtcrn_half_binaural import LearnableFilterBank


MODEL_SPECS = [
    ("Baseline #1 (CRM)", "configs/cfg_train_full.yaml"),
    ("Exp #2 (Cross+SC)", "configs/cfg_train_exp2_cross_sc.yaml"),
    ("Exp #3 (V3 Duplex)", "configs/cfg_train_exp3_v3.yaml"),
    ("LBCCN (Official)", "configs/cfg_train_baseline_lbccn.yaml"),
    ("DBSEnh (Paper Re-impl)", "configs/cfg_train_baseline_dbsenh.yaml"),
    ("BiTasNet (SpeechBrain)", "configs/cfg_train_baseline_bitasnet.yaml"),
    ("BCCTN (Official)", "configs/cfg_train_baseline_bcctn.yaml"),
]


def count_macs_1s(model: nn.Module, sr: int = 16000) -> dict:
    """
    Accumulating forward-hook MACs counter for a 1.0-second stereo waveform (1, 2, sr).
    Accurately counts multi-call modules (e.g. complex convolutions calling conv_r/conv_i twice),
    RNNs (GRU/LSTM), MultiheadAttention, and LearnableFilterBank (F.linear).
    """
    model = model.eval()
    breakdown = {
        "conv": 0,
        "linear": 0,
        "rnn": 0,
        "attn": 0,
        "filterbank": 0,
    }
    handles = []

    def conv_hook(m, inp, out):
        # Conv1d / Conv2d
        x = inp[0]
        y = out
        b = y.shape[0]
        c_in = m.in_channels // m.groups
        c_out = m.out_channels
        k_ops = 1
        for k in m.kernel_size:
            k_ops *= k
        spatial = 1
        for s in y.shape[2:]:
            spatial *= s
        breakdown["conv"] += int(b * c_out * spatial * c_in * k_ops)

    def conv_t_hook(m, inp, out):
        # ConvTranspose1d / ConvTranspose2d: each input elem multiplies (c_out/groups)*prod(k)
        x = inp[0]
        b = x.shape[0]
        c_in = m.in_channels
        c_out_g = m.out_channels // m.groups
        k_ops = 1
        for k in m.kernel_size:
            k_ops *= k
        spatial = 1
        for s in x.shape[2:]:
            spatial *= s
        breakdown["conv"] += int(b * c_in * spatial * c_out_g * k_ops)

    def linear_hook(m, inp, out):
        x = inp[0]
        n_vecs = x.numel() // x.shape[-1]
        breakdown["linear"] += int(n_vecs * m.in_features * m.out_features)

    def gru_hook(m, inp, out):
        x = inp[0]
        if m.batch_first:
            b, t, _ = x.shape
        else:
            t, b, _ = x.shape
        d = 2 if m.bidirectional else 1
        h = m.hidden_size
        macs = 0
        for layer in range(m.num_layers):
            in_sz = m.input_size if layer == 0 else h * d
            # 3 gates: reset, update, new
            macs += b * t * d * 3 * (in_sz * h + h * h)
        breakdown["rnn"] += int(macs)

    def lstm_hook(m, inp, out):
        x = inp[0]
        if m.batch_first:
            b, t, _ = x.shape
        else:
            t, b, _ = x.shape
        d = 2 if m.bidirectional else 1
        h = m.hidden_size
        macs = 0
        for layer in range(m.num_layers):
            in_sz = m.input_size if layer == 0 else h * d
            # 4 gates: i, f, g, o
            macs += b * t * d * 4 * (in_sz * h + h * h)
        breakdown["rnn"] += int(macs)

    def mha_hook(m, inp, out):
        q, k, v = inp[0], inp[1], inp[2]
        if m.batch_first:
            b, t_q, e = q.shape
            t_k = k.shape[1]
        else:
            t_q, b, e = q.shape
            t_k = k.shape[0]
        # Q/K/V projections + Q@K^T + Attn@V + Out projection
        proj = b * (t_q * e * e + 2 * t_k * e * e + t_q * e * e)
        sdpa = b * (2 * t_q * t_k * e)
        breakdown["attn"] += int(proj + sdpa)

    # Hook LearnableFilterBank bm/bs methods (which invoke F.linear directly)
    wrapped_fbs = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
            handles.append(mod.register_forward_hook(conv_t_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.GRU):
            handles.append(mod.register_forward_hook(gru_hook))
        elif isinstance(mod, nn.LSTM):
            handles.append(mod.register_forward_hook(lstm_hook))
        elif isinstance(mod, nn.MultiheadAttention):
            handles.append(mod.register_forward_hook(mha_hook))
        elif isinstance(mod, LearnableFilterBank):
            orig_bm = mod.bm
            orig_bs = mod.bs

            def make_bm(fn, m_ref):
                def _bm(x):
                    out = fn(x)
                    in_f = m_ref.forward_fc.in_features
                    out_f = m_ref.forward_fc.out_features
                    n_vecs = x[..., m_ref.low_subband :].numel() // in_f
                    breakdown["filterbank"] += int(n_vecs * in_f * out_f)
                    return out

                return _bm

            def make_bs(fn, m_ref):
                def _bs(x_trans):
                    out = fn(x_trans)
                    in_f = m_ref.inverse_fc.in_features
                    out_f = m_ref.inverse_fc.out_features
                    n_vecs = x_trans[..., m_ref.low_subband :].numel() // in_f
                    breakdown["filterbank"] += int(n_vecs * in_f * out_f)
                    return out

                return _bs

            mod.bm = make_bm(orig_bm, mod)
            mod.bs = make_bs(orig_bs, mod)
            wrapped_fbs.append((mod, orig_bm, orig_bs))

    x = torch.randn(1, 2, sr)
    with torch.no_grad():
        _ = model(x)

    for h in handles:
        h.remove()
    for mod, orig_bm, orig_bs in wrapped_fbs:
        mod.bm = orig_bm
        mod.bs = orig_bs

    total = sum(breakdown.values())
    return {
        "total_macs": total,
        "gmacs_per_sec": total / 1e9,
        "mmacs_per_sec": total / 1e6,
        "breakdown_mmacs": {k: round(v / 1e6, 4) for k, v in breakdown.items()},
    }


def check_causality(model: nn.Module, sr: int = 16000, margin: int = 1024) -> dict:
    """
    Tests strict causality by perturbing future audio samples at t >= 1.0s
    and measuring max absolute output difference on past samples t < 1.0s - margin.
    """
    model = model.eval()
    torch.manual_seed(0)
    a = torch.randn(1, 2, sr)
    b = torch.randn(1, 2, sr)
    c = torch.randn(1, 2, sr)
    with torch.no_grad():
        y1 = model(torch.cat([a, b], dim=2))
        y2 = model(torch.cat([a, c], dim=2))
    past_diff = float((y1[:, :, : sr - margin] - y2[:, :, : sr - margin]).abs().max().item())
    future_diff = float((y1[:, :, sr:] - y2[:, :, sr:]).abs().max().item())
    return {
        "strict_causal": past_diff < 1e-5,
        "past_diff": past_diff,
        "future_diff": future_diff,
    }


def measure_rtf_cpu(model: nn.Module, duration_s: float = 2.0, sr: int = 16000, warmup: int = 3, runs: int = 15) -> dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = model.cpu().eval()
    x = torch.randn(1, 2, int(sr * duration_s))
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            times.append(time.perf_counter() - t0)
    torch.set_num_threads(prev_threads)
    avg_s = sum(times) / len(times)
    med_s = sorted(times)[len(times) // 2]
    return {
        "duration_s": duration_s,
        "mean_ms": round(avg_s * 1e3, 3),
        "median_ms": round(med_s * 1e3, 3),
        "rtf_1thread": round(med_s / duration_s, 6),
    }


def measure_rtf_gpu(model: nn.Module, duration_s: float = 2.0, sr: int = 16000, warmup: int = 15, runs: int = 80) -> dict:
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda:0")
    model = model.to(device).eval()
    x = torch.randn(1, 2, int(sr * duration_s), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    model.cpu()
    torch.cuda.empty_cache()
    avg_s = sum(times) / len(times)
    med_s = sorted(times)[len(times) // 2]
    return {
        "device": torch.cuda.get_device_name(0),
        "duration_s": duration_s,
        "mean_ms": round(avg_s * 1e3, 3),
        "median_ms": round(med_s * 1e3, 3),
        "rtf_gpu": round(med_s / duration_s, 6),
        "peak_vram_mb": round(peak_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Params, GMACs/s, Causality & RTF for all BSEtrain models")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    parser.add_argument("--cpu_runs", type=int, default=15)
    parser.add_argument("--gpu_runs", type=int, default=80)
    args = parser.parse_args()

    results = {}
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    header = f"{'Model':<24} {'Params':>10} {'MMACs/s':>10} {'Causal':>7} {'past_diff':>10} {'CPU_RTF':>10} {'GPU_RTF':>10}"
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for label, cfg_rel in MODEL_SPECS:
        cfg = OmegaConf.load(str(REPO_ROOT / cfg_rel))
        net_cfg = OmegaConf.to_container(cfg.network_config, resolve=True)
        model = build_model(**net_cfg).eval()

        n_params = sum(p.numel() for p in model.parameters())
        macs_info = count_macs_1s(model, sr=16000)
        causal_info = check_causality(model, sr=16000)
        # Heavy models like BCCTN take ~0.5-1s per CPU call, cap runs for speed while keeping accuracy
        cpu_runs = min(args.cpu_runs, 6) if macs_info["gmacs_per_sec"] > 2.0 else args.cpu_runs
        cpu_info = measure_rtf_cpu(model, duration_s=2.0, sr=16000, warmup=2, runs=cpu_runs)
        gpu_info = measure_rtf_gpu(model, duration_s=2.0, sr=16000, warmup=15, runs=args.gpu_runs)

        results[label] = {
            "cfg": cfg_rel,
            "model_name": net_cfg.get("name", "GTCRN_Half_Binaural"),
            "params": n_params,
            "macs_1s": macs_info,
            "causality": causal_info,
            "cpu": cpu_info,
            "gpu": gpu_info,
        }

        c_str = "YES" if causal_info["strict_causal"] else "NO"
        gpu_rtf_str = f"{gpu_info['rtf_gpu']:.5f}" if gpu_info else "N/A"
        p_str = f"{n_params/1e6:.2f}M" if n_params >= 1e6 else f"{n_params/1e3:.2f}K"
        print(
            f"{label:<24} {p_str:>10} {macs_info['mmacs_per_sec']:>10.2f} "
            f"{c_str:>7} {causal_info['past_diff']:>10.2e} {cpu_info['rtf_1thread']:>10.5f} {gpu_rtf_str:>10}"
        )

    print("=" * len(header))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
