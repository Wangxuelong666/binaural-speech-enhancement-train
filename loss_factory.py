"""
Binaural speech enhancement loss functions.

Key improvements over raw BCCTN/DCNN/loss.py:
  1. Numerically safe speechMask (adds eps before log10 and in denominator to avoid -inf/NaN).
  2. Wrap-safe cosine IPD loss: 1 - cos(IPD_target - IPD_pred) computed directly via
     normalized cross-spectral phasors, avoiding +-pi discontinuity jumps.
  3. Scale-preserving joint binaural SNR (does not allow independent L/R gain drift).
  4. Combines SEtrain's proven compressed complex RI + magnitude loss (c=0.3) with
     binaural SNR and spatial cue preservation losses (ILD + IPD).
"""

import torch
import torch.nn as nn

try:
    from torch_stoi import NegSTOILoss
except ImportError:
    NegSTOILoss = None


def compute_speech_mask(
    target_l: torch.Tensor, target_r: torch.Tensor, threshold_db: float = 20.0, eps: float = 1e-12
) -> torch.Tensor:
    """
    Binary mask of active speech TF bins where BOTH ears are within `threshold_db`
    of each frequency bin's temporal peak power.
    target_l, target_r: complex tensors of shape (B, F, T).
    Returns float mask of shape (B, F, T).
    """
    pow_l = target_l.real ** 2 + target_l.imag ** 2 + eps
    pow_r = target_r.real ** 2 + target_r.imag ** 2 + eps

    db_l = 10.0 * torch.log10(pow_l)
    db_r = 10.0 * torch.log10(pow_r)

    thresh_l = db_l.max(dim=-1, keepdim=True).values - threshold_db
    thresh_r = db_r.max(dim=-1, keepdim=True).values - threshold_db

    mask = ((db_l > thresh_l) & (db_r > thresh_r)).float()
    return mask


def ild_loss_db(
    target_l: torch.Tensor,
    target_r: torch.Tensor,
    pred_l: torch.Tensor,
    pred_r: torch.Tensor,
    mask: torch.Tensor = None,
    threshold_db: float = 20.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Masked L1 ILD error in dB across active speech TF bins."""
    if mask is None:
        mask = compute_speech_mask(target_l, target_r, threshold_db=threshold_db)

    t_ild = 20.0 * (torch.log10(target_l.abs() + eps) - torch.log10(target_r.abs() + eps))
    p_ild = 20.0 * (torch.log10(pred_l.abs() + eps) - torch.log10(pred_r.abs() + eps))
    err = (t_ild - p_ild).abs()

    denom = mask.sum(dim=(1, 2)).clamp_min(1.0)
    return ((err * mask).sum(dim=(1, 2)) / denom).mean()


def ipd_loss_cos(
    target_l: torch.Tensor,
    target_r: torch.Tensor,
    pred_l: torch.Tensor,
    pred_r: torch.Tensor,
    mask: torch.Tensor = None,
    threshold_db: float = 20.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Wrap-safe masked cosine IPD loss: 1 - cos(IPD_target - IPD_pred) in [0, 2].
    Computed from unit cross-spectral phasors u = (S_L * conj(S_R)) / (|S_L * S_R| + eps)
    so gradients remain smooth across the +-pi branch cut.
    """
    if mask is None:
        mask = compute_speech_mask(target_l, target_r, threshold_db=threshold_db)

    cpsd_t = target_l * target_r.conj()
    cpsd_p = pred_l * pred_r.conj()

    u_t_r = cpsd_t.real / (cpsd_t.abs() + eps)
    u_t_i = cpsd_t.imag / (cpsd_t.abs() + eps)
    u_p_r = cpsd_p.real / (cpsd_p.abs() + eps)
    u_p_i = cpsd_p.imag / (cpsd_p.abs() + eps)

    cos_diff = (u_t_r * u_p_r + u_t_i * u_p_i).clamp(-1.0, 1.0)
    err = 1.0 - cos_diff

    denom = mask.sum(dim=(1, 2)).clamp_min(1.0)
    return ((err * mask).sum(dim=(1, 2)) / denom).mean()


def joint_snr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-preserving joint binaural SNR loss: -mean(SNR_joint).
    pred, target: (B, 2, L)
    """
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    noise = pred_flat - target_flat
    sig_pow = torch.sum(target_flat ** 2, dim=-1)
    err_pow = torch.sum(noise ** 2, dim=-1)
    snr = 10.0 * torch.log10((sig_pow + eps) / (err_pow + eps))
    return -snr.mean()


class BinauralHybridLoss(nn.Module):
    """
    Recommended binaural loss for GTCRN_Half_Binaural:
      L = lamda_ri  * (L_real + L_imag)
        + lamda_mag * L_mag
        + lamda_snr * (-SNR_joint_dB)
        + lamda_ild * L_ILD_dB
        + lamda_ipd * L_IPD_cos
        + lamda_stoi * L_NegSTOI (optional)
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_len: int = 256,
        win_len: int = 512,
        sr: int = 16000,
        compress_factor: float = 0.3,
        eps: float = 1e-12,
        lamda_ri: float = 30.0,
        lamda_mag: float = 70.0,
        lamda_snr: float = 0.05,
        lamda_ild: float = 0.1,
        lamda_ipd: float = 1.0,
        lamda_stoi: float = 0.0,
        speech_mask_db: float = 20.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag
        self.lamda_snr = lamda_snr
        self.lamda_ild = lamda_ild
        self.lamda_ipd = lamda_ipd
        self.lamda_stoi = lamda_stoi
        self.speech_mask_db = speech_mask_db
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        if lamda_stoi > 0:
            if NegSTOILoss is None:
                raise ImportError("torch_stoi is required when lamda_stoi > 0")
            self.stoi_loss = NegSTOILoss(sample_rate=sr)
        else:
            self.stoi_loss = None

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            return_complex=True,
        )

    def _compressed_spec_loss(self, pred_stft: torch.Tensor, true_stft: torch.Tensor):
        pred_mag = torch.abs(pred_stft).clamp(min=self.eps)
        true_mag = torch.abs(true_stft).clamp(min=self.eps)

        pred_c = pred_stft / (pred_mag ** (1.0 - self.c))
        true_c = true_stft / (true_mag ** (1.0 - self.c))

        real_loss = torch.mean((pred_c.real - true_c.real) ** 2)
        imag_loss = torch.mean((pred_c.imag - true_c.imag) ** 2)
        mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)
        return real_loss + imag_loss, mag_loss

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, return_dict: bool = False):
        assert y_pred.shape == y_true.shape and y_pred.ndim == 3 and y_pred.shape[1] == 2

        pred_l = self._stft(y_pred[:, 0])
        pred_r = self._stft(y_pred[:, 1])
        true_l = self._stft(y_true[:, 0])
        true_r = self._stft(y_true[:, 1])

        ri_l, mag_l = self._compressed_spec_loss(pred_l, true_l)
        ri_r, mag_r = self._compressed_spec_loss(pred_r, true_r)
        ri_loss = 0.5 * (ri_l + ri_r)
        mag_loss = 0.5 * (mag_l + mag_r)

        total = self.lamda_ri * ri_loss + self.lamda_mag * mag_loss
        details = {
            "ri": float(ri_loss.detach()),
            "mag": float(mag_loss.detach()),
        }

        if self.lamda_snr > 0:
            snr_l = joint_snr_loss(y_pred, y_true)
            total = total + self.lamda_snr * snr_l
            details["snr_loss"] = float(snr_l.detach())

        if self.lamda_ild > 0 or self.lamda_ipd > 0:
            mask = compute_speech_mask(true_l, true_r, threshold_db=self.speech_mask_db)
            if self.lamda_ild > 0:
                ild_l = ild_loss_db(true_l, true_r, pred_l, pred_r, mask=mask)
                total = total + self.lamda_ild * ild_l
                details["ild"] = float(ild_l.detach())
            if self.lamda_ipd > 0:
                ipd_l = ipd_loss_cos(true_l, true_r, pred_l, pred_r, mask=mask)
                total = total + self.lamda_ipd * ipd_l
                details["ipd"] = float(ipd_l.detach())

        if self.stoi_loss is not None and self.lamda_stoi > 0:
            stoi_l = self.stoi_loss(y_pred[:, 0], y_true[:, 0]).mean()
            stoi_r = self.stoi_loss(y_pred[:, 1], y_true[:, 1]).mean()
            stoi_val = 0.5 * (stoi_l + stoi_r)
            total = total + self.lamda_stoi * stoi_val
            details["stoi_loss"] = float(stoi_val.detach())

        details["total"] = float(total.detach())
        if return_dict:
            return total, details
        return total


class BCCTNFixedBinauralLoss(nn.Module):
    """
    Numerically safe BCCTN-style binaural loss (SNR + NegSTOI + ILD + wrap-safe IPD)
    for direct ablation against BinauralHybridLoss.
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_len: int = 100,
        win_len: int = 400,
        sr: int = 16000,
        snr_weight: float = 1.0,
        stoi_weight: float = 10.0,
        ild_weight: float = 1.0,
        ipd_weight: float = 10.0,
        speech_mask_db: float = 20.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.snr_weight = snr_weight
        self.stoi_weight = stoi_weight
        self.ild_weight = ild_weight
        self.ipd_weight = ipd_weight
        self.speech_mask_db = speech_mask_db
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)
        self.stoi_loss = NegSTOILoss(sample_rate=sr) if (stoi_weight > 0 and NegSTOILoss is not None) else None

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            return_complex=True,
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, return_dict: bool = False):
        pred_l = self._stft(y_pred[:, 0])
        pred_r = self._stft(y_pred[:, 1])
        true_l = self._stft(y_true[:, 0])
        true_r = self._stft(y_true[:, 1])
        mask = compute_speech_mask(true_l, true_r, threshold_db=self.speech_mask_db)

        total = y_pred.new_tensor(0.0)
        details = {}

        if self.snr_weight > 0:
            s = joint_snr_loss(y_pred, y_true)
            total = total + self.snr_weight * s
            details["snr_loss"] = float(s.detach())

        if self.stoi_loss is not None and self.stoi_weight > 0:
            st = 0.5 * (
                self.stoi_loss(y_pred[:, 0], y_true[:, 0]).mean()
                + self.stoi_loss(y_pred[:, 1], y_true[:, 1]).mean()
            )
            total = total + self.stoi_weight * st
            details["stoi_loss"] = float(st.detach())

        if self.ild_weight > 0:
            ild_l = ild_loss_db(true_l, true_r, pred_l, pred_r, mask=mask)
            total = total + self.ild_weight * ild_l
            details["ild"] = float(ild_l.detach())

        if self.ipd_weight > 0:
            ipd_l = ipd_loss_cos(true_l, true_r, pred_l, pred_r, mask=mask)
            total = total + self.ipd_weight * ipd_l
            details["ipd"] = float(ipd_l.detach())

        details["total"] = float(total.detach())
        if return_dict:
            return total, details
        return total


def build_loss(name: str = "BinauralHybridLoss", **kwargs) -> nn.Module:
    registry = {
        "BinauralHybridLoss": BinauralHybridLoss,
        "BCCTNFixedBinauralLoss": BCCTNFixedBinauralLoss,
    }
    if name not in registry:
        raise ValueError(f"Unknown loss '{name}', choose from {list(registry.keys())}")
    return registry[name](**kwargs)
