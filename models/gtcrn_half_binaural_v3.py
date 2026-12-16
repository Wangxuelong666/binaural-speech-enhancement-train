"""
Experiment #3: GTCRN_Half_Binaural_V3 — Duplex Spatial-Spectral Gated Cross-Filter Network.

Architectural innovations over Exp #2 (still strictly causal & <100K parameters):
  1. Decoupled Dual-Stream Input Encoding (DSGF - Duplex Spatial-Spectral Gated Fusion):
       - Spectral Stream: [mag_L, real_L, imag_L, mag_R, real_R, imag_R] (6 ch)
       - Spatial Cue Stream: [cos(IPD), sin(IPD), tanh(ILD/5), log_energy_diff] (4 ch)
       - Both pass through LearnableFilterBank(65, 64) aligned with human Duplex hearing
         (0-2 kHz lossless IPD band + 2-8 kHz learnable ERB ILD subbands).
       - Spatial stream generates a frequency-dependent real-valued sigmoid attention gate
         to modulate spectral features without distorting phase, plus a residual injection.
  2. Expanded Ultra-Lightweight Causal Backbone (hidden_channels=24, ~92K total params):
       - Eliminates capacity contention between harmonic denoising (PESQ) and spatial
         phase preservation (ILD/IPD) while remaining smaller than GAF-Net (129K).
  3. Scale-Relaxed 2x2 Cross-Ear Complex Filter Head (`filter_bound * tanh`):
       - Relaxes the artificial (-1, 1) Tanh saturation in Exp #2 to (-2, 2) via a learnable
         per-channel bound, allowing proper contralateral head-shadow compensation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gtcrn_half_binaural import (
    ConvBlock,
    DPGRNN,
    GTConvBlock,
    HalfDecoder,
    LearnableFilterBank,
    SFE,
    complex_mul_ri,
)


class DuplexFusionEncoder(nn.Module):
    """
    Decoupled spectral & spatial stem followed by Duplex gated fusion and causal GTConv stack.
    """

    def __init__(self, spec_in_ch=18, spat_in_ch=12, hidden_channels=24):
        super().__init__()
        # Spectral stream stem (stride 2 along F: 129 -> 65)
        self.spec_stem = ConvBlock(spec_in_ch, hidden_channels, (1, 5), stride=(1, 2), padding=(0, 2))
        # Spatial cue stream stem (stride 2 along F: 129 -> 65)
        self.spat_stem = nn.Sequential(
            ConvBlock(spat_in_ch, hidden_channels, (1, 5), stride=(1, 2), padding=(0, 2)),
            ConvBlock(hidden_channels, hidden_channels, (1, 3), stride=(1, 1), padding=(0, 1)),
        )
        # Duplex spatial-to-spectral real-valued gate + residual projection
        self.spat_gate = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spat_proj = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)
        self.fuse_norm = nn.BatchNorm2d(hidden_channels)
        self.fuse_act = nn.PReLU()

        # Shared causal encoder layers (65 -> 33, then dilated causal GTConv blocks)
        self.en_convs = nn.ModuleList(
            [
                ConvBlock(hidden_channels, hidden_channels, (1, 5), stride=(1, 2), padding=(0, 2), groups=2),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1)),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(2, 1)),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(5, 1)),
            ]
        )

    def forward(self, x_spec, x_spat):
        """
        x_spec: (B, 18, T, 129)
        x_spat: (B, 12, T, 129)
        """
        f_spec = self.spec_stem(x_spec)  # (B, C, T, 65)
        f_spat = self.spat_stem(x_spat)  # (B, C, T, 65)

        gate = self.spat_gate(f_spat)
        x = self.fuse_act(self.fuse_norm(f_spec * (1.0 + gate) + self.spat_proj(f_spat)))

        en_outs = [x]
        for conv in self.en_convs:
            x = conv(x)
            en_outs.append(x)
        return x, en_outs


class GTCRN_Half_Binaural_V3(nn.Module):
    def __init__(
        self,
        n_fft=512,
        hop_len=256,
        win_len=512,
        low_subband=65,
        high_subband=64,
        hidden_channels=24,
        filter_bound=2.0,
        init_with_erb=True,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        self.spec_erb = LearnableFilterBank(low_subband, high_subband, nfft=n_fft, init_with_erb=init_with_erb)
        self.spat_erb = LearnableFilterBank(low_subband, high_subband, nfft=n_fft, init_with_erb=init_with_erb)
        self.sfe = SFE(3, 1)

        self.encoder = DuplexFusionEncoder(
            spec_in_ch=6 * 3,
            spat_in_ch=4 * 3,
            hidden_channels=hidden_channels,
        )

        f_trans = low_subband + high_subband
        width = ((f_trans + 1) // 2 + 1) // 2  # 129 -> 65 -> 33
        self.dpgrnn1 = DPGRNN(hidden_channels, width, hidden_channels)
        self.dpgrnn2 = DPGRNN(hidden_channels, width, hidden_channels)

        # 8-ch 2x2 cross-ear complex filter output
        self.decoder = HalfDecoder(in_channels=hidden_channels, out_channels=8)
        # Learnable filter amplitude scale (initialized to filter_bound=2.0 to avoid (-1, 1) saturation)
        self.filter_scale = nn.Parameter(torch.full((1, 8, 1, 1), float(filter_bound)))

    def _stft_ear(self, wav_1d: torch.Tensor):
        spec = torch.stft(
            wav_1d,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            return_complex=True,
        )
        spec_ri = torch.view_as_real(spec)  # (B, F, T, 2)
        real = spec_ri[..., 0].permute(0, 2, 1)
        imag = spec_ri[..., 1].permute(0, 2, 1)
        mag = torch.sqrt(real ** 2 + imag ** 2 + 1e-12)
        return spec_ri.permute(0, 3, 2, 1), real, imag, mag

    def _istft_ear(self, spec_btf: torch.Tensor, n_samples: int) -> torch.Tensor:
        spec_ft2 = spec_btf.permute(0, 3, 2, 1).contiguous()
        spec_c = torch.complex(spec_ft2[..., 0], spec_ft2[..., 1])
        return torch.istft(
            spec_c,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            length=n_samples,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[1] == 2, f"Expected (B, 2, L), got {tuple(x.shape)}"
        n_samples = x.shape[2]

        spec_l, real_l, imag_l, mag_l = self._stft_ear(x[:, 0])
        spec_r, real_r, imag_r, mag_r = self._stft_ear(x[:, 1])

        # Spectral stream (6 ch)
        x_spec = torch.stack([mag_l, real_l, imag_l, mag_r, real_r, imag_r], dim=1)

        # Explicit Duplex spatial cues stream (4 ch):
        # cos(IPD), sin(IPD), normalized ILD, and log joint-energy confidence
        cpsd_r = real_l * real_r + imag_l * imag_r
        cpsd_i = imag_l * real_r - real_l * imag_r
        cpsd_mag = torch.sqrt(cpsd_r ** 2 + cpsd_i ** 2 + 1e-12)
        cos_ipd = cpsd_r / cpsd_mag
        sin_ipd = cpsd_i / cpsd_mag
        ild_norm = torch.tanh(torch.log((mag_l + 1e-6) / (mag_r + 1e-6)) / 5.0)
        joint_mag = torch.log1p(0.5 * (mag_l + mag_r))
        x_spat = torch.stack([cos_ipd, sin_ipd, ild_norm, joint_mag], dim=1)

        x_spec = self.sfe(self.spec_erb.bm(x_spec))  # (B, 18, T, 129)
        x_spat = self.sfe(self.spat_erb.bm(x_spat))  # (B, 12, T, 129)

        feat, en_outs = self.encoder(x_spec, x_spat)
        feat = self.dpgrnn1(feat)
        feat = self.dpgrnn2(feat)

        m_feat = self.decoder(feat, en_outs)  # (B, 8, T, 129), Tanh in (-1, 1)
        m = self.spec_erb.bs(m_feat) * self.filter_scale  # (B, 8, T, 257)

        # 2x2 cross-ear complex filtering
        enh_l = complex_mul_ri(m[:, 0:2], spec_l) + complex_mul_ri(m[:, 2:4], spec_r)
        enh_r = complex_mul_ri(m[:, 4:6], spec_l) + complex_mul_ri(m[:, 6:8], spec_r)

        out_l = self._istft_ear(enh_l, n_samples)
        out_r = self._istft_ear(enh_r, n_samples)
        return torch.stack([out_l, out_r], dim=1)


if __name__ == "__main__":
    model = GTCRN_Half_Binaural_V3().eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(2, 2, 32000)
    y = model(x)
    assert y.shape == x.shape

    a = torch.randn(1, 2, 16000)
    b = torch.randn(1, 2, 16000)
    c = torch.randn(1, 2, 16000)
    y1 = model(torch.cat([a, b], dim=2))
    y2 = model(torch.cat([a, c], dim=2))
    past_diff = (y1[:, :, : 16000 - 512] - y2[:, :, : 16000 - 512]).abs().max().item()
    future_diff = (y1[:, :, 16000:] - y2[:, :, 16000:]).abs().max().item()
    print(f"GTCRN_Half_Binaural_V3 | params={params/1e3:.2f}K | past_diff={past_diff:.2e}, future_diff={future_diff:.2e}")
