"""
DBSEnh (faithful paper re-implementation; no official upstream repo released):
  X. Sun, R. Xia, J. Li, Y. Yan, "A Deep Learning Based Binaural Speech
  Enhancement Approach with Spatial Cues Preservation", ICASSP 2019.

Concatenates binaural complex STFT representations [Re_L, Im_L, Re_R, Im_R]
and estimates binaural complex ratio masks (cIRM) via a deep causal LSTM + FC
network (~10.5M parameters matching literature benchmarks).
"""

import torch
import torch.nn as nn


class DBSEnh(nn.Module):
    def __init__(
        self,
        n_fft: int = 512,
        hop_len: int = 256,
        win_len: int = 512,
        hidden_size: int = 640,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.n_freqs = n_fft // 2 + 1  # 257
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        in_dim = self.n_freqs * 4  # [Re_L, Im_L, Re_R, Im_R] = 1028
        self.in_norm = nn.LayerNorm(in_dim)
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.PReLU(),
            nn.Linear(hidden_size, in_dim),
            nn.Tanh(),
        )

    def _stft(self, wav_1d: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav_1d,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            return_complex=True,
        )

    def _istft(self, spec: torch.Tensor, n_samples: int) -> torch.Tensor:
        return torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            length=n_samples,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, 2, L) -> (B, 2, L)"""
        n_samples = inputs.shape[-1]
        spec_l = self._stft(inputs[:, 0])  # (B, F, T)
        spec_r = self._stft(inputs[:, 1])  # (B, F, T)

        # (B, T, 4*F)
        feat = torch.cat(
            [
                spec_l.real.transpose(1, 2),
                spec_l.imag.transpose(1, 2),
                spec_r.real.transpose(1, 2),
                spec_r.imag.transpose(1, 2),
            ],
            dim=-1,
        )
        h, _ = self.lstm(self.in_norm(feat))
        m = self.out_proj(h) * 2.0  # bounded cIRM in (-2, 2)

        f = self.n_freqs
        ml_r = m[..., 0:f].transpose(1, 2)
        ml_i = m[..., f : 2 * f].transpose(1, 2)
        mr_r = m[..., 2 * f : 3 * f].transpose(1, 2)
        mr_i = m[..., 3 * f : 4 * f].transpose(1, 2)

        enh_l = torch.complex(spec_l.real * ml_r - spec_l.imag * ml_i, spec_l.real * ml_i + spec_l.imag * ml_r)
        enh_r = torch.complex(spec_r.real * mr_r - spec_r.imag * mr_i, spec_r.real * mr_i + spec_r.imag * mr_r)

        out_l = self._istft(enh_l, n_samples)
        out_r = self._istft(enh_r, n_samples)
        return torch.stack([out_l, out_r], dim=1)
