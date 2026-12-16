"""
Official LBCCN architecture adapted from:
  J. Wang et al., "A Lightweight and Real-Time Binaural Speech Enhancement Model
  with Spatial Cues Preservation", ICASSP 2025 (github.com/JYWanng/LBCCN).

Self-contained PyTorch module (~38K params).
Numerical safety note:
  - Stabilizes the closed-form RATF restoration `vrc = (xlc - b*xrc) / (a - b)`
    using `(xlc - b*xrc) * conj(a - b) / (|a - b|^2 + 1e-6)` to prevent 0/0 NaNs.
  - Uses exact length=n_samples in istft and returns stereo voice (B, 2, L).
"""

import torch
import torch.nn as nn


def _apply_complex(fr, fi, x: torch.Tensor) -> torch.Tensor:
    return torch.complex(fr(x.real) - fi(x.imag), fr(x.imag) + fi(x.real))


class _ComplexConv1d(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv_r = nn.Conv1d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = nn.Conv1d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        return _apply_complex(self.conv_r, self.conv_i, x)


class _ComplexConv2d(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv_r = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        return _apply_complex(self.conv_r, self.conv_i, x)


class _ComplexPReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.r_prelu = nn.PReLU()
        self.i_prelu = nn.PReLU()

    def forward(self, x):
        return torch.complex(self.r_prelu(x.real), self.i_prelu(x.imag))


class _ComplexInstanceNorm1d(nn.Module):
    def __init__(self, num_features, affine=True):
        super().__init__()
        self.bn_r = nn.InstanceNorm1d(num_features, affine=affine)
        self.bn_i = nn.InstanceNorm1d(num_features, affine=affine)

    def forward(self, x):
        return torch.complex(self.bn_r(x.real), self.bn_i(x.imag))


class _ComplexInstanceNorm2d(nn.Module):
    def __init__(self, num_features, affine=True):
        super().__init__()
        self.bn_r = nn.InstanceNorm2d(num_features, affine=affine)
        self.bn_i = nn.InstanceNorm2d(num_features, affine=affine)

    def forward(self, x):
        return torch.complex(self.bn_r(x.real), self.bn_i(x.imag))


class _Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, : -self.chomp_size].contiguous() if self.chomp_size > 0 else x


class _Chomp2d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, : -self.chomp_size, :].contiguous() if self.chomp_size > 0 else x


class _Conv1dBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, dilation=1):
        super().__init__()
        pad = dilation * (kernel_size - 1)
        self.net = nn.Sequential(
            _ComplexConv1d(in_c, in_c, kernel_size, padding=pad, dilation=dilation, groups=in_c),
            _Chomp1d(pad),
            _ComplexConv1d(in_c, out_c, kernel_size=1),
            _ComplexInstanceNorm1d(out_c, affine=True),
            _ComplexPReLU(),
        )

    def forward(self, x):
        return self.net(x)


class _Conv2dBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, dilation=1, use_norm=True):
        super().__init__()
        pad_t = int(kernel_size * dilation - dilation)
        pad_f = int((kernel_size - 1) / 2)
        layers = [
            _ComplexConv2d(in_c, in_c, kernel_size, padding=(pad_t, pad_f), dilation=(dilation, 1), groups=in_c),
            _Chomp2d(pad_t),
            _ComplexConv2d(in_c, out_c, kernel_size=(1, 1)),
        ]
        if use_norm:
            layers.append(_ComplexInstanceNorm2d(out_c, affine=True))
        layers.append(_ComplexPReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _LBCCNEncoder(nn.Module):
    def __init__(self, band_num=40, n_bins=129, kernel_size=5):
        super().__init__()
        self.conv_1_1 = _Conv1dBlock(band_num, band_num, kernel_size, dilation=1)
        self.conv_1_2 = _Conv1dBlock(n_bins - band_num, band_num, kernel_size, dilation=1)
        self.conv_2 = _Conv1dBlock(band_num, band_num, kernel_size, dilation=2)
        self.conv_3 = _Conv1dBlock(band_num, band_num, kernel_size, dilation=4)

    def forward(self, xlc, xrc, xln, xrn):
        xl = self.conv_3(self.conv_2(self.conv_1_1(xlc) + self.conv_1_2(xln)))
        xr = self.conv_3(self.conv_2(self.conv_1_1(xrc) + self.conv_1_2(xrn)))
        return torch.stack((xl, xr), dim=1)


class _LBCCNDecoder(nn.Module):
    def __init__(self, kernel_size=9):
        super().__init__()
        self.conv_1 = _Conv2dBlock(16, 16, kernel_size, dilation=1, use_norm=False)
        self.conv_2 = _Conv2dBlock(16, 16, kernel_size, dilation=2, use_norm=False)
        self.conv_3 = _Conv2dBlock(16, 1, kernel_size, dilation=4, use_norm=False)

    def forward(self, x):
        return self.conv_3(self.conv_2(self.conv_1(x))).squeeze(1).permute(0, 2, 1)


class LBCCN(nn.Module):
    def __init__(self, n_dft=256, hop_size=128, band_num=40, eps=1e-5):
        super().__init__()
        self.n_dft = n_dft
        self.hop_size = hop_size
        self.band_num = band_num
        self.eps = eps
        self.register_buffer("window", torch.hann_window(n_dft), persistent=False)

        self.encoder = _LBCCNEncoder(band_num=band_num, n_bins=n_dft // 2 + 1, kernel_size=5)
        self.mid_conv = _Conv2dBlock(2, 16, kernel_size=9, dilation=1, use_norm=True)
        self.A_decoder = _LBCCNDecoder(kernel_size=9)
        self.B_decoder = _LBCCNDecoder(kernel_size=9)

    def _stft(self, wav_1d: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav_1d,
            self.n_dft,
            hop_length=self.hop_size,
            win_length=self.n_dft,
            onesided=True,
            return_complex=True,
            window=self.window,
            normalized=True,
        )

    def _istft(self, spec: torch.Tensor, n_samples: int) -> torch.Tensor:
        return torch.istft(
            spec,
            self.n_dft,
            hop_length=self.hop_size,
            win_length=self.n_dft,
            onesided=True,
            window=self.window,
            normalized=True,
            length=n_samples,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, 2, L) -> voice (B, 2, L)"""
        n_samples = inputs.shape[-1]
        xl = self._stft(inputs[:, 0])
        xr = self._stft(inputs[:, 1])

        xlc, xln = xl[:, : self.band_num, :], xl[:, self.band_num :, :]
        xrc, xrn = xr[:, : self.band_num, :], xr[:, self.band_num :, :]

        x = self.encoder(xlc, xrc, xln, xrn)  # (B, 2, F_low, T)
        x = self.mid_conv(x.permute(0, 1, 3, 2))  # (B, 16, T, F_low)

        a = self.A_decoder(x)  # (B, F_low, T)
        b = self.B_decoder(x)  # (B, F_low, T)

        # Stabilized closed-form RATF restoration: vrc = (xlc - b*xrc) / (a - b)
        denom = a - b
        denom_pow = denom.real ** 2 + denom.imag ** 2 + self.eps
        vrc = (xlc - b * xrc) * denom.conj() / denom_pow
        vlc = a * vrc

        vl = torch.cat((vlc, xln), dim=1)
        vr = torch.cat((vrc, xrn), dim=1)
        out_l = self._istft(vl, n_samples)
        out_r = self._istft(vr, n_samples)
        return torch.stack((out_l, out_r), dim=1)
