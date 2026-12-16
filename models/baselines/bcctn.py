"""
Official BCCTN (BinauralAttentionDCNN) architecture adapted from:
  V. Tokala et al., "Binaural Speech Enhancement using Deep Complex Convolutional
  Transformer Networks", ICASSP 2024 (github.com/VikasTokala/BCCTN).

Self-contained PyTorch module for unified BSEtrain benchmarking (~11.1M params).
Numerical safety notes:
  - Uses exact length=n_samples in istft so output shape strictly equals (B, 2, L).
  - Supports masking_mode='C' (algebraic complex multiplication, NaN-safe) and
    eps-stabilized polar masking_mode='E'.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _apply_complex(fr, fi, x: torch.Tensor) -> torch.Tensor:
    return torch.complex(fr(x.real) - fi(x.imag), fr(x.imag) + fi(x.real))


class _ComplexConv2d(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv_r = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        return _apply_complex(self.conv_r, self.conv_i, x)


class _ComplexConvTranspose2d(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True):
        super().__init__()
        self.conv_tran_r = nn.ConvTranspose2d(in_c, out_c, kernel_size, stride, padding, output_padding, groups, bias)
        self.conv_tran_i = nn.ConvTranspose2d(in_c, out_c, kernel_size, stride, padding, output_padding, groups, bias)

    def forward(self, x):
        return _apply_complex(self.conv_tran_r, self.conv_tran_i, x)


class _NaiveComplexBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.bn_r = nn.BatchNorm2d(num_features, eps, momentum, affine)
        self.bn_i = nn.BatchNorm2d(num_features, eps, momentum, affine)

    def forward(self, x):
        return torch.complex(self.bn_r(x.real), self.bn_i(x.imag))


class _ComplexPReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.r_prelu = nn.PReLU()
        self.i_prelu = nn.PReLU()

    def forward(self, x):
        return torch.complex(self.r_prelu(x.real), self.i_prelu(x.imag))


class _ComplexMultiheadAttention(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=32, batch_first=True):
        super().__init__()
        self.mha_re = nn.MultiheadAttention(embed_dim, num_heads, batch_first=batch_first)
        self.mha_im = nn.MultiheadAttention(embed_dim, num_heads, batch_first=batch_first)

    def forward(self, x):
        rr = self.mha_re(x.real, x.real, x.real, need_weights=False)[0]
        ii = self.mha_im(x.imag, x.imag, x.imag, need_weights=False)[0]
        ir = self.mha_re(x.imag, x.imag, x.imag, need_weights=False)[0]
        ri = self.mha_im(x.real, x.real, x.real, need_weights=False)[0]
        return torch.complex(rr - ii, ir + ri)


class _MultiAttnBlock(nn.Module):
    def __init__(self, input_size=1024, embed_dim=1024, num_heads=32):
        super().__init__()
        self.mattn = _ComplexMultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.transform_r = nn.Linear(input_size, input_size)
        self.transform_i = nn.Linear(input_size, input_size)

    def forward(self, x):
        b, c, f, t = x.shape
        x = x.flatten(start_dim=1, end_dim=2).transpose(1, 2)  # (B, T, C*F)
        x = self.mattn(x)
        x = _apply_complex(self.transform_r, self.transform_i, x)
        x = x.unflatten(-1, (c, f)).movedim(1, -1)  # (B, C, F, T)
        return x


class _BCCTNEncoder(nn.Module):
    def __init__(self, kernel_num, kernel_size=5):
        super().__init__()
        self.model = nn.ModuleList()
        for idx in range(len(kernel_num) - 1):
            self.model.append(
                nn.Sequential(
                    _ComplexConv2d(
                        kernel_num[idx] // 2,
                        kernel_num[idx + 1] // 2,
                        kernel_size=(kernel_size, 2),
                        stride=(2, 1),
                        padding=(2, 1),
                    ),
                    _NaiveComplexBatchNorm2d(kernel_num[idx + 1] // 2),
                    _ComplexPReLU(),
                )
            )

    def forward(self, x):
        outs = []
        for layer in self.model:
            x = layer(x)
            outs.append(x)
        return outs


class _BCCTNDecoder(nn.Module):
    def __init__(self, kernel_num, kernel_size=5):
        super().__init__()
        self.model = nn.ModuleList()
        for idx in range(len(kernel_num) - 1, 0, -1):
            block = [
                _ComplexConvTranspose2d(
                    kernel_num[idx],
                    kernel_num[idx - 1] // 2,
                    kernel_size=(kernel_size, 2),
                    stride=(2, 1),
                    padding=(2, 1),
                    output_padding=(1, 0),
                )
            ]
            if idx != 1:
                block.append(_NaiveComplexBatchNorm2d(kernel_num[idx - 1] // 2))
                block.append(_ComplexPReLU())
            self.model.append(nn.Sequential(*block))

    def forward(self, x, encoder_out):
        for idx, layer in enumerate(self.model):
            x = torch.cat([x, encoder_out[-1 - idx]], dim=1)
            x = layer(x)
        return x


def _apply_mask(mask: torch.Tensor, specs: torch.Tensor, mode: str = "C") -> torch.Tensor:
    if mode == "C":
        real = specs.real * mask.real - specs.imag * mask.imag
        imag = specs.real * mask.imag + specs.imag * mask.real
    elif mode == "E":
        # Smooth polar masking with eps to prevent NaN gradients at 0+0j
        m_mag = torch.tanh(torch.sqrt(mask.real ** 2 + mask.imag ** 2 + 1e-12))
        m_phase_r = mask.real / torch.sqrt(mask.real ** 2 + mask.imag ** 2 + 1e-12)
        m_phase_i = mask.imag / torch.sqrt(mask.real ** 2 + mask.imag ** 2 + 1e-12)
        mr = m_mag * m_phase_r
        mi = m_mag * m_phase_i
        real = specs.real * mr - specs.imag * mi
        imag = specs.real * mi + specs.imag * mr
    else:
        real = specs.real * mask.real
        imag = specs.imag * mask.imag
    # Pad DC bin back
    real = F.pad(real, [0, 0, 1, 0])
    imag = F.pad(imag, [0, 0, 1, 0])
    return torch.complex(real, imag)


class BCCTN(nn.Module):
    def __init__(
        self,
        win_len=400,
        win_inc=100,
        fft_len=512,
        kernel_size=5,
        kernel_num=(16, 32, 64, 128, 256, 256),
        embed_dim=1024,
        num_heads=32,
        masking_mode="C",
    ):
        super().__init__()
        self.win_len = win_len
        self.win_inc = win_inc
        self.fft_len = fft_len
        self.masking_mode = masking_mode
        self.kernel_num = [2] + list(kernel_num)
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        self.encoder = _BCCTNEncoder(self.kernel_num, kernel_size=kernel_size)
        self.mattn = _MultiAttnBlock(input_size=embed_dim, embed_dim=embed_dim, num_heads=num_heads)
        self.decoder = _BCCTNDecoder(self.kernel_num, kernel_size=kernel_size)
        self.split_ch = self.kernel_num[-1] // 2  # 128

    def _stft(self, wav_1d: torch.Tensor) -> torch.Tensor:
        y = torch.stft(
            wav_1d,
            self.fft_len,
            hop_length=self.win_inc,
            win_length=self.win_len,
            onesided=True,
            return_complex=True,
            window=self.window,
            normalized=True,
        )
        return y[:, 1:]  # drop DC bin -> 256 freq bins

    def _istft(self, spec: torch.Tensor, n_samples: int) -> torch.Tensor:
        return torch.istft(
            spec,
            self.fft_len,
            hop_length=self.win_inc,
            win_length=self.win_len,
            onesided=True,
            window=self.window,
            normalized=True,
            length=n_samples,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, 2, L) -> (B, 2, L)"""
        n_samples = inputs.shape[-1]
        cspecs_l = self._stft(inputs[:, 0])
        cspecs_r = self._stft(inputs[:, 1])

        enc_l = self.encoder(cspecs_l.unsqueeze(1))
        enc_r = self.encoder(cspecs_r.unsqueeze(1))

        attn_in = torch.cat([enc_l[-1], enc_r[-1]], dim=1)  # (B, 256, 4, T')
        x_attn = self.mattn(attn_in)
        x_l_attn = x_attn[:, : self.split_ch]
        x_r_attn = x_attn[:, self.split_ch :]

        x_l = self.decoder(x_l_attn, enc_l)
        x_r = self.decoder(x_r_attn, enc_r)

        out_spec_l = _apply_mask(x_l[:, 0], cspecs_l, self.masking_mode)
        out_spec_r = _apply_mask(x_r[:, 0], cspecs_r, self.masking_mode)

        out_l = self._istft(out_spec_l, n_samples)
        out_r = self._istft(out_spec_r, n_samples)
        return torch.stack([out_l, out_r], dim=1)
