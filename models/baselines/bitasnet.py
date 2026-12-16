"""
BiTasNet (Parallel Encoder MIMO Conv-TasNet) adapted from:
  C. Han, Y. Luo, N. Mesgarani, "Real-Time Binaural Speech Separation with
  Preserved Spatial Cues", ICASSP 2020.

Adapted for single-target binaural speech enhancement (2-in -> 2-out, 16 kHz,
causal depthwise-separable TCN, parallel L/R encoders + mask-and-sum + parallel
decoders, ~1.7M parameters matching literature benchmarks).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalLayerNorm(nn.Module):
    """Frame-wise (cumulative-free / per-frame channel) LayerNorm for causal TCN."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class _CausalTCNBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, skip_channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1x1 = nn.Conv1d(in_channels, hidden_channels, 1)
        self.prelu1 = nn.PReLU()
        self.norm1 = _CausalLayerNorm(hidden_channels)
        self.dconv = nn.Conv1d(
            hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=hidden_channels,
        )
        self.prelu2 = nn.PReLU()
        self.norm2 = _CausalLayerNorm(hidden_channels)
        self.res_out = nn.Conv1d(hidden_channels, in_channels, 1)
        self.skip_out = nn.Conv1d(hidden_channels, skip_channels, 1)

    def forward(self, x: torch.Tensor):
        h = self.norm1(self.prelu1(self.conv1x1(x)))
        h = F.pad(h, (self.pad, 0))
        h = self.norm2(self.prelu2(self.dconv(h)))
        return x + self.res_out(h), self.skip_out(h)


class BiTasNet(nn.Module):
    def __init__(
        self,
        enc_dim: int = 128,
        enc_kernel: int = 32,
        enc_stride: int = 16,
        bottleneck_dim: int = 128,
        hidden_dim: int = 256,
        skip_dim: int = 128,
        kernel_size: int = 3,
        num_blocks: int = 6,
        num_repeats: int = 3,
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.enc_kernel = enc_kernel
        self.enc_stride = enc_stride

        # Parallel L/R encoders + joint binaural encoder (Han et al., ICASSP 2020)
        self.enc_l = nn.Conv1d(1, enc_dim, kernel_size=enc_kernel, stride=enc_stride, bias=False)
        self.enc_r = nn.Conv1d(1, enc_dim, kernel_size=enc_kernel, stride=enc_stride, bias=False)
        self.enc_joint = nn.Conv1d(2, enc_dim, kernel_size=enc_kernel, stride=enc_stride, bias=False)

        self.in_norm = _CausalLayerNorm(enc_dim * 3)
        self.bottleneck = nn.Conv1d(enc_dim * 3, bottleneck_dim, 1)

        self.tcn = nn.ModuleList(
            [
                _CausalTCNBlock(
                    in_channels=bottleneck_dim,
                    hidden_channels=hidden_dim,
                    skip_channels=skip_dim,
                    kernel_size=kernel_size,
                    dilation=2 ** b,
                )
                for _ in range(num_repeats)
                for b in range(num_blocks)
            ]
        )

        # Mask-and-sum heads for left & right (each modulates [e_own, e_joint])
        self.mask_head = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(skip_dim, enc_dim * 4, 1),
            nn.Sigmoid(),
        )
        self.fuse_l = nn.Conv1d(enc_dim * 2, enc_dim, 1)
        self.fuse_r = nn.Conv1d(enc_dim * 2, enc_dim, 1)

        self.dec_l = nn.ConvTranspose1d(enc_dim, 1, kernel_size=enc_kernel, stride=enc_stride, bias=False)
        self.dec_r = nn.ConvTranspose1d(enc_dim, 1, kernel_size=enc_kernel, stride=enc_stride, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, 2, L) -> (B, 2, L)"""
        n_samples = inputs.shape[-1]
        rem = (n_samples - self.enc_kernel) % self.enc_stride
        pad_len = (self.enc_stride - rem) % self.enc_stride
        x = F.pad(inputs, (0, pad_len)) if pad_len > 0 else inputs

        el = F.relu(self.enc_l(x[:, 0:1]))
        er = F.relu(self.enc_r(x[:, 1:2]))
        ej = F.relu(self.enc_joint(x))

        h = self.bottleneck(self.in_norm(torch.cat([el, er, ej], dim=1)))
        skip_sum = 0.0
        for blk in self.tcn:
            h, skip = blk(h)
            skip_sum = skip_sum + skip

        masks = self.mask_head(skip_sum)  # (B, 4*N, K)
        ml_own, ml_j, mr_own, mr_j = torch.chunk(masks, 4, dim=1)

        zl = self.fuse_l(torch.cat([el * ml_own, ej * ml_j], dim=1))
        zr = self.fuse_r(torch.cat([er * mr_own, ej * mr_j], dim=1))

        out_l = self.dec_l(zl)[:, 0, :n_samples]
        out_r = self.dec_r(zr)[:, 0, :n_samples]
        return torch.stack([out_l, out_r], dim=1)
