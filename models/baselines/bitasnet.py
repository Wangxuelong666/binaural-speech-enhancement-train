"""
Official SpeechBrain Binaural Conv-TasNet (BiTasNet / convtasnet-parallel)
verbatim PyTorch port from SpeechBrain (Apache-2.0, commit c0241278f93ef02cd5191f03caf4e5f8e1292bf6):
  - recipes/BinauralWSJ0Mix/separation/hparams/convtasnet-parallel.yaml
  - recipes/BinauralWSJ0Mix/separation/train.py (lines 139-185)
  - speechbrain/lobes/models/conv_tasnet.py (MaskNet, TemporalBlock, DepthwiseSeparableConv)
  - speechbrain/lobes/models/dual_path.py (Encoder, Decoder, GlobalLayerNorm)

Paper: C. Han, Y. Luo, N. Mesgarani, "Real-Time Binaural Speech Separation with
Preserved Spatial Cues", ICASSP 2020.

Adapted from num_spks=2 to num_spks=1 for single-target binaural enhancement (2-in -> 2-out).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GlobalLayerNorm(nn.Module):
    """Global Layer Normalization (gLN) over (C, T), matching SpeechBrain."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        mean = x.mean(dim=(1, 2), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(1, 2), keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class _ChannelwiseLayerNorm(nn.Module):
    """Per-frame LayerNorm across channel dimension (cLN), matching SpeechBrain."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


def _choose_norm(norm_type: str, channels: int) -> nn.Module:
    if norm_type == "gLN":
        return _GlobalLayerNorm(channels)
    if norm_type == "cLN":
        return _ChannelwiseLayerNorm(channels)
    return nn.BatchNorm1d(channels)


class _TemporalBlock(nn.Module):
    """Exact SpeechBrain conv_tasnet.TemporalBlock + DepthwiseSeparableConv."""

    def __init__(self, B: int, H: int, P: int, dilation: int, norm_type: str = "gLN", causal: bool = False):
        super().__init__()
        self.causal = causal
        self.pad = (P - 1) * dilation if causal else ((P - 1) * dilation) // 2

        self.conv1 = nn.Conv1d(B, H, kernel_size=1, bias=False)
        self.prelu1 = nn.PReLU()
        self.norm1 = _choose_norm(norm_type, H)

        self.dconv = nn.Conv1d(
            H,
            H,
            kernel_size=P,
            stride=1,
            padding=0 if causal else self.pad,
            dilation=dilation,
            groups=H,
            bias=False,
        )
        self.prelu2 = nn.PReLU()
        self.norm2 = _choose_norm(norm_type, H)
        self.conv_out = nn.Conv1d(H, B, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm1(self.prelu1(self.conv1(x)))
        if self.causal:
            h = F.pad(h, (self.pad, 0))
        h = self.norm2(self.prelu2(self.dconv(h)))
        return residual + self.conv_out(h)


class _MaskNet(nn.Module):
    """Exact SpeechBrain conv_tasnet.MaskNet."""

    def __init__(
        self,
        N: int = 128,
        B: int = 64,
        H: int = 128,
        P: int = 3,
        X: int = 8,
        R: int = 4,
        C: int = 1,
        norm_type: str = "gLN",
        causal: bool = False,
        mask_nonlinear: str = "relu",
    ):
        super().__init__()
        self.C = C
        self.N = N
        self.mask_nonlinear = mask_nonlinear

        self.layer_norm = _ChannelwiseLayerNorm(N)
        self.bottleneck_conv1x1 = nn.Conv1d(N, B, kernel_size=1, bias=False)
        self.temporal_conv_net = nn.Sequential(
            *[_TemporalBlock(B, H, P, dilation=2**x, norm_type=norm_type, causal=causal) for _ in range(R) for x in range(X)]
        )
        self.mask_conv1x1 = nn.Conv1d(B, C * N, kernel_size=1, bias=False)

    def forward(self, mixture_w: torch.Tensor) -> torch.Tensor:
        # mixture_w: (M, N, K) -> est_mask: (C, M, N, K)
        M, N, K = mixture_w.shape
        y = self.bottleneck_conv1x1(self.layer_norm(mixture_w))
        y = self.temporal_conv_net(y)
        score = self.mask_conv1x1(y).reshape(M, self.C, N, K).permute(1, 0, 2, 3)
        if self.mask_nonlinear == "relu":
            return F.relu(score)
        if self.mask_nonlinear == "sigmoid":
            return torch.sigmoid(score)
        return F.softmax(score, dim=0)


class BiTasNet(nn.Module):
    """
    Official SpeechBrain convtasnet-parallel architecture (EncoderL/R + MaskNetL/R + DecoderL/R).
    Default hparams match recipes/BinauralWSJ0Mix/separation/hparams/convtasnet-parallel.yaml
    with C=1 for single-target binaural speech enhancement.
    """

    def __init__(
        self,
        N_encoder_out: int = 64,
        kernel_size: int = 16,
        kernel_stride: int = 8,
        B: int = 64,
        H: int = 128,
        P: int = 3,
        X: int = 8,
        R: int = 4,
        norm_type: str = "gLN",
        causal: bool = False,
        mask_nonlinear: str = "relu",
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.kernel_stride = kernel_stride
        N = N_encoder_out * 2  # 128

        self.encoderL = nn.Conv1d(1, N_encoder_out, kernel_size=kernel_size, stride=kernel_stride, bias=False)
        self.encoderR = nn.Conv1d(1, N_encoder_out, kernel_size=kernel_size, stride=kernel_stride, bias=False)

        self.masknetL = _MaskNet(N=N, B=B, H=H, P=P, X=X, R=R, C=1, norm_type=norm_type, causal=causal, mask_nonlinear=mask_nonlinear)
        self.masknetR = _MaskNet(N=N, B=B, H=H, P=P, X=X, R=R, C=1, norm_type=norm_type, causal=causal, mask_nonlinear=mask_nonlinear)

        self.decoderL = nn.ConvTranspose1d(N_encoder_out, 1, kernel_size=kernel_size, stride=kernel_stride, bias=False)
        self.decoderR = nn.ConvTranspose1d(N_encoder_out, 1, kernel_size=kernel_size, stride=kernel_stride, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, 2, L) -> (B, 2, L)"""
        T_origin = inputs.shape[-1]
        x_l = inputs[:, 0:1, :]
        x_r = inputs[:, 1:2, :]

        # Exact SpeechBrain convtasnet-parallel forward (train.py lines 139-160)
        mix_wl1 = F.relu(self.encoderL(x_l))
        mix_wr2 = F.relu(self.encoderR(x_r))
        mix_wl = torch.cat((mix_wl1, mix_wr2), dim=1)  # (B, 128, K)
        est_maskl = self.masknetL(mix_wl)[0]  # (B, 128, K)
        ml1, ml2 = torch.chunk(est_maskl, 2, dim=1)
        sep_hl = mix_wl1 * ml1 + mix_wr2 * ml2

        mix_wl2 = F.relu(self.encoderR(x_l))
        mix_wr1 = F.relu(self.encoderL(x_r))
        mix_wr = torch.cat((mix_wl2, mix_wr1), dim=1)  # (B, 128, K)
        est_maskr = self.masknetR(mix_wr)[0]  # (B, 128, K)
        mr1, mr2 = torch.chunk(est_maskr, 2, dim=1)
        sep_hr = mix_wl2 * mr1 + mix_wr1 * mr2

        out_l = self.decoderL(sep_hl).squeeze(1)
        out_r = self.decoderR(sep_hr).squeeze(1)

        T_est = out_l.shape[-1]
        if T_origin > T_est:
            out_l = F.pad(out_l, (0, T_origin - T_est))
            out_r = F.pad(out_r, (0, T_origin - T_est))
        elif T_est > T_origin:
            out_l = out_l[:, :T_origin]
            out_r = out_r[:, :T_origin]

        return torch.stack((out_l, out_r), dim=1)
