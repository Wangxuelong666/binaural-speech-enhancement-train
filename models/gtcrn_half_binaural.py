"""
Binaural GTCRN_Half model evolved from SEtrain/models/gtcrn_end2end_half_bs.py.

Key binaural extensions:
  - Input shape: (B, 2, L), Output shape: (B, 2, L) [channel 0 = Left, channel 1 = Right]
  - Preserves LearnableFilterBank(65, 64) which keeps 0-2 kHz lossless (ITD/IPD region)
    and adaptively compresses 2-8 kHz (ILD envelope region)
  - Supports two masking heads via `mask_type`:
      * 'crm'   (out_channels=4): Dual-ear Complex Ratio Mask (minimal baseline)
      * 'cross' (out_channels=8): 2x2 cross-ear complex filter (learned binaural beamformer)
  - Supports optional explicit spatial cue inputs (`use_spatial_cues=True`):
      appends [cos(IPD), sin(IPD), tanh(ILD/5)] -> 9 input channels
  - Strictly causal along time axis.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LearnableFilterBank(nn.Module):
    def __init__(self, low_subband=65, high_subband=64, nfft=512, high_lim=8000, fs=16000, init_with_erb=True):
        super().__init__()
        if init_with_erb:
            erb_filters = self.init_erb_filter_banks(low_subband, high_subband, nfft, high_lim, fs)
        else:
            erb_filters = torch.rand(high_subband, nfft // 2 + 1 - low_subband, dtype=torch.float32)

        nfreqs = nfft // 2 + 1
        self.low_subband = low_subband

        self.forward_fc = nn.Linear(nfreqs - low_subband, high_subband, bias=False)
        self.inverse_fc = nn.Linear(high_subband, nfreqs - low_subband, bias=False)

        self.forward_fc.weight = nn.Parameter(erb_filters, requires_grad=True)
        self.inverse_fc.weight = nn.Parameter(erb_filters.T.contiguous(), requires_grad=True)

    @staticmethod
    def hz2erb(freq_hz):
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    @staticmethod
    def erb2hz(erb_f):
        return (10 ** (erb_f / 21.4) - 1) / 0.00437

    def init_erb_filter_banks(self, low_subband, high_subband, nfft=512, high_lim=8000, fs=16000):
        low_lim = low_subband / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, high_subband)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        erb_filters = np.zeros([high_subband, nfft // 2 + 1], dtype=np.float32)

        erb_filters[0, bins[0] : bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) / (
            bins[1] - bins[0] + 1e-12
        )
        for i in range(high_subband - 2):
            erb_filters[i + 1, bins[i] : bins[i + 1]] = (np.arange(bins[i], bins[i + 1]) - bins[i] + 1e-12) / (
                bins[i + 1] - bins[i] + 1e-12
            )
            erb_filters[i + 1, bins[i + 1] : bins[i + 2]] = (
                bins[i + 2] - np.arange(bins[i + 1], bins[i + 2]) + 1e-12
            ) / (bins[i + 2] - bins[i + 1] + 1e-12)

        erb_filters[-1, bins[-2] : bins[-1] + 1] = 1 - erb_filters[-2, bins[-2] : bins[-1] + 1]
        erb_filters = erb_filters[:, low_subband:]
        return torch.from_numpy(np.abs(erb_filters))

    def bm(self, x):
        """Forward band merge: x (B, C, T, F)"""
        x_low = x[..., : self.low_subband]
        weights = torch.relu(self.forward_fc.weight)
        x_high = F.linear(x[..., self.low_subband :], weights)
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_trans):
        """Inverse band split: x_trans (B, C, T, F_trans)"""
        x_low = x_trans[..., : self.low_subband]
        weights = torch.relu(self.inverse_fc.weight)
        x_high = F.linear(x_trans[..., self.low_subband :], weights)
        return torch.cat([x_low, x_high], dim=-1)


class SFE(nn.Module):
    """Subband Feature Extraction"""

    def __init__(self, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.unfold = nn.Unfold(
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            padding=(0, (kernel_size - 1) // 2),
        )

    def forward(self, x):
        """x: (B, C, T, F)"""
        return self.unfold(x).reshape(x.shape[0], x.shape[1] * self.kernel_size, x.shape[2], x.shape[3])


class TRA(nn.Module):
    """Temporal Recurrent Attention (causal GRU)"""

    def __init__(self, channels):
        super().__init__()
        self.att_gru = nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.att_fc = nn.Linear(channels * 2, channels)
        self.att_act = nn.Sigmoid()

    def forward(self, x):
        """x: (B, C, T, F)"""
        zt = torch.mean(x.pow(2), dim=-1)  # (B, C, T)
        at = self.att_gru(zt.transpose(1, 2))[0]
        at = self.att_fc(at).transpose(1, 2)
        at = self.att_act(at)
        return x * at[..., None]


class ConvBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding, groups=1, use_deconv=False, is_last=False
    ):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.conv = conv_module(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Tanh() if is_last else nn.PReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class GTConvBlock(nn.Module):
    """Group Temporal Convolution (causal)"""

    def __init__(self, in_channels, hidden_channels, kernel_size, stride, padding, dilation, use_deconv=False):
        super().__init__()
        self.use_deconv = use_deconv
        self.pad_size = (kernel_size[0] - 1) * dilation[0]
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d

        self.sfe = SFE(kernel_size=3, stride=1)

        self.point_conv1 = conv_module(in_channels // 2 * 3, hidden_channels, 1)
        self.point_bn1 = nn.BatchNorm2d(hidden_channels)
        self.point_act = nn.PReLU()

        self.depth_conv = conv_module(
            hidden_channels,
            hidden_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=hidden_channels,
        )
        self.depth_bn = nn.BatchNorm2d(hidden_channels)
        self.depth_act = nn.PReLU()

        self.point_conv2 = conv_module(hidden_channels, in_channels // 2, 1)
        self.point_bn2 = nn.BatchNorm2d(in_channels // 2)

        self.tra = TRA(in_channels // 2)

    @staticmethod
    def shuffle(x1, x2):
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()
        return rearrange(x, "b c g t f -> b (c g) t f")

    def forward(self, x):
        x1, x2 = torch.chunk(x, chunks=2, dim=1)
        x1 = self.sfe(x1)
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1)))
        h1 = F.pad(h1, [0, 0, self.pad_size, 0])
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))
        h1 = self.point_bn2(self.point_conv2(h1))
        h1 = self.tra(h1)
        return self.shuffle(h1, x2)


class GRNN(nn.Module):
    """Grouped RNN"""

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True, bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.rnn1 = nn.GRU(
            input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional
        )
        self.rnn2 = nn.GRU(
            input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional
        )

    def forward(self, x, h=None):
        if h is None:
            mult = 2 if self.bidirectional else 1
            h = torch.zeros(self.num_layers * mult, x.shape[0], self.hidden_size, device=x.device)
        x1, x2 = torch.chunk(x, chunks=2, dim=-1)
        h1, h2 = torch.chunk(h, chunks=2, dim=-1)
        h1, h2 = h1.contiguous(), h2.contiguous()
        y1, h1 = self.rnn1(x1, h1)
        y2, h2 = self.rnn2(x2, h2)
        return torch.cat([y1, y2], dim=-1), torch.cat([h1, h2], dim=-1)


class DPGRNN(nn.Module):
    """Grouped Dual-path RNN (bidirectional intra-freq, causal inter-time)"""

    def __init__(self, input_size, width, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.width = width
        self.hidden_size = hidden_size

        self.intra_rnn = GRNN(input_size=input_size, hidden_size=hidden_size // 2, bidirectional=True)
        self.intra_fc = nn.Linear(hidden_size, hidden_size)
        self.intra_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size, bidirectional=False)
        self.inter_fc = nn.Linear(hidden_size, hidden_size)
        self.inter_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

    def forward(self, x):
        """x: (B, C, T, F)"""
        x = x.permute(0, 2, 3, 1)  # (B, T, F, C)
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        intra_x = self.intra_fc(self.intra_rnn(intra_x)[0])
        intra_x = self.intra_ln(intra_x.reshape(x.shape[0], -1, self.width, self.hidden_size))
        intra_out = x + intra_x

        x_inter = intra_out.permute(0, 2, 1, 3)  # (B, F, T, C)
        inter_x = x_inter.reshape(x_inter.shape[0] * x_inter.shape[1], x_inter.shape[2], x_inter.shape[3])
        inter_x = self.inter_fc(self.inter_rnn(inter_x)[0])
        inter_x = inter_x.reshape(x_inter.shape[0], self.width, -1, self.hidden_size).permute(0, 2, 1, 3)
        inter_out = intra_out + self.inter_ln(inter_x)

        return inter_out.permute(0, 3, 1, 2)  # (B, C, T, F)


class Encoder(nn.Module):
    def __init__(self, in_channels=18, hidden_channels=16):
        super().__init__()
        self.en_convs = nn.ModuleList(
            [
                ConvBlock(in_channels, hidden_channels, (1, 5), stride=(1, 2), padding=(0, 2)),
                ConvBlock(hidden_channels, hidden_channels, (1, 5), stride=(1, 2), padding=(0, 2), groups=2),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1)),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(2, 1)),
                GTConvBlock(hidden_channels, hidden_channels, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(5, 1)),
            ]
        )

    def forward(self, x):
        en_outs = []
        for conv in self.en_convs:
            x = conv(x)
            en_outs.append(x)
        return x, en_outs


class HalfDecoder(nn.Module):
    def __init__(self, in_channels=16, out_channels=4):
        super().__init__()
        self.final_conv = nn.Sequential(
            GTConvBlock(
                in_channels, in_channels, (3, 3), stride=(1, 1), padding=(2 * 1, 1), dilation=(1, 1), use_deconv=True
            ),
            ConvBlock(
                in_channels, out_channels, (1, 5), stride=(1, 2), padding=(0, 2), use_deconv=True, is_last=True
            ),
        )

    def forward(self, bottleneck_feat, en_outs):
        target_size = en_outs[0].shape[2:]  # (T, F_1)
        all_features = en_outs + [bottleneck_feat]
        upsampled = [
            F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            for feat in all_features
        ]
        fused_feat = torch.stack(upsampled, dim=0).sum(dim=0)
        return self.final_conv(fused_feat)


def complex_mul_ri(mask_ri: torch.Tensor, spec_ri: torch.Tensor) -> torch.Tensor:
    """Multiply two (B, 2, T, F) real/imag tensors."""
    real = spec_ri[:, 0] * mask_ri[:, 0] - spec_ri[:, 1] * mask_ri[:, 1]
    imag = spec_ri[:, 1] * mask_ri[:, 0] + spec_ri[:, 0] * mask_ri[:, 1]
    return torch.stack([real, imag], dim=1)


class GTCRN_Half_Binaural(nn.Module):
    def __init__(
        self,
        n_fft=512,
        hop_len=256,
        win_len=512,
        low_subband=65,
        high_subband=64,
        hidden_channels=16,
        mask_type="crm",
        use_spatial_cues=False,
        init_with_erb=True,
    ):
        super().__init__()
        assert mask_type in ("crm", "cross"), f"Unsupported mask_type: {mask_type}"
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.mask_type = mask_type
        self.use_spatial_cues = use_spatial_cues
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        in_feat_ch = 9 if use_spatial_cues else 6
        out_mask_ch = 4 if mask_type == "crm" else 8

        self.erb = LearnableFilterBank(low_subband, high_subband, nfft=n_fft, init_with_erb=init_with_erb)
        self.sfe = SFE(3, 1)

        self.encoder = Encoder(in_channels=in_feat_ch * 3, hidden_channels=hidden_channels)

        # Width after two stride-2 frequency downsamplings on (low_subband + high_subband)
        f_trans = low_subband + high_subband
        width = ((f_trans + 1) // 2 + 1) // 2  # 129 -> 65 -> 33
        self.dpgrnn1 = DPGRNN(hidden_channels, width, hidden_channels)
        self.dpgrnn2 = DPGRNN(hidden_channels, width, hidden_channels)

        self.decoder = HalfDecoder(in_channels=hidden_channels, out_channels=out_mask_ch)

    def _stft_ear(self, wav_1d: torch.Tensor):
        """wav_1d: (B, L) -> spec_ri (B, 2, T, F), real (B, T, F), imag (B, T, F), mag (B, T, F)"""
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
        real = spec_ri[..., 0].permute(0, 2, 1)  # (B, T, F)
        imag = spec_ri[..., 1].permute(0, 2, 1)  # (B, T, F)
        mag = torch.sqrt(real ** 2 + imag ** 2 + 1e-12)
        return spec_ri.permute(0, 3, 2, 1), real, imag, mag  # (B, 2, T, F)

    def _istft_ear(self, spec_btf: torch.Tensor, n_samples: int) -> torch.Tensor:
        """spec_btf: (B, 2, T, F) -> wav (B, L)"""
        spec_ft2 = spec_btf.permute(0, 3, 2, 1).contiguous()  # (B, F, T, 2)
        spec_c = torch.complex(spec_ft2[..., 0], spec_ft2[..., 1])
        out = torch.istft(
            spec_c,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            length=n_samples,
        )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 2, L) stereo noisy waveform
        returns: (B, 2, L) stereo enhanced waveform
        """
        assert x.ndim == 3 and x.shape[1] == 2, f"Expected (B, 2, L), got {tuple(x.shape)}"
        n_samples = x.shape[2]

        spec_l, real_l, imag_l, mag_l = self._stft_ear(x[:, 0])
        spec_r, real_r, imag_r, mag_r = self._stft_ear(x[:, 1])

        feats = [mag_l, real_l, imag_l, mag_r, real_r, imag_r]
        if self.use_spatial_cues:
            cpsd_r = real_l * real_r + imag_l * imag_r
            cpsd_i = imag_l * real_r - real_l * imag_r
            cpsd_mag = torch.sqrt(cpsd_r ** 2 + cpsd_i ** 2 + 1e-12)
            cos_ipd = cpsd_r / cpsd_mag
            sin_ipd = cpsd_i / cpsd_mag
            ild_norm = torch.tanh(torch.log((mag_l + 1e-6) / (mag_r + 1e-6)) / 5.0)
            feats.extend([cos_ipd, sin_ipd, ild_norm])

        feat = torch.stack(feats, dim=1)  # (B, C_in, T, 257)
        feat = self.erb.bm(feat)  # (B, C_in, T, 129)
        feat = self.sfe(feat)  # (B, C_in*3, T, 129)

        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn1(feat)
        feat = self.dpgrnn2(feat)

        m_feat = self.decoder(feat, en_outs)  # (B, out_ch, T, 129)
        m = self.erb.bs(m_feat)  # (B, out_ch, T, 257)

        if self.mask_type == "crm":
            enh_l = complex_mul_ri(m[:, 0:2], spec_l)
            enh_r = complex_mul_ri(m[:, 2:4], spec_r)
        else:
            # 2x2 complex cross-ear filtering
            enh_l = complex_mul_ri(m[:, 0:2], spec_l) + complex_mul_ri(m[:, 2:4], spec_r)
            enh_r = complex_mul_ri(m[:, 4:6], spec_l) + complex_mul_ri(m[:, 6:8], spec_r)

        out_l = self._istft_ear(enh_l, n_samples)
        out_r = self._istft_ear(enh_r, n_samples)
        return torch.stack([out_l, out_r], dim=1)


if __name__ == "__main__":
    for mt in ("crm", "cross"):
        for sc in (False, True):
            model = GTCRN_Half_Binaural(mask_type=mt, use_spatial_cues=sc).eval()
            params = sum(p.numel() for p in model.parameters())
            x = torch.randn(2, 2, 32000)
            y = model(x)
            assert y.shape == x.shape

            # Strict causality check
            a = torch.randn(1, 2, 16000)
            b = torch.randn(1, 2, 16000)
            c = torch.randn(1, 2, 16000)
            y1 = model(torch.cat([a, b], dim=2))
            y2 = model(torch.cat([a, c], dim=2))
            past_diff = (y1[:, :, : 16000 - 512] - y2[:, :, : 16000 - 512]).abs().max().item()
            future_diff = (y1[:, :, 16000:] - y2[:, :, 16000:]).abs().max().item()
            print(
                f"mask_type={mt:5s}, spatial_cues={str(sc):5s} | "
                f"params={params/1e3:6.2f}K | past_diff={past_diff:.2e}, future_diff={future_diff:.2e}"
            )
