# Baseline #1：从单耳语音增强（SEtrain）到双耳语音增强（BSEtrain）改造详解

> **适用读者**：本文档面向刚接触双耳语音增强的读者与论文评审/协作者，从零讲清楚如何把原有单耳超轻量语音增强项目 [SEtrain](https://github.com/Wangxuelong666/speech-enhancement-train)（`GTCRN_Half`）系统性改造为当前已完成全量 5,000 条独立测试的双耳基线 **Baseline #1（`GTCRN_Half_Binaural-CRM`）**，覆盖声学动机、数据构造、模型结构、损失函数、评估体系、工程续传与全量实测结果。

---

## 1. 为什么要专门做“双耳”？单耳模型直接处理左右耳行不行？

### 1.1 人耳双耳听觉的物理基础（Duplex 理论）
当目标说话人在空间中某个方位（例如右前方 40°）讲话、周围存在扩散环境噪声时，声音到达左右耳会产生两类关键**双耳空间线索（Binaural Spatial Cues）**：
1. **双耳时间差 / 相位差（ITD / IPD）**：声音先到达靠近声源的一侧耳朵，在 **低频（0–2 kHz）** 表现为稳定的相位差，是人耳判断低频声源方向的主要依据。
2. **双耳声级差（ILD）**：头部的遮挡（头影效应）使高频声波在远侧耳显著衰减，在 **高频（2–8 kHz）** 表现为明显的能量差（dB），是人耳判断高频声源方向的主要依据。

### 1.2 直接用单耳模型分别增强左右耳的两大硬伤
如果把立体声录音拆成左耳、右耳两条单声道，分别喂给原来的单耳模型 `GTCRN_Half`：
- **硬伤 1（浪费空间线索）**：模型每次只能“闭着一只眼”看单侧频谱，无法对比左右耳的 IPD/ILD 来区分“来自固定方向的目标人声”和“四面八方来的扩散噪声”，低信噪比下降噪上限明显受限。
- **硬伤 2（破坏声像与方向感）**：左右耳各自独立预测不同的复数掩码，输出语音的左右耳相位差（IPD）和声级差（ILD）会被严重扭曲，戴上耳机后会出现“说话人位置漂移、声像发散/塌陷到头中”的问题，这对助听器、AR/VR 耳机、空间音频通话是不可接受的。

因此，**不能只换双耳数据集**，必须对 **数据管道、模型结构、损失函数、评估体系** 进行协同改造。

---

## 2. 改造全景总览：`SEtrain`（单耳）vs `BSEtrain`（双耳 Baseline #1）

```mermaid
flowchart LR
    subgraph Mono["原单耳系统 (SEtrain)"]
        M1["单声道带噪语音<br/>(B, L)"] --> M2["STFT + 3通道特征<br/>mag/real/imag"]
        M2 --> M3["LearnableFilterBank(65,64)<br/>+ SFE + Encoder(9->16)"]
        M3 --> M4["2×DPGRNN + HalfDecoder<br/>输出2通道单耳CRM"]
        M4 --> M5["HybridLoss<br/>压缩谱 + SI-SNR"]
        M5 --> M6["单耳评估<br/>PESQ"]
    end

    subgraph Bin["双耳 Baseline #1 (BSEtrain)"]
        B1["双声道带噪语音<br/>(B, 2, L)"] --> B2["左右耳STFT + 6通道拼接<br/>L(mag/r/i) + R(mag/r/i)"]
        B2 --> B3["共享 LearnableFilterBank(65,64)<br/>+ SFE + Encoder(18->16)"]
        B3 --> B4["2×DPGRNN + HalfDecoder<br/>输出4通道双耳CRM (M_L, M_R)"]
        B4 --> B5["BinauralHybridLoss<br/>双耳压缩谱 + 联合SNR<br/>+ 语音掩码ILD + 余弦IPD"]
        B5 --> B6["双耳五维评估<br/>PESQ/STOI/SNR + ΔILD/ΔIPD"]
    end

    Mono ==>|"保留轻量因果骨干<br/>升级空间联合建模"| Bin
```

| 维度 | 原单耳项目（`SEtrain`） | 双耳 Baseline #1（`BSEtrain`） | 核心改动意图 |
|---|---|---|---|
| **任务定义** | 单通道去噪（1入1出） | 单目标语音（19方位）+ 扩散噪声（2入2出，无DOA输入） | 真实双耳盲增强场景 |
| **输入/输出张量** | `(B, L)` → `(B, L)` | `(B, 2, L)` → `(B, 2, L)`（通道0=左耳，通道1=右耳） | 左右耳联合输入、同步输出 |
| **输入特征通道** | 3 通道（经 SFE 变 9） | 6 通道（经 SFE 变 18） | 同时向编码器暴露左右耳幅度与实虚部（隐含 ILD/IPD） |
| **输出掩码通道** | 2 通道（单耳 CRM） | 4 通道（左耳 CRM + 右耳 CRM） | 联合预测双耳复数掩码 |
| **参数量与因果性** | ~43K，严格因果 | **44.12K**（仅增 ~1K），严格因果（`past_diff=0`） | 保持超轻量与实时流式部署能力 |
| **损失函数** | 压缩 RI/Mag + SI-SNR + PESQ/ReLU | 双耳压缩 RI/Mag + **联合保尺度 SNR** + **语音掩码 ILD** + **周期连续余弦 IPD** | 防止左右耳增益漂移，显式保护双耳空间线索 |
| **评估与选模** | 单耳 PESQ | 双耳平均 PESQ / STOI / Joint SNR + **$\Delta$ILD (dB)** + **$\Delta$IPD (rad)** | 兼顾语音质量与空间定位保真 |

---

## 3. 数据层改造：如何合成物理正确的双耳数据集

### 3.1 原始素材与严格互斥划分（全量 `full_v1`：40,000 / 5,000 / 5,000）
单耳常用的 VoiceBank-DEMAND / DNS3 都是单声道录音。双耳实验严格按照协议，由三类公开资源在 16 kHz / 2.0 秒（32,000 采样点）下合成（实现见 `prepare_datasets/download_binaural_subset.py` 与 `prepare_datasets/gen_binaural_dataset.py`）：

| 素材 | 公开来源 | 训练集（40,000） | 验证集（5,000） | 测试集（5,000） |
|---|---|---|---|---|
| **干净语音** | VCTK 0.92 `mic2` | 88 位说话人 | 10 位说话人（互斥） | 10 位说话人（互斥） |
| **实测 HRIR** | HUTUBS 水平面 `.sofa`（排除重复个体 88 & 96） | 74 个体 | 10 个体（互斥） | 10 个体（互斥） |
| **环境噪声** | SPIB NOISE-ROM-0（原 19,980 Hz，235 秒） | `white, pink, factory1, babble` `[0, 78)s` | 同左 4 类 `[78, 156)s` | 以上 4 类 + **未见 `volvo`** `[156, 234)s` |
| **信噪比 SNR** | 左右耳联合功率计算 | 连续均匀 `[-7, 16]` dB | 连续均匀 `[-7, 16]` dB | 8 档 `-6, -3, 0, 3, 6, 9, 12, 15` dB（每档 625 条） |

### 3.2 四条必须守住的双耳合成物理铁律
1. **干净双耳参考**：从 `-90°` 到 `+90°`（步长 `10°`，共 19 个水平目标方位）随机采样一个方位，用该方位的实测左右耳 HRIR（由 44.1 kHz 多相重采样至 16 kHz）分别与单声道干净语音卷积，得到 $(s_L, s_R)$。
2. **36 方向扩散噪声**：为了模拟真实的各向同性扩散噪声场，从对应集合的噪声段中随机切取 **36 段互不相关的 2 秒噪声**，分别与水平面 36 个方位（`0°..350°` 步长 `10°`）的 HRIR 卷积并叠加（代码中使用 `rfft` + `einsum` 向量化实现，与时域 36 次线性卷积数学等价但快 20 倍），得到 $(n_L, n_R)$。
3. **原始噪声“先切分、再重采样”**：SPIB 原始噪声为 19,980 Hz，必须先按原始时间 `[0,78) / [78,156) / [156,234)` 秒切开，再分别重采样到 16 kHz，防止重采样滤波器跨越划分边界造成数据泄露。
4. **联合功率控 SNR + 左右耳共同 Peak 缩放**：
   - SNR 必须用左右耳**联合功率**计算：$P_s = \frac{1}{2N}\sum(s_L^2 + s_R^2)$，$P_n = \frac{1}{2N}\sum(n_L^2 + n_R^2)$；
   - 混合后，对 `noisy` 和 `clean` 的**左右两耳乘以同一个标量**（将最大峰值统一缩放到 `0.9`），**绝对禁止左右耳分别归一化**，否则原始 ILD 会被彻底摧毁。

### 3.3 DataLoader 改造（`dataloader.py`）
- 原 `SEtrain/dataloader.py` 按 1D `(T,)` 读取和 padding。
- 新 `BSEtrain/dataloader.py` 的 `BinauralDataset`：
  - 按文件名严格校验 `noisy_dir/xxx.wav` 与 `clean_dir/xxx.wav` 一一配对，并断言 `channels == 2, sr == 16000`；
  - 读取 `(T, 2)` 后沿时间轴裁剪/零填充，转置为连续张量 `(2, T)` 返回，batch 拼装后即为 `(B, 2, L)`；
  - 保留 `sample_data_per_epoch`（全量 40,000 条中每 epoch 随机采样 10,000 条训练），避免单 epoch 过长。

---

## 4. 模型层改造：`GTCRN_Half` → `GTCRN_Half_Binaural`

完整代码见 `models/gtcrn_half_binaural.py`。改造策略是**“最大化保留原单耳模型的高效轻量设计，最小化引入参数，同时天然契合双耳心理声学规律”**。

### 4.1 数据流与张量维度逐层对照（以 `L = 32000`、2 秒音频为例）

```mermaid
flowchart TD
    X["带噪双耳波形 x: (B, 2, 32000)"] --> STFT["左右耳分别做 STFT (n_fft=512, hop=256)<br/>X_L, X_R: 各 (B, 2, T=126, F=257)"]
    STFT --> FEAT["6通道特征拼接<br/>[mag_L, real_L, imag_L, mag_R, real_R, imag_R]<br/>(B, 6, 126, 257)"]
    FEAT --> ERB1["LearnableFilterBank.bm (65低频直通 + 64高频压缩)<br/>(B, 6, 126, 129)"]
    ERB1 --> SFE["SFE (核宽3子带展开)<br/>(B, 18, 126, 129)"]
    SFE --> ENC["Encoder (2层下采样Conv + 3层因果膨胀GTConv)<br/>瓶颈特征 (B, 16, 126, 33) + 5层多尺度特征"]
    ENC --> DP["2 × DPGRNN (频域双向 + 时域单向因果GRU)<br/>(B, 16, 126, 33)"]
    DP --> DEC["HalfDecoder (全尺度上采样相加融合 + GTConv + Deconv)<br/>输出4通道掩码特征 (B, 4, 126, 129)"]
    DEC --> ERB2["LearnableFilterBank.bs (恢复至257频点)<br/>M = [M_L_r, M_L_i, M_R_r, M_R_i]: (B, 4, 126, 257)"]
    ERB2 --> MASK["双耳复数掩码相乘 (CRM)<br/>S_L = M_L ⊙ X_L,  S_R = M_R ⊙ X_R"]
    STFT -.-> MASK
    MASK --> ISTFT["左右耳分别 iSTFT 并堆叠<br/>增强双耳波形 y: (B, 2, 32000)"]
```

### 4.2 为什么 `LearnableFilterBank(65, 64)` 与双耳任务高度契合？
原单耳模型的亮点模块 `LearnableFilterBank(low_subband=65, high_subband=64)` 在 `16 kHz / n_fft=512` 下：
- **前 65 个频点（0–2000 Hz）完全无损直通** —— 正好覆盖人耳双耳听觉依赖 **IPD/ITD 精细相位差** 的低频区；
- **高 192 个频点（2000–8000 Hz）自适应压缩为 64 个子带** —— 正好对应人耳主要依赖 **ILD 幅度包络差** 的高频区。

因此该模块**无需改写内部结构**，直接沿频率维共享作用于双耳所有通道，既有清晰的声学物理动机，又将计算量压到极低。

### 4.3 具体代码改动清单（共 4 处）
1. **STFT 与特征构造**：对 `x[:, 0]`（左耳）和 `x[:, 1]`（右耳）分别做 STFT，将两耳的 `[mag, real, imag]` 沿通道维拼接为 `(B, 6, T, 257)`（注：模型同时预留了 `use_spatial_cues=True` 开关，可追加 `[cos(IPD), sin(IPD), tanh(ILD/5)]` 变为 9 通道，供实验 #2 消融使用）。
2. **`Encoder` 首层输入通道**：由单耳 `ConvBlock(3 * 3, 16, ...)` 改为 `ConvBlock(6 * 3, 16, ...)`（9 → 18 通道）。
3. **`HalfDecoder` 输出通道**：由单耳 `out_channels=2` 改为 `out_channels=4`（左耳复数掩码实虚部 2 通道 + 右耳 2 通道；同时预留 `mask_type='cross'` 输出 8 通道实现 2×2 跨耳复数波束成形，供实验 #2 使用）。
4. **双耳复数掩码与 iSTFT**：分别对左右耳施加复数乘法 `enh_l = M_L * X_L`、`enh_r = M_R * X_R`，各自 `torch.istft(..., length=n_samples)` 后 `torch.stack([out_l, out_r], dim=1)` 输出 `(B, 2, L)`。

经严格因果性校验（改变 $t \ge 1.0\text{s}$ 后的未来输入，检查 $t < 1.0\text{s} - 512\text{ samples}$ 的输出变化），**4 种配置均满足 `past_diff = 0.00e+00`**，Baseline #1 参数量仅 **44.12K**。

---

## 5. 损失函数改造：兼顾语音降噪与空间线索保真

完整代码见 `loss_factory.py`（`BinauralHybridLoss`）。

### 5.1 为什么不能直接沿用单耳 Loss，也不能直接照搬 BCCTN Loss？
- **原单耳 `HybridLoss` 的问题**：
  1. 仅支持 2D 单声道输入，缺少任何双耳空间约束；
  2. 原来的 **SI-SNR** 允许模型对预测波形做任意整体缩放——在双耳中若左右耳分别算 SI-SNR，模型可以随意改变左/右耳整体增益比，直接毁掉 ILD。
- **调研的 `BCCTN/DCNN/loss.py` 的参考价值与工程坑点**：
  - **值得借鉴**：用**保尺度的 SNR** 替代 SI-SNR；用 20 dB 语音活跃区 `speechMask` 只在有语音的时频点约束 ILD 和 IPD，避免静音/纯噪声帧干扰梯度。
  - **必须修复的坑**：① 原 BCCTN `speechMask` 里直接 `log10(abs)` 未加 `eps`，静音帧会出 `-inf/NaN`，且分母 `mask.sum()` 无下界保护；② 原 BCCTN `ipd_loss_rads` 直接写 `|target_ipd - output_ipd|`，存在 $\pm\pi$ **相位卷绕跳变**（例如真实 IPD 为 `+3.10 rad`、预测为 `-3.10 rad`，物理只差 `0.08 rad`，直接相减却算出 `6.20 rad` 的错误大梯度）；③ 缺少 `GTCRN_Half` 最依赖的压缩复数谱/幅度损失。

### 5.2 Baseline #1 最终采用的 `BinauralHybridLoss`

$$\mathcal{L} = \lambda_{\text{ri}}\,\mathcal{L}_{\text{RI}}^{(c=0.3)} + \lambda_{\text{mag}}\,\mathcal{L}_{\text{Mag}}^{(c=0.3)} + \lambda_{\text{snr}}\,\mathcal{L}_{\text{SNR}}^{\text{joint}} + \lambda_{\text{ild}}\,\mathcal{L}_{\text{ILD}}^{\text{mask}} + \lambda_{\text{ipd}}\,\mathcal{L}_{\text{IPD}}^{\text{cos}}$$

各损失项作用与 Baseline #1 默认权重：
1. **双耳压缩复数谱 + 压缩幅度损失（`c=0.3`，$\lambda_{\text{ri}}=30, \lambda_{\text{mag}}=70$）**：对左右耳分别计算后取均值，保证模型高效去噪、频谱恢复平滑且训练高度稳定。
2. **双耳联合保尺度 SNR 损失（$\lambda_{\text{snr}}=0.2$）**：把左右耳拼成一条联合向量计算保尺度 SNR（不引入尺度不变缩放），既提升时域波形保真度又锁住左右耳相对能量尺度。
3. **数值安全的语音掩码 ILD 损失（$\lambda_{\text{ild}}=0.2$）**：在干净双耳各自距频点峰值能量 20 dB 以内的共同语音活跃区域 $M(f,t)$ 上，惩罚声级差绝对误差（所有 `log10` 与分母均加安全下界防 `NaN`）：
   $$\mathcal{L}_{\text{ILD}} = \frac{\sum_{f,t} M(f,t)\left|\text{ILD}_{\text{true}}(f,t) - \text{ILD}_{\text{pred}}(f,t)\right|}{\max(\sum M, 1)}$$
4. **周期连续的余弦 IPD 损失（$\lambda_{\text{ipd}}=2.0$）**：直接通过归一化互谱单位相量 $u = \frac{S_L S_R^*}{|S_L S_R^*| + \varepsilon}$ 计算 $\cos(\Delta\text{IPD}) = \text{Re}(u_{\text{true}} \cdot u_{\text{pred}}^*)$，优化 $1 - \cos(\text{IPD}_{\text{true}} - \text{IPD}_{\text{pred}}) \in [0, 2]$，彻底消除 $\pm\pi$ 相位跳变与 `.angle()` 梯度不连续问题。

---

## 6. 训练、评估与工程体系改造

1. **双耳五维客观评估（`metrics.py`）**：
   - 语音质量与可懂度：**双耳平均 PESQ**、**双耳平均 STOI**、**联合 SNR (dB)**；
   - 空间线索保真度：**语音掩码 $\Delta$ILD (dB)**（越小越好）、**语音掩码卷绕安全 $\Delta$IPD (rad)**（范围 $[0, \pi]$，越小越好）。
2. **联合选模打分（`train.py`）**：验证集保存 `best_model.tar` 时不再只看单耳 PESQ，而是采用综合分数 $\text{Score} = \text{PESQ} - 0.05\,\Delta\text{ILD} - 0.2\,\Delta\text{IPD}$，防止选出“去噪高但空间感坍塌”的模型。
3. **防断电全链路断点续传**：
   - 下载（`aria2c` 16 线程 `.aria2` 续传）、合成（每样本确定性种子 + 原子写 `.tmp.wav` 跳过已合法样本）、训练（`auto_resume: true` + 每 epoch 原子写 `latest.tar` 含完整优化器/scheduler/RNG 状态）、推理评测（跳过已推理 wav + 16 核并行算指标）全 4 阶段均可断电无缝续跑。
4. **验证提速（`val_metric_interval: 5`）**：每个 epoch 照常算快速 GPU `val_loss` 并存 `latest.tar`，每 5 epoch 算一次耗时较长的 5,000 条 CPU PESQ，将 150-epoch 全量训练从 ~4.5 小时压缩至 **~1.5 小时**。

---

## 7. Baseline #1 全量实验结果与诊断分析

### 7.1 训练配置与收敛情况
- **数据**：`full_v1`（40,000 train，每 epoch 采样 10,000 / 5,000 val / 5,000 test）
- **硬件与超参**：单卡 RTX 4090（GPU 0，仅占 ~1.8 GB 显存），`batch_size=32`，`Adam`，`LinearWarmupCosineAnnealingLR`（`warmup=2000`，`decay_until=47000`，`1e-3 → 1e-5`），`150 epochs`。
- **收敛结论**：验证集在 `Epoch 124` 达到最佳点（`PESQ=2.222, STOI=0.895, SNR=13.48 dB, ΔILD=4.70 dB, ΔIPD=0.931 rad`），`Epoch 120–150` 期间 `val_loss` 稳定在 `5.642–5.662` 完全收敛且无过拟合（`train_loss=5.93` vs `val_loss=5.65`），**150 epochs 已充分足够**。

### 7.2 5,000 条独立测试集总体结果

| 指标 | Noisy 基线 | Baseline #1 (`GTCRN_Half_Binaural-CRM`) | 绝对改善 |
|---|---:|---:|---:|
| **PESQ** ↑ | `1.3665` | **`2.1643`** | **`+0.7978`** |
| **STOI** ↑ | `0.8103` | **`0.8770`** | **`+0.0667`** |
| **Joint SNR (dB)** ↑ | `4.5000` | **`11.7384`** | **`+7.2384 dB`** |
| **$\Delta$ILD (dB)** ↓ | `7.0779` | **`4.3259`** | **`-2.7520 dB`** |
| **$\Delta$IPD (rad)** ↓ | `0.8502` | **`0.8302`** | **`-0.0200 rad`** |

### 7.3 按噪声类型分层（每类 1,000 条）

| 噪声类型 | PESQ ↑ | STOI ↑ | Joint SNR (dB) ↑ | $\Delta$ILD (dB) ↓ | $\Delta$IPD (rad) ↓ |
|---|---:|---:|---:|---:|---:|
| `babble` | 1.9583 | 0.8242 | 11.48 | 4.66 | 0.882 |
| `factory1` | 1.9766 | 0.8434 | 12.42 | 5.23 | 1.045 |
| `pink` | 2.1850 | 0.8646 | 13.42 | 5.13 | 1.047 |
| `white` | 2.5983 | 0.9117 | 16.01 | 4.89 | 0.993 |
| **`volvo`（训练未见）** | **2.1037** | **0.9410** | **5.36** | **1.73** | **0.184** |

### 7.4 按输入 SNR 分层（每档 625 条）

| 输入 SNR | PESQ ↑ | STOI ↑ | 输出 Joint SNR ↑ | $\Delta$ILD (dB) ↓ | $\Delta$IPD (rad) ↓ |
|---:|---:|---:|---:|---:|---:|
| `-6 dB` | 1.3679 | 0.7564 | 4.25 dB | 5.24 | 1.099 |
| `-3 dB` | 1.5477 | 0.8094 | 6.63 dB | 5.09 | 1.050 |
| `0 dB` | 1.7160 | 0.8491 | 8.43 dB | 4.79 | 0.968 |
| `3 dB` | 1.9685 | 0.8823 | 10.20 dB | 4.46 | 0.860 |
| `6 dB` | 2.2581 | 0.9048 | 12.66 dB | 4.16 | 0.783 |
| `9 dB` | 2.5275 | 0.9280 | 15.02 dB | 3.95 | 0.711 |
| `12 dB` | 2.8190 | 0.9355 | 17.11 dB | 3.62 | 0.622 |
| `15 dB` | 3.1098 | 0.9503 | 19.61 dB | 3.30 | 0.550 |

---

## 8. 问题诊断与实验 #2 设计动机

Baseline #1 证明了超轻量 44K 参数 `GTCRN_Half` 架构在双耳全量任务上具备极强的去噪和 ILD 恢复能力，但从分层数据也能清晰看到当前基线的**核心瓶颈**：
- **$\Delta$IPD 改善幅度偏小**（整体仅从 `0.850` 降至 `0.830 rad`，中高频宽带噪声 `factory1 / pink / white` 上仍约 `1.0 rad`）。
- **根因分析**：
  1. Baseline #1 输入端只拼了左右耳原始 STFT，需要小网络（16 通道）自己从实虚部隐式拟合双耳相位差；
  2. 输出端采用左右耳各自独立的 4 通道 CRM（$\hat{S}_L = M_L X_L, \hat{S}_R = M_R X_R$），无法做真正的跨耳线性空域滤波（波束成形）；
  3. $\lambda_{\text{ipd}} = 2.0$ 相对压缩谱损失权重偏温和。

因此，**实验 #2（`cfg_train_exp2_cross_sc.yaml`）** 在严格保持数据、划分、训练步数与超参一致的前提下，针对性引入三项升级（参数量仅从 `44.12K` 微增至 `45.17K`，仍保持严格因果）：
1. **`mask_type: cross`（8 通道 2×2 复数跨耳滤波）**：$\hat{S}_L = W_{LL}X_L + W_{LR}X_R$、$\hat{S}_R = W_{RL}X_L + W_{RR}X_R$，赋予网络端到端双耳复数波束成形能力；
2. **`use_spatial_cues: true`（显式空间线索输入）**：输入端显式拼接 $[\cos(\text{IPD}), \sin(\text{IPD}), \tanh(\text{ILD}/5)]$（9 通道入），直接把双耳方向先验喂给轻量编码器；
3. **强化空间损失权重**：提高 $\lambda_{\text{ipd}}: 2.0 \to 5.0$、$\lambda_{\text{ild}}: 0.2 \to 0.3$，并启用 `val_metric_interval: 5` 将全量训练加速至约 1.5 小时。
