## UNet 中的上采样与下采样

UNet 的编码器（下采样）逐步缩小特征图，解码器（上采样）逐步还原尺寸，二者通过 skip connection 连接。

### down_sample — 步长卷积

```python
def down_sample(dim, dim_out=None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, stride=2, padding=1)
```

用一个 **stride=2 的卷积**同时完成"提取特征"和"缩小尺寸"两件事：

```
输入:  (B, dim,     H,   W)
输出:  (B, dim_out, H/2, W/2)
```

kernel=4、stride=2、padding=1 的尺寸计算：

```
output = (input + 2×padding - kernel) / stride + 1
       = (H + 2 - 4) / 2 + 1
       = H / 2          ✓ 恰好减半
```

相比 MaxPooling，步长卷积的权重是**可学习的**，模型能自主决定"保留哪些空间信息"。

**举例：**

```
输入  (1, 64, 8, 8)
         ↓  kernel=4, stride=2, padding=1
输出  (1, 128, 4, 4)

尺寸：(8 + 2×1 - 4) / 2 + 1 = 4  ✓ 恰好减半
通道：64 → 128（由 dim_out 控制，通常翻倍）
```

---

### up_sample — 最近邻插值 + 卷积

```python
def up_sample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )
```

分两步完成上采样：

```
输入:  (B, dim,     H,   W)
  ↓ Upsample(nearest, ×2)   把每个像素复制到 2×2 的格子（无参数）
中间:  (B, dim,     2H,  2W)
  ↓ Conv2d(3×3)              卷积平滑并调整通道数（有参数）
输出:  (B, dim_out, 2H,  2W)
```

**举例 — 步骤1，最近邻插值（纯复制，无参数）：**

```
原始 2×2:          插值后 4×4:
┌───┬───┐          ┌───┬───┬───┬───┐
│ 1 │ 2 │          │ 1 │ 1 │ 2 │ 2 │
├───┼───┤   ×2     ├───┼───┼───┼───┤
│ 3 │ 4 │  ────→  │ 1 │ 1 │ 2 │ 2 │
└───┴───┘          ├───┼───┼───┼───┤
                   │ 3 │ 3 │ 4 │ 4 │
                   ├───┼───┼───┼───┤
                   │ 3 │ 3 │ 4 │ 4 │
                   └───┴───┴───┴───┘
```

**举例 — 步骤2，3×3 卷积（平滑 + 调整通道）：**

```
(1, 128, 4, 4)  →  (1, 64, 8, 8)
   通道减半            尺寸不变（padding=1 保持大小）
```

**为什么不用转置卷积（ConvTranspose2d）？**

转置卷积容易产生棋盘格伪影（checkerboard artifact）——由于 kernel 与 stride 不整除，某些位置被重叠计算的次数不同，导致输出有规律性的格纹。先插值再卷积可以完全避免这个问题。

```
转置卷积可能的输出（夸张示意）：        最近邻 + 卷积：
┌────┬────┬────┬────┐                ┌────┬────┬────┬────┐
│ 高 │ 低 │ 高 │ 低 │  ← 棋盘格      │    │    │    │    │
├────┼────┼────┼────┤                ├────┼────┼────┼────┤
│ 低 │ 高 │ 低 │ 高 │                │    均匀平滑    │    │
└────┴────┴────┴────┘                └────┴────┴────┴────┘
```

---

### 在 UNet 中的位置

```
init_conv
    ↓
down_sample × N   ← 编码器：32→16→8→4（特征图尺寸）
    ↓
  bottleneck
    ↓
up_sample × N     ← 解码器：4→8→16→32（还原尺寸）
    ↓
final_conv
```

每次下采样后通道数翻倍（dim_mults 控制），上采样后通道数减半，保持计算量大致平衡。

以 CIFAR-10（32×32，dim=64，dim_mults=(1,2,4,8)）为例：

| 阶段 | 特征图尺寸 | 通道数 |
|------|-----------|--------|
| init_conv 后 | 32×32 | 64 |
| down ×1 | 16×16 | 128 |
| down ×2 | 8×8 | 256 |
| down ×3 | 4×4 | 512 |
| bottleneck | 4×4 | 512 |
| up ×1 | 8×8 | 256 |
| up ×2 | 16×16 | 128 |
| up ×3 | 32×32 | 64 |
| final_conv 后 | 32×32 | 3（RGB）|

---

## WeightStandardizedConv2d — 权重标准化卷积

```python
class WeightStandardizedConv2d(nn.Conv2d):
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        w = self.weight
        mean = w.mean(dim=(1, 2, 3), keepdim=True)
        var  = w.var (dim=(1, 2, 3), keepdim=True, unbiased=False)
        w = (w - mean) * torch.rsqrt(var + eps)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
```

普通 Conv2d 的权重直接参与卷积，权重值域随训练自由变化。这里在每次前向传播时，先把权重**标准化成均值=0、方差=1**，再做卷积。

---

### 核心计算举例

假设一个卷积层有 2 个输出通道，每个滤波器展开后有 8 个值：

```
权重形状: (out_ch=2, in_ch=2, kH=2, kW=2)

滤波器0 原始值: [1, 2, 3, 4, 5, 6, 7, 8]
滤波器1 原始值: [9, 10, 11, 12, 13, 14, 15, 16]
```

**第1步：计算每个滤波器自己的均值（dim=1,2,3 即对 in_ch×kH×kW 求统计）**

```
滤波器0 均值 = mean([1,2,3,4,5,6,7,8]) = 4.50
滤波器1 均值 = mean([9,10,...,16])      = 12.50
```

**第2步：计算方差**

```
滤波器0 方差 = 5.25
滤波器1 方差 = 5.25
```

**第3步：标准化  `w = (w - mean) * rsqrt(var + eps)`**

```
滤波器0 标准化后: [-1.528, -1.091, -0.655, -0.218, 0.218, 0.655, 1.091, 1.528]
滤波器1 标准化后: [-1.528, -1.091, -0.655, -0.218, 0.218, 0.655, 1.091, 1.528]

验证：
  滤波器0 均值 = -0.000000  ✓（≈ 0）
  滤波器0 方差 =  0.999998  ✓（≈ 1）
```

---

### dim=(1,2,3) 的含义

权重张量形状是 `(out_ch, in_ch, kH, kW)`，对 `dim=(1,2,3)` 求均值意味着：

```
每个输出通道（滤波器）独立统计，把它负责的所有"感受野权重"视为一组
                                              ↑
                            in_ch × kH × kW 个数值 → 计算出 1 个均值/方差
```

`keepdim=True` 保持形状为 `(out_ch, 1, 1, 1)`，方便后续广播减法。

---

### 为什么和 GroupNorm 配合好

DDPM 的 Block 结构是：`WeightStandardizedConv2d → GroupNorm → SiLU`

| | 普通 Conv2d + GroupNorm | WeightStandardizedConv2d + GroupNorm |
|---|---|---|
| 训练初期 | 权重随机，某些滤波器值极大，GroupNorm 输入方差不稳定 | 权重始终均值=0、方差=1，GroupNorm 输入天然稳定 |
| 收敛速度 | 慢，需要更多步数稳定 | 快，梯度流动更顺畅 |

---

### eps 的作用

防止方差为 0 时除以 0（`rsqrt(0) = inf`）：

```
极端情况：某滤波器所有权重几乎相同（方差 ≈ 0）

  不加 eps：rsqrt(0.00000000)       = inf   ← 数值爆炸！
  加  eps：rsqrt(0.00000000 + 1e-5) = 316   ← 有界，安全

float16 下精度更低，所以 eps 从 1e-5 放大到 1e-3 留出更大余量。
```

---

## LayerNorm — 通道维度归一化

```python
class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var  = x.var (dim=1, keepdim=True, unbiased=False)
        mean = x.mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + eps) * self.g
```

对每个空间位置，把它的 C 个通道值归一化成均值=0、方差=1，再乘以可学习的缩放参数 `g`。

---

### 举例

输入特征图形状 `(1, 4, 2, 2)`，即 4 个通道、2×2 的空间：

```
通道0:  [[1,  2 ],      通道1:  [[5,  6 ],
         [3,  4 ]]               [7,  8 ]]

通道2:  [[9,  10],      通道3:  [[13, 14],
         [11, 12]]               [15, 16]]
```

**归一化的单位是"每个空间位置的所有通道值"（dim=1）：**

```
位置(0,0) 处 4 个通道的值: [1, 5, 9, 13]
  均值 = (1+5+9+13)/4     = 7.00
  方差 = var([1,5,9,13])  = 20.00

标准化: (x - 7) / √(20 + eps)
  通道0: (1 - 7) / √20 = -1.342
  通道1: (5 - 7) / √20 = -0.447
  通道2: (9 - 7) / √20 =  0.447
  通道3: (13- 7) / √20 =  1.342

验证: 均值 = 0.000000 ✓   方差 = 1.000000 ✓
```

每个空间位置都独立做一次这样的归一化，`mean/var` 的形状是 `(1, 1, 2, 2)`，通过广播对所有通道同时操作。

---

### 可学习参数 g

```python
self.g = nn.Parameter(torch.ones(1, dim, 1, 1))  # 初始全 1
```

归一化后强制均值=0、方差=1，但这可能太"死板"——模型有时需要某些通道的响应更强。`g` 给每个通道一个独立的缩放比例，训练中自动学习最合适的值：

```
最终输出 = 标准化结果 × g
初始: g=1，不改变标准化结果
训练后: g 可能变成 [0.5, 1.2, 0.8, 2.0]，让重要通道响应更大
```

---

### 与 PyTorch 原生 LayerNorm 的区别

| | PyTorch `nn.LayerNorm` | 这里的 `LayerNorm` |
|---|---|---|
| 归一化维度 | 最后 N 个维度（通常是特征维） | 仅 channel 维（dim=1） |
| 适用格式 | `(B, seq_len, dim)` NLP 格式 | `(B, C, H, W)` 图像格式 |
| 每组统计 | 每个 token 的所有特征 | 每个空间位置的所有通道 |

---

### 在 DDPM 中的两处使用

```python
# 1. LinearAttention 输出后（ddpm_torch.py:163）
self.to_out = nn.Sequential(
    nn.Conv2d(hidden, dim, 1),
    LayerNorm(dim),          # ← 归一化注意力输出，防止值域过大
)

# 2. PreNorm 中（ddpm_torch.py:128）
class PreNorm(nn.Module):
    def forward(self, x):
        return self.fn(self.norm(x))  # ← 先归一化再做注意力（Pre-LN 结构）
```

Pre-LN（先归一化）比 Post-LN（后归一化）训练更稳定，是 Transformer 类模型的现代标准做法。

---

## ResnetBlock — 时间条件残差块

```python
class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2),
        ) if exists(time_emb_dim) else None
        self.block1   = Block(dim,     dim_out, groups=groups)
        self.block2   = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb).unsqueeze(-1).unsqueeze(-1)
            scale_shift = time_emb.chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)
```

在普通 ResNet 块基础上，注入时间步信息，让每一层卷积都"知道当前处于哪个噪声级别"。

---

### 整体数据流

```
输入 x: (2, 64, 16, 16)          time_emb: (2, 256)
                                      ↓ MLP: SiLU + Linear(256, 256)
                                   (2, 256)
                                      ↓ unsqueeze(-1).unsqueeze(-1)
                                   (2, 256, 1, 1)
                                      ↓ chunk(2, dim=1)
                              scale(2,128,1,1)  shift(2,128,1,1)
         ↓                               ↓
      block1: Conv+GroupNorm ──注入scale/shift──→ SiLU
         ↓
      block2: Conv+GroupNorm+SiLU
         ↓                    ↑
      h  +  res_conv(x) ──────┘  (残差连接)
         ↓
输出: (2, 128, 16, 16)
```

---

### 举例：时间信息如何注入

**MLP 把时间嵌入映射成 scale 和 shift：**

```
time_emb:  (2, 256)
  ↓ SiLU + Linear(256 → 256)
  (2, 256)  → 前128维是 scale，后128维是 shift
  ↓ unsqueeze × 2
  (2, 256, 1, 1)  ← 增加 H、W 维，方便与特征图广播
  ↓ chunk(2, dim=1)
  scale: (2, 128, 1, 1)   shift: (2, 128, 1, 1)

实际数值（batch 0 前4个通道）：
  scale = [0.08, 0.357, -0.196, 0.06]
  shift = [-0.166, 0.005, 0.387, 0.333]
```

**block1 内部注入：`h × (scale + 1) + shift`**

```
Conv+GroupNorm 后：h[0,0,0,0] = -0.9518

注入时间信息：
  h × (scale + 1) + shift
= -0.9518 × (0.08 + 1) + (-0.166)
= -0.9518 × 1.08 - 0.166
= -1.1941                           ← 被时间步调制过的特征
```

---

### 为什么是 scale+1 而不是直接 scale

```python
x = x * (scale + 1) + shift   # 不是 x * scale + shift
```

网络初始化时权重接近 0，所以 `scale ≈ 0`：

```
初始：h × (0 + 1) + 0 = h   ← 相当于恒等变换，特征完全保留
训练后：scale 学习到偏差量，在恒等变换基础上微调
```

直接用 `h × scale` 的话，初始 scale≈0 会让特征直接变成 0，破坏早期训练。

---

### res_conv 的作用

```python
self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()
```

残差连接要求 `h` 和 `x` 形状相同才能相加。当 `dim != dim_out` 时（通道数变了），用 **1×1 卷积**调整 `x` 的通道数：

```
dim=64, dim_out=128 时：
  h:          (2, 128, 16, 16)  ← block2 输出
  res_conv(x):(2, 128, 16, 16)  ← 1×1卷积把通道从64调到128
  输出 = h + res_conv(x)        ← 形状匹配，可以相加 ✓

dim=dim_out 时：
  res_conv = nn.Identity()，x 直接跳过，无额外参数
```

---

## SinusoidalPosEmb — 正弦时间步编码

```python
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half) * -emb)
        self.register_buffer('emb', emb)

    def forward(self, x):
        emb = x.unsqueeze(1) * self.emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)
```

把一个标量时间步 `t`（如 t=500）编码成一个 `dim` 维向量，让 UNet 知道"现在处于哪个噪声级别"。

---

### 为什么不直接把 t 作为输入

直接输入 `t=500` 是一个标量，网络很难从单个数字感知"t=499 和 t=501 很接近、t=1 和 t=999 很远"这种关系。正弦编码把 t 展开成多频率的波形向量，让网络能从多个角度感知时间位置。

---

### 举例（dim=8）

**`__init__`：预计算 4 个不同频率（一次性，固定不变）**

```
emb_scale = log(10000) / (half-1) = 9.2103 / 3 = 3.0701

freqs[0] = exp(-0 × 3.0701) = 1.00000  ← 高频，t 每增加1，角度变化 1.0 rad
freqs[1] = exp(-1 × 3.0701) = 0.04642  ← 中频
freqs[2] = exp(-2 × 3.0701) = 0.00215  ← 中频
freqs[3] = exp(-3 × 3.0701) = 0.00010  ← 低频，t 每增加1，角度变化 0.0001 rad
```

频率从 1 到 1/10000 指数衰减，覆盖从"极快变化"到"极慢变化"的全部尺度。

---

**`forward`：t × freqs 得到角度，再取 sin 和 cos**

```
t=0:
  角度 = [0×1.0,  0×0.046, 0×0.002, 0×0.0001] = [0,    0,    0,    0   ]
  sin  = [0,      0,       0,       0          ]
  cos  = [1,      1,       1,       1          ]
  向量 = [0, 0, 0, 0,  1, 1, 1, 1]

t=1:
  角度 = [1.0,   0.046,  0.002,  0.0001]
  sin  = [0.841, 0.046,  0.002,  0.0  ]
  cos  = [0.540, 0.999,  1.000,  1.0  ]
  向量 = [0.841, 0.046, 0.002, 0.0,  0.540, 0.999, 1.0, 1.0]

t=100:
  角度 = [100.0,  4.642,  0.215,  0.010]
  sin  = [-0.506, -0.997,  0.214,  0.010]
  cos  = [ 0.862, -0.071,  0.977,  1.000]
  向量 = [-0.506, -0.997, 0.214, 0.010,  0.862, -0.071, 0.977, 1.0]

t=999:
  向量 = [-0.026, 0.685, 0.836, 0.1,  1.0, -0.729, -0.549, 0.995]
```

每个时间步都得到一个**唯一的、有规律的**向量指纹。

---

### 高频 vs 低频维度的分工

```
维度0（高频 freq=1.0）：t 每变化 1，sin/cos 变化明显 → 区分相邻时间步
维度3（低频 freq=0.0001）：t 变化1000，角度才变化 0.1 rad → 区分远距离时间步

两者配合，t=100 和 t=101 能区分（靠高频），t=1 和 t=999 也能区分（靠低频）
```

关键性质：**任意两个不同时间步之间的 L2 距离完全相同（=0.96）**，模型看到任何 t 都有同等"感知难度"，训练更均衡。

---

### 数据流：t 如何流入 UNet 每一层

```
t（标量，如 500）
  ↓ SinusoidalPosEmb
(b, dim) 的正弦向量
  ↓ Linear → GELU → Linear（time_mlp）
(b, time_dim) 的时间特征
  ↓ 注入每个 ResnetBlock（通过 scale+shift）
每一层卷积都知道"现在是第几步"
```