# DDPM-PyTorch


code reference:
1. PyTorch implement: https://github.com/lucidrains/denoising-diffusion-pytorch

一个分布可以通过不断地添加噪声变成另一个分布。放到图像生成任务里，就是来自训练集的图像可以通过不断添加噪声变成符合标准正态分布的图像。从这个角度出发，我们可以对VAE做以下修改：1）不再训练一个可学习的编码器，而是把编码过程固定成不断添加噪声的过程；2）不再把图像压缩成更短的向量，而是自始至终都对一个等大的图像做操作。解码器依然是一个可学习的神经网络，它的目的也同样是实现编码的逆操作。不过，既然现在编码过程变成了加噪，那么解码器就应该负责去噪。而对于神经网络来说，去噪任务学习起来会更加有效。因此，扩散模型既不会涉及GAN中复杂的对抗训练，又比VAE更强大一点。

---

## 为什么逐步加噪可以把图像变成纯噪声——理论推导

### 1. 单步加噪的定义

每一步的加噪过程定义为条件高斯分布：

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1-\beta_t}\, x_{t-1},\ \beta_t \mathbf{I}\right)$$

其中 $\beta_t \in (0,1)$ 是预先设定的噪声强度，$t = 1, 2, \ldots, T$。

#### 1.1 为什么每一步加噪定义为条件高斯分布

这里的“条件”来自马尔可夫链假设：第 $t$ 步的图像只依赖上一时刻 $x_{t-1}$，不需要直接依赖更早的 $x_0, x_1, \ldots, x_{t-2}$：

$$q(x_t \mid x_{t-1}, x_{t-2}, \ldots, x_0) = q(x_t \mid x_{t-1})$$

所以正向扩散过程可以写成：

$$x_0 \rightarrow x_1 \rightarrow x_2 \rightarrow \cdots \rightarrow x_T$$

每一步只做一件事：在上一时刻图像的基础上加入一点随机噪声。

之所以选“高斯分布”，主要有几个原因：

1. **符合加噪直觉**：高斯噪声是最常见的连续随机扰动，$\beta_t\mathbf{I}$ 表示每个像素/维度都加入独立、同尺度的噪声。
2. **数学上可解析**：高斯分布经过线性变换后仍然是高斯，独立高斯相加仍然是高斯。因此可以推导出 $q(x_t\mid x_0)$ 的闭合形式，不需要真的一步步采样到第 $t$ 步。
3. **最终方便生成**：反复加噪后，$x_T$ 会接近标准正态分布 $\mathcal{N}(0,\mathbf{I})$。生成时就可以从标准高斯噪声开始，再逐步反向去噪。
4. **反向过程更容易建模**：当每一步加的噪声很小，反向分布 $p_\theta(x_{t-1}\mid x_t)$ 也可以近似建模为高斯分布，神经网络主要负责预测均值或噪声。

均值写成 $\sqrt{1-\beta_t}\,x_{t-1}$，方差写成 $\beta_t\mathbf{I}$，还有一个很重要的稳定性含义：从边缘分布的尺度看，如果 $x_{t-1}$ 的方差大约是 $\mathbf{I}$，那么

$$\mathrm{Var}(x_t) \approx (1-\beta_t)\mathbf{I} + \beta_t\mathbf{I} = \mathbf{I}$$

也就是说，每一步既削弱一点原信号，又补上一点噪声，总体尺度不会突然爆炸或塌缩。

#### 1.2 重参数化采样为什么成立

用重参数化写成等价的采样公式：

$$x_t = \sqrt{1-\beta_t}\ x_{t-1} + \sqrt{\beta_t}\ \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \mathbf{I})$$

这是高斯采样的标准重参数化形式。一般地，如果

$$z \sim \mathcal{N}(\mu,\sigma^2\mathbf{I})$$

那么可以先采一个标准高斯噪声

$$\varepsilon \sim \mathcal{N}(0,\mathbf{I})$$

再通过线性变换得到：

$$z = \mu + \sigma \varepsilon$$

为什么这两个写法等价？因为高斯分布经过仿射变换后仍然是高斯。验证均值：

$$\mathbb{E}[z] = \mathbb{E}[\mu + \sigma\varepsilon] = \mu + \sigma\mathbb{E}[\varepsilon] = \mu$$

验证协方差：

$$\mathrm{Cov}(z) = \mathrm{Cov}(\mu + \sigma\varepsilon) = \sigma^2\mathrm{Cov}(\varepsilon) = \sigma^2\mathbf{I}$$

所以：

$$\mu + \sigma\varepsilon \sim \mathcal{N}(\mu,\sigma^2\mathbf{I})$$

回到 DDPM 的单步加噪分布：

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \underbrace{\sqrt{1-\beta_t}\,x_{t-1}}_{\mu_t},\ \underbrace{\beta_t\mathbf{I}}_{\sigma_t^2\mathbf{I}}\right)$$

因此：

$$\mu_t = \sqrt{1-\beta_t}\,x_{t-1}, \qquad \sigma_t = \sqrt{\beta_t}$$

代入 $z=\mu+\sigma\varepsilon$：

$$x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t,\qquad \varepsilon_t\sim\mathcal{N}(0,\mathbf{I})$$

注意这里乘的是 $\sqrt{\beta_t}$，因为 $\beta_t$ 是方差，采样时要乘标准差。

直觉：每步把上一步的图像**缩小一点**（乘以 $\sqrt{1-\beta_t} < 1$），再**叠加一点新噪声**。

---

### 2. 关键推导：从 x₀ 一步直达 xₜ

连续展开两步（令 $\alpha_t = 1 - \beta_t$）：

$$x_1 = \sqrt{\alpha_1}\ x_0 + \sqrt{1-\alpha_1}\ \varepsilon_1$$

$$x_2 = \sqrt{\alpha_2}\ x_1 + \sqrt{1-\alpha_2}\ \varepsilon_2
      = \sqrt{\alpha_1\alpha_2}\ x_0
        + \underbrace{\sqrt{\alpha_2(1-\alpha_1)}\ \varepsilon_1 + \sqrt{1-\alpha_2}\ \varepsilon_2}_{\text{两个独立高斯}}$$

利用**高斯分布的叠加性质**：两个独立高斯之和仍是高斯，且方差相加：

$$\text{方差} = \alpha_2(1-\alpha_1) + (1-\alpha_2) = 1 - \alpha_1\alpha_2$$

因此：

$$x_2 = \sqrt{\alpha_1\alpha_2}\ x_0 + \sqrt{1 - \alpha_1\alpha_2}\ \bar{\varepsilon}$$

以此类推，对任意 $t$ 步，令 $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$，得到**闭合公式**：

$$\boxed{q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar{\alpha}_t}\ x_0,\ (1-\bar{\alpha}_t)\mathbf{I}\right)}$$

采样等价于：

$$x_t = \sqrt{\bar{\alpha}_t}\ x_0 + \sqrt{1-\bar{\alpha}_t}\ \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0,\mathbf{I})$$

这就是代码中 `q_sample` 的实现：

```python
# ddpm_torch.py — q_sample
x_t = sqrt_alphas_cumprod[t] * x_start + sqrt_one_minus_alphas_cumprod[t] * noise
```

---

### 3. 为什么最终变成纯高斯噪声

当 $t \to T$ 时，$\beta_t$ 逐步增大，导致累积乘积趋近于零：

$$\bar{\alpha}_T = \prod_{t=1}^{T}(1-\beta_t) \approx 0$$

代入闭合公式：

$$x_T = \underbrace{\sqrt{\bar{\alpha}_T}}_{\approx\ 0}\ x_0 + \underbrace{\sqrt{1-\bar{\alpha}_T}}_{\approx\ 1}\ \varepsilon \approx \varepsilon \sim \mathcal{N}(0,\mathbf{I})$$

以 T=1000、余弦调度为例，实际数值为：

| 时间步 t | $\bar{\alpha}_t$ | 原图权重 | 噪声权重 |
|:---:|:---:|:---:|:---:|
| 1 | 0.9998 | 100% | 1.5% |
| 250 | 0.5214 | 72% | 69% |
| 500 | 0.0778 | 28% | 96% |
| 999 | 0.00004 | 0.6% | 100% |

---

### 4. 为什么要分 T 步而不是一步加完

一步加噪很简单，但**一步去噪极难**——模型需要从纯噪声直接"脑补"出图像。

分 T 步的核心优势：每步任务足够简单，模型只需在 $x_t$ 基础上预测并去除**一点点**噪声，同一个 UNet 通过时间步 $t$ 区分当前阶段，就能胜任所有 T 步。

---

### 5. 训练目标的推导

**目标**：训练逆向过程 $p_\theta(x_{t-1} \mid x_t)$ 来逐步去噪。

由于 $\log p_\theta(x_0)$ 难以直接最大化，转而最大化其变分下界（ELBO），化简后等价于最小化：

$$L = \sum_{t=2}^{T} D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t, x_0)\ \Big\|\ p_\theta(x_{t-1}\mid x_t)\right)$$

其中后验 $q(x_{t-1} \mid x_t, x_0)$ 有解析形式（均值为 $\tilde{\mu}_t$，方差为 $\tilde{\beta}_t$）：

$$\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t}\ x_0 + \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\ x_t$$

$$\tilde{\beta}_t = \frac{(1-\bar{\alpha}_{t-1})\,\beta_t}{1-\bar{\alpha}_t}$$

#### 5.1 KL 散度为什么会变成预测噪声的损失

这里的 KL 比较的是两个高斯分布：

$$q(x_{t-1}\mid x_t,x_0)=\mathcal{N}(\tilde{\mu}_t,\tilde{\beta}_t\mathbf{I})$$

$$p_\theta(x_{t-1}\mid x_t)=\mathcal{N}(\mu_\theta(x_t,t),\sigma_t^2\mathbf{I})$$

$q$ 是真实后验，也就是“标准答案”；$p_\theta$ 是模型预测的反向去噪分布，也就是“模型答案”。当两个分布都是高斯，并且方差被固定或不由模型主要学习时，KL 的核心惩罚项会变成两个均值之间的平方误差：

$$D_{\mathrm{KL}}(q\|p_\theta)=\text{常数}+\text{权重}\cdot\|\tilde{\mu}_t-\mu_\theta(x_t,t)\|^2$$

为什么会变成这个形式？因为两个高斯分布的 KL 散度有解析公式。设：

$$q=\mathcal{N}(\mu_q,\Sigma_q),\qquad p=\mathcal{N}(\mu_p,\Sigma_p)$$

那么：

$$D_{\mathrm{KL}}(q\|p)=\frac{1}{2}\left[
\log\frac{|\Sigma_p|}{|\Sigma_q|}
-d
+\mathrm{tr}(\Sigma_p^{-1}\Sigma_q)
+(\mu_p-\mu_q)^T\Sigma_p^{-1}(\mu_p-\mu_q)
\right]$$

前面三项：

$$\log\frac{|\Sigma_p|}{|\Sigma_q|},\qquad -d,\qquad \mathrm{tr}(\Sigma_p^{-1}\Sigma_q)$$

只和方差有关。在 DDPM 里通常把反向方差固定为已知值：

$$\Sigma_q=\tilde{\beta}_t\mathbf{I},\qquad \Sigma_p=\sigma_t^2\mathbf{I}$$

这些方差项不由神经网络预测，所以对模型参数 $\theta$ 来说都是常数。剩下唯一和模型有关的是均值项：

$$(\mu_p-\mu_q)^T\Sigma_p^{-1}(\mu_p-\mu_q)$$

由于 $\Sigma_p=\sigma_t^2\mathbf{I}$，所以：

$$\Sigma_p^{-1}=\frac{1}{\sigma_t^2}\mathbf{I}$$

于是均值项变成：

$$(\mu_p-\mu_q)^T\frac{1}{\sigma_t^2}\mathbf{I}(\mu_p-\mu_q)=\frac{1}{\sigma_t^2}\|\mu_p-\mu_q\|^2$$

再乘上 KL 公式外面的 $\frac{1}{2}$，得到：

$$D_{\mathrm{KL}}(q\|p)=\text{常数}+\frac{1}{2\sigma_t^2}\|\mu_p-\mu_q\|^2$$

对应到扩散模型：

$$\mu_q=\tilde{\mu}_t,\qquad \mu_p=\mu_\theta(x_t,t)$$

所以：

$$D_{\mathrm{KL}}(q\|p_\theta)=\text{常数}+\frac{1}{2\sigma_t^2}\|\tilde{\mu}_t-\mu_\theta(x_t,t)\|^2$$

这里的“常数”不是指它的数值永远不变，而是指它不依赖模型参数 $\theta$，训练时不会产生梯度；“权重”就是由方差决定的系数，比如这里的 $\frac{1}{2\sigma_t^2}$。

所以最小化 KL，本质上是在让模型预测的反向均值 $\mu_\theta(x_t,t)$ 接近真实后验均值 $\tilde{\mu}_t$。

接下来关键问题是：$\tilde{\mu}_t$ 里面有 $x_0$，而生成时模型并不知道 $x_0$。利用正向加噪的闭合公式：

$$x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon$$

可以反解出：

$$x_0=\frac{x_t-\sqrt{1-\bar{\alpha}_t}\,\varepsilon}{\sqrt{\bar{\alpha}_t}}$$

把这个 $x_0$ 代入真实后验均值 $\tilde{\mu}_t$，可以整理得到：

$$\tilde{\mu}_t=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon\right)$$

也就是说，真实后验均值其实可以由“真实噪声” $\varepsilon$ 表示。

模型均值也用同样的形式参数化，只是把真实噪声 $\varepsilon$ 换成模型预测噪声 $\varepsilon_\theta(x_t,t)$：

$$\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t,t)\right)$$

于是两者相减时，$x_t$ 项会抵消：

$$\tilde{\mu}_t-\mu_\theta(x_t,t)=\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar{\alpha}_t}}\left(\varepsilon_\theta(x_t,t)-\varepsilon\right)$$

因此：

$$\|\tilde{\mu}_t-\mu_\theta(x_t,t)\|^2=\text{权重}\cdot\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2$$

所以 KL 原本是在训练“模型均值接近真实后验均值”，但经过重参数化后，就等价于训练“模型预测噪声接近真实噪声”。原论文进一步去掉权重系数，得到**最终简化损失**：

$$\boxed{L_{\text{simple}} = \mathbb{E}_{t,\, x_0,\, \varepsilon}\!\left[\left\|\varepsilon - \varepsilon_\theta\!\left(\sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon,\ t\right)\right\|^2\right]}$$

对应代码：

```python
# ddpm_torch.py — p_losses
x    = q_sample(x_start, t, noise)   # 加噪得到 x_t
pred = model(x, t)                    # UNet 预测噪声 ε_θ
loss = |pred - noise|                 # L1 回归损失
```

推导脉络总结：

```
最大化 log p(x₀)
  ↓ 引入变分下界（ELBO）
最小化 KL(q后验 ‖ p模型)
  ↓ 两个高斯的KL有解析解
最小化 |真实均值 - 预测均值|²
  ↓ 代入重参数化 x₀ → 转化为预测噪声
最小化 |ε - ε_θ(x_t, t)|²   ←  最终训练目标
```

---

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
  ↓ Upsample(nearest, ×2)   把每个像素复制到 2×2 的格子
中间:  (B, dim,     2H,  2W)
  ↓ Conv2d(3×3)              卷积平滑并调整通道数
输出:  (B, dim_out, 2H,  2W)
```

**为什么不用转置卷积（ConvTranspose2d）？**

转置卷积容易产生棋盘格伪影（checkerboard artifact）——由于 kernel 与 stride 不整除，某些位置被重叠计算的次数不同，导致输出有规律性的格纹。先插值再卷积可以完全避免这个问题。

---

### 在 UNet 中的位置

```
init_conv
    ↓
down_sample × N   ← 编码器：16→8→4→2（特征图尺寸）
    ↓
  bottleneck
    ↓
up_sample × N     ← 解码器：2→4→8→16（还原尺寸）
    ↓
final_conv
```

每次下采样后通道数翻倍（dim_mults 控制），上采样后通道数减半，保持计算量大致平衡。
```
