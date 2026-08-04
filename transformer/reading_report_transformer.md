# 阅读报告：Attention Is All You Need

> Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin (Google Brain / Google Research)
> arXiv:1706.03762v7 · NIPS 2017

---

## 一、问题背景与动机

### RNN 的根本局限

2017年以前，序列转换任务（如机器翻译）的主流方案是**循环神经网络（RNN/LSTM/GRU）**，结合 encoder-decoder 结构和 attention 机制。

RNN 有一个无法回避的缺陷：**计算必须按时间步顺序进行**。

```
x₁ → h₁ → x₂ → h₂ → x₃ → h₃ → ... → xₙ → hₙ
```

- 生成 $h_t$ 必须等 $h_{t-1}$ 完成，**无法并行**
- 序列越长，学习远距离依赖越难（梯度消失/爆炸）
- 内存限制了批处理中的跨样本并行

虽然已有 Extended Neural GPU、ByteNet、ConvS2S 等用卷积替代循环的尝试，但卷积连接远距离位置需要 $O(\log n)$ 层，仍不理想。

### 核心洞察

**自注意力**（self-attention，又称 intra-attention）可以在 $O(1)$ 步内连接序列中任意两个位置，而且天然支持并行计算。

本文提出 **Transformer**：**完全抛弃循环和卷积**，仅用注意力机制构建编解码器。

---

## 二、模型架构

### 2.1 整体结构

Transformer 是标准的 encoder-decoder 结构：

```
输入序列 (x₁,...,xₙ)
    ↓
[Encoder × 6]   → 连续表示 z = (z₁,...,zₙ)
    ↓
[Decoder × 6]   → 自回归输出 (y₁,...,yₘ)
```

**Encoder 每层**：两个子层
1. Multi-Head Self-Attention
2. Position-wise Feed-Forward Network (FFN)

**Decoder 每层**：三个子层
1. Masked Multi-Head Self-Attention（防止看到未来位置）
2. Multi-Head Encoder-Decoder Attention（Q 来自解码器，K/V 来自编码器）
3. Position-wise FFN

每个子层都包裹残差连接 + Layer Norm：
$$\text{output} = \text{LayerNorm}(x + \text{Sublayer}(x))$$

所有子层及嵌入层的输出维度统一为 $d_{\text{model}} = 512$。

---

### 2.2 Scaled Dot-Product Attention（缩放点积注意力）

注意力的核心公式：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- $Q \in \mathbb{R}^{n \times d_k}$：查询矩阵（Query）
- $K \in \mathbb{R}^{m \times d_k}$：键矩阵（Key）
- $V \in \mathbb{R}^{m \times d_v}$：值矩阵（Value）

**为什么除以 $\sqrt{d_k}$？**

当 $d_k$ 较大时，$q \cdot k$ 的值会很大（方差为 $d_k$），推入 softmax 的饱和区，梯度趋近于零。除以 $\sqrt{d_k}$ 把方差压回 1，保持梯度流动。

```
具体例子（d_k = 64）：
  q·k 的方差 ≈ 64，标准差 ≈ 8
  除以 √64 = 8 后，方差压回 1
```

**实际应用例子：电商搜索如何找商品**

场景：用户在电商 App 里搜索：

```
夏天跑步穿的轻便鞋
```

系统里有 3 个候选商品：

| 商品 | 商品描述 |
|------|----------|
| A | 轻便透气跑鞋 |
| B | 真皮商务皮鞋 |
| C | 高帮篮球鞋 |

为了讲清公式，先假设模型只看 4 个特征：

| 维度 | 含义 |
|------|------|
| 第 1 维 | 是否适合跑步 |
| 第 2 维 | 是否轻便 |
| 第 3 维 | 是否透气、适合夏天 |
| 第 4 维 | 是否正式商务 |

用户搜索词形成一个查询向量 $Q$：

$$Q=[1,\ 1,\ 1,\ 0]$$

含义是：用户想要“跑步 + 轻便 + 透气”，不关心“商务正式”。

每个商品形成一个 key 向量 $K$：

$$K_A=[1,\ 1,\ 1,\ 0] \quad \text{轻便透气跑鞋}$$

$$K_B=[0,\ 0,\ 0,\ 1] \quad \text{真皮商务皮鞋}$$

$$K_C=[0.6,\ 0.3,\ 0.4,\ 0] \quad \text{高帮篮球鞋}$$

第一步，计算 $QK^T$，也就是“用户需求”和每个商品标签的匹配分数：

$$Q \cdot K_A = 1\times1 + 1\times1 + 1\times1 + 0\times0 = 3$$

$$Q \cdot K_B = 1\times0 + 1\times0 + 1\times0 + 0\times1 = 0$$

$$Q \cdot K_C = 1\times0.6 + 1\times0.3 + 1\times0.4 + 0\times0 = 1.3$$

所以：

$$QK^T=[3,\ 0,\ 1.3]$$

第二步，除以 $\sqrt{d_k}$。这里 $d_k=4$，所以除以 2：

$$\frac{QK^T}{\sqrt{d_k}}=[1.5,\ 0,\ 0.65]$$

第三步，做 softmax，把分数变成“注意力权重”：

$$\text{softmax}([1.5,\ 0,\ 0.65]) \approx [0.61,\ 0.14,\ 0.25]$$

这三个数的意思是：

| 商品 | 权重 | 解释 |
|------|------|------|
| A 轻便透气跑鞋 | 0.61 | 最符合用户需求，重点读取 |
| B 真皮商务皮鞋 | 0.14 | 相关性低，少量读取 |
| C 高帮篮球鞋 | 0.25 | 和“运动鞋”有点相关，但不如 A |

第四步，乘以 $V$。这里 $V$ 可以理解为商品真正携带的信息，例如价格、材质、销量、标题、图片特征等：

$$\text{Attention}(Q,K,V)=0.61V_A+0.14V_B+0.25V_C$$

这句话的实际含义是：模型最后得到的搜索结果表示，主要来自 A 商品的信息，也混入少量 C 的运动鞋信息，几乎不采用 B 的商务皮鞋信息。

所以这条公式在应用里不是抽象矩阵运算，而是在做：
1. $QK^T$：计算“用户需求”和“每个商品”的匹配度
2. 除以 $\sqrt{d_k}$：避免分数过大，让 softmax 不要过度极端
3. softmax：把匹配分数变成百分比权重
4. 乘以 $V$：按权重汇总商品信息，用于后续排序、推荐或生成答案

**与加法注意力（Bahdanau attention）的对比**：

| 方式 | 公式 | 速度 | 大 d_k 表现 |
|------|------|------|------------|
| 加法注意力 | FFN(q, k) | 慢 | 好（无饱和问题）|
| 缩放点积注意力 | q·k / √d_k | 快（矩阵乘法优化） | 好（有缩放）|

---

### 2.3 Multi-Head Attention（多头注意力）

**核心思想**：与其用 $d_{\text{model}}$ 维空间做一次注意力，不如把 Q/K/V **投影到 h 个不同的低维子空间**，分别做注意力，再拼接。

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W^O$$

$$\text{head}_i = \text{Attention}(QW_i^Q,\, KW_i^K,\, VW_i^V)$$

参数：
- $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$，$W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$，$W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$
- $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$

本文配置：$h=8$，$d_k = d_v = d_{\text{model}}/h = 64$

**直觉**：每个头专注于捕捉不同类型的依赖关系。实验可视化（见附录 Figure 3-5）确认了这一点：有的头关注句法关系，有的头关注指代消解，有的头捕捉长距离依赖。

**计算量**：总计算量与 $d_{\text{model}}$ 维的单头注意力相近，因为 $h \times d_k = d_{\text{model}}$。

**实际应用例子：多个头分别看商品的不同方面**

仍然看电商搜索：

```
夏天跑步穿的轻便鞋
```

如果只用一个注意力头，它只能给商品算出一套总权重，比如 A 商品 0.61、B 商品 0.14、C 商品 0.25。但真实推荐并不只看“整体像不像”，还要同时看多个方面：是否适合跑步、是否适合夏天、是否轻便、价格是否合适、品牌是否可靠等。

多头注意力可以理解成：让多个评审员同时看同一批商品，但每个人关注的角度不同。

| 注意力头 | 主要关注什么 | 可能更偏向的商品 |
|---------|--------------|------------------|
| head 1 | 跑步相关性 | 跑鞋 A |
| head 2 | 夏天透气性 | 透气跑鞋 A |
| head 3 | 运动场景 | 跑鞋 A、篮球鞋 C |
| head 4 | 轻便程度 | 跑鞋 A |
| head 5 | 正式/商务场景 | 皮鞋 B |

每个头都会独立算一遍：

$$\text{head}_i=\text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)$$

区别在于，不同头使用不同的投影矩阵 $W_i^Q,W_i^K,W_i^V$，所以它们看到的是不同角度的特征。例如：
- head 1 的投影空间更强调“跑步”
- head 2 的投影空间更强调“透气、夏天”
- head 5 的投影空间更强调“正式、商务”

最后把所有头的结果拼接起来：

$$\text{Concat}(\text{head}_1,\ldots,\text{head}_h)W^O$$

这样得到的商品表示就不只是“这个商品总体匹配多少”，而是综合了多个角度的判断：跑步是否匹配、夏天是否匹配、轻便是否匹配、商务属性是否应该降低排序等。也就是说，多头注意力不是重复算 8 次同一个分数，而是让模型从 8 个不同角度同时理解同一个搜索需求。

为什么计算量没有明显增加？因为原来一次在 $d_{\text{model}}=512$ 维里做注意力，现在变成 8 个头分别在 64 维里做注意力；总维度仍然是 $8 \times 64 = 512$。

---

### 2.4 三种注意力使用场景

| 场景 | Q 来源 | K/V 来源 | 作用 |
|------|--------|---------|------|
| 编码器自注意力 | 编码器上一层 | 编码器上一层 | 每个位置关注序列内所有其他位置 |
| 解码器自注意力（Masked）| 解码器上一层 | 解码器上一层（只看历史）| 保证自回归：生成 $y_i$ 时只能看到 $y_{<i}$ |
| 编码器-解码器注意力 | 解码器 | 编码器输出 | 解码器的每个位置可关注输入序列的所有位置 |

**Mask 实现**：在解码器自注意力中，将 softmax 输入中"未来位置"的值设为 $-\infty$，使其 softmax 后权重为 0。

---

### 2.5 Position-wise Feed-Forward Network（逐位置前馈网络）

每层的第二个子层：

$$\text{FFN}(x) = \max(0,\ xW_1 + b_1)W_2 + b_2$$

- 对序列中**每个位置独立**施加相同的两层全连接
- 内层维度 $d_{ff} = 2048$（输入/输出维度 512 的 4 倍）
- 等价于两个 kernel=1 的卷积，在各位置之间不混合信息
- 这里发生的是**非线性特征变换**，而注意力负责位置间的信息聚合

---

### 2.6 Positional Encoding（位置编码）

由于 Transformer 没有循环和卷积，天然对位置顺序无感知。解决方案：在输入嵌入上**叠加**位置编码。

$$PE_{(pos,\, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

$$PE_{(pos,\, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

**直觉**：不同维度对应不同"频率"的正弦波，形成几何级数：

```
维度 0   (最高频): 周期 ≈ 2π  ≈ 6.28
维度 64  (中频):   周期 ≈ 200π ≈ 628
维度 511 (最低频): 周期 ≈ 20000π ≈ 62832
```

每个位置的编码是独特的多频率信号，且对任意固定偏移 $k$，$PE_{pos+k}$ 可以表示为 $PE_{pos}$ 的线性变换（因为 $\sin(a+b)$ 可以由 $\sin a, \cos a$ 线性组合），所以模型可以轻松学习**相对位置**关系。

**与可学习位置嵌入的对比**：实验（Table 3 row E）表明两者效果几乎相同，但 sin/cos 版本可以外推到训练时未见过的序列长度。

---

### 2.7 与 DDPM 中 SinusoidalPosEmb 的联系

DDPM 里的时间步编码借鉴了同样的思路：

| | Transformer 位置编码 | DDPM 时间步编码 |
|---|---|---|
| 编码对象 | 序列位置 pos（整数） | 扩散时间步 t（整数）|
| 公式 | $\sin(pos / 10000^{2i/d})$ | $\sin(t / 10000^{2i/d})$ |
| 目的 | 让模型感知 token 在序列中的位置 | 让 UNet 感知当前噪声程度 |
| 注入方式 | 直接加到 token 嵌入 | 经 MLP 变换后注入 ResnetBlock（FiLM scale/shift）|

---

## 三、为什么用自注意力：与 RNN/CNN 的对比

论文 Section 4 从三个维度系统比较（Table 1）：

| 层类型 | 每层复杂度 | 顺序操作数 | 最大路径长度 |
|--------|-----------|-----------|------------|
| Self-Attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Self-Attention (restricted) | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n/r)$ |

- **顺序操作数 $O(1)$**：自注意力可以完全并行，训练速度大幅提升
- **最大路径长度 $O(1)$**：任意两个位置之间的信息传递只需一步，学习长距离依赖极为容易
- **复杂度**：当序列长度 $n < d$（实际 NLP 任务中通常满足）时，自注意力比循环更高效

**唯一劣势**：当 $n$ 很大时，$O(n^2)$ 的注意力矩阵可能成为瓶颈。论文提出限制注意力到大小为 $r$ 的局部窗口作为缓解方案。

---

## 四、训练细节

### 4.1 数据

- **EN-DE**：WMT 2014 英德数据集，约 450 万句对，37000 token BPE 词表
- **EN-FR**：WMT 2014 英法数据集，3600 万句对，32000 词片段（wordpiece）词表

### 4.2 硬件与速度

- 8 块 NVIDIA P100 GPU
- Base model：每步 0.4 秒，训练 10 万步（约 12 小时）
- Big model：每步 1.0 秒，训练 30 万步（约 3.5 天）

### 4.3 优化器：Warmup 学习率调度

Adam 优化器（$\beta_1=0.9, \beta_2=0.98, \epsilon=10^{-9}$），学习率按如下公式变化：

$$lrate = d_{\text{model}}^{-0.5} \cdot \min(step^{-0.5},\ step \cdot warmup\_steps^{-1.5})$$

```
  学习率
   |      /\
   |     /  \
   |    /    \__________ (step⁻⁰·⁵ 衰减)
   |   /
   |  / (线性增长)
   |_/_________________________ steps
         warmup_steps=4000
```

前 4000 步线性增大学习率（warmup），之后按步数的倒数平方根衰减。这种设计稳定了 Transformer 的早期训练。

### 4.4 正则化

1. **Residual Dropout**：在每个子层输出（加残差之前）施加 dropout，$P_{drop}=0.1$
2. **Attention Dropout**：对注意力权重施加 dropout（在原文代码中）
3. **Label Smoothing**：$\varepsilon_{ls}=0.1$，让模型对自己不那么确定，提高 BLEU 同时略降 perplexity

---

## 五、实验结果

### 5.1 机器翻译

| 模型 | EN-DE BLEU | EN-FR BLEU | 训练代价（FLOPs）|
|------|:----------:|:----------:|:---------------:|
| ByteNet | 23.75 | — | — |
| GNMT + RL (Ensemble) | 26.30 | 41.16 | $1.8 \times 10^{20}$ |
| ConvS2S Ensemble | 26.36 | **41.29** | $7.7 \times 10^{19}$ |
| **Transformer (base)** | **27.3** | 38.1 | $\mathbf{3.3 \times 10^{18}}$ |
| **Transformer (big)** | **28.4** | **41.8** | $2.3 \times 10^{19}$ |

关键结论：
- Transformer (big) 在 EN-DE 上以 **28.4 BLEU** 超越所有此前模型（包括集成模型）超过 2 BLEU
- 训练代价仅为最好集成模型的约 1/4
- Base model 单模型就超越所有此前发表的单模型和集成模型

### 5.2 模型变体消融（Table 3）

| 变体 | 改动 | EN-DE dev BLEU |
|------|------|:--------------:|
| base | — | 25.8 |
| (A) h=1（单头）| heads 减少 | 24.9 (-0.9) |
| (A) h=32（过多头）| heads 过多 | 25.4 (-0.4) |
| (B) $d_k$ 减小 | key 维度变小 | 25.1 (-0.7) |
| (C) 更大模型 $d_{\text{model}}=1024$ | 更多参数 | 26.0 (+0.2) |
| (D) dropout=0.0 | 去掉 dropout | 24.6 (-1.2) |
| (E) 可学习位置嵌入 | 替换 sin/cos | 25.7（≈相同）|

**发现**：h=8 是甜点，太少或太多都会下降；dropout 对防过拟合很重要；位置编码方式影响不大。

### 5.3 英语成分句法分析

在 WSJ Penn Treebank 上，4 层 Transformer（$d_{\text{model}}=1024$）：

| 模型 | 训练数据 | WSJ 23 F1 |
|------|----------|:---------:|
| Dyer et al. (RNN) | WSJ only | 91.7 |
| **Transformer (4 layers)** | **WSJ only** | **91.3** |
| McClosky et al. | semi-supervised | 92.1 |
| **Transformer (4 layers)** | **semi-supervised** | **92.7** |

Transformer 无需任何任务特定调整即可胜任结构预测任务，展示了强大的泛化能力。

---

## 六、注意力可视化

论文附录提供了三张可视化图，揭示多头注意力自发学习到的结构：

**Figure 3**：编码器第 5 层（共 6 层）的自注意力，聚焦单词 "making"，多个头捕捉到它与远距离的 "more difficult" 的依存关系（完成短语 "making...more difficult"）。

**Figure 4**：两个头（头 5 和头 6）明显在做**指代消解**（anaphora resolution）——"its" 强烈关注 "its application" 中的 "application" 和 "Law"，注意力极度集中。

**Figure 5**：同一层的绿色和红色两个头表现出完全不同的行为：绿色头呈现弥散分布（全局关注），红色头则有明确的局部对角线模式（关注附近词）。

**结论**：不同头确实学到了不同的语言学功能，无需人工设计。

---

## 七、核心贡献总结

1. **第一个纯注意力序列转换模型**：完全抛弃循环和卷积，仅用 self-attention 构建 encoder-decoder

2. **Scaled Dot-Product Attention**：$\frac{QK^T}{\sqrt{d_k}}V$，缩放因子解决大维度下的梯度饱和问题

3. **Multi-Head Attention**：$h$ 个并行注意力头，允许模型同时关注不同子空间的信息

4. **Sinusoidal Positional Encoding**：sin/cos 多频率编码，可外推到更长序列

5. **训练效率**：并行化带来的训练速度大幅提升，在更低计算代价下达到 SOTA

---

## 八、历史影响与后续发展

这篇 2017 年的论文是现代 AI 最重要的基石之一。它直接催生了：

| 后续工作 | 关键改进 |
|---------|---------|
| BERT (2018) | Transformer Encoder 做预训练，双向语言模型 |
| GPT 系列 | Transformer Decoder 做自回归语言模型 |
| T5 (2019) | 相对位置偏置替代绝对位置编码 |
| RoPE (2021) | 旋转位置编码，当前 LLM 主流方案 |
| Vision Transformer (ViT, 2020) | 把图像切成 patch 当 token，用 Transformer 处理图像 |
| **Stable Diffusion / DDPM** | UNet 内部的注意力层直接借用了 Multi-Head Attention |

我们的 DDPM 项目中，`LinearAttention` 和 `Attention` 类正是本文 Scaled Dot-Product Attention 的直接应用——只不过 Q/K/V 来自图像特征图而非 token 嵌入，且本项目的 `LinearAttention` 使用核近似把复杂度从 $O(n^2)$ 降到 $O(n)$，适合高分辨率特征图。

---

## 九、阅读延伸

- **Shaw et al. 2018**（本目录另一篇报告）：为 Transformer 加入相对位置编码，修正绝对位置编码的泛化局限
- **Ho et al. 2020 (DDPM)**：将 Transformer 的注意力思想引入图像生成，与 UNet 结合
- **RoPE**：将位置编码融入 Q/K 的旋转操作，成为当前 LLM 标准
