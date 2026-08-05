# BERT-pytorch 项目说明

这份文档用于快速看懂当前仓库在做什么。更细的训练 pipeline 和代码逐段解释见
`PROJECT_PIPELINE.md`。

## 这个项目在做什么

这个仓库是一个用 PyTorch 实现的简化版 BERT 预训练项目。它不是一个已经封装好的
中文分类、问答或向量检索服务，而是用来从语料开始训练一个 BERT encoder，并同时学习
BERT 论文中的两个预训练任务：

- MLM, Masked Language Model：随机遮住部分 token，让模型预测原始 token。
- NSP, Next Sentence Prediction：判断第二句话是否是第一句话的下一句。

当前工作区已经包含：

- `data/corpus.small`：一个很小的中文分词示例语料。
- `data/vocab.small`：基于示例语料构建出来的词表。
- `output/bert.model.ep*`：每个 epoch 保存的 BERT encoder checkpoint。
- `output/bert.model.lm.ep*`：每个 epoch 保存的完整 BERTLM checkpoint，包含 MLM/NSP 预测头。
- `probe_mlm.py`：用于加载 `*.lm.ep*` checkpoint，查看 mask 预测和 NSP 概率。

## 数据从哪里来

训练语料要求每行是两句话，中间用 tab 分隔。每句话内部必须提前分词，词之间用空格分开：

```text
我 喜欢 自然 语言 处理	BERT 是 一个 语言 模型
今天 天气 很 好	我们 去 公园 散步
深度 学习 很 有趣	Transformer 使用 注意力 机制
```

项目内部只调用 `sentence.split()`，不会自动做中文分词。因此中文数据必须先经过分词工具处理。

## 一次训练会发生什么

整体流程是：

```text
原始语料
  -> bert-vocab 构建词表
  -> BERTDataset 动态构造 MLM/NSP 样本
  -> DataLoader 组 batch
  -> BERT encoder 编码序列
  -> BERTLM 同时输出 NSP 和 MLM 结果
  -> next_loss + mask_loss
  -> 反向传播并更新参数
  -> 每个 epoch 保存 checkpoint
```

每条训练样本会被整理成：

```text
bert_input      输入 token id: <sos> 句子1 <eos> 句子2 <eos>
bert_label      MLM 标签: 只有被选中的位置保留原词 id，其余位置为 0
segment_label   句子段标记: 句子1 为 1，句子2 为 2，padding 为 0
is_next         NSP 标签: 1 表示真实下一句，0 表示随机第二句
```

这里 `<sos>` 在代码中相当于 BERT 的 `[CLS]`，`<eos>` 相当于 `[SEP]`，`<mask>` 相当于
`[MASK]`。

## 核心代码位置

```text
bert_pytorch/__main__.py
```

命令行训练入口。`bert` 命令最终会调用这里的 `train()`，加载词表、创建数据集、构建模型并启动训练。

```text
bert_pytorch/dataset/vocab.py
```

构建和保存词表。词表会固定加入 `<pad>`、`<unk>`、`<eos>`、`<sos>`、`<mask>` 这些特殊 token。

```text
bert_pytorch/dataset/dataset.py
```

把每行语料动态变成 BERT 预训练样本。这里实现了随机 mask token 和随机替换第二句。

```text
bert_pytorch/model/bert.py
```

BERT encoder 主体：embedding 后接多层 `TransformerBlock`。

```text
bert_pytorch/model/language_model.py
```

把 BERT encoder 接上两个预测头：`NextSentencePrediction` 和 `MaskedLanguageModel`。

```text
bert_pytorch/trainer/pretrain.py
```

训练循环、loss 计算、优化器更新、checkpoint 保存。

```text
probe_mlm.py
```

加载训练好的完整语言模型 checkpoint，查看 `<mask>` 位置的 top-k 预测和 NSP 概率。

## 常用命令

安装本地包：

```bash
python -m pip install -e .
```

重新构建词表：

```bash
bert-vocab -c data/corpus.small -o data/vocab.small
```

训练一个小模型：

```bash
bert \
  -c data/corpus.small \
  -v data/vocab.small \
  -o output/bert.model \
  -hs 64 \
  -l 2 \
  -a 2 \
  -s 32 \
  -b 2 \
  -e 1 \
  -w 0
```

查看 mask 预测：

```bash
python probe_mlm.py \
  --vocab data/vocab.small \
  --model output/bert.model.lm.ep99 \
  --text "我 喜欢 <mask> 语言 处理" \
  --text2 "BERT 是 一个 语言 模型" \
  --seq-len 32 \
  --topk 5
```

## 当前仓库的状态怎么理解

`data/corpus.small` 只有 3 行示例数据，所以它更适合验证训练代码能否跑通，不适合期待真实的语言理解效果。

`output/` 里已经有 100 个 encoder checkpoint 和 100 个完整 BERTLM checkpoint，说明当前工作区曾经跑过
100 个 epoch。由于语料非常小，哪怕训练到 100 epoch，预测结果也可能只是记住少量样例或表现不稳定。

如果目标是学习代码，这个仓库已经足够小，适合顺着 `PROJECT_PIPELINE.md` 阅读。如果目标是训练一个可用模型，
下一步应该准备更大的分词语料，并根据数据量调整 `hidden`、`layers`、`attn_heads`、`seq_len`、`batch_size` 和
`epochs`。

## 需要注意的限制

- 这个实现偏教学和实验，缺少现代训练工程中的很多能力，例如 tokenizer、配置文件、断点续训、验证指标管理和日志系统。
- `test.py` 目前只是空的 unittest 骨架，没有实际测试。
- 代码使用 pickle 保存词表和整模型对象，跨 Python/PyTorch 版本加载时可能有兼容风险。
- 如果只想做下游任务，通常更建议使用 Hugging Face `transformers` 中已经预训练好的模型。
