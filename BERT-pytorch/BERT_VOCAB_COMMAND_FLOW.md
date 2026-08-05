# `bert-vocab` 命令执行流程示例

本文档解释下面这条命令在当前代码中到底做了什么：

```bash
bert-vocab -c data/corpus.small -o data/vocab.small
```

它的作用是：读取 `data/corpus.small` 语料，统计 token 词频，构建 `WordVocab` 词表对象，然后用
pickle 保存到 `data/vocab.small`。

## 1. 命令从哪里进入代码

`bert-vocab` 不是系统自带命令，而是项目安装后注册出来的 console script。

入口定义在 `setup.py`：

```python
entry_points={
    'console_scripts': [
        'bert = bert_pytorch.__main__:train',
        'bert-vocab = bert_pytorch.dataset.vocab:build',
    ]
}
```

所以运行：

```bash
bert-vocab -c data/corpus.small -o data/vocab.small
```

等价于调用：

```python
bert_pytorch.dataset.vocab.build()
```

并把命令行参数交给这个函数解析。

## 2. 参数如何被解析

入口函数在 `bert_pytorch/dataset/vocab.py`：

```python
def build():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--corpus_path", required=True, type=str)
    parser.add_argument("-o", "--output_path", required=True, type=str)
    parser.add_argument("-s", "--vocab_size", type=int, default=None)
    parser.add_argument("-e", "--encoding", type=str, default="utf-8")
    parser.add_argument("-m", "--min_freq", type=int, default=1)
    args = parser.parse_args()
```

对这条命令来说，解析结果相当于：

```text
args.corpus_path = "data/corpus.small"
args.output_path = "data/vocab.small"
args.vocab_size = None
args.encoding = "utf-8"
args.min_freq = 1
```

也就是说：

- `-c data/corpus.small` 指定输入语料文件。
- `-o data/vocab.small` 指定输出词表文件。
- 没有传 `-s`，所以词表大小不限制。
- 没有传 `-e`，所以按 `utf-8` 读取。
- 没有传 `-m`，所以出现 1 次的 token 也会进入词表。

## 3. 打开语料并创建词表对象

参数解析完成后，`build()` 继续执行：

```python
with open(args.corpus_path, "r", encoding=args.encoding) as f:
    vocab = WordVocab(f, max_size=args.vocab_size, min_freq=args.min_freq)

print("VOCAB SIZE:", len(vocab))
vocab.save_vocab(args.output_path)
```

代入当前参数后，逻辑相当于：

```python
with open("data/corpus.small", "r", encoding="utf-8") as f:
    vocab = WordVocab(f, max_size=None, min_freq=1)

print("VOCAB SIZE:", len(vocab))
vocab.save_vocab("data/vocab.small")
```

这里的 `f` 是一个文件迭代器，`WordVocab` 会逐行读取它。

## 4. 示例语料如何被统计

当前 `data/corpus.small` 内容是：

```text
我 喜欢 自然 语言 处理	BERT 是 一个 语言 模型
今天 天气 很 好	我们 去 公园 散步
深度 学习 很 有趣	Transformer 使用 注意力 机制
```

`WordVocab.__init__()` 负责统计词频：

```python
counter = Counter()
for line in tqdm.tqdm(texts):
    if isinstance(line, list):
        words = line
    else:
        words = line.replace("\n", "").replace("\t", "").split()

    for word in words:
        counter[word] += 1
```

注意当前代码是：

```python
line.replace("\n", "").replace("\t", "").split()
```

它会直接删除 tab，而不是把 tab 替换成空格。因此第一行：

```text
我 喜欢 自然 语言 处理	BERT 是 一个 语言 模型
```

会先变成：

```text
我 喜欢 自然 语言 处理BERT 是 一个 语言 模型
```

再执行 `.split()`，得到：

```text
我
喜欢
自然
语言
处理BERT
是
一个
语言
模型
```

所以 `处理` 和 `BERT` 在当前词表构建代码里会被合并成 `处理BERT`。

同理：

```text
好	我们
```

会变成：

```text
好我们
```

```text
有趣	Transformer
```

会变成：

```text
有趣Transformer
```

这是当前代码的真实行为。如果期望两个句子之间仍然保留分隔，应该把 tab 替换成空格，或者先按 tab
拆成两句话后分别统计。

## 5. 特殊 token 如何加入

`WordVocab` 统计完词频后，会调用父类 `Vocab`：

```python
super().__init__(counter, max_size=max_size, min_freq=min_freq)
```

`Vocab` 固定定义了几个特殊 token 的 id：

```python
self.pad_index = 0
self.unk_index = 1
self.eos_index = 2
self.sos_index = 3
self.mask_index = 4
```

并把特殊 token 放在词表最前面：

```python
specials=["<pad>", "<unk>", "<eos>", "<sos>", "<mask>"]
```

因此词表开头固定是：

```text
0  <pad>
1  <unk>
2  <eos>
3  <sos>
4  <mask>
```

这些 token 后续会被训练数据使用：

- `<pad>`：padding。
- `<unk>`：未知词。
- `<eos>`：在本项目中相当于 `[SEP]`。
- `<sos>`：在本项目中相当于 `[CLS]`。
- `<mask>`：MLM 任务的 mask token。

## 6. 普通 token 如何排序

普通 token 的排序逻辑在 `TorchVocab.__init__()`：

```python
words_and_frequencies = sorted(counter.items(), key=lambda tup: tup[0])
words_and_frequencies.sort(key=lambda tup: tup[1], reverse=True)

for word, freq in words_and_frequencies:
    if freq < min_freq or len(self.itos) == max_size:
        break
    self.itos.append(word)
```

流程是：

1. 先按 token 字符串排序。
2. 再按词频从高到低排序。
3. 词频低于 `min_freq` 的 token 被丢弃。
4. 如果设置了 `vocab_size`，超过大小限制的 token 被丢弃。
5. 保留下来的 token 依次追加到 `itos`。

举一个简化例子。假设 `Counter` 里统计到了这些 token：

```python
counter = Counter({
    "语言": 2,
    "很": 2,
    "我": 1,
    "喜欢": 1,
    "自然": 1,
    "一个": 1,
})
```

第一步执行：

```python
words_and_frequencies = sorted(counter.items(), key=lambda tup: tup[0])
```

它只看 token 字符串，也就是 `tup[0]`。排序后大概是：

```python
[
    ("一个", 1),
    ("喜欢", 1),
    ("很", 2),
    ("我", 1),
    ("自然", 1),
    ("语言", 2),
]
```

第二步执行：

```python
words_and_frequencies.sort(key=lambda tup: tup[1], reverse=True)
```

它只看词频，也就是 `tup[1]`，并且从大到小排。Python 的 sort 是稳定排序，所以词频相同的 token
会保留第一步的字符串排序结果。排序后变成：

```python
[
    ("很", 2),
    ("语言", 2),
    ("一个", 1),
    ("喜欢", 1),
    ("我", 1),
    ("自然", 1),
]
```

接下来执行：

```python
for word, freq in words_and_frequencies:
    if freq < min_freq or len(self.itos) == max_size:
        break
    self.itos.append(word)
```

如果 `min_freq = 1` 且没有设置 `max_size`，这些 token 都会保留下来。因为特殊 token 已经先放进
`self.itos`：

```python
self.itos = ["<pad>", "<unk>", "<eos>", "<sos>", "<mask>"]
```

所以普通 token 会从 id 5 开始追加：

```python
self.itos = [
    "<pad>",   # 0
    "<unk>",   # 1
    "<eos>",   # 2
    "<sos>",   # 3
    "<mask>",  # 4
    "很",      # 5
    "语言",    # 6
    "一个",    # 7
    "喜欢",    # 8
    "我",      # 9
    "自然",    # 10
]
```

此时 token 的 id 就由它在 `itos` 里的位置决定。例如：

```python
vocab.itos[5]        # "很"
vocab.itos[6]        # "语言"
vocab.stoi["很"]     # 5
vocab.stoi["语言"]   # 6
```

如果把 `min_freq` 改成 2：

```bash
bert-vocab -c data/corpus.small -o data/vocab.small -m 2
```

那么词频为 1 的 token 会被丢弃，只保留词频至少为 2 的普通 token。以上简化例子里只会保留：

```text
很
语言
```

如果再设置词表大小，例如 `-s 1`：

```bash
bert-vocab -c data/corpus.small -o data/vocab.small -s 1
```

代码会最多保留 1 个普通 token，再加上固定的 5 个特殊 token。因此简化例子中最后只会得到：

```text
<pad> <unk> <eos> <sos> <mask> 很
```

`itos` 表示 index to string：

```python
vocab.itos[5]  # 根据 id 找 token
```

然后代码生成反向映射 `stoi`：

```python
self.stoi = {tok: i for i, tok in enumerate(self.itos)}
```

`stoi` 表示 string to index：

```python
vocab.stoi["语言"]  # 根据 token 找 id
```

## 7. 当前示例会生成什么词表

用当前 `data/corpus.small` 构建出的词表大小是 26。

实际 `itos` 内容是：

```text
0   <pad>
1   <unk>
2   <eos>
3   <sos>
4   <mask>
5   很
6   语言
7   一个
8   今天
9   使用
10  公园
11  去
12  喜欢
13  处理BERT
14  天气
15  好我们
16  学习
17  我
18  散步
19  是
20  有趣Transformer
21  机制
22  模型
23  注意力
24  深度
25  自然
```

其中 `很` 和 `语言` 词频较高，所以排在其他普通 token 前面。

## 8. 词表文件如何保存

最后调用：

```python
vocab.save_vocab(args.output_path)
```

实现是：

```python
def save_vocab(self, vocab_path):
    with open(vocab_path, "wb") as f:
        pickle.dump(self, f)
```

所以 `data/vocab.small` 不是普通文本文件，而是一个 pickle 二进制文件，里面保存的是整个
`WordVocab` Python 对象。

训练时会通过下面的代码读回来：

```python
vocab = WordVocab.load_vocab(args.vocab_path)
```

也就是从 `data/vocab.small` 反序列化出原来的词表对象，继续用于把 token 转成 id。

## 9. 完整执行链路

把整条链路串起来就是：

```text
Shell 执行 bert-vocab
  -> setup.py 注册的 console script
  -> bert_pytorch.dataset.vocab:build
  -> argparse 解析 -c 和 -o
  -> open("data/corpus.small", encoding="utf-8")
  -> WordVocab(f, max_size=None, min_freq=1)
  -> Counter 逐行统计 token 词频
  -> Vocab 加入特殊 token
  -> TorchVocab 按词频和字典序整理 itos/stoi
  -> print("VOCAB SIZE:", len(vocab))
  -> pickle.dump(vocab, "data/vocab.small")
```

最终得到的 `data/vocab.small` 会被后续训练命令使用：

```bash
bert -c data/corpus.small -v data/vocab.small -o output/bert.model
```
