# 第5阶段 第4课：PretrainDataset 数据集 —— 把原始文本变成 (input_ids, labels) 对

> 📍 源码路径：项目中 `dataset/lm_dataset.py` 的 `PretrainDataset` 类（参考 [train_pretrain.py#L128](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L128) 加载方式，
> 和 [docs/training-methods-explained.md 第4.2节](file:///Users/dongxg/SourceCode/minimind/docs/training-methods-explained.md) 中的描述）

---

## 1. 🎯 学习目标

1. 预训练的数据集格式是什么？一行 jsonl 长什么样？
2. 从一段 `{"text": "今天天气真好"}` 到最终 `(input_ids, labels)` 的 6 步处理流程是什么？
3. 为什么 labels 里 padding 位置要设成 `-100`？bos/eos 怎么加？为什么是因果对齐？
4. DataLoader + DistributedSampler + SkipBatchSampler 三者怎么配合工作？

---

## 2. 🍎 生活比喻：课本 → 习题集

想象你是老师，手里有一整套语文课本（pre-train 语料 `pretrain_hq.jsonl`），你要把它加工成"**完形填空习题集**"给学生（模型）做。

### 原始课本（1条 jsonl）

```json
{"text": "今天天气真好，我和朋友一起去公园玩。"}
```

### 加工成习题集（6步）

```
Step 1: 【Tokenize】让学生先认字，把汉字变编号
   今天 天气 真 好 ， 我 和 朋友 一起 去 公园 玩 。
   ↓ Tokenizer 切 + 查词表
   [1034, 567, 892, 1001, 29, 301, 55, 820, 910, 723, 1000, 777, 19]

Step 2: 【加BOS】每篇课文开头加一个"开始符号"（<|im_start|>）
   让模型知道"这是一段新内容的开始"
   [1, 1034, 567, 892, 1001, 29, 301, 55, 820, 910, 723, 1000, 777, 19]

Step 3: 【加EOS】课文结尾加"结束符号"（<|im_end|>）
   让模型知道"这段内容到这里就结束了"
   [1, 1034, 567, 892, 1001, 29, 301, 55, 820, 910, 723, 1000, 777, 19, 2]
   (长度 15)

Step 4: 【Pad 到 max_seq_len】所有课文剪到一样长（340），短的补 0
   前 15 个是真实内容，后面 325 个全是 0（padding）
   [1, 1034, 567, ..., 19, 2, 0, 0, 0, 0, ..., 0]   （总长 340）

Step 5: 【生成 labels】把 input_ids 拷贝一份，padding 的位置改成 -100
   labels = input_ids.copy()
   labels[15:] = -100   ← padding 位不参与 Loss 计算
   这样 Loss 只会惩罚前 15 个真实 token 预测得准不准

Step 6: 【因果对齐】训练时 Cross Entropy 再做一次 shift
   input_ids[0..N-2] 的预测 ↔ labels[1..N-1] 的真实答案
   （就是第2-3课学过的 shift_logits / shift_labels）
```

最终拿到：`(input_ids: Tensor[340], labels: Tensor[340])`

10000 条这样的样本打包成 Dataset，`DataLoader` 一次拿 batch_size=32 条，丢进模型训。

---

## 3. 📐 完整数据流形状

```
PretrainDataset[i] → (input_ids: [340], labels: [340])
DataLoader 取 batch=32 → 形状:
    input_ids: [B=32, T=340]
    labels   : [B=32, T=340]
       │
       ▼  进 MiniMindForCausalLM.forward(input_ids, labels)
       │
       ├──→ 裸模型 → hidden_states [32, 340, 512]
       ├──→ LM Head → logits [32, 340, V=6400]
       ├──→ shift_logits [32, 339, 6400]
       ├──→ shift_labels [32, 339]
       └──→ CrossEntropy(ignore_index=-100) → 标量 loss (只算前~15×32个非-100的位置)
```

### Pad 用 0，labels 的 pad 用 -100 的原因

```
input_ids 里的 pad 位置是 0 = tokenizer.pad_token_id = <|endoftext|>
  → 它还是一个合法 token（虽然是 padding），模型可以"看到它"
     但没关系，labels 里对应的位置是 -100，CE不会罚这些 pad 位置的预测

labels 里的 -100 是 PyTorch CrossEntropy 的"魔法忽略值"
  → 只要 label = -100，这个位置就不算 loss，连梯度都不会有
     这样模型就不会"被迫去学 padding token 后面是什么"
```

---

## 4. 💻 源码形态精解（对照 MiniMind 的调用方式）

### 4.1 PretrainDataset 的实现骨架

虽然 `dataset/lm_dataset.py` 不在当前工作目录，但从 `train_pretrain.py#L128` 和文档可以还原它的标准实现：

```python
import json
import torch
from torch.utils.data import Dataset

class PretrainDataset(Dataset):
    """
    预训练数据集：读取 jsonl 文件，每行是 {"text": "..."}
    处理成 (input_ids, labels) 对，pad 到 max_length
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 340):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer.bos_token_id    # 默认 1 = <|im_start|>
        self.eos_id = tokenizer.eos_token_id    # 默认 2 = <|im_end|>
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0  # 默认 0

        # 读取所有 jsonl 行（.jsonl：每行一个独立 JSON 对象）
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line)["text"])
        # 此时 self.samples = ["今天天气真好...", "我最喜欢...", ...]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]

        # ===== 核心 6 步 =====
        # Step 1: Tokenize 编码
        tokens = self.tokenizer.encode(text, add_special_tokens=False)  # 不要自动加BOS/EOS，我们手动加

        # Step 2 + 3: 手动加 BOS + EOS
        tokens = [self.bos_id] + tokens + [self.eos_id]

        # Step 4: 截断到 max_length（超长就砍掉后面的）+ padding 补到 max_length
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]          # 超长截断
            valid_len = self.max_length
        else:
            valid_len = len(tokens)
            tokens = tokens + [self.pad_id] * (self.max_length - len(tokens))  # pad

        # Step 5: 生成 labels，padding 位设为 -100（CE ignore_index）
        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
        labels[valid_len:] = -100  # pad 位忽略

        return input_ids, labels
```

### 4.2 DataLoader + Sampler 的三件套（train_pretrain.py#L148-L153）

```python
# 主循环里每个 epoch：
for epoch in range(start_epoch, args.epochs):

    # L149: DistributedSampler 要 set_epoch，每轮 shuffle 顺序不同
    train_sampler and train_sampler.set_epoch(epoch)

    # L150: 自己也做一遍 torch.randperm 打乱 indices（DDP不用Sampler时兜底用）
    setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()

    # L151-L152: SkipBatchSampler
    #   如果 --from_resume=1 且断点在 epoch=0 step=500 → 跳过前 500 个 batch
    #   保证训练连续（之前已经训练过的 batch 不重跑）
    skip = start_step if (epoch == start_epoch and start_step > 0) else 0
    batch_sampler = SkipBatchSampler(
        train_sampler or indices,  # DDP模式用 train_sampler；单卡模式用自己打乱的 indices
        args.batch_size,
        skip                      # 跳过几个 batch
    )

    # L153: 最终的 DataLoader
    #   batch_sampler：已经定义了"每批拿哪些 idx，batchsize 是多少"，所以不能再传 batch_size/shuffle
    #   num_workers：多线程预取数据（CPU读jsonl+tokenize），GPU不用等
    #   pin_memory=True：把数据放在"锁页内存"，搬到 GPU 更快
    loader = DataLoader(train_ds, batch_sampler=batch_sampler,
                        num_workers=args.num_workers, pin_memory=True)
```

### 4.3 SkipBatchSampler 的实现（trainer_utils.py#L146-L169）

简单但有用的类：把前 N 个 batch 跳过不返回

```python
class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler          # 底层 sampler（DistributedSampler 或 indices）
        self.batch_size = batch_size
        self.skip_batches = skip_batches  # 要跳过多少个 batch

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:         # 从 sampler 拿样本索引
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:  # 还没跳过够？
                    skipped += 1
                    batch = []
                    continue
                yield batch                      # 够了就 yield 一个 batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch  # 最后不够 batch_size 的也 yield

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)
```

---

## 5. 🔧 动手实验

```python
import sys, os, json, tempfile, torch
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from transformers import AutoTokenizer
from torch.utils.data import DataLoader

# 1. 造一个假的 PretrainDataset（类定义抄上面的）
class PretrainDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, tokenizer, max_length=20):  # max_length 设小方便看
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer.bos_token_id or 1
        self.eos_id = tokenizer.eos_token_id or 2
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                self.samples.append(json.loads(line)["text"])
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        tokens = self.tokenizer.encode(self.samples[idx], add_special_tokens=False)
        tokens = [self.bos_id] + tokens + [self.eos_id]
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            valid_len = self.max_length
        else:
            valid_len = len(tokens)
            tokens = tokens + [self.pad_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
        labels[valid_len:] = -100
        return input_ids, labels

# 造 3 条假数据的临时 jsonl
with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
    json.dump({"text": "我喜欢学习大模型"}, f); f.write('\n')
    json.dump({"text": "今天的天气非常好"}, f); f.write('\n')
    json.dump({"text": "Python是一门很棒的编程语言"}, f); f.write('\n')
    tmp_path = f.name

# 2. 加载 Tokenizer（和 MiniMind 用的同一个）
tok = AutoTokenizer.from_pretrained(os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'model')))
ds = PretrainDataset(tmp_path, tok, max_length=20)
print("📋 假数据共", len(ds), "条")

# 3. 逐条看处理结果
print("\n🔍 逐条查看 dataset[i]：")
for i in range(len(ds)):
    ids, lab = ds[i]
    real_len = (lab != -100).sum().item()
    print(f"\n样本{i}（真实长度{real_len} / 总长{len(ids)}）：")
    print(f"  input_ids: {ids.tolist()}")
    print(f"  labels:    {lab.tolist()}")
    print(f"  decode(前{real_len}个真实token): {tok.decode(ids[:real_len].tolist())!r}")
    print(f"  前几个是 BOS+内容+EOS？ ids[0]={ids[0].item()}(应=BOS={tok.bos_token_id})")

# 4. 打成 DataLoader
loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
for step, (b_ids, b_lab) in enumerate(loader):
    print(f"\n🧱 DataLoader step{step}:")
    print(f"  batch input_ids 形状: {tuple(b_ids.shape)}（应该是 [2, 20]）")
    print(f"  算 Loss 时要忽略的 -100 元素个数: {(b_lab == -100).sum().item()}（padding 数）")

os.unlink(tmp_path)
print("\n✅ 实验结束！你已经亲眼看到了 text→input_ids+labels 的完整转换 ✅")
```

---

## 6. ❓ 检查问题

**Q1**：为什么 label 是 `input_ids.clone()`，而不是专门的 next-token 标签？next-token 对齐在哪一步做？

> 答：预训练（Causal LM）的目标就是"**给定前文，预测下一个 token**"，所以 input_ids[t] 之后应该是 input_ids[t+1]，正好 labels[t+1] = input_ids[t+1]，直接 clone 最方便。
>
> 真正的 "预测 t → 监督 t+1" 对齐，是在 `MiniMindForCausalLM.forward` 里做的：
> - `shift_logits = logits[..., :-1, :]` （去掉最后一位预测）
> - `shift_labels = labels[..., 1:]` （去掉第一位，因为第一位没有前置 token 来预测它）

**Q2**：为什么还要手动加 BOS / EOS？Tokenizer 的 encode 不已经有 BOS/EOS 选项吗？

> 答：Tokenizer 的 `encode(add_special_tokens=True)` 到底加什么取决于 `tokenizer_config.json` 里配置。MiniMind 的 tokenizer 是 BPE 训练出来的，特殊 token（BOS=1, EOS=2）的配置在 chat template 里用于 Chat，**预训练阶段我们希望显式、确定性地用我们自己的 BOS/EOS 规则**（一段文章一个 BOS 开头+一个 EOS 结尾），所以自己加比靠 tokenizer 默认值更稳。

**Q3**：数据集中一段文本超长（> 340）怎么办？真的直接截断会丢信息吧？有更优做法吗？

> 答：MiniMind 这里是简单版——直接截断取前 340 个 token，后面的扔了。简单粗暴但稳定（对 Zero/少量数据阶段够用）。
>
> 进阶的做法有两种：
> 1. **Chunking（切块）**：把超长篇切成连续的 340 块，每块一个样本（每块独立 BOS/EOS 或只在首尾加一次）——这是 LLaMA/GPT 的标准做法
> 2. **Packing（打包）**：把短文本拼接在一起（中间加分隔符），形成一条 340 的样本——最大化每 batch 的信息量
>
> MiniMind 代码里是简单截断，说明项目主打"快速跑通 + 小数据"，足够教学理解。

---

## 7. 📝 今日总结

```
原始语料 pretrain_hq.jsonl
  │ 每行 = {"text": "一段文字"}
  ▼
PretrainDataset.__getitem__ 6 步流水线：
  ① Tokenize           文字 → token IDs
  ② 加 BOS             [1] + tokens         让模型知道段落开始
  ③ 加 EOS             tokens + [2]         让模型知道段落结束
  ④ Truncate/Pad       截断或补0 到 max_seq_len(340)
  ⑤ 生成 labels        input_ids.clone()，padding 位设为 -100
  ⑥ 返回 (input_ids[340], labels[340])
  │
  ▼
Sampler 三件套配合：
  ├ DistributedSampler   → DDP 多卡切分数据，set_epoch(epoch) 每轮打乱
  ├ SkipBatchSampler     → 断点续训时跳过已训过的 N 个 batch
  └ DataLoader           → 多 worker 预取 + pin_memory 加速搬到 GPU
  │
  ▼
最终进入 train_epoch: for step, (input_ids, labels) in enumerate(loader)
     形状都是 [B=32, T=340]，丢进 model() 算 Loss
```

**一句话**：预训练数据集 = 把 jsonl 里的纯文本，经过"BOS → Tokenize → EOS → Pad → labels pad 设 -100"5 步加工，变成模型能吃的 (input_ids, labels) 对。配合三种 Sampler（分布式+断点跳过+批量化）和 DataLoader 的多 worker/锁页内存，数据才能在 GPU 训练时"源源不断喂进来不卡顿"。
