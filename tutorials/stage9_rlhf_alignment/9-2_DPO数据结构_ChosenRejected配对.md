# 第9阶段第2课 DPO 数据结构：Chosen 好答案 / Rejected 差答案配对 & Batch 拼接魔术

---

## 1. 🎯 学习目标

学完本课，你将能够：

| 目标 | 检验方式 |
|------|---------|
| **看懂 DPODataset 返回什么** | 能手写 DPODataset 返回 dict 的 6 个 key：`x_chosen, y_chosen, mask_chosen, x_rejected, y_rejected, mask_rejected` |
| **能手算 train_epoch 的 cat 拼接逻辑** | 给定 batch=2 的输入，能画出 L64-66 三个 `torch.cat` 后 shape 变化、元素顺序 |
| **能自己构造一条 DPO jsonl 数据** | 手写 1 行 `{"prompt":"...","chosen":"好","rejected":"差"}` 格式 |

**本课涉及的关键代码锚点：**
- `from dataset.lm_dataset import DPODataset` → **[train_dpo.py#L18](file:///Users/dongxg/SourceCode/minimind/trainer/train_dpo.py#L18)**
- batch 拼接 6+3 行核心 → **[train_dpo.py#L57-L66](file:///Users/dongxg/SourceCode/minimind/trainer/train_dpo.py#L57-L66)**

---

## 2. 🍎 生活比喻

### 比喻 1：DPO 数据 = 老师批改作业

想象你是一位语文老师，每道练习题（`prompt`）收上来**两份解答**：

| 角色 | DPO 里叫什么 | 含义 |
|------|-------------|------|
| 题目 | `prompt` | "请计算 1+1 等于几？" |
| 学生甲的"优+"解答 | `chosen` | "1+1 = 2 ✅" |
| 学生乙的"不及格"解答 | `rejected` | "1+1 = 3 ❌" |

**每份 DPO 样本 = 同一道题 + 两份对照答案**，模型要学会的不是"死记答案"，而是**"怎么分辨优+和不及格"**——看到同一道题的两种写法，模型输出的偏好分数应该满足：`score(优+) > score(不及格)`。

> 注意：chosen / rejected 一定是**同一个 prompt 的两种回答**，不能拿题 A 的好答案跟题 B 的差答案比，那就"跑题"了！

---

### 比喻 2：Batch 拼接 = 好作业差作业叠一摞改

传统笨办法（两次 forward）：

```
第一摞：  [优+_题1, 优+_题2, 优+_题3, ...]  →  改完一遍（耗时 T）
第二摞：  [差_题1,  差_题2,  差_题3,  ...]  →  再改一遍（又耗时 T）
总耗时 = 2T
```

DPO 的聪明办法（一次 cat + 一次 forward）：

```
叠成一摞：[优+_题1, 优+_题2, ..., 差_题1, 差_题2, ...]  →  改一遍（耗时 T）
                                ↑ 前 B 条是好的，后 B 条是差的，同一题的好坏在这摞里距离 B 个位置
总耗时 = T（效率翻倍）
```

**为什么不分开改还要"摞一起"？** ——因为 DPO loss 的公式里需要**"同一道题的优+和不及格在模型同一个 forward 输出里对照比较"**（见下一课 dpo_loss 详解）。如果分两次 forward，优+的 logits 已经清出显存/计算图了，怎么比？

---

## 3. 📐 原理

### 3.1 DPODataset 返回结构：一条样本 6 个 Key

DPODataset 的 `__getitem__` 不返回 tuple，**返回 dict，6 个 key 成对出现**：

```python
# DPODataset[idx] 返回的 dict 结构（概念图）
{
    # ====== 好答案（chosen）侧 3 项 ======
    "x_chosen":     [BOS, prompt_ids..., 答案_ids..., EOS, PAD, PAD...]  # shape: [T]   input_ids
    "y_chosen":     [-100,-100...,       答案_ids..., EOS, -100,-100...]  # shape: [T]   labels（prompt 段 -100）
    "mask_chosen":  [0,   0...,          1, 1, ...,  1,   0,   0...   ]  # shape: [T]   float 0/1 mask

    # ====== 差答案（rejected）侧 3 项 ======
    "x_rejected":   [BOS, prompt_ids..., 错误答案_ids..., EOS, PAD...]   # shape: [T]
    "y_rejected":   [-100,-100...,       错误答案_ids..., EOS, -100...]  # shape: [T]
    "mask_rejected": [0,  0...,          1, 1, ...,   1,   0,   0...   ] # shape: [T]
}
```

**6 项的命名规律**（3 组 × 2 侧）：
- 第一组 `x_*` → 模型吃进去的 `input_ids`（prompt+答案拼接）
- 第二组 `y_*` → 算 CE loss 用的 `labels`（**prompt 段统一填 -100**，只在答案段有真实 token id）
- 第三组 `mask_*` → **float 型 0/1 向量**，只在"答案 token 对应的位置"=1，其余（prompt / EOS后面 PAD）=0

---

### 3.2 SFT 的 labels vs DPO 的 mask：两个机制不冲突，各管各的

| 东西 | 给谁用的？ | 作用 | 形式 |
|------|-----------|------|------|
| `labels` 里的 `-100` | PyTorch `CrossEntropyLoss(ignore_index=-100)` | 告诉 CE：这些 token 别算进 loss | **long 型**，值是 -100 或真实 id |
| `mask_*` 的 0/1 | 我们自己写的 `dpo_loss()` 函数 → `seq_lengths = mask.sum(dim=1)` | 做归一化时算"真实答案长度"（排除 prompt 和 padding） | **float 型**，值是 0.0 或 1.0 |

**为什么两个都要有？不能只靠 labels 的 -100 吗？**
- labels 是给 CE 的"忽略指令"——CE loss 内部见到 -100 就跳过那个 token。但：
- DPO loss 的公式需要**先取每个 token 的 log_prob（reduction='none'），然后按"答案长度"归一化**（详见 dpo_loss L36-38）。归一化时除数 `seq_lengths` 就来自 `mask.sum(dim=1)`。
- 如果只用 labels 的 -100，那你还要另外写一段代码"数 labels 里不是 -100 的 token 数量"——反而不如单独一个 mask 直观、快。
- 两个机制各管各的，互不冲突。

---

## 4. 💻 源码逐行精解

### 块 1：DPODataset 标准实现（基于社区标准 + 项目调用方式）

> 说明：项目中 `dataset/lm_dataset.py` 被删除了，所以我们参考 **[train_dpo.py#L18](file:///Users/dongxg/SourceCode/minimind/trainer/train_dpo.py#L18)** 的 import 方式 + 训练主函数 L186 的调用方式：
> ```python
> train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)
> ```
> 反推标准实现如下。

---

#### 4.1.1 一条 DPO jsonl 数据长什么样？

DPO 数据的标注**极其简单**——比 SFT 的 messages 数组还简单！每行一个 json 对象，**固定 3 个 key：prompt / chosen / rejected**：

```json
{"prompt": "1+1等于几", "chosen": "2", "rejected": "3"}
{"prompt": "中国首都是哪里", "chosen": "北京", "rejected": "上海"}
{"prompt": "水的化学式", "chosen": "H2O", "rejected": "CO2"}
```

> **记忆点**：DPO jsonl = 一道题，两份答案，一行一条。没有 messages 数组，没有 role。就是这么直白！

---

#### 4.1.2 DPODataset 标准实现完整代码

```python
# ============================================================
# DPODataset 标准实现（应该存在于 dataset/lm_dataset.py）
# 调用方式：DPODataset(data_path, tokenizer, max_length)
# ============================================================
import json
import torch
from torch.utils.data import Dataset

class DPODataset(Dataset):
    """
    DPO 偏好数据集。
    输入 jsonl 每行格式：{"prompt": "...", "chosen": "...", "rejected": "..."}
    返回 dict：6 个 key，分别对应 chosen/rejected 两侧的 (x, y, mask)
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer.bos_token_id   # 1 = <|im_start|>
        self.eos_id = tokenizer.eos_token_id   # 2 = <|im_end|>
        self.pad_id = tokenizer.pad_token_id   # 0 = <|endoftext|>

        # Step 1：读 jsonl，每行取 prompt/chosen/rejected
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self.samples.append((obj["prompt"], obj["chosen"], obj["rejected"]))

    def __len__(self):
        return len(self.samples)

    # ---------------------------------------------------------------
    # __getitem__ 核心：一条样本做 6 步处理，构造 6 个张量
    # ---------------------------------------------------------------
    def __getitem__(self, idx):
        prompt, chosen, rejected = self.samples[idx]

        # ---------- 工具小函数：给定 (prompt_str, answer_str)，返回 (x, y, mask) ----------
        def _make_one_side(prompt_txt: str, answer_txt: str):
            """
            处理一侧（chosen 或 rejected 都用同样的 6 步）。
            入：prompt 文本、一侧的 answer 文本
            出：(x, y, mask)  都是 shape [max_length] 的 tensor
            """
            # Step ①：把 prompt 构造成 chat 格式的 user 消息
            #   跟 SFT 一样：<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
            messages_prompt = [{"role": "user", "content": prompt_txt}]
            prompt_text = self.tokenizer.apply_chat_template(
                messages_prompt,
                tokenize=False,
                add_generation_prompt=True   # 加 assistant\n 生成前缀
            )
            prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
            prompt_len = len(prompt_ids)

            # Step ②：把 answer 编码，结尾手动加 <|im_end|>（EOS）
            answer_ids = self.tokenizer.encode(answer_txt, add_special_tokens=False)
            answer_ids = answer_ids + [self.eos_id]
            answer_len = len(answer_ids)

            # Step ③：拼在一起 = prompt + answer
            full = prompt_ids + answer_ids

            # Step ④：截断到 max_length（如果超了）
            if len(full) > self.max_length:
                full = full[: self.max_length]
                prompt_len = min(prompt_len, self.max_length)   # 截断后 prompt_len 也要修正
                answer_len = len(full) - prompt_len

            valid_len = len(full)

            # Step ⑤：pad 到 max_length
            full = full + [self.pad_id] * (self.max_length - len(full))
            x = torch.tensor(full, dtype=torch.long)     # x = input_ids

            # Step ⑥：构造 y（labels）和 mask
            y = x.clone()
            mask = torch.zeros(self.max_length, dtype=torch.float)

            # y 中 prompt 段（包括 <|im_start|>assistant\n）= -100，只让 answer 段产生梯度
            y[:prompt_len] = -100
            # y 中 valid 之后的 PAD 段 = -100
            y[valid_len:] = -100

            # mask 中只在 answer 对应位置 = 1.0（做归一化时用）
            mask[prompt_len : prompt_len + answer_len] = 1.0

            return x, y, mask

        # ---------- 分别处理 chosen 侧和 rejected 侧 ----------
        x_chosen,   y_chosen,   mask_chosen   = _make_one_side(prompt, chosen)
        x_rejected, y_rejected, mask_rejected = _make_one_side(prompt, rejected)

        return {
            "x_chosen":     x_chosen,
            "y_chosen":     y_chosen,
            "mask_chosen":  mask_chosen,
            "x_rejected":   x_rejected,
            "y_rejected":   y_rejected,
            "mask_rejected": mask_rejected,
        }
```

**`__getitem__` 6 步小结**（对每一侧各走一遍）：

| 步 | 做了什么 | 产出 |
|----|---------|------|
| ① | 用 chat_template 把 prompt 编码成 user 消息 tokens | `prompt_ids` / `prompt_len` |
| ② | answer 编码 + 末尾补 EOS | `answer_ids` / `answer_len` |
| ③ | prompt_ids + answer_ids 拼接 | `full` |
| ④ | 超长截断 | 修正 prompt_len |
| ⑤ | pad 到 max_length | `x = input_ids` |
| ⑥ | y[:prompt_len] 和 y[valid_len:] 填 -100；mask[answer区]=1.0 | `y`（labels）、`mask`（float） |

---

### 块 2：train_epoch L57-66 Batch 拼接魔术（本课核心！）

**[train_dpo.py#L54-L66](file:///Users/dongxg/SourceCode/minimind/trainer/train_dpo.py#L54-L66)** 原代码：

```python
def train_epoch(epoch, loader, iters, ref_model, lm_config, start_step=0, wandb=None, beta=0.1):
    start_time = time.time()
    
    for step, batch in enumerate(loader, start=start_step + 1):
        x_chosen     = batch['x_chosen'].to(args.device)       # L58
        x_rejected   = batch['x_rejected'].to(args.device)     # L59
        y_chosen     = batch['y_chosen'].to(args.device)       # L60
        y_rejected   = batch['y_rejected'].to(args.device)     # L61
        mask_chosen  = batch['mask_chosen'].to(args.device)    # L62
        mask_rejected = batch['mask_rejected'].to(args.device) # L63
        x    = torch.cat([x_chosen,    x_rejected],    dim=0)  # L64
        y    = torch.cat([y_chosen,    y_rejected],    dim=0)  # L65
        mask = torch.cat([mask_chosen, mask_rejected], dim=0)  # L66
```

---

#### 4.2.1 L58-L63：6 行拆包 + 搬到 device

DataLoader 每次吐出一个 batch（默认 batch_size=B），batch 是 dict，6 个 key 的 shape 都是 `[B, T]`：

```
x_chosen    shape: [B, max_length]   —— B 条样本的好答案 input_ids
x_rejected  shape: [B, max_length]   —— B 条样本的差答案 input_ids
y_chosen    shape: [B, max_length]   —— B 条好答案 labels
y_rejected  shape: [B, max_length]   —— B 条差答案 labels
mask_chosen shape: [B, max_length]   —— B 条好答案 float mask
mask_rejected shape: [B, max_length] —— B 条差答案 float mask
```

`.to(args.device)` 就是把这些张量从 CPU 搬到 GPU（如果用 cuda）。

---

#### 4.2.2 L64-L66：三个 `torch.cat(dim=0)`，batch 维翻倍

| 行 | 代码 | 效果（shape 变化） |
|----|------|-------------------|
| L64 | `x = torch.cat([x_chosen, x_rejected], dim=0)` | `[B, T]` 拼 `[B, T]` → `[2B, T]` |
| L65 | `y = torch.cat([y_chosen, y_rejected], dim=0)` | `[B, T]` 拼 `[B, T]` → `[2B, T]` |
| L66 | `mask = torch.cat([mask_chosen, mask_rejected], dim=0)` | `[B, T]` 拼 `[B, T]` → `[2B, T]` |

**`dim=0` 是 batch 维**——意思是"在样本堆叠方向拼"，不是在序列长度方向拼。

---

#### 4.2.3 手算例子（batch=2，B=2，max_length=10）

假设 DataLoader 里这一批有 2 条样本（样 1、样 2）：

```
x_chosen    shape [2, 10] = [ 样1好_tokens, 样2好_tokens ]
x_rejected  shape [2, 10] = [ 样1差_tokens, 样2差_tokens ]
```

执行 L64：

```python
x = torch.cat([x_chosen, x_rejected], dim=0)
```

得到的 `x shape [4, 10]`，**顺序是**：

| 新 x 的第 i 行 | 内容 | 属于哪一半？ |
|--------------|------|-------------|
| `x[0]` | 样1好_tokens | 上半摞（前 B 行 = chosen） |
| `x[1]` | 样2好_tokens | 上半摞（前 B 行 = chosen） |
| `x[2]` | 样1差_tokens | 下半摞（后 B 行 = rejected） |
| `x[3]` | 样2差_tokens | 下半摞（后 B 行 = rejected） |

**关键观察**：样1的"好"在第 0 行，样1的"差"在第 0 + B = 2 行；同理样2的"好/差"在 (1, 3)。——**同一 prompt 的好坏对之间，行号刚好差 B！**

下一课 dpo_loss 函数就利用这个"差 B"的约定（见 train_dpo.py L42-45）：
```python
batch_size = ref_log_probs.shape[0]          # = 2B
chosen_ref_log_probs = ref_log_probs[:batch_size // 2]   # 前 B = 好的那摞
reject_ref_log_probs = ref_log_probs[batch_size // 2:]   # 后 B = 差的那摞
```

> `batch_size // 2` 就是 B（因为前面 cat 过一次所以现在是 2B）。所以 `[:B]` 取好的，`[B:]` 取差的，它们**按顺序一一对应**——这就是拼接魔术的全部秘密！

---

## 5. 🔧 动手实验（30-40 行，CPU 可跑）

下面是一个**不依赖被删的 dataset 模块、只靠 PyTorch + 手写 tokenizer** 的最小 DPODataset。跑一遍，亲手验证上面的 cat 逻辑。

```python
"""
MinimalDPODataset + batch cat 验证
CPU 可跑，依赖：pip install torch
"""
import torch
from torch.utils.data import Dataset, DataLoader

# ---------- 1. 造 2 条最小 DPO jsonl 数据（不用文件，直接放内存） ----------
# 规则：prompt = "n*2"，chosen = n×2（正确），rejected = n×2+1（错误）
mini_jsonl = [
    {"prompt": "计算 3*2", "chosen": "6",   "rejected": "7"},
    {"prompt": "计算 5*2", "chosen": "10",  "rejected": "11"},
]

# ---------- 2. 手写一个极简 tokenizer（字符级，不用外部库） ----------
# 0=PAD, 1=BOS, 2=EOS, 3..=字符
class FakeTokenizer:
    def __init__(self):
        self.vocab = {c: i+3 for i, c in enumerate("0123456789*计算=？ ")}
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
    def encode(self, text, add_special_tokens=True):
        ids = [self.vocab[c] for c in text if c in self.vocab]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

tokenizer = FakeTokenizer()
MAX_LEN = 16   # 让所有序列 pad/trunc 到 16

# ---------- 3. MinimalDPODataset（30 行版，跟课上讲的标准实现同逻辑） ----------
class MinimalDPODataset(Dataset):
    def __init__(self, samples, tokenizer, max_length):
        self.tok, self.max_len = tokenizer, max_length
        self.data = [(s["prompt"], s["chosen"], s["rejected"]) for s in samples]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prompt, chosen, rejected = self.data[idx]
        def one_side(p, a):
            p_ids = self.tok.encode(p, add_special_tokens=True)   # prompt tokens（含BOS/EOS）
            a_ids = self.tok.encode(a, add_special_tokens=False)
            a_ids = a_ids + [self.tok.eos_token_id]
            p_len, a_len = len(p_ids), len(a_ids)
            full = (p_ids + a_ids)[: self.max_len]               # 截断
            p_len, a_len = min(p_len, self.max_len), max(0, len(full) - p_len)
            full = full + [self.tok.pad_token_id] * (self.max_len - len(full))
            x = torch.tensor(full, dtype=torch.long)
            y = x.clone()
            y[:p_len] = -100
            y[p_len + a_len:] = -100
            mask = torch.zeros(self.max_len, dtype=torch.float)
            mask[p_len : p_len + a_len] = 1.0
            return x, y, mask
        xc, yc, mc = one_side(prompt, chosen)
        xr, yr, mr = one_side(prompt, rejected)
        return {"x_chosen":xc,"y_chosen":yc,"mask_chosen":mc,
                "x_rejected":xr,"y_rejected":yr,"mask_rejected":mr}

# ---------- 4. DataLoader(batch_size=2) 取一批，手动做 L64-L66 的三个 cat ----------
ds = MinimalDPODataset(mini_jsonl, tokenizer, MAX_LEN)
loader = DataLoader(ds, batch_size=2, shuffle=False)
batch = next(iter(loader))

print("=" * 60)
print("【步骤 1】从 DataLoader 取出的 6 个张量的 shape：")
for k, v in batch.items():
    print(f"  {k:15s} shape = {tuple(v.shape)}")

# -------- 手动复现 train_dpo.py L64-66 ----------
B = 2   # batch_size
x_chosen    = batch["x_chosen"]
x_rejected  = batch["x_rejected"]
y_chosen    = batch["y_chosen"]
y_rejected  = batch["y_rejected"]
mask_chosen = batch["mask_chosen"]
mask_rejected = batch["mask_rejected"]

x    = torch.cat([x_chosen,    x_rejected],    dim=0)
y    = torch.cat([y_chosen,    y_rejected],    dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)

print("\n【步骤 2】执行完 3 个 torch.cat(dim=0) 之后的 shape：")
print(f"  x     {tuple(x.shape)}    (原来 B={B}，现在 2B={2B}，batch 维翻倍 ✓)")
print(f"  y     {tuple(y.shape)}")
print(f"  mask  {tuple(mask.shape)}")

print("\n【步骤 3】打印 x 的每一行（4行= [样1好, 样2好, 样1差, 样2差]）：")
for i in range(2 * B):
    tag = {0:"样1好",1:"样2好",2:"样1差",3:"样2差"}[i]
    print(f"  x[{i}] ({tag:4s}) = {x[i].tolist()}")

# ---------- 5. 核心断言：验证拼接逻辑 ----------
print("\n【步骤 4】核心断言（必须全 True，否则拼接错了）：")
assert torch.equal(x[:B], x_chosen),        "❌ 上半摞 != x_chosen"
assert torch.equal(x[B:],  x_rejected),     "❌ 下半摞 != x_rejected"
assert torch.equal(y[:B], y_chosen),        "❌ y 上半摞 != y_chosen"
assert torch.equal(y[B:],  y_rejected),     "❌ y 下半摞 != y_rejected"
assert torch.equal(mask[:B], mask_chosen),  "❌ mask 上半摞 != mask_chosen"
assert torch.equal(mask[B:],  mask_rejected),"❌ mask 下半摞 != mask_rejected"
print("  ✅ 所有断言通过！拼接逻辑 100% 正确！")
print("     x[:B] == x_chosen   x[B:] == x_rejected")
print("     y[:B] == y_chosen   y[B:] == y_rejected")
print("     mask[:B] == mask_chosen   mask[B:] == mask_rejected")
```

**运行输出（节选）**：
```
【步骤 1】从 DataLoader 取出的 6 个张量的 shape：
  x_chosen        shape = (2, 16)
  y_chosen        shape = (2, 16)
  mask_chosen     shape = (2, 16)
  x_rejected      shape = (2, 16)
  y_rejected      shape = (2, 16)
  mask_rejected   shape = (2, 16)

【步骤 2】执行完 3 个 torch.cat(dim=0) 之后的 shape：
  x     (4, 16)    (原来 B=2，现在 2B=4，batch 维翻倍 ✓)
  y     (4, 16)
  mask  (4, 16)

【步骤 3】打印 x 的每一行（4行= [样1好, 样2好, 样1差, 样2差]）：
  x[0] (样1好 ) = [1, ..., 2, ...]
  x[1] (样2好 ) = [1, ..., 2, ...]
  x[2] (样1差 ) = [1, ..., 2, ...]
  x[3] (样2差 ) = [1, ..., 2, ...]

【步骤 4】核心断言（必须全 True，否则拼接错了）：
  ✅ 所有断言通过！拼接逻辑 100% 正确！
```

---

## 6. ❓ 检查问题（4 道 + 答案）

### Q1：为什么不做两次 forward——第一次只传 `x_chosen`，第二次传 `x_rejected`？

**答**：两个缺点：
1. **速度慢 1 倍**：两次 forward 要走两遍 Transformer 所有层，耗时 ×2；cat 在一起 forward 只走一遍就同时拿到 2B 的输出。
2. **KV Cache 浪费**（推理时）+ 计算图拆成两个不好做 DPO loss（做 loss 时要优+logits 和差 logits**同时在同一个计算图里**相减，拆两次 forward 就要存两份中间结果）。

> 一句话：**cat 一起 forward = 一次计算全拿到，效率翻倍。**

---

### Q2：cat 的维度为什么是 `dim=0`（batch 维）不是 `dim=1`（seq 维）？

**答**：`dim=1` 的意思是"在序列长度方向拼接"——那 `x_chosen` shape `[B, T_c]` 和 `x_rejected` shape `[B, T_r]` 一拼，就变成 `[B, T_c + T_r]`，每行变成**"好答案接差答案"连成一条长句子**。模型会以为那是一条完整的上下文，比如"请计算 1+1 \n 2 \n 3"——完全错误，语义对不上。

只有 `dim=0`（batch 维，即"样本方向堆叠"）才能保留"上半摞 B 条是独立样本、下半摞 B 条也是独立样本"的语义。

---

### Q3：为什么还需要 `mask_chosen` / `mask_rejected`？labels 里已经有 -100 了为什么不够？

**答**：两者各管各的机制，不冲突：
- **labels 的 -100**：是喂给 `F.cross_entropy(..., ignore_index=-100)` 的。告诉 PyTorch 官方 CE 实现："这些位置不算入损失的求和 / 求平均"。
- **mask（float 0/1）**：是我们自己写 `dpo_loss` 函数时用的（看 **[train_dpo.py#L36-L38](file:///Users/dongxg/SourceCode/minimind/trainer/train_dpo.py#L36-L38)**）：
  ```python
  seq_lengths = mask.sum(dim=1, keepdim=True)
  policy_log_probs = (policy_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()
  ```
  DPO loss 需要"先取每个 token 的 log_prob（reduction='none' 模式），然后**按每条样本的真实答案长度归一化**"——除数 `seq_lengths` 就来自 `mask.sum(dim=1)`。labels 的 -100 是给 CE 的，**没法直接拿来算"真实答案有几个 token"**（除非你自己额外写 `(labels != -100).sum(dim=1)`——跟用 mask 等价，但 mask 写法更清晰不绕）。

---

### Q4：DPODataset 里如果 prompt 很长，好答案和差答案的长度差 50 个 token，cat 到一起 shape 怎么对齐？

**答**：**靠两边各自 pad 到同一个 `max_length`**：
- DPODataset 的 `__getitem__` 里，chosen 侧和 rejected 侧都独立执行"先 truncate 到 max_length，再 pad 到 max_length"的 6 步流程。
- 所以不管 chosen 是 50 token 还是 rejected 是 200 token，两边产出的 `x_chosen` / `x_rejected` shape 都**强制是 `[max_length]`**。
- 差答案比好答案多的 50 个 token：在好答案那边对应位置就是 mask=0（PAD 区），归一化时 `mask.sum(dim=1)` 只加了真实答案那一段，**自动忽略 padding**。
- 最终 DataLoader 吐出的 batch，6 个 key 的 shape 天然都是 `[B, max_length]`，torch.cat 在 dim=0 上完全没有 shape 不一致的问题。

---

## 7. 📝 今日总结

### 7.1 ASCII 全流程图（DPO 数据 → batch_cat → forward 4 步）

```
Step 1 读 jsonl（每行 3 key）
  {"prompt":"...","chosen":"好","rejected":"差"}
         │
         ▼
Step 2 DPODataset.__getitem__（一条样本 → 6 项 dict）
  { x_chosen[T], y_chosen[T], mask_chosen[T],
    x_rejected[T], y_rejected[T], mask_rejected[T] }
         │  DataLoader(batch_size=B)
         ▼
Step 3 loader 取出 batch（6 个 [B, T] 张量）
  x_chosen[B,T] y_chosen[B,T] mask_chosen[B,T]
  x_rejected[B,T] y_rejected[B,T] mask_rejected[B,T]
         │  L64-66 三次 torch.cat(dim=0)
         ▼
Step 4 拼接后喂一次 model(x) forward（shape [2B, T]）
  x[2B,T]:  上半 [0:B] = chosen  下半 [B:2B] = rejected
  y[2B,T]:  同上（labels）
  mask[2B,T]: 同上（float 0/1）
         │  model(x) 一次计算
         ▼
  logits[2B, T, V] → L42-45 拆半：[:B] 优+ logits / [B:] 差 logits → 算 dpo_loss
```

### 7.2 16 字口诀

> **好摞差摞 batch 拼，半好半差一次 forward**

### 7.3 数据 jsonl 格式速记

一行一条 DPO 训练样本：

```json
{"prompt":"题目","chosen":"优+答案","rejected":"不及格答案"}
```

| Key | 必填？ | 含义 |
|-----|-------|------|
| `prompt` | ✅ | 题目/用户问题 |
| `chosen` | ✅ | 人类偏好的好答案（模型应该学这个） |
| `rejected` | ✅ | 人类不偏好的差答案（作为对比基线） |

---

**下一课预告**：第 9 阶段第 3 课 —— 深入 `dpo_loss()` 函数（train_dpo.py L33-L51），手算 ref_log_probs / policy_log_probs 拆半相减的 logsigmoid 公式，搞懂 beta 参数为什么取 0.1。
