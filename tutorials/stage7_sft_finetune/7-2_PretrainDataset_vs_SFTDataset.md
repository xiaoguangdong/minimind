# 第7阶段 第2课：Pretrain vs SFT 数据集——为什么 System/User 部分 label=-100？

> 📍 源码锚点（对照实际训练脚本）：
> - 预训练：[train_pretrain.py#L17](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L17) `import PretrainDataset` / [L91](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L91) `data_path=pretrain_hq.jsonl` / [L128](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L128) `train_ds=PretrainDataset(data_path, tokenizer, max_length)`
> - SFT 全参：[train_full_sft.py#L17](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L17) `import SFTDataset` / [L92](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L92) `data_path=sft_mini_512.jsonl` / [L129](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L129) `train_ds=SFTDataset(data_path, tokenizer, max_length)`
> - Loss 计算核心：[model_minimind.py#L456-L459](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L456-L459) `shift_logits + shift_labels + F.cross_entropy(ignore_index=-100)`

---

## 1. 🎯 学习目标

学完本课，你要能做到：

1. **搞懂 3 个核心区别**：Pretrain 数据集和 SFT 数据集在「数据格式」「labels 构造方式」「Loss 计算范围」上的三个根本不同
2. **手画 4 种 label mask 对比表**：不看笔记，凭记忆画出下表（每一行的 label 值 + CE 是否计算）：

| 段落类型 | Pretrain 的 label | Pretrain 算 CE? | SFT 的 label | SFT 算 CE? |
|---------|-------------------|-----------------|--------------|------------|
| System Prompt | 真实 token id | ✅ 算 | **-100** | ❌ 不算 |
| User 问题 | 真实 token id | ✅ 算 | **-100** | ❌ 不算 |
| Assistant 答案 | 真实 token id | ✅ 算 | 真实 token id | ✅ 算 |
| PAD 填充 | **-100** | ❌ 不算 | **-100** | ❌ 不算 |

3. **手算 shift 后 loss**：给一条 8 token 的 SFT 样本（带具体 token id），你能正确写出 `input_ids[1:]` 和 `labels[:-1]`，并指出「哪些位置算 CE、哪些跳过」

---

## 2. 🍎 生活比喻：基础教育 vs 课外补课

这是理解 Pretrain vs SFT 最直观的方式——用"上学"来比喻：

### Pretrain 训练 = 小学 12 年基础教育

```
📚 课本内容：《静夜思》李白
床前明月光，疑是地上霜。
举头望明月，低头思故乡。

🎯 考试要求：全文背诵！
  书："床前明月_" → 你要答 "光"
  书："举头望明_" → 你要答 "月"
  书："低头思乡_" → 你要答 "故"
  → 课本上每一个字都要会背（全位置算 loss）
  → 任何位置填错都扣分
```

**一句话**：Pretrain 就是「给模型灌几百万篇课文，课文里每一个字（token）的下一个字都要能预测对」——**所有真实内容位置都参与 CE Loss**，只有 PAD 填充位不算（label=-100）。

### SFT 训练 = 课外补数学课

```
📖 补课教材（一张卷子 = 一条 SFT 数据）：
┌─────────────────────────────────────┐
│ 【System = 卷头说明】                │ ← 老师印在卷头的，不用背
│   你是优秀数学老师，请用简洁方式回答  │
├─────────────────────────────────────┤
│ 【User = 题目】                      │ ← 题目是给你看的，不用默写
│   1 + 1 等于几？                     │
├─────────────────────────────────────┤
│ 【Assistant = 答题区】               │ ← 只有这里写的答案算分！
│   等于 2                             │
└─────────────────────────────────────┘

🎯 考试要求：
  卷头说明（System） → 不用背，不扣分
  题目内容（User）   → 不用背，不扣分（你考试时题目不用默写出来）
  答题区（Assistant）→ 必须写对！写错扣分
  → 只有 Assistant 段的 token 算 loss
  → System/User 段即使预测错了也完全不罚
```

**一句话**：SFT 就是「把模型当补课学生，告诉它规则 + 给题目，只检查它**写出来的答案（Assistant）**对不对，不考它"背题"或"背考试规则"」。

---

### ⚠️ Attention Mask vs Label Mask：两个极易混淆的概念！

这是 SFT 初学者 **Top1 易错点**。再用一次考试比喻：

| 概念 | 考试中的比喻 | 作用 | SFT 中 System/User 段的取值 |
|------|------------|------|---------------------------|
| **Attention Mask**（注意力掩码） | 「考试时允许不允许看某一页书」 | 控制模型**能不能看到**这个 token（注意力能不能打到它） | **=1（看得到！）** ✅ 必须让模型看到 System 提示 + User 题目 |
| **Label Mask**（标签掩码，即 label=-100） | 「这道题要不要算分」 | 控制 CE Loss **计不计算**这个位置的预测误差 | **=-100（不算分！）** ❌ System/User 段不扣分 |

**反例说明（如果你搞错了会怎样）：**

- ❌ **错误 1**：System/User 段 Attention Mask 设为 0（不让模型看见）
  → 相当于考试时把卷头和题目都遮起来，模型只能看到自己写的答案，根本不知道在考什么！
- ❌ **错误 2**：System/User 段 Label 不设 -100（也算分）
  → 相当于考试时要求学生"先默写一遍卷头说明，再默写题目，再答题"，学生被迫学一堆无用内容，答题能力反而下降。

**正确做法：Attention Mask 全 1（都看见），Label Mask 只让 Assistant 段保留真实值（只算答案的分）。**

---

## 3. 📐 原理：两种 Dataset 的数据处理逻辑

### 3.1 PretrainDataset：纯文本大段文章，全位置参与学习

**数据格式**：`pretrain_hq.jsonl`，每行一条纯文本：
```jsonl
{"text": "1949年10月1日，毛泽东在天安门城楼上向世界宣告中华人民共和国成立了。"}
{"text": "牛顿第二定律的公式是 F=ma，其中 F 是合外力，m 是质量，a 是加速度。"}
...
```

**标准处理 5 步**（每条数据都走这个流水线）：

```
1. 读 jsonl：取 data['text'] → "1949年10月1日..."
2. Tokenizer 编码（不加特殊 token，手动控制）
3. 手动包 BOS/EOS：[<|im_start|>] + tokens + [<|im_end|>]
4. Truncate/Pad：截断或补 <|endoftext|> 到 max_length（如 340）
5. 构造 labels：labels = input_ids.clone()
                labels[padding位置:] = -100  ← 只有 PAD 不算分
```

**结果形状**：每条样本 `(input_ids: [340], labels: [340])`
- labels 中：**真实内容 token = 真实 id（算 CE），只有 PAD 位 = -100（跳过）**

### 3.2 SFTDataset：三段式对话，只学 Assistant 段

**数据格式**：`sft_mini_512.jsonl`，每行是多轮对话 messages：
```jsonl
{"messages": [
  {"role":"system","content":"你是优秀数学老师"},
  {"role":"user","content":"1+1等于几"},
  {"role":"assistant","content":"等于2"},
  {"role":"user","content":"2+3呢"},
  {"role":"assistant","content":"等于5"}
]}
```

**标准处理流程（核心差异）**：

```
1. 读 jsonl：取 data['messages'] 数组
2. 用 tokenizer.apply_chat_template 把 messages 展开成带格式的 token 序列
   （用 chat_template.jinja 模板 + <|im_start|>/<|im_end|> 包装）
   结果形如：
   <|im_start|>system\n你是优秀数学老师<|im_end|>\n
   <|im_start|>user\n1+1等于几<|im_end|>\n
   <|im_start|>assistant\n等于2<|im_end|>\n
   <|im_start|>user\n2+3呢<|im_end|>\n
   <|im_start|>assistant\n等于5<|im_end|>\n
3. Truncate/Pad 到 max_length
4. ★★ 手工构造 labels（SFT 的灵魂！）★★：
   ① labels 先 = input_ids.clone() （全是真实值）
   ② 遍历 token 序列，识别段边界：
      - 找到 <|im_start|>system  → 从这里开始，直到下一个 <|im_start|> 前 → 全部设为 -100
      - 找到 <|im_start|>user    → 从这里开始，直到下一个 <|im_start|> 前 → 全部设为 -100
      - 找到 <|im_start|>assistant → 这段保留真实值（直到下一个 <|im_start|> 或末尾）
   ③ PAD 位置同样设为 -100
```

**关键点**：**System 段和 User 段在 input_ids 里是存在的**（模型 attention 能看到它们），**但 labels 里被盖成了 -100**（CE Loss 不算这些位置）。

### 3.3 Shift 对齐：input_ids[1:] ↔ labels[:-1]

不管 Pretrain 还是 SFT，MiniMind 的 Loss 计算逻辑是同一个函数（见 [model_minimind.py#L456-L459](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L456-L459)）：

```python
shift_logits = logits[..., :-1, :].contiguous()   # 预测：去掉最后一位（因为它没有"下一个"要预测）
shift_labels = labels[..., 1:].contiguous()       # 答案：去掉第一位（因为它没有"前文"来预测它）
loss = F.cross_entropy(
    shift_logits.view(-1, shift_logits.size(-1)),
    shift_labels.view(-1),
    ignore_index=-100                             # 魔法值：=-100 的位置直接跳过不算
)
```

**对齐示意图（Pretrain vs SFT 对比）**：

```
【Pretrain】一条 8 token 的纯文本样本：
位置 i:       0    1    2    3    4    5    6    7
input_ids:   BOS   今   天   天   气   真   好  EOS
labels:      BOS   今   天   天   气   真   好  EOS   ← 全是真实值（除了PAD）
           ────────────────────────────────────────
shift后:     ┌─用 i=0 预测 i=1────┐
             │   用 i=1 预测 i=2     │
             │     ...                │  → 这 7 个位置全部算 CE
             └─用 i=6 预测 i=7────────┘

【SFT】一条 8 token 的对话样本（简化，实际更长）：
位置 i:       0        1     2     3     4     5     6     7
input_ids:  <|im_s|> sys   你  是... <|im_s|>  答    等   于2
           ┌───── SYSTEM 段 ─────┐┌── USER ──┐┌─ ASSISTANT ─┐
labels:     -100   -100  -100  -100  -100   -100   等    于2
           └─ label=-100 不算分 ──┘└─-100不算分┘└── 算分 ─────┘
           ────────────────────────────────────────
shift后:     预测位置 vs 监督位置：
             i=0→i=1 (label=-100, 跳过)
             i=1→i=2 (label=-100, 跳过)
             i=2→i=3 (label=-100, 跳过)
             i=3→i=4 (label=-100, 跳过)
             i=4→i=5 (label=-100, 跳过)
             i=5→i=6 (label=等, 算CE!) ← ASSISTANT第一个预测位
             i=6→i=7 (label=于2, 算CE!) ← ASSISTANT第二个预测位
           → 8 个位置里，只有最后 2 个位置真正算 loss
```

### 3.4 一张 ASCII 图：SFT 的 input_ids vs labels 对照

假设 24 个 token 的 SFT 样本（System+User+Assistant+PAD）：

```
token 序号:   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19  20  21  22  23
段分界:     |←<|im_s|>system─────────────────────→||<|im_s|>user──────→||<|im_s|>assistant────→||←PAD→|
内容:       <s>sys 你  是  优  秀  数  学  老  师 </s> <s>usr 1+1 等  于  几 </s> <s>ast 等  于  2 </s> PAD PAD PAD PAD PAD
input_ids:  1   10  25  33  47  51  62  77  88  2  1   11  15  16  17  18  19  2   1   12  17  18  20  2   0   0   0   0   0
labels:    -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100 -100  17  18  20   2 -100 -100 -100 -100
           └───────────────── SYSTEM=-100 ────────────────┘└────── USER=-100 ──────┘└──ASSIST=真实id──┘└─ PAD=-100 ─┘
算 CE?     ─────────────────── NO ──────────────────┘└──── NO ──────┘└───── YES ─────┘└── NO ───┘
```

---

## 4. 💻 源码精解（对照实际 train 脚本 + 标准实现）

### 4.1 PretrainDataset：3 参数 + 5 步标准处理

先看训练脚本是怎么用的：

**[train_pretrain.py#L17](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L17)**：
```python
from dataset.lm_dataset import PretrainDataset  # 导入类
```
**[train_pretrain.py#L91](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L91)**：
```python
parser.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl", ...)
```
**[train_pretrain.py#L128](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L128)**：
```python
train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
#                        ↑ 参数1: data_path  ↑ 参数2: tokenizer  ↑ 参数3: max_length
```

从这 3 行就能还原 PretrainDataset 的**标准实现骨架**（应该怎么做 + 为什么这么做）：

```python
# ==========================================
# PretrainDataset 标准实现（应该怎么做）
# ==========================================
import json, torch
from torch.utils.data import Dataset

class PretrainDataset(Dataset):
    """
    应该怎么做：接收 3 个参数 (data_path, tokenizer, max_length)
    为什么这么做：
      - data_path: 要告诉它 jsonl 文件在哪儿
      - tokenizer: 文本编码需要分词器实例（不是路径！训练脚本里 init_model 返回的 tokenizer 已经加载好）
      - max_length: 每条样本统一 pad/截断到这个长度，batch 才能拼成矩阵
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 340):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer.bos_token_id    # MiniMind: 1 = <|im_start|>
        self.eos_id = tokenizer.eos_token_id    # MiniMind: 2 = <|im_end|>
        self.pad_id = tokenizer.pad_token_id    # MiniMind: 0 = <|endoftext|>

        # Step 1: 读 jsonl → 每行取 data['text']
        # 为什么这么做：pretrain_hq.jsonl 每行是 {"text":"..."} 格式
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                self.samples.append(json.loads(line)["text"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]

        # Step 2: tokenizer.encode (add_special_tokens=False)
        # 为什么手动加：我们要精确定义 BOS/EOS 的位置（每篇文章一对），不让 tokenizer 自动乱加
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        # Step 3: 手动加 BOS + EOS
        # 为什么这么做：让模型学会段落边界（看到 BOS 知道新内容开始，看到 EOS 知道内容结束）
        tokens = [self.bos_id] + tokens + [self.eos_id]

        # Step 4: 截断 + Pad 到 max_length
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            valid_len = self.max_length
        else:
            valid_len = len(tokens)
            tokens = tokens + [self.pad_id] * (self.max_length - len(tokens))

        # Step 5: 构造 labels
        #   labels = input_ids.clone() → 所有真实 token 都算 loss
        #   labels[pad部分] = -100    → padding 位不算分
        # 为什么这么做：PyTorch F.cross_entropy 的 ignore_index=-100 约定，直接用框架特性
        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
        labels[valid_len:] = -100

        return input_ids, labels
```

### 4.2 SFTDataset：同样 3 参数，labels 构造 4 步走

同样看调用方式：

**[train_full_sft.py#L17](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L17)**：
```python
from dataset.lm_dataset import SFTDataset
```
**[train_full_sft.py#L92](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L92)**：
```python
parser.add_argument("--data_path", type=str, default="../dataset/sft_mini_512.jsonl", ...)
```
**[train_full_sft.py#L129](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L129)**：
```python
train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
```

**SFTDataset 标准实现骨架**（重点在 labels 的 4 步构造）：

```python
# ==========================================
# SFTDataset 标准实现（应该怎么做 + 为什么这么做）
# ==========================================
import json, torch
from torch.utils.data import Dataset

class SFTDataset(Dataset):
    """
    参数和 PretrainDataset 完全相同：(data_path, tokenizer, max_length)
    为什么接口一致？ → 方便训练脚本几乎一模一样（只是 import 的 Dataset 类不同）
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 340):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_id = tokenizer.bos_token_id    # 1 = <|im_start|>
        self.eos_id = tokenizer.eos_token_id    # 2 = <|im_end|>
        self.pad_id = tokenizer.pad_token_id    # 0 = <|endoftext|>

        # Step 1: 读 jsonl → 每行取 data['messages']（不是 text！是数组）
        # sft_mini_512.jsonl 每行是 {"messages":[{"role":"system",...},...]}
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                self.samples.append(json.loads(line)["messages"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]

        # Step ①：用 apply_chat_template 把 messages 展开成 input_ids
        # 为什么这么做：
        #   MiniMind 的 chat_template.jinja 定义了 messages→文本的标准格式（带<|im_start|>/<|im_end|>）
        #   直接用 tokenizer 的模板机制，不用自己手写字符串拼接（防出错）
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,          # 先拿到格式化后的字符串（方便调试），也可以直接 tokenize=True
            add_generation_prompt=False  # SFT 训练时不加 "assistant\n" 生成提示
        )
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        # Truncate 到 max_length（先截断，后面才好定位段边界）
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        valid_len = len(tokens)

        # Pad 到 max_length
        tokens = tokens + [self.pad_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(tokens, dtype=torch.long)

        # ================================================================
        # ★★★ labels 构造 4 步走（SFT 的灵魂！和 Pretrain 最大不同）★★★
        # ================================================================
        labels = input_ids.clone()   # Step ①：先 clone 成全真实值

        # 先获取两个关键 special token 的 id（识别段分界用）
        # bos_id = <|im_start|> = 每段（system/user/assistant）的开始标记
        # eos_id = <|im_end|>   = 每段的结束标记
        im_start_id = self.bos_id   # 1
        im_end_id = self.eos_id     # 2

        # Step ②：遍历 tokens，识别 "<|im_start|>X" 模式，定位每段的 role
        # 工作方式：
        #   - 只要看到一个 token == <|im_start|> (im_start_id)
        #   - 就看下一个 token 是什么（"system" "user" "assistant" 编码后的第一个 token）
        #   - 然后确定"当前段的 role 是什么"，决定这段的 label 设不设 -100
        i = 0
        current_role = None  # 'system' / 'user' / 'assistant'
        while i < valid_len:  # 只遍历真实内容区（PAD 区后面统一设）
            if tokens[i] == im_start_id:  # 找到段开头 <|im_start|>
                # <|im_start|> 后面紧跟的第一个普通 token 之前，通常有一个 role name（system/user/assistant）
                # 我们通过"查看这段开始后的几个 token 是否匹配 role name"来判断段类型
                # 更稳健的做法：decode 一小段判断 role，然后标记这段范围
                segment_start = i  # 段起点（包含 <|im_start|>）

                # 找到下一个 <|im_start|> 或末尾：这就是本段的结束位置
                segment_end = valid_len
                for j in range(i + 1, valid_len):
                    if tokens[j] == im_start_id:
                        segment_end = j
                        break

                # decode 本段的 role（取第 1 个 \n 之前的内容就是 role name）
                segment_text = self.tokenizer.decode(tokens[segment_start:segment_start + 10])
                # segment_text 的开头应该是 "<|im_start|>system" 或 "<|im_start|>user" 或 "<|im_start|>assistant"
                if segment_text.startswith("<|im_start|>system"):
                    current_role = "system"
                elif segment_text.startswith("<|im_start|>user"):
                    current_role = "user"
                elif segment_text.startswith("<|im_start|>assistant"):
                    current_role = "assistant"

                # Step ③：System / User 段 → labels 全部填 -100
                # 为什么这么做：这些是模型"应该看到但不用预测的内容"（卷头说明 + 题目）
                if current_role in ("system", "user"):
                    labels[segment_start:segment_end] = -100
                # Step ④：Assistant 段 → 保留真实值（不用改，因为 clone 过来就是真值）
                # 为什么这么做：这些才是模型需要学习输出的"答案"

                i = segment_end  # 跳到下一段开头
            else:
                i += 1

        # 最后：PAD 位置统一设 -100（和 Pretrain 一样）
        labels[valid_len:] = -100

        return input_ids, labels
```

### 4.3 SFT labels 构造流程图（6 行 ASCII）

```
messages = [system, user, assistant, user, assistant...]
    │
    ▼ Step 1: apply_chat_template
"<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n"
    │
    ▼ Step 2: tokenize + pad/truncate 到 max_length
input_ids:  [BOS,s,y,s,... EOS, BOS,u,s,e,r,...,EOS, BOS,a,s,s,i,s,t,...,EOS, PAD, PAD, ...]
    │
    ▼ Step 3: labels = input_ids.clone()
labels:     [BOS,s,y,s,... EOS, BOS,u,s,e,r,...,EOS, BOS,a,s,s,i,s,t,...,EOS, PAD, PAD, ...]
    │
    ▼ Step 4: 遍历，识别 system/user 段 → 填 -100
labels:     [-100,-100,...,-100, -100,-100,...,-100, BOS,a,s,s,i,s,t,...,EOS, -100,-100,...]
            └── SYSTEM=-100 ──┘└── USER=-100 ──┘└─ ASSISTANT=真值 ─┘└─ PAD=-100 ─┘
```

### 4.4 为什么 SFT **必须**做 mask？（不做会怎样？）

如果 SFT 中 System/User 段也用真实 id（不设 -100），会有 3 个大问题：

1. **训练效率低**：模型花大量算力去学习"默写 System prompt 的原文""默写 User 问题的原文"——这些都是完全没用的能力，浪费 GPU 时间
2. **回复质量下降**：模型可能学歪了，推理时自己输出 `<|im_start|>system\n你是优秀数学老师<|im_end|>` 这种段（把 System 段当作"也要生成的内容"）
3. **Loss 被稀释**：System/User 段的 loss 通常比 Assistant 段小（格式固定容易学），导致总 loss 看起来很小，但真正关心的"答题能力"其实没学好——loss 假象

---

## 5. 🔧 动手实验：手写伪 SFTDataset（40 行，直接可跑）

**实验目标**：用 MiniMind 自带 tokenizer，对一条样例对话：
1. 用 `apply_chat_template` 拿到 input_ids
2. 手动构造 labels（system=-100, user=-100, assistant=真值）
3. 逐位置打印对比，让你**亲眼**看见 label mask 的效果
4. （附加）用 F.cross_entropy 对比 SFT mask vs 全 mask 的 CE 数值差

```python
# ===================================================================
#  动手实验：伪 SFTDataset —— 手算 label mask
#  运行方式：在项目根目录下执行 python _mini_sft_dataset_demo.py
# ===================================================================
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoTokenizer

# ====== 1. 加载 MiniMind 自带 tokenizer ======
tok = AutoTokenizer.from_pretrained(
    os.path.join(os.path.dirname(__file__), "model")
)
IM_START = tok.bos_token_id       # 1 = <|im_start|>
IM_END = tok.eos_token_id         # 2 = <|im_end|>
PAD = tok.pad_token_id            # 0 = <|endoftext|>
print(f"✅ tokenizer 加载完毕: bos={IM_START}, eos={IM_END}, pad={PAD}")

# ====== 2. 一条样例对话 ======
messages = [
    {"role": "system",    "content": "你是优秀数学老师"},
    {"role": "user",      "content": "1+1等于几"},
    {"role": "assistant", "content": "等于2"}
]

# ====== 3. apply_chat_template → input_ids ======
text_formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
input_ids_list = tok.encode(text_formatted, add_special_tokens=False)
print(f"\n📝 apply_chat_template 后的原始文本（{len(input_ids_list)} tokens）:")
print(text_formatted)
print(f"input_ids: {input_ids_list}")

# ====== 4. ★ 手动构造 labels（核心！）★ ======
labels = input_ids_list.copy()

i = 0
N = len(input_ids_list)
while i < N:
    if input_ids_list[i] == IM_START:
        segment_start = i
        segment_end = N
        for j in range(i + 1, N):
            if input_ids_list[j] == IM_START:
                segment_end = j
                break
        seg_decode = tok.decode(input_ids_list[segment_start:segment_start + 10])
        if seg_decode.startswith("<|im_start|>system") or seg_decode.startswith("<|im_start|>user"):
            for k in range(segment_start, segment_end):
                labels[k] = -100
        i = segment_end
    else:
        i += 1

# ====== 5. 逐位置打印对比（关键！）======
pd_label = lambda v: f"{v:>6}"
print(f"\n{'位置':>3} | {'token_id':>8} | {'label':>6} | {'decode':>10} | 算CE? | 段落")
print("-" * 75)
seg_name = "?"
for pos in range(len(input_ids_list)):
    tok_id = input_ids_list[pos]
    lab = labels[pos]
    dec = tok.decode([tok_id]).replace('\n', '\\n')
    # 判断段类型（遇到新的 IM_START 就判断）
    if tok_id == IM_START:
        rest = tok.decode(input_ids_list[pos:pos+10])
        if rest.startswith("<|im_start|>system"):    seg_name = "SYSTEM"
        elif rest.startswith("<|im_start|>user"):    seg_name = "USER"
        elif rest.startswith("<|im_start|>assistant"): seg_name = "ASSISTANT"
    ce = " ✅ " if lab != -100 else " ❌ "
    print(f"{pos:>3} | {tok_id:>8} | {pd_label(lab)} | {dec:>10} | {ce}  | {seg_name}")

# ====== 6. 附加：跑一遍 F.cross_entropy 对比 ======
import torch.nn.functional as F
input_ids = torch.tensor([input_ids_list], dtype=torch.long)
labels_t = torch.tensor([labels], dtype=torch.long)

# 模拟 MiniMindForCausalLM 内部的 shift + CE
# 注意：真实 logits 是模型输出，这里用随机 logits 演示 mask 的效果
torch.manual_seed(42)
V = tok.vocab_size
fake_logits = torch.randn(1, len(input_ids_list), V)  # 随机预测

shift_logits = fake_logits[:, :-1, :].contiguous()
shift_labels = labels_t[:, 1:].contiguous()

# SFT mask（我们构造的 labels）
sft_loss = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)

# 对比：全位置都算（相当于 Pretrain 模式算 labels 全是真值）
labels_all_real = torch.tensor([input_ids_list], dtype=torch.long)[:, 1:].contiguous()
all_loss = F.cross_entropy(shift_logits.view(-1, V), labels_all_real.view(-1), ignore_index=-100)

print(f"\n📊 Cross Entropy 对比（随机 logits 演示）:")
print(f"  全位置算 Loss (Pretrain 模式): {all_loss.item():.4f}  （算 {shift_labels.view(-1).numel()} 个位置）")
sft_count = (shift_labels.view(-1) != -100).sum().item()
print(f"  SFT mask 算 Loss (只算 Assistant): {sft_loss.item():.4f}  （只算 {sft_count} 个位置）")
print(f"\n💡 观察：SFT 的有效位置更少（只算答案），Loss 更集中在"答题能力"上 ✅")
print("\n🎊 实验完成！你已经亲手构造了 SFT 的 labels mask！")
```

**预期输出（节选）**：

```
✅ tokenizer 加载完毕: bos=1, eos=2, pad=0

📝 apply_chat_template 后的原始文本（约 30 tokens）:
<|im_start|>system
你是优秀数学老师<|im_end|>
<|im_start|>user
1+1等于几<|im_end|>
<|im_start|>assistant
等于2<|im_end|>

位置 | token_id |  label |     decode | 算CE? | 段落
---------------------------------------------------------------------------
  0 |        1 |   -100 | <|im_start|> |  ❌   | SYSTEM
  1 |       XX |   -100 |       system |  ❌   | SYSTEM
  2 |       XX |   -100 |         \n |  ❌   | SYSTEM
  3 |       XX |   -100 |         你  |  ❌   | SYSTEM
...（SYSTEM 段全是 -100）...
 10 |        1 |   -100 | <|im_start|> |  ❌   | USER
 11 |       XX |   -100 |        user |  ❌   | USER
...（USER 段全是 -100）...
 20 |        1 |      1 | <|im_start|> |  ✅   | ASSISTANT
 21 |       XX |     XX |  assistant |  ✅   | ASSISTANT
 22 |       XX |     XX |        等  |  ✅   | ASSISTANT
 23 |       XX |     XX |        于  |  ✅   | ASSISTANT
 24 |       XX |     XX |         2  |  ✅   | ASSISTANT
 25 |        2 |      2 |   <|im_end|> |  ✅   | ASSISTANT

📊 Cross Entropy 对比（随机 logits 演示）:
  全位置算 Loss (Pretrain 模式): 11.xxxx  （算 29 个位置）
  SFT mask 算 Loss (只算 Assistant): 12.xxxx  （只算 ~6 个位置）
```

> 💡 **思考**：为什么 SFT 的 loss 数值反而略大？因为全位置模式里 SYSTEM/USER 段的"固定格式预测"（如预测换行、`\n` 这种容易的 token）拉低了平均 loss，但这些**容易预测的 token 学了也没用**——SFT 把它们去掉，留下的 Assistant 段都是难学的"语义内容"，loss 更真实地反映了"答题能力"。

---

## 6. ❓ 检查问题（至少做对 3 道才算过关）

### Q1：Pretrain 中 PAD 位的 label 填什么？为什么？

> **答**：填 **-100**。因为 `F.cross_entropy(ignore_index=-100)`（见 [model_minimind.py#L459](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L459)）的约定——只要 label 是这个魔法值，PyTorch 就自动跳过这个位置：不算 loss，也不传梯度。PAD 是凑矩阵长度用的"假 token"，根本不该让模型去学"PAD 后面接什么"。

---

### Q2：SFT 中 User 段为什么也要 label=-100？它不是 System 呀？

> **答**：因为 User 的问题是"**模型应该看到的输入**"，不是"模型应该输出的答案"。
>
> 考试比喻：你参加数学考试，卷面上印着「第 1 题：1+1=？」——你**需要读题（看见 User 段）**，但**不需要把题目再默写一遍（不用预测 User 段）**。老师批改时只看答题区写的"=2"对不对，不会因为你没在答题区里把"1+1=？"再抄一遍而扣你分。
>
> 同理：模型推理时 User 段是用户传入的（不是模型生成的），训练时也没必要让模型学"预测 User 说什么"。

---

### Q3：SFT 的 System/User 段在 attention mask 里要不要 mask（设为 0）？为什么？

> **答**：**千万不要！Attention mask 全设 1（全看得见），只在 label mask 上动手。**
>
> 这是 Attention Mask 和 Label Mask 的**根本区别**：
>
> | 机制 | 作用 | System/User 段取值 | 比喻 |
> |------|------|-------------------|------|
> | Attention Mask | 模型**看不看得见**这个 token（注意力能不能打到它） | = 1（看得见！） | 考试时卷头、题目要不要印在卷子上？当然要印！ |
> | Label Mask (=-100) | CE Loss **算不算分**这个位置 | = -100（不算分） | 批改时题目算不算分？不算！只看答案对不对 |
>
> ❌ **反面教材**：如果你把 System/User 段 attention mask 设为 0，相当于考试时用黑胶布把卷头和题目都贴住——模型只看到自己的 Assistant 区，根本不知道自己在回答什么问题、要遵守什么规则，输出当然是乱的。

---

### Q4：如果 SFT 不小心把 Assistant 段也写成了 -100 会怎么样？这是真实存在的 Bug 吗？

> **答**：**这是 SFT 训练最常见的 Bug，没有之一。**结果就是：
>
> - 训练时 `loss` 全程是 **0.0000** 或接近 0（因为 CE 跳过了所有位置）
> - 模型**啥也学不到**（没有梯度更新，权重不变）
> - 但 loss 曲线看起来特别"完美"（一条 0 的水平线），初学者很容易被迷惑，以为"模型训得很好"
>
> 🚨 **调试技巧**：SFT 训练开始前，一定要打印 1 条样本的 labels 数组，数一下「不是 -100 的位置有几个」——如果 0 个，或者比例极低（< 10% 甚至 0），100% 是 labels 构造逻辑写反了（把 Assistant 也设成了 -100）。

---

### Q5（附加题）：为什么 SFT 训练的 learning_rate 通常比 Pretrain 小很多？
（提示：查看 [train_pretrain.py#L79](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L79) 默认 lr=5e-4，[train_full_sft.py#L80](file:///Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py#L80) 默认 lr=1e-6）

> **答**：3 个原因：
> 1. **模型已经训过了**：SFT 是在 Pretrain 权重基础上做的，模型已经有语言能力了，只需要"微调方向"，不需要大学习率重新学
> 2. **数据量小**：SFT 数据量（几千~几万条）通常远小于 Pretrain 数据量（几百万~几十亿条），大 lr 会在小数据集上过拟合 + 灾难性遗忘（把之前学的通用语言能力忘了）
> 3. **只学一小部分位置**：SFT 的有效 token（Assistant 段）占比很低（通常 < 30%），梯度虽然稀疏但方向更准，用小 lr 足够稳定更新

---

## 7. 📝 今日总结

### 📋 Pretrain vs SFT label mask 对比总表

| 段落 / 位置 | Pretrain label 值 | Pretrain 算 CE? | SFT label 值 | SFT 算 CE? |
|------------|-------------------|----------------|--------------|------------|
| **System Prompt** | 真实 token id | ✅ 算 | **-100** | ❌ 不算 |
| **User 问题** | 真实 token id | ✅ 算 | **-100** | ❌ 不算 |
| **Assistant 答案** | 真实 token id | ✅ 算 | 真实 token id | ✅ 算 |
| **PAD 填充** | **-100** | ❌ 不算 | **-100** | ❌ 不算 |

### ⚠️ Attention Mask vs Label Mask 再强调（初学者最容易混淆）

| 概念 | 控制什么 | 考试比喻 | SFT 中 System/User 段 |
|------|---------|---------|----------------------|
| **Attention Mask** | 模型**能不能看到**这个 token（注意力可达性） | 卷子上这部分有没有被黑胶布贴住 | ✅ =1（看得见！贴住就不知道题目了） |
| **Label Mask** (= -100) | CE Loss **计不计算**这个位置的预测误差 | 老师改卷时这部分要不要打分 | ❌ =-100（不打分！只改答题区） |

### 🔑 一句话记牢

> **Pretrain 全学（除了 PAD），SFT 只学 Assistant 段（System/User/PAD 全 -100，Attention 全看得见）。**

### 🧠 下节课预告

接下来我们会学「LoRA 微调为什么只训 Wq/Wk/Wv/Wo 矩阵？为什么冻结 embedding 和 LM Head？」——到时候你会发现：今天学的「SFT Dataset 只算 Assistant 段 Loss」这个思想，和 LoRA「只训一小部分参数」的思想是一脉相承的：**SFT 的核心就是"用最小的代价（最少数据、最少算力、最少参数更新）把预训练模型的输出方向掰对齐到对话任务上"**。
