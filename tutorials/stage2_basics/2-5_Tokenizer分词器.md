# 第2阶段 第5课：Tokenizer 分词器 —— 汉字怎么变成数字

> 📍 源码位置：
> - Tokenizer 加载：[trainer_utils.py#L129-L132](file:///Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py#L129-L132)
> - Tokenizer 文件：`model/tokenizer.json`、`model/tokenizer_config.json`

---

## 1. 🎯 学习目标

1. 为什么模型只认数字不认汉字？Tokenizer 怎么把文字变成数字序列？
2. 什么是 BPE？为什么不直接一个字当一个 token？
3. 三个特殊 token `<|endoftext|>` / `<|im_start|>` / `<|im_end|>` 分别有什么用？

---

## 2. 🍎 生活比喻

### 为什么不能按"字"切？

看这两句话：

```
"我喜欢自然语言处理"  → 我/喜/欢/自/然/语/言/处/理   （9个单位）
"I love NLP"         → I/ /l/o/v/e/ /N/L/P        （10个单位）
```

看上去挺合理？但考虑下面两个问题：

1. **英语单词太长**：`"antidisestablishmentarianism"` 按字母切有28个字母！但如果把它当一个词只占 1 个 token，效率提升28倍。
2. **中文常用搭配**：`"人工智能"` 如果当成一个整体 token，而不是 4 个单字，模型一看就知道"AI"这个概念，不用再从4个字拼起来。

所以大模型**不是按字切，也不是按词切，而是按"子词（subword）"切**。

### BPE（Byte Pair Encoding）是什么？

想象你是一个老师，手里有一本语文课本：

**第1步**：把所有字拆开，频率统计。比如所有内容都拆成单字，你看到"的"出现1000次，"你"出现900次……

**第2步**：找**最常连在一起出现的一对**，把它们合并成一个新符号。比如"人工"经常在一起，就合并成 `[人工]`。

**第3步**：重复第2步 N 次，直到你积累了**词表大小**那么多符号（MiniMind是 6400 个）。

结果就是：
- 高频词（"人工智能"）→ 整个是一个 token
- 中频词（"学习"）→ 也许是一个 token，也许拆成2个子词
- 生僻词/罕见词 → 拆成单字
- 从来没见过的字符 → 拆成字节（byte），保证 OOV（未登录词）也能表示

---

### 三个特殊 token

| Token | ID | 作用 | 什么时候出现 |
|-------|----|------|-------------|
| `<|endoftext|>` | 0 | 文档分隔符 | 一段话的开始/结束，预训练里不同文章之间用它隔开 |
| `<|im_start|>` | 1 | 聊天消息开始 | ChatML 格式：`<|im_start|>user\n你好<|im_end|>` |
| `<|im_end|>` | 2 | 聊天消息结束 | 上面这个格式的结束标记 |

（ChatML 是 Chat Markup Language 的缩写，是 OpenAI 风格的聊天协议。）

---

## 3. 📐 数学/算法原理

BPE 的完整算法（理解个大概就行）：

```
输入：训练文本语料 T，目标词表大小 V
输出：词表 merges 规则（怎么合并的顺序）

1. 初始化：把 T 所有文本按 Unicode 字符拆开
   词表初始 = {所有出现过的字符}  （几百个而已）

2. 当 len(词表) < V：
   a) 统计所有相邻对 (a, b) 的出现频率
   b) 找频率最高的那一对 (best_a, best_b)
   c) 把它们合并成新符号 "ab"，加入词表
   d) 把 T 里所有 "a b" 替换成 "ab"

3. 输出所有合并规则（几百个字符合并到 V=6400 大约要 5000+ 次合并）
```

**为什么 MiniMind 的词表是 6400？**
- 中文单字常用的大概 5000 个
- 加上常用搭配、英文常用词、标点……6400 够表达绝大多数内容
- 词表太小 → 一句话拆成很多 token，慢、上下文装不下
- 词表太大 → Embedding/LM Head 参数爆炸，显存不够

MiniMind 选 6400 是**对小模型友好的折中**（GPT-2是5万，LLaMA是3.2万，中文更适合用小词表）。

---

## 4. 💻 源码逐行精解

### 4.1 Tokenizer 加载（trainer_utils.py#L129-L132）

```python
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', ...):
    # L130-L131: 把相对路径转成绝对路径（内部函数，之前读过）
    tokenizer_path = _resolve_path(tokenizer_path)

    # L132: 核心一行！从 pretrained 路径加载 tokenizer
    # AutoTokenizer 会自动去 tokenizer_path 下面找：
    #   - tokenizer.json        ← BPE 的合并规则、词表
    #   - tokenizer_config.json ← 特殊token配置、chat_template配置
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
```

### 4.2 打开 tokenizer.json 看看（可选）

`model/tokenizer.json` 是 HuggingFace 格式，核心字段：

```json
{
  "model": {
    "type": "BPE",
    "vocab": {
      "<|endoftext|>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "!": 3,
      "\"": 4,
      ...（6400个条目，每个子词一个ID）
    },
    "merges": [
      ["人", "工"],     ← 先合并这个
      ["学", "习"],     ← 再合并这个
      ...（几千条合并规则，按顺序来）
    ]
  }
}
```

### 4.3 Tokenizer 实际用法例子

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("../model")

# ===== 编码 encode：文字 → 数字 =====
text = "你好，我正在学习MiniMind大模型！"
ids = tokenizer.encode(text)
print("原始文本：", text)
print("Token IDs：", ids)
print("解码回去：", tokenizer.decode(ids))
print("每个 token 是什么：", tokenizer.convert_ids_to_tokens(ids))

# ===== 解码 decode：数字 → 文字 =====
# 顺便看看特殊 token
chat_text = """<|im_start|>user
你好呀<|im_end|>
<|im_start|>assistant
你好，有什么能帮你的？<|im_end|>"""
chat_ids = tokenizer.encode(chat_text)
print("\n聊天格式的IDs：", chat_ids)
# 看看 token 1 和 2 是不是 <|im_start|> 和 <|im_end|>
for idx in chat_ids:
    if idx < 3:
        print(f"  ID {idx} = {tokenizer.decode([idx])!r}")

# ===== apply_chat_template：自动拼聊天模板 =====
messages = [
    {"role": "user", "content": "1+1等于几"},
    {"role": "assistant", "content": "等于2"},
    {"role": "user", "content": "那2+3呢"},
]
rendered = tokenizer.apply_chat_template(messages, tokenize=False)
print("\nChat Template 渲染后：")
print(rendered)
# 输出应该类似：<|im_start|>user\n1+1等于几<|im_end|>\n<|im_start|>assistant\n等于2<|im_end|>\n...
```

---

## 5. 🔧 动手实验

```python
from transformers import AutoTokenizer
import os, json

# 1. 加载 tokenizer
tokenizer_path = os.path.join(os.path.dirname(__file__), "..", "model")
tokenizer_path = os.path.abspath(tokenizer_path)
tok = AutoTokenizer.from_pretrained(tokenizer_path)

print("="*60)
print("📋 Tokenizer 基本信息")
print(f"词表大小: {tok.vocab_size}")
print(f"特殊token bos: id={tok.bos_token_id}, val={tok.bos_token}")
print(f"特殊token eos: id={tok.eos_token_id}, val={tok.eos_token}")
print(f"特殊token pad: id={tok.pad_token_id}, val={tok.pad_token}")
print("="*60)

# 2. 测试各种中文/英文混合文本
test_texts = [
    "今天天气真好！",
    "Hello, how are you?",
    "我正在学习AI，特别是LLM（大语言模型）。",
    "比特币价格上涨，GPU销量激增100%！",
    "antidisestablishmentarianism",  # 英文超长词
]

for text in test_texts:
    ids = tok.encode(text)
    tokens = tok.convert_ids_to_tokens(ids)
    print(f"\n📝 {text}")
    print(f"   Token数: {len(ids)}, tokens: {tokens}")

# 3. 手动看 tokenizer.json 的前几条 merge 规则
json_path = os.path.join(tokenizer_path, "tokenizer.json")
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)
merges = data["model"]["merges"]
print(f"\n🔧 BPE 合并规则总共有 {len(merges)} 条，前10条是：")
for i, m in enumerate(merges[:10]):
    print(f"   [{i}] {m[0]!r} + {m[1]!r} → {m[0]+m[1]!r}")
print("后5条（最后合并的都是最稀有的搭配）：")
for i, m in enumerate(merges[-5:]):
    print(f"   [{len(merges)-5+i}] {m[0]!r} + {m[1]!r} → {m[0]+m[1]!r}")

# 4. 验证 OOV 也能表示（生僻字也能切）
rare = "𬺡𬺢𬺣"  # 特别生僻的 Unicode 字
ids_rare = tok.encode(rare)
print(f"\n🔍 生僻字 {rare!r} 切成了 {len(ids_rare)} 个 token")
print("   decode回去:", tok.decode(ids_rare))
print("   token具体:", tok.convert_ids_to_tokens(ids_rare))
```

---

## 6. ❓ 检查问题

**Q1**：词表大小 V 设大一点（比如10万）有什么优缺点？

> 答：
> - 优点：一句话拆出来的 token 数变少，上下文中能装更多内容，Embedding 表达更强
> - 缺点：Embedding 层（V×H）和 LM Head（H×V）参数变多。V=64000比6400多10倍 → 这两层参数多10倍 → 显存/训练时间暴增
> - 对小模型（MiniMind）来说，6400 刚刚好，又能表达中文，参数又少

**Q2**：`<|im_start|>` 和 `<|endoftext|>` 有什么区别？混着用会怎样？

> 答：
> - `<|endoftext|>` (ID 0) = 文档/段落分隔符，pretrain 里把不同文章隔开
> - `<|im_start|>` (ID 1) = 聊天消息开头 + role，SFT/Chat 用
> - `<|im_end|>` (ID 2) = 聊天消息结束
>
> 混着用 = 模型会混乱。比如 pretrain 时模型学到 `<|endoftext|>` 后是下一篇文章的开头；SFT 时如果你误把它当消息开头，模型就不知道该续写什么了。

**Q3**：为什么 BPE 能处理未见过的词（OOV）？哪怕生僻字也能编码？

> 答：因为 BPE 的底层是"字节级"（ByteLevel 预分词），任何字符最终都可以退化成 UTF-8 字节表示。每个字节 0-255 都是词表里的条目，所以最坏情况把一个字拆成 3-4 个字节 token，总能表示出来。

---

## 7. 📝 今日总结

```
"今天真开心"
    ↓ Tokenizer.encode()
┌───────────────────────────────────────┐
│ Step1: 按合并规则切开（BPE）           │
│   "今天"+"真"+"开心" → 3个 subword    │
└───────────────────────────────────────┘
    ↓ 查词表 vocab:
     今天 → ID 2480
     真   → ID 672
     开心 → ID 1345
    ↓
[2480, 672, 1345]  ← 模型只认这个！

模型输出 [672, 1345, ...]
    ↓ Tokenizer.decode()
"真开心……"  ← 变回文字
```

**一句话**：Tokenizer = 文字 ↔ 数字的翻译官，用 BPE 算法把"字"切成"子词"再编号。高频词少切、低频词多切、生僻字节兜底，让模型在效率和表达力之间找到平衡。

---

## 🎉 第二阶段完成！

恭喜你把大模型的 5 大基础工具都搞明白了：

- ✅ RMSNorm：拉平数值尺度，训练更稳
- ✅ RoPE：给向量旋转角度，编码位置信息
- ✅ 交叉熵：衡量"答得准不准"的罚分函数
- ✅ 优化器+学习率：盲人下山策略，一步步走到 Loss 谷底
- ✅ Tokenizer：文字和数字的双向翻译官

现在你可以挑战**第三阶段：Attention 和 MLP 核心组件**了！那里有大模型真正的灵魂——注意力机制。💪
