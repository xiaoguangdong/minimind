# 第7阶段第1课：BPE 分词器训练原理 & 为什么不建议重训

> 前置知识：建议先学习第2阶段第5课《Tokenizer分词器》，了解 tokenizer 的基本作用
> 对应源码：`trainer/train_tokenizer.py`

---

## 1. 🎯 学习目标

完成本课学习后，你将能：

1. **理解 BPE 合并原理**：掌握 Byte Pair Encoding 算法的4个核心步骤，知道"词表"是怎么从0到6400一步步长出来的
2. **看懂训练脚本流程**：能独立阅读 `train_tokenizer.py` 的每一行代码，知道每个参数的作用
3. **理解"不建议重训"的原因**：明白为什么 MiniMind 开头第一句就警告"别重训 tokenizer"，理解"社区复用性"这5个字的分量

> 🔑 一句话总结本课：**LoRA 是给模型装外挂，tokenizer 是给模型换语言。** 外挂随便装，语言不能乱换。

---

## 2. 🍎 生活比喻

### 比喻一：BPE = 幼儿园学汉字的过程

想象你是一个幼儿园小朋友，正在学说话：

| 阶段 | 会什么 | 对应 BPE 步骤 |
|------|--------|---------------|
| 第1天 | 只会26个英文字母（a, b, c...）+ 几个中文笔画 | 初始词表 = 256 个单字节 |
| 第1个月 | 发现"妈"和"妈"总是一起出现，把它们拼成"妈妈" | 统计相邻 pair，合并最高频的那个 |
| 第3个月 | 发现"爸爸""妈妈""吃饭"这些词组合出现频率最高，都当作一个"积木"来记 | 不断合并，词表越变越大 |
| 上小学前 | 你脑子里存了 6400 个常用"积木"（字+词+常用短语） | 达到 VOCAB_SIZE=6400，停止训练 |

**核心思想**：**越长的、越常用的组合，越先学。** 比如"我爱北京天安门"里，"北京"是高频词，先合成一个 token；"天安门"也是高频词，又合成一个 token。最终这句话可能只需要 3-4 个 token 就能表示，而不是拆成7个单独的字。

### 比喻二：tokenizer 一致 = 大家说同一种语言

想象你和朋友做了一套"密码本"来传纸条：

- **你的密码本**：狗=2333，猫=2334，吃=100
- **朋友的密码本**：狗=1888，猫=999，吃=520

结果：你写了张纸条 `[2333, 100, 2334]`（狗吃猫），朋友拿到手一看，按他的密码本翻译出来是"XXX吃YYY"，**完全对不上！**

这就是 tokenizer 的问题：

> 🚨 **你用 6400 词表训好的 MiniMind 模型，别人用 8000 词表的 tokenizer 去加载，结果就是"鸡同鸭讲"——词 embedding 层的每一行都对应错了，输出完全是乱码。**

更严重的是：整个社区（HuggingFace、ModelScope）大家都在互相分享模型权重。如果每个人都用自己训的 tokenizer，那模型权重就彻底没法共享了——你下载别人的模型，还得先下载他的 tokenizer，还要保证词表顺序完全一致……这就像全世界人说话用不同的字典，根本没法交流。

---

## 3. 📐 原理详解

### 3.1 BPE 合并算法 4 步走

**BPE（Byte Pair Encoding，字节对编码）** 是目前几乎所有大模型（GPT、LLaMA、Qwen、MiniMind）都在用的分词算法。它的核心思路特别简单，就4步：

#### 第①步：初始化词表 = 所有单字节

```
初始词表（256个）：
┌─────────────────────────────────────┐
│  0x00, 0x01, ..., 0xFF  (256个字节)  │
│  + 3个特殊 token（共259个）           │
└─────────────────────────────────────┘
```

任何一个 Unicode 字符（中文、英文、emoji、阿拉伯文……）都可以用 UTF-8 编码成 1~4 个字节。所以**从理论上讲，只要有这 256 个字节，就能表示世界上任何文字**——这就是 ByteLevel 版 BPE 天然无 OOV（Out-Of-Vocabulary，词表外）的秘密。

#### 第②步：统计所有相邻 pair 的出现次数

假设我们有语料：`"我爱中国我爱中国我爱北京"`

先按字节切（简化起见用字代替）：
```
[我, 爱, 中, 国, 我, 爱, 中, 国, 我, 爱, 北, 京]
```

统计相邻 pair：
```
(我,爱) → 出现 3 次  ← 最高频！
(爱,中) → 出现 2 次
(中,国) → 出现 2 次
(我,爱) → 又是这个，加起来3次了
(爱,北) → 出现 1 次
(北,京) → 出现 1 次
```

#### 第③步：把次数最多的 pair 合并，加入词表

找到最高频的 `(我,爱)`，把它合并成新 token `"我爱"`，加入词表：
```
词表现在有 260 个了（256字节 + 3特殊 + 1个新合成）
```

然后把语料中所有的 `(我,爱)` 替换成 `"我爱"`：
```
[我爱, 中, 国, 我爱, 中, 国, 我爱, 北, 京]
```

#### 第④步：重复 ②→③，直到词表大小达到上限

继续统计 pair：
```
(我爱,中) → 2次
(中,国)   → 2次
(我爱,北) → 1次
(北,京)   → 1次
```

这次有两个 pair 都是2次，随便选一个（比如按字节顺序选 `(我爱,中)`），合并成 `"我爱中"`，加入词表……

就这样一轮一轮合并下去，直到词表数量达到 `VOCAB_SIZE=6400`，训练停止！

> 💡 **BPE 为什么叫"字节对编码"**：最原始的 BPE 是在**字节**级别做合并的，不是在字级别。所以一个中文字符（3个UTF-8字节）可能会被拆成3个字节，然后和隔壁字的字节拼成新 token。

### 3.2 特殊 tokens 位置为什么固定 0,1,2？

MiniMind 的 tokenizer 强制规定：

| ID | Token | 作用 |
|----|-------|------|
| **0** | `<|endoftext|>` | 文本结束标记 + padding（补齐序列用） |
| **1** | `<|im_start|>` | 对话开始标记（ChatML 格式） |
| **2** | `<|im_end|>` | 对话结束标记（ChatML 格式） |

**为什么非要 0,1,2，不能改成 10,20,30 吗？** 原因有3个：

1. **chat_template 通用**：`apply_chat_template()` 是 HuggingFace 的标准函数，它生成 `<|im_start|>system\n...<|im_end|>` 这样的字符串。如果特殊 token 的 id 不固定，A 模型的 chat_template 在 B 模型上 tokenize 出来的 id 就不一样。

2. **padding 要在最前面**：`<|endoftext|>` 同时当 pad token 用，而 PyTorch 的 `nn.Embedding` 的 padding_idx 通常设为0，这样 pad 位置的 embedding 永远是0向量，不影响计算。

3. **社区约定**：几乎所有开源模型（GPT-2、LLaMA、Qwen）都把 `<|endoftext|>` 放在 id=0 的位置，这是一个不成文的约定。你改了，别人的脚本、工具、checkpoint 转换代码都会出错。

---

## 4. 💻 源码逐行精解

对应文件：`trainer/train_tokenizer.py`，行号严格对应 L7-L127

---

### L7-L9：常量定义——为什么选 6400？

```python
# L7
DATA_PATH = '../dataset/pretrain_hq.jsonl'
# L8
TOKENIZER_DIR = '../model_learn_tokenizer/'
# L9
VOCAB_SIZE = 6400
```

逐行解析：

| 行号 | 代码 | 解释 |
|------|------|------|
| L7 | `DATA_PATH` | 训练语料路径，jsonl 格式（每行一个 JSON），MiniMind 用的是高质量预训练数据 |
| L8 | `TOKENIZER_DIR` | 训练好的 tokenizer 保存目录，注意是 `model_learn_tokenizer`（学习用），不是 `model`（正式用） |
| L9 | `VOCAB_SIZE = 6400` | **词表大小=6400**。这个数字怎么来的？ |

**为什么是 6400，不是更大的 32000 呢？**

- **小模型的权衡**：MiniMind 参数量只有 ~1B 甚至更小。embedding 层大小 = `vocab_size × hidden_dim`。如果 vocab_size=32000，hidden_dim=768，那 embedding 层就有 `32000×768 ≈ 24M 参数`，占了整个模型的很大一部分。
- **够用就行**：6400 个 token 对于中文+英文混合场景已经完全够用了——常用中文 3000 字+常用英文词+数字符号，再加上合并出来的常用词组，6400 绰绰有余。
- **行业参考**：大模型（7B 以上）一般用 32000~64000（GPT-3 是 50257，LLaMA 是 32000，Qwen2 是 152064）；小模型可以酌情减小。

---

### L11-L16：get_texts——从 jsonl 读取语料

```python
# L11
def get_texts(data_path):
    # L12
    with open(data_path, 'r', encoding='utf-8') as f:
        # L13
        for i, line in enumerate(f):
            # L14
            if i >= 10000: break
            # L15
            data = json.loads(line)
            # L16
            yield data['text']
```

逐行解析：

| 行号 | 代码 | 解释 |
|------|------|------|
| L11 | `def get_texts(data_path)` | 定义生成器函数，返回一个迭代器（节省内存，不用一次性全读进内存） |
| L12 | `with open(...)` | 打开 jsonl 文件，指定 utf-8 编码（避免中文乱码） |
| L13 | `for i, line in enumerate(f)` | 逐行读，i 是行号计数 |
| L14 | `if i >= 10000: break` | **实验性限制**：只读前 10000 行。BPE 训练其实不需要全量数据，10000 行高质量文本已经足够学到稳定的合并规则了。正式训练时可以去掉这行 |
| L15 | `data = json.loads(line)` | 把每行 JSON 字符串解析成 Python dict，结构大概是 `{"text": "xxx", "source": "xxx"}` |
| L16 | `yield data['text']` | 用 yield 返回 text 字段（**生成器模式**，一次返回一条，省内存） |

> 💡 **为什么用 yield 而不是 return list？** 如果你有 1000 万行语料，全部加载到 list 里可能占几十 GB 内存。yield 是"惰性求值"——训练器要一条，才生成一条，内存占用几乎为0。

---

### L18-L36：train_tokenizer 核心函数

#### L19：创建 BPE Tokenizer

```python
# L19
tokenizer = Tokenizer(models.BPE())
```

- 用 HuggingFace `tokenizers` 库（注意不是 transformers 库，是更底层的 `tokenizers` Rust 实现）创建一个空的 Tokenizer。
- `models.BPE()` 表示底层模型是 BPE 算法（可选的还有 WordPiece、Unigram 等，但 BPE 是事实标准）。

#### L20：设置预分词器——ByteLevel 是关键！

```python
# L20
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
```

这是非常重要的一行，单独拿出来讲：

**什么是 pre_tokenizer？** 就是在 BPE 合并之前，先把文本"切一刀"的规则。比如按空格切、按标点切……

**为什么选 ByteLevel？**

普通的 BPE 按字/词切，遇到不认识的字直接 OOV 报错。但 **ByteLevel 是按 UTF-8 字节切分**：

```
"你好" → UTF-8 编码 → [0xE4, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD] → 6个字节
```

这6个字节全部在 0x00~0xFF（256个）范围内，所以**不管遇到什么奇怪字符（包括生僻字、emoji、阿拉伯文、楔形文字……），都能拆成字节表示**——天然无 OOV！

**参数 `add_prefix_space=False` 是什么意思？**

- `True`（GPT-2 默认）：在每个文本开头自动加一个空格。这样 "Hello" 和 " hello" 会被分成不同的 token（后者带空格前缀）。
- `False`（MiniMind 用这个）：不在开头加空格。**什么时候 True 会出问题？** 做中文分词时，中文之间没有空格，如果你加了 prefix_space，句子第一个字前面会多出一个看不见的空格字节，导致 token id 偏移，chat_template 拼出来的对话格式也会乱。

#### L21-L26：配置 BpeTrainer——3 个特殊 token 顺序不能乱！

```python
# L21
trainer = trainers.BpeTrainer(
    # L22
    vocab_size=vocab_size,
    # L23
    special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    # L24
    show_progress=True,
    # L25
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    # L26
)
```

逐参数解析：

| 行号 | 参数 | 解释 |
|------|------|------|
| L22 | `vocab_size=vocab_size` | 目标词表大小 6400，合并到这么多就停 |
| L23 | `special_tokens=[...]` | **重中之重！** 这三个 token 的**顺序决定了 id**：第一个就是 id=0，第二个 id=1，第三个 id=2。顺序错了，id 就全错了！ |
| L24 | `show_progress=True` | 显示训练进度条（好看） |
| L25 | `initial_alphabet=ByteLevel.alphabet()` | 初始字母表 = 所有 256 个字节。如果不写这个，trainer 会从语料里统计出现过的字节当初始词表，那有些生僻字节没出现在语料里就进不了初始词表，可能 OOV！ |

#### L27-L29：开始训练 + 设置解码器

```python
# L27
texts = get_texts(data_path)
# L28
tokenizer.train_from_iterator(texts, trainer=trainer)
# L29
tokenizer.decoder = decoders.ByteLevel()
```

- L27：拿到语料迭代器（前面讲的 yield 生成器）
- L28：**真正的训练开始了！** 这一行会跑 BPE 四步流程，可能需要几分钟到几十分钟（取决于数据量和 CPU）
- L29：设置解码器和编码器对应——编码用 ByteLevel 拆字节，解码也得用 ByteLevel 把字节拼回去，否则中文会乱码！

#### L31-L33：三个 assert——保证通用性的最后防线

```python
# L31
assert tokenizer.token_to_id("<|endoftext|>") == 0
# L32
assert tokenizer.token_to_id("<|im_start|>") == 1
# L33
assert tokenizer.token_to_id("<|im_end|>") == 2
```

**这三行是整个脚本里最重要的三行，没有之一！**

- `assert` 的意思是"必须成立，否则立刻报错"。
- 为什么需要这三行？因为 HuggingFace 的 `BpeTrainer` 虽然按 `special_tokens` 列表顺序分配 id，但这是**实现细节不是 API 承诺**——说不定哪天版本更新，顺序就变了。
- 有了这三个 assert，只要训练能通过，就 100% 保证特殊 token id 是 0,1,2，和 MiniMind 主模型、chat_template、所有社区脚本完全兼容。

> 🔒 **你可以把这三行想象成"安全红线"——过不了红线的 tokenizer 根本不允许保存！**

#### L35-L84：保存 tokenizer 文件

```python
# L35
os.makedirs(tokenizer_dir, exist_ok=True)
# L36
tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
# L37
tokenizer.model.save(tokenizer_dir)
# L38-L80
config = { ... }  # 这个 dict 很长
# L82-L83
with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=4)
# L84
print("Tokenizer training completed.")
```

| 行号 | 代码 | 解释 |
|------|------|------|
| L35 | `os.makedirs(..., exist_ok=True)` | 创建保存目录，目录已存在也不报错 |
| L36 | `tokenizer.save(...)` | 保存 **tokenizer.json**（这是核心文件！包含完整的合并规则、词表、特殊 token 映射） |
| L37 | `tokenizer.model.save(...)` | 额外保存 **vocab.json** 和 **merges.txt**（兼容老版本 tokenizers 库，现在其实可以不用，但保存也无害） |
| L38-L80 | `config = {...}` | 手写一个超长的配置 dict，这就是 **tokenizer_config.json** 的内容 |

**L38-L80 的 config 里面有什么？挑几个关键字段：**

```python
"added_tokens_decoder": {
    "0": {"content": "<|endoftext|>", "special": True, ...},  # id=0 对应哪个 token
    "1": {"content": "<|im_start|>",   "special": True, ...},  # id=1
    "2": {"content": "<|im_end|>",     "special": True, ...},  # id=2
}
"pad_token": "<|endoftext|>",    # pad 用哪个 token
"bos_token": "<|im_start|>",     # 句子开头用哪个
"eos_token": "<|im_end|>",       # 句子结尾用哪个
"unk_token": "<|endoftext|>",    # 真遇到未知字符用哪个兜底
"chat_template": "{%- if ... %}"  # 超长的 Jinja2 模板！对话格式化规则
```

为什么要手写这么长的 config？因为 `tokenizer.save()` 只保存合并规则，**不会帮你生成 chat_template**——你需要自己把 ChatML 格式的对话模板写进去，这样后面用 `tokenizer.apply_chat_template(messages)` 时才能正确把多轮对话拼成字符串。

---

### L87-L123：eval_tokenizer——验证 tokenizer 好不好用

```python
# L87
def eval_tokenizer(tokenizer_dir):
    # L88
    from transformers import AutoTokenizer
    # L89
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    # L90-L94
    messages = [
        {"role": "system", "content": "你是一个优秀的聊天机器人，总是给我正确的回应！"},
        {"role": "user", "content": '你来自哪里？'},
        {"role": "assistant", "content": '我来自地球'}
    ]
    # L95-L98
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    # L99-L100
    print('-'*100)
    print(new_prompt)
    # L103-L108
    print('-'*100)
    print('tokenizer词表长度：', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('encoder长度：', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('decoder一致性：', response == new_prompt, "\n")
    # L111-L122
    print('-'*100)
    print('流式解码（字节缓冲）测试：')
    input_ids = model_inputs['input_ids']
    token_cache = []
    for tid in input_ids:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in (token_cache if isinstance(token_cache, list) else [token_cache])]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []
```

逐段解析：

**L88-L89：用 transformers 库加载**
- 注意这里用的是 `transformers.AutoTokenizer`，不是底层的 `tokenizers.Tokenizer` 了。这是为了验证：**我们训练的 tokenizer 能不能被上层 API 正确识别**。

**L90-L100：测试 apply_chat_template**
- 模拟一个 3 轮对话（system / user / assistant），然后用 `apply_chat_template(tokenize=False)` 把它拼成 ChatML 格式的字符串。
- 输出应该长这样：
  ```
  <|im_start|>system
  你是一个优秀的聊天机器人...<|im_end|>
  <|im_start|>user
  你来自哪里？<|im_end|>
  <|im_start|>assistant
  我来自地球<|im_end|>
  ```

**L103-L108：验证 encode→decode 的一致性**
- `len(tokenizer)` 应该是 6400（词表大小）
- `model_inputs['input_ids']` 是 tokenize 出来的 id 列表
- **核心验证**：`decode(encode(x)) == x`？如果这是 True，说明 tokenizer 没毛病，编解码是无损的。如果 False，通常是 ByteLevel 解码器没配对或者 special token 有 bug。

**L111-L122：流式解码（字节缓冲）演示**
这一段很有意思，模拟了**流式输出时怎么处理"半个汉字"**的问题：

问题来了：一个中文字是 3 个字节，可能被拆成了 2~3 个 token。如果你逐个 token 解码：

```
收到第1个字节 token：0xE4 → decode 出来是 "�"（乱码标记 \ufffd）
收到第2个字节 token：0xBD → 两个一起 decode 还是 "�"
收到第3个字节 token：0xA0 → 三个一起 decode 出来是 "你" ✓
```

MiniMind 的做法是 **token_cache 缓存机制**：
1. 每收到一个 token id 就塞进 cache
2. 尝试 decode cache 里所有 token
3. 如果 decode 结果里没有 `\ufffd`（乱码标记），说明字节对齐了，可以打印
4. 清空 cache，继续下一个

这样流式输出时就不会出现"半个字一闪一闪"的情况了。

---

### L124-L126：主入口

```python
# L124
if __name__ == '__main__':
    # L125
    train_tokenizer(DATA_PATH, TOKENIZER_DIR, VOCAB_SIZE)
    # L126
    eval_tokenizer(TOKENIZER_DIR)
```

- 直接 `python train_tokenizer.py` 就能跑：先训练，再评估。
- 但再次强调：**仅供学习，不要真的拿训出来的 tokenizer 替换 model/ 目录下的官方 tokenizer！**

---

## 5. 🔧 动手实验（2个）

### 实验 A：手动训练一个极小 tokenizer，看第一个合并出来的是什么

**目标**：造 100 条重复的"我爱中国"语料，用 BPE 训一个 vocab_size=50 的小 tokenizer，观察 merges.txt 里第一个合并规则是什么。

#### 完整代码（新建 `experiment_a.py`）：

```python
from tokenizers import models, pre_tokenizers, trainers, Tokenizer
import os

# 1. 造 100 条"我爱中国"
texts = ["我爱中国"] * 100  # 重复 100 次，保证"我"+"爱"是最高频 pair

# 2. 创建 tokenizer
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

# 3. 训练 vocab_size=50（只要50个，快速出结果）
trainer = trainers.BpeTrainer(
    vocab_size=50,
    special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False
)
tokenizer.train_from_iterator(texts, trainer=trainer)

# 4. 保存 merges.txt 到临时目录
os.makedirs("./exp_a_output", exist_ok=True)
tokenizer.model.save("./exp_a_output")  # 会生成 vocab.json 和 merges.txt

# 5. 打印前 10 条合并规则
with open("./exp_a_output/merges.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

print("=" * 60)
print("🔍 前 10 条合并规则（按合并顺序排列，第1条 = 第一个合并的 pair）：")
print("=" * 60)
for i, line in enumerate(lines[:10]):
    print(f"第 {i+1:2d} 条合并: {line.strip()}")

# 6. 顺便 encode 一下看看
encoded = tokenizer.encode("我爱中国")
print("\n✅ encode('我爱中国') 得到的 ids:", encoded.ids)
print("✅ 对应的 tokens:", encoded.tokens)
```

#### 运行结果预测：

**第 1 条合并规则**大概率会和"我"字的字节相关。因为"我爱中国"重复了100次，"我"字后面紧跟"爱"字的字节相邻出现了100次——这是最高频的 pair。

你会看到类似：
```
第  1 条合并: æĀ  +  ŀ  =  我  （实际是字节，显示出来可能是乱码符号）
...
✅ encode('我爱中国') 得到的 ids: [35, 42, 28, ...]  # 只用了少量 token
```

> 💡 思考：如果语料变成 100 条"中国中国中国"，第一个合并的会是什么？（答案：和"中""国"相关的字节对）

---

### 实验 B：官方 tokenizer vs 新训 tokenizer——对比 encode 结果

**目标**：加载 MiniMind 自带的 tokenizer（`model/` 目录下）和你自己随便训的一个新 tokenizer，同时 encode("你好世界")，看看 id 是不是一样——**结果会完全不一样，这就是为什么不要乱训 tokenizer！**

#### 完整代码（新建 `experiment_b.py`）：

```python
from transformers import AutoTokenizer
from tokenizers import models, pre_tokenizers, trainers, Tokenizer, decoders
import json
import os
import tempfile

# ==========================================
# 1. 加载 MiniMind 官方 tokenizer
# ==========================================
print("=" * 70)
print("📦 加载 MiniMind 官方 tokenizer (model/ 目录)")
print("=" * 70)

official_tokenizer = AutoTokenizer.from_pretrained("../model/")
text = "你好世界"

official_ids = official_tokenizer.encode(text)
official_tokens = [official_tokenizer.convert_ids_to_tokens(i) for i in official_ids]

print(f"文本:           {text}")
print(f"官方 ids:       {official_ids}")
print(f"官方 tokens:    {official_tokens}")
print(f"官方词表大小:   {len(official_tokenizer)}")

# ==========================================
# 2. 自己训练一个新的 tokenizer（故意用不同的语料）
# ==========================================
print("\n" + "=" * 70)
print("🧪 自己训练一个新的 tokenizer（用 100 条随机语料）")
print("=" * 70)

# 造一些和"你好世界"完全没关系的语料（故意让合并规则不一样）
random_texts = [
    "机器学习深度学习神经网络人工智能",
    "Python编程Java编程C++编程Go编程",
    "计算机科学算法数据结构操作系统",
    "春天夏天秋天冬天四季分明",
] * 25  # 共 100 条

# 训练过程和官方脚本一样，只是语料不同
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=6400,  # 和官方一样的大小
    special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],  # 顺序也一样
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)
tokenizer.train_from_iterator(random_texts, trainer=trainer)
tokenizer.decoder = decoders.ByteLevel()

# 临时保存，以便用 AutoTokenizer 加载
tmp_dir = tempfile.mkdtemp()
tokenizer.save(os.path.join(tmp_dir, "tokenizer.json"))

# 写一个最小的 tokenizer_config.json
config = {
    "add_prefix_space": False,
    "pad_token": "<|endoftext|>",
    "bos_token": "<|im_start|>",
    "eos_token": "<|im_end|>",
    "unk_token": "<|endoftext|>",
    "tokenizer_class": "PreTrainedTokenizerFast",
    "clean_up_tokenization_spaces": False,
}
with open(os.path.join(tmp_dir, "tokenizer_config.json"), "w") as f:
    json.dump(config, f)

my_tokenizer = AutoTokenizer.from_pretrained(tmp_dir)

# ==========================================
# 3. 对比结果
# ==========================================
my_ids = my_tokenizer.encode(text)
my_tokens = [my_tokenizer.convert_ids_to_tokens(i) for i in my_ids]

print(f"文本:           {text}")
print(f"新训 ids:       {my_ids}")
print(f"新训 tokens:    {my_tokens}")
print(f"新训词表大小:   {len(my_tokenizer)}")

# ==========================================
# 4. 终极对比：一样吗？
# ==========================================
print("\n" + "=" * 70)
print("❓ 终极对比：两个 tokenizer encode 出来的 ids 一样吗？")
print("=" * 70)

same = official_ids == my_ids
if same:
    print("✅ 完全一样！（概率 < 0.0001%，真的一样去买彩票吧）")
else:
    print("❌ 完全不一样！")
    print(f"   官方 id 列表长度: {len(official_ids)} vs 新训长度: {len(my_ids)}")
    
    # 逐个对比相同位置
    min_len = min(len(official_ids), len(my_ids))
    match_count = sum(1 for i in range(min_len) if official_ids[i] == my_ids[i])
    print(f"   相同位置上，id 一致的只有 {match_count}/{min_len} 个")
    
print("\n" + "!" * 70)
print("💥 结论：")
print("   这就是为什么 MiniMind 说'不建议重训 tokenizer'！")
print("   你自己训的 tokenizer，encode('你好世界') 的 id 全变了。")
print("   如果拿这个 tokenizer 去配官方的模型权重：")
print("     - 词表 embedding 层的第 1888 行，官方表示'狗'，你可能表示'猫'")
print("     - 整个模型输出完全乱码，和随机初始化没区别！")
print("   社区共享模型？不可能的——每个人的'字典'都不一样！")
print("!" * 70)

# 清理临时目录
import shutil
shutil.rmtree(tmp_dir, ignore_errors=True)
```

#### 运行结果预测：

```
...
❓ 终极对比：两个 tokenizer encode 出来的 ids 一样吗？
======================================================================
❌ 完全不一样！
   官方 id 列表长度: 4 vs 新训长度: 12  （切分方式都不一样！）
   相同位置上，id 一致的只有 0/4 个
```

**为什么连长度都不一样？**

因为合并规则不同：
- 官方 tokenizer 见过大量中文，可能把"你好"合并成了 1 个 token，所以 4 个字可能只用 3~4 个 token。
- 你新训的 tokenizer 语料是"机器学习 Python 编程"，"你好世界"这几个字在训练语料里根本没出现过！BPE 只能把它们拆回最原始的字节，所以 4 个字 × 3 字节 = 12 个 token。

**这就是 tokenizer 的"语料偏见"**：你用什么语料训，它就擅长什么语料的分词。

---

## 6. ❓ 检查问题（附答案）

### Q1：为什么 LoRA 可以随便训，tokenizer 不建议随便训？

**答案**：

两者的"修改层次"完全不同：

| 对比维度 | LoRA 微调 | 重训 tokenizer |
|---------|-----------|----------------|
| **修改对象** | 在模型注意力层上加了两个小矩阵（A和B），叫做"外挂" | **替换了整个词表**（字典） |
| **词表 embedding 层** | 完全不动！原来的 6400 行 embedding 一个字都没变 | **全变了！** 原来 id=1888 是"狗"，现在可能是"猫" |
| **和官方权重的兼容性** | 100% 兼容。加载官方权重 → 叠加 LoRA 外挂 → 可以推理 | 0% 兼容。官方权重的 embedding 层和你的 tokenizer 对不上，输出是纯乱码 |
| **社区复用性** | 极高。别人下载你的 LoRA adapter，配合官方 tokenizer + 官方 base model 就能用 | 极低。别人要用你的模型，必须同时下载你的 tokenizer，还得保证他的所有下游脚本（chat_template、数据集处理）都适配你的词表 |

**口诀**：**LoRA = 给人换眼镜（看得更清楚），tokenizer = 给人换大脑语言区（学了新语言，旧的忘了）。**

---

### Q2：`add_prefix_space=False` 是什么意思？True 的话什么时候会出问题？

**答案**：

**含义**：ByteLevel pre_tokenizer 的 `add_prefix_space` 参数决定了**要不要在每个文本的最前面自动插入一个空格字节**。

- **True**（GPT-2 风格）：`"Hello"` → 实际上 tokenize 的是 `" Hello"`（前面多了空格）。好处是 "hello" 和 " Hello" 会被分成两个 token（后者表示"单词开头位置的 hello"），这对英文空格分词很友好。
- **False**（MiniMind 中文场景用这个）：前面不加空格，输入是什么就 tokenize 什么。

**True 会出问题的场景：**

1. **中文 chat_template**：ChatML 格式要求 `<|im_start|>system\n你好`，如果加了 prefix_space，就会变成 `<|im_start|> system\n 你好`——多了两个空格，对话格式被破坏，模型学习时会困惑。

2. **流式输出拼接**：推理时，每生成一个 token 就解码一次。如果 prefix_space=True，第一个生成的 token 前面永远有个空格——"今天天气好"会变成" 今天天气好"，前面有个恼人的空格。

3. **字符串精确匹配**：比如你要做 `decode(ids) == original_text` 一致性检查（L108 做的事），prefix_space=True 时，输入没有空格但解码结果有空格，一致性断言直接失败。

---

### Q3：ByteLevel 为什么天然无 OOV？（任何 Unicode 都能表示）

**答案**：

OOV（Out-Of-Vocabulary）= 遇到了词表里没有的字符，tokenizer 不知道怎么办。

**ByteLevel 的原理**：

1. **初始词表 = 256 个单字节**（0x00 到 0xFF），也就是所有可能的字节值都在词表里了。
2. 任何 Unicode 字符（中文、英文、emoji、阿拉伯文、甚至古埃及象形文字）都可以用 **UTF-8 编码**转换成 1~4 个字节：
   - 英文字母 `'A'` → UTF-8 → `[0x41]`（1个字节）
   - 中文 `'你'` → UTF-8 → `[0xE4, 0xBD, 0xA0]`（3个字节）
   - emoji `'🎉'` → UTF-8 → `[0xF0, 0x9F, 0x8E, 0x89]`（4个字节）
3. 这些字节 **100% 都在初始词表里**，所以最坏情况下，任何字符都可以拆成字节表示——最多就是多花几个 token，但绝不会 OOV！

**对比非 ByteLevel 的 WordPiece（BERT 中文用的）：**

BERT 中文词表只有 ~21000 个常用汉字，遇到生僻字（比如"齉""麤""龘"）或者新的 emoji（比如 🫡），词表里没有就直接输出 `[UNK]`（id=100）——信息直接丢失了！

所以结论：**ByteLevel BPE = 永远的神，永不 OOV。**

---

### Q4：为什么要 assert 三个特殊 token id 固定 0,1,2？改 10,20,30 不行吗？

**答案**：

**不行！** 必须是 0,1,2，有三个刚性原因：

#### 原因 1：padding_idx=0 的硬性限制

PyTorch 的 `nn.Embedding(vocab_size, hidden_dim, padding_idx=0)` 里，`padding_idx=0` 是全局约定：
- id=0 的 embedding 永远被初始化为全 0 向量，并且训练时不更新梯度
- padding 的位置不参与 loss 计算，也不影响注意力

如果你把 `<|endoftext|>`（同时是 pad_token）改成 id=10：
- 要么你得把所有代码里的 `padding_idx=0` 改成 `padding_idx=10`（容易漏）
- 要么 padding 位置的 embedding 不是 0，会引入噪声，loss 计算错误

#### 原因 2：chat_template 和社区脚本的兼容性

`apply_chat_template()` 输出的字符串是：
```
<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>
```

这个字符串经过不同 tokenizer encode 的结果**必须一样**，否则：
- 官方模型的训练数据：`<|im_start|>` → id=1
- 你的 tokenizer：`<|im_start|>` → id=20
- 你拿官方 checkpoint 做推理：模型的 embedding 第 1 行学的是 "对话开始" 的语义，你传进去的 id=20 是个随机 embedding，模型完全懵了

#### 原因 3：added_tokens_decoder 的顺序依赖

L42-L66 的 `added_tokens_decoder` 是按 id 查 token 的：
```json
"0": {"content": "<|endoftext|>"},
"1": {"content": "<|im_start|>"},
"2": {"content": "<|im_end|>"}
```

如果你特殊 token id 改成了 10,20,30，那 added_tokens_decoder 里也要对应改成 key="10", key="20", key="30"。**漏改一个地方，decode 就会出错。**

> 💡 总结：0,1,2 不是随意的数字，是整个生态系统的"通用接口标准"。你改了，相当于把 USB 接口改成了 Lightning——别人的设备全都插不上！

---

## 7. 📝 今日总结

### 一、BPE 4 步流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                    BPE 训练 4 步循环                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    语料: "我爱中国我爱北京..."                   │
│  │  Step 1      │                                               │
│  │  初始化词表  │──► 初始词表 = 256个单字节 + 3个特殊token        │
│  │              │    (共259个)                                   │
│  └──────┬───────┘                                               │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │  Step 2      │    统计: (我,爱)=3次, (中,国)=2次, ...         │
│  │  统计 pair   │──► 找出出现次数最多的相邻字节对                  │
│  │  出现次数    │                                               │
│  └──────┬───────┘                                               │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │  Step 3      │    合并最高频 pair → 新 token 加入词表          │
│  │  合并最高频  │──► 语料中所有该 pair 替换成新 token              │
│  │  pair        │                                               │
│  └──────┬───────┘                                               │
│         │                                                       │
│         │  词表大小 < VOCAB_SIZE=6400 ?                          │
│         ├── 是 ──────────────────────────────────┐              │
│         │                                        │              │
│         ▼ 否                                     │              │
│  ┌──────────────┐                                │              │
│  │  Step 4      │                                │              │
│  │  训练完成!   │◄───────────────────────────────┘              │
│  │  保存文件    │   (回到 Step 2 继续循环)                       │
│  └──────────────┘                                               │
│                                                                 │
│  最终产物: tokenizer.json (合并规则) + tokenizer_config.json     │
└─────────────────────────────────────────────────────────────────┘
```

### 二、特殊 Token 速查表

| ID | Token | 别名 | 作用 | 位置固定原因 |
|----|-------|------|------|-------------|
| **0** | `<|endoftext|>` | EOS / PAD / UNK | 文本结束 + Padding补齐 + 未知字符兜底 | padding_idx=0 要求 id=0 是全0向量 |
| **1** | `<|im_start|>` | BOS | 对话/消息开始标记（ChatML标准） | chat_template 通用，生态兼容 |
| **2** | `<|im_end|>` | EOS（对话级） | 对话/消息结束标记（ChatML标准） | 同上 |

> 📌 **记忆技巧**：012 = 空·起·止 → 0是空（padding），1是开始，2是结束。

### 三、终极口诀（背诵并默写）

```
┌───────────────────────────────────────────────────────────┐
│                                                           │
│    训 tokenizer = 换语言，LoRA = 加外挂！                  │
│                                                           │
│    换了语言没人懂，加个外挂人人能用！                       │
│                                                           │
│    特殊 token 零一二，社区通用不翻车！                     │
│                                                           │
│    BPE 合并高频对，字节天然无 OOV！                        │
│                                                           │
└───────────────────────────────────────────────────────────┘
```

### 四、下节课预告

下节课我们将学习 **7-2 LoRA 微调原理与实现**：
- LoRA 低秩适配的数学原理（为什么用两个小矩阵代替大矩阵）
- MiniMind 中 `model_lora.py` 的源码逐行解析
- 为什么 LoRA 不修改 embedding 层 = 天生兼容官方 tokenizer
- 动手实战：用 LoRA 微调一个"话痨 MiniMind"

---

> ✅ **课后作业**：
> 1. 跑通实验 A 和实验 B，把结果贴到你的学习笔记里
> 2. 不看源码，凭记忆画出 BPE 4步流程图
> 3. 思考题：如果我一定要训自己的 tokenizer，同时还想用官方的模型权重，有什么办法？（提示：看 Qwen 系列的"词表扩展 + embedding 扩充"方案，属于进阶内容，有兴趣可以自行搜索）
