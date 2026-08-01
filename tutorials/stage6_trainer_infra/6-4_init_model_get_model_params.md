# 第6阶段第4课：init_model 模型构建 & get_model_params 参数统计

---

## 1. 🎯 学习目标

上完这节课，你要能做到这三件事：

✅ **搞懂 init_model 函数的三种加载模式**
- `from_weight='none'`：完全随机初始化，从头开始训练
- `from_weight='pretrain'`：加载预训练权重，在已有知识上学新东西
- `from_weight='full_sft'`：加载全量微调权重，继续之前的训练

✅ **理解 strict=False 的"宽容"加载**
- 新模型有但权重文件没有的参数（missing_keys）会怎样？
- 权重文件有但新模型没有的参数（unexpected_keys）会怎样？
- 为什么 MiniMind 要用 strict=False 而不是 strict=True？

✅ **看懂 MoE 的 active params vs total params**
- total params：模型里所有专家的参数加起来（比如8个专家全算）
- active params：实际推理时只用的那几个专家的参数（比如只激活2个）
- 为什么两者差这么多？这正是 MoE "省钱"的秘密！

---

## 2. 🍎 生活比喻

### 比喻一：from_weight 的三种模式 = 三种招聘方式

| from_weight 值 | 招聘方式 | 解释 |
|---|---|---|
| `'none'` | 招应届毕业生 | 完全没工作经验，所有技能都要从零学起。优点是"一张白纸好画图"，缺点是训练时间长、学得慢。 |
| `'pretrain'` | 社招有经验的员工 | 之前在别的公司干过，有通用技能（比如会写代码）。来了公司只需要学公司特有的业务规则就行，上手快很多！ |
| `'full_sft'` | 返聘老员工 | 之前就在咱们公司干过，不仅有通用技能，还熟悉咱们公司的业务。回来直接就能干活！ |

**举个 MiniMind 的例子**：
- 预训练阶段（pretrain）：模型在大量通用语料上学习，学会了"说话"的基本能力
- 微调阶段（full_sft）：在特定任务数据上继续训练，让它更会做"对话"或者"写代码"
- 这就是为什么微调的收敛速度比预训练快得多——因为不是从零开始！

---

### 比喻二：strict=False 加载 = 穿新衣服的宽容度

想象一下：你有一件去年的旧夹克（权重文件），今年买了一件同款但升级版的新夹克（新模型）。

**strict=True（严格模式）**：
- 要求新夹克和旧夹克**完全一模一样**：口袋数量要一样、拉链位置要一样、甚至扣子数量都不能差
- 但凡有一点不一样，直接报错："穿不上！"
- 比如：旧夹克有4个口袋，新夹克加了2个内袋（新增 MoE 专家模块）→ 直接报错

**strict=False（宽容模式）**：
- 允许有差异，分两种情况处理：
  - **missing_keys**：新衣服多出来的口袋 → 没关系！反正这些新口袋本来就是空的，用的时候再装东西就行（这些参数保持随机初始化，训练时再学）
  - **unexpected_keys**：旧衣服有但新衣服没有的口袋 → 也没关系！那些旧口袋的东西我们不要了，直接丢掉就行
- 比如：旧夹克4个口袋，新夹克6个口袋 → 4个旧口袋的东西照旧放，2个新口袋空着，完美穿上！

**MiniMind 中的真实场景**：
- 你先训了一个普通的 Dense 模型（没有 MoE）
- 现在想升级成 MoE 模型，在旧模型基础上继续训练
- 如果 strict=True，会因为 MoE 的 gate 参数、expert 参数不存在于旧权重而报错
- 用 strict=False，这些新增的 MoE 参数就保持随机初始化，其他能匹配上的参数照常加载 ✅

---

## 3. 📐 原理

### 原理一：AutoTokenizer.from_pretrained 如何找到 tokenizer.json？

#### 为什么要先 resolve_path 转成绝对路径？

假设你的项目目录是这样的：
```
minimind/
├── model/
│   └── tokenizer.json        ← 分词器文件在这里
└── trainer/
    └── train_distillation.py ← 你从这里运行脚本
```

如果你写死相对路径 `'../model'`，会有什么问题？

**问题1：从不同目录运行会找不到文件**
```bash
# 在 trainer/ 目录下运行 → 能找到
cd trainer && python train_distillation.py   # ../model → minimind/model/ ✓

# 但在项目根目录运行 → 找不到！
cd minimind && python trainer/train_distillation.py  # ../model → minimind/../model/ ✗
```

**问题2：不同人的工作目录不一样**
- 你在 `/home/alice/minimind` 下工作
- 我在 `/Users/bob/SourceCode/minimind` 下工作
- 写死相对路径很容易在别人电脑上跑不起来

#### resolve_path 的三步查找策略（和代码一一对应）：

1. **第一步（L120-L121）**：如果传入的路径已经是绝对路径（以 `/` 开头），直接返回
   - 输入：`/Users/dongxg/SourceCode/minimind/model`
   - 输出：`/Users/dongxg/SourceCode/minimind/model`（不变）

2. **第二步（L122-L125）**：以 `trainer_utils.py` 所在目录（trainer/）为基准，拼相对路径。如果这个路径存在，就返回它
   - 输入：`'../model'`
   - trainer_dir = `/Users/dongxg/SourceCode/minimind/trainer`
   - 拼出：`/Users/dongxg/SourceCode/minimind/trainer/../model`
   - 规范成绝对路径：`/Users/dongxg/SourceCode/minimind/model` ✓ 存在，返回它

3. **第三步（L126）**：兜底方案——以当前工作目录（你运行命令时所在的目录）为基准，转成绝对路径
   - 输入：`'./some_folder'`
   - 如果前两步都没找到，就用 `os.path.abspath('./some_folder')`
   - 这是最后的保底，确保不会因为路径问题直接崩溃

---

### 原理二：load_state_dict(strict=False) 的 2 种容忍

`load_state_dict()` 的返回值是一个**二元组**：
```python
(missing_keys, unexpected_keys) = model.load_state_dict(weights, strict=False)
```

#### 🔴 missing_keys（模型有，权重文件没有）= "新衣服多出来的口袋"

**MiniMind 例子**：从 Dense 模型升级到 MoE 模型
- 旧权重文件里只有：`model.layers.0.mlp.gate_proj.weight`（普通 MLP）
- 新模型里新增了：`model.layers.0.mlp.gate.weight`（MoE 门控层）、`model.layers.0.mlp.experts.0.gate_proj.weight` 等
- 这些新增的 key 就会出现在 `missing_keys` 列表里
- **它们会怎样？** 保持模型初始化时的随机值，训练过程中慢慢学到合适的参数

#### 🟡 unexpected_keys（权重文件有，模型没有）= "旧衣服有但新衣服没有的口袋"

**MiniMind 例子**：反向场景——从 MoE 模型降级到 Dense 模型
- 旧权重文件里有：`model.layers.0.mlp.gate.weight`、`model.layers.0.mlp.experts.*`
- 新模型（Dense）里没有这些 MoE 相关的层
- 这些 key 就会出现在 `unexpected_keys` 列表里
- **它们会怎样？** 直接被丢弃！不会加载到模型里，也不会报错

> 💡 **思考题**：既然 strict=False 这么方便，为什么不永远用它？
> 答：因为如果是拼写错误导致 key 不匹配（比如把 `gate_proj` 写成了 `gate_poj`），strict=False 会悄悄漏掉这个错误，让你以为加载成功了但其实那个层是随机的！strict=True 会立刻报错提醒你。

---

## 4. 💻 源码逐行精解

### 4.1 _resolve_path 小工具（L119-L126）

**文件位置**：`trainer/trainer_utils.py:119-126`

```python
def _resolve_path(path):                     # L119
    if os.path.isabs(path):                  # L120
        return path                          # L121
    trainer_dir = os.path.dirname(__file__)  # L122
    path_from_trainer = os.path.abspath(os.path.join(trainer_dir, path))  # L123
    if os.path.exists(path_from_trainer):    # L124
        return path_from_trainer             # L125
    return os.path.abspath(path)             # L126
```

**逐行讲解**：

| 行号 | 代码 | 讲解 |
|---|---|---|
| L119 | `def _resolve_path(path):` | 定义函数，参数 `path` 是要解析的路径（可以是相对或绝对）。函数名前面的下划线 `_` 是 Python 惯例，表示"这是内部工具函数，外部模块不要直接调用"。 |
| L120 | `if os.path.isabs(path):` | 检查传入的路径是不是**绝对路径**。绝对路径的特点：Linux/Mac 下以 `/` 开头，Windows 下以 `C:\` 之类开头。 |
| L121 | `return path` | 如果已经是绝对路径，直接原样返回——不需要做任何转换，这是最快的路径。 |
| L122 | `trainer_dir = os.path.dirname(__file__)` | `__file__` 是 Python 的特殊变量，代表**当前这个 py 文件的绝对路径**，比如 `/Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py`。`os.path.dirname()` 取它的父目录，得到 `/Users/dongxg/SourceCode/minimind/trainer`。 |
| L123 | `path_from_trainer = ...` | 两步操作：① `os.path.join(trainer_dir, path)` 把 trainer 目录和传入的相对路径拼起来；② `os.path.abspath()` 把中间的 `..` 之类都解析掉，得到干净的绝对路径。例：`trainer/../model` → `/Users/dongxg/SourceCode/minimind/model`。 |
| L124 | `if os.path.exists(path_from_trainer):` | 检查这个拼出来的路径在磁盘上**真实存在吗**？ |
| L125 | `return path_from_trainer` | 如果存在，返回它——这说明用户传的是"相对于 trainer 目录的相对路径"，这是最常见的情况。 |
| L126 | `return os.path.abspath(path)` | 兜底方案：如果前两步都不行，就用**当前工作目录**（你敲命令时所在的文件夹）作为基准，转成绝对路径返回。 |

**三种输入路径举例**：

| 输入例子 | 走哪条分支 | 输出（假设项目在 minimind/） |
|---|---|---|
| `/Users/dongxg/SourceCode/minimind/model` | L120-L121（绝对路径） | `/Users/dongxg/SourceCode/minimind/model` |
| `../model`（从 trainer/ 下运行） | L122-L125（相对 trainer） | `/Users/dongxg/SourceCode/minimind/model` |
| `./checkpoints`（在根目录运行） | L126（相对 cwd） | `/Users/dongxg/SourceCode/minimind/checkpoints` |

---

### 4.2 init_model 主函数（L129-L143）

**文件位置**：`trainer/trainer_utils.py:129-143`

```python
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):  # L129
    tokenizer_path = _resolve_path(tokenizer_path)  # L130
    save_dir = _resolve_path(save_dir)              # L131
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)  # L132
    model = MiniMindForCausalLM(lm_config)          # L133

    if from_weight != 'none':                       # L135
        moe_suffix = '_moe' if lm_config.use_moe else ''  # L136
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'  # L137
        weights = torch.load(weight_path, map_location=device)  # L138
        model.load_state_dict(weights, strict=False)  # L139

    get_model_params(model, lm_config)              # L141
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')  # L142
    return model.to(device), tokenizer              # L143
```

**逐行讲解**：

| 行号 | 代码 | 讲解 |
|---|---|---|
| L129 | `def init_model(lm_config, ...)` | 函数定义。5个参数：`lm_config` 是 MiniMindConfig 配置对象；`from_weight` 决定加载模式（默认 pretrain）；`tokenizer_path` 分词器路径；`save_dir` 权重存放目录；`device` 训练设备（cuda/cpu）。 |
| L130 | `tokenizer_path = _resolve_path(...)` | 用刚才讲的 `_resolve_path` 把分词器路径转成**绝对路径**，避免"从不同目录运行找不到文件"的坑。 |
| L131 | `save_dir = _resolve_path(save_dir)` | 同样，把权重保存目录也转成绝对路径。 |
| L132 | `tokenizer = AutoTokenizer...` | 调用 HuggingFace 的 `AutoTokenizer.from_pretrained()`，传入解析后的绝对路径。这个函数会自动在路径下找 `tokenizer.json`、`tokenizer_config.json` 等文件，把它们加载成一个可以直接用的分词器对象。 |
| L133 | `model = MiniMindForCausalLM(lm_config)` | **创建新模型实例**！传入配置对象，模型会按照配置里的 hidden_size、num_layers、use_moe 等参数一层层搭建好。此时所有参数都是**随机初始化**的（还没加载权重）。 |
| L135 | `if from_weight != 'none':` | 判断是否需要加载权重。如果是 `'none'`，跳过整个 if 块——模型就保持随机初始化状态，完全从头训。 |
| L136 | `moe_suffix = '_moe' if ... else ''` | 生成文件名后缀。如果配置里 `use_moe=True`，后缀就是 `'_moe'`；否则是空字符串。这是为了区分 Dense 模型和 MoE 模型的权重文件，避免互相覆盖。 |
| L137 | `weight_path = f'{save_dir}/...'` | 拼接完整的权重文件路径。例：如果 save_dir 是 `out`，from_weight 是 `pretrain`，hidden_size 是 512，use_moe=True，那拼出来就是 `out/pretrain_512_moe.pth`。 |
| L138 | `weights = torch.load(..., map_location=device)` | 用 PyTorch 的 `torch.load` 把权重文件从磁盘读到内存。`map_location=device` 很重要：如果权重是在 GPU 上保存的，但你现在要用 CPU 加载（或者换了 GPU 编号），不加这个会报错。加了之后 PyTorch 会自动把张量搬到你指定的 device 上。 |
| L139 | `model.load_state_dict(weights, strict=False)` | 把读出来的权重字典**灌进刚创建的模型里**。`strict=False` 是关键——允许 missing_keys 和 unexpected_keys，不会因为模型结构有微调（比如加了 MoE）就直接报错。 |
| L141 | `get_model_params(model, lm_config)` | 调用下面要讲的参数统计函数，打印一下模型总参数量和 MoE 激活参数量，方便我们确认模型大小对不对。 |
| L142 | `Logger(f'Trainable Params: ...')` | 再统计一下**可训练参数**（`requires_grad=True` 的那些）。默认情况下所有参数都是可训练的，但如果用了 LoRA 之类的微调方法，只有一小部分参数是 True。这里用 `Logger` 包装是为了多卡训练时只在主进程打印。 |
| L143 | `return model.to(device), tokenizer` | 最后，把模型搬到指定 device 上（比如 GPU），和分词器一起返回给调用者。大功告成！ |

---

### 4.3 get_model_params 参数统计（L18-L28）

**文件位置**：`trainer/trainer_utils.py:18-28`

```python
def get_model_params(model, config):                     # L18
    total = sum(p.numel() for p in model.parameters()) / 1e6  # L19
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))  # L20
    n_active = getattr(config, 'num_experts_per_tok', 0)     # L21
    n_shared = getattr(config, 'n_shared_experts', 0)        # L22
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6  # L23
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6  # L24
    base = total - (expert * n_routed) - (shared_expert * n_shared)  # L25
    active = base + (expert * n_active) + (shared_expert * n_shared)  # L26
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')  # L27
    else: Logger(f'Model Params: {total:.2f}M')  # L28
```

**逐行讲解**：

| 行号 | 代码 | 讲解 |
|---|---|---|
| L18 | `def get_model_params(model, config):` | 函数定义。两个参数：`model` 是建好的模型对象，`config` 是 MiniMindConfig 配置。 |
| L19 | `total = sum(p.numel() ...) / 1e6` | 统计**总参数量**。遍历模型所有参数，每个参数用 `.numel()` 取元素个数，加起来后除以 `1e6`（=1,000,000）转成"M 百万"单位。比如 5000000 个参数 = 5.0M。 |
| L20 | `n_routed = getattr(config, ...)` | 从 config 里取"路由专家总数"。`getattr(obj, attr, default)` 是安全取值：如果 config 有 `n_routed_experts` 属性就用它；没有就退而求其次用 `num_experts`；还没有就默认 0（表示不是 MoE 模型）。 |
| L21 | `n_active = getattr(config, 'num_experts_per_tok', 0)` | 取"每个 token 实际激活的专家数"。比如默认值是 2，意思是每个 token 过来只会选 2 个专家来处理它。 |
| L22 | `n_shared = getattr(config, 'n_shared_experts', 0)` | 取"共享专家数"。共享专家是 MoE 里的特殊角色：它们不参与路由选择，**每个 token 都一定会经过共享专家**。默认值是 1。 |
| L23 | `expert = sum(...) if 'mlp.experts.0.' in n` | 统计**单个路由专家的参数量**。技巧：不遍历所有专家，只看名字里包含 `mlp.experts.0.` 的参数（也就是第 0 号专家的所有参数）。因为所有专家结构都一样，单个专家参数量 × 专家数 = 所有路由专家总参数量。 |
| L24 | `shared_expert = sum(...) if 'mlp.shared_experts.0.' in n` | 同理，统计**单个共享专家**的参数量。找名字包含 `mlp.shared_experts.0.` 的参数。 |
| L25 | `base = total - (expert * n_routed) - (shared_expert * n_shared)` | 算"基础参数量"（非专家部分）。思路：从总参数里，把所有路由专家的参数（expert × n_routed）减去，再把所有共享专家的参数（shared_expert × n_shared）减去。剩下的就是 Embedding、Attention、RMSNorm、lm_head 这些所有模型都有的公共部分。 |
| L26 | `active = base + (expert * n_active) + ...` | 算**激活参数量**（推理时实际计算的参数）。公式：<br>基础参数（永远都要用）+ 被激活的路由专家参数（不是 n_routed 而是 n_active！）+ 共享专家参数（每个 token 都用）。<br>这就是 MoE 的精髓：总参数有 8 个专家，但推理时只算 2 个，速度快 4 倍！ |
| L27 | `if active < total: Logger(...)` | 如果激活参数 < 总参数（说明这是 MoE 模型），打印两个值：`total` 后面加 `-Aactive`。比如 `Model Params: 120.50M-A45.20M` 就是总参数 1.2 亿，激活参数 4520 万。 |
| L28 | `else: Logger(f'Model Params: {total:.2f}M')` | 如果激活参数 == 总参数（说明不是 MoE，是普通 Dense 模型），就只打印一个总参数就行。 |

---

## 5. 🔧 动手实验

**前置条件**：确保你在 `minimind/` 目录下，安装好了依赖。把下面两段代码分别保存成 `exp_A.py` 和 `exp_B.py`，或者直接在 Python 交互环境里运行。

### 实验A：strict=False vs strict=True 加载对比

**目的**：亲眼看看 missing_keys 和 unexpected_keys 长什么样，以及 strict=True 时的报错。

```python
import torch
import sys
sys.path.append('.')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 1. 建一个普通 Dense 模型（use_moe=False），hidden_size 设小一点跑的快
config = MiniMindConfig(use_moe=False, hidden_size=128, num_hidden_layers=2,
                        vocab_size=1000, max_position_embeddings=512)
model = MiniMindForCausalLM(config)

# 2. 手动造一个假的 state_dict：从真实模型里拷贝，但故意漏掉一个 key
real_dict = model.state_dict()
fake_dict = {}
skip_key = "model.layers.0.mlp.gate_proj.weight"  # 故意漏掉这个 key
for k, v in real_dict.items():
    if k != skip_key:
        fake_dict[k] = v.clone()

# 3. 再建一个新模型，试试 strict=False 加载
print("=" * 50)
print("实验 1：strict=False 加载")
model2 = MiniMindForCausalLM(config)
missing, unexpected = model2.load_state_dict(fake_dict, strict=False)
print(f"missing_keys 数量: {len(missing)}")
if missing:
    print(f"  第一个 missing key: {missing[0]}")
    assert skip_key in missing, f"应该漏掉 {skip_key}！"
    print("  ✓ 和预期一致，漏掉了 gate_proj.weight")
print(f"unexpected_keys 数量: {len(unexpected)}")

# 4. 再试试 strict=True 加载，看报错
print("\n" + "=" * 50)
print("实验 2：strict=True 加载（应该报错）")
model3 = MiniMindForCausalLM(config)
try:
    model3.load_state_dict(fake_dict, strict=True)
    print("  咦？居然没报错？")
except RuntimeError as e:
    error_msg = str(e)
    print("  ✓ 成功报错！错误信息开头：")
    print(error_msg[:200] + "..." if len(error_msg) > 200 else error_msg)

print("\n🎉 实验A完成！你亲眼看到了 strict=False 的宽容和 strict=True 的严格。")
```

---

### 实验B：MoE active vs total 参数差多少？

**目的**：亲手算出当 num_experts=8，num_experts_per_tok=2 时，激活参数比总参数少了多少（应该正好少 6 个专家的参数）。

```python
import sys
sys.path.append('.')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 1. 建一个 MoE 模型：8个路由专家，但每个 token 只激活 2 个
config = MiniMindConfig(use_moe=True,
                        hidden_size=128,
                        num_hidden_layers=2,
                        vocab_size=1000,
                        max_position_embeddings=512,
                        n_routed_experts=8,      # 总共有 8 个专家
                        num_experts_per_tok=2,   # 但每次只激活 2 个
                        n_shared_experts=1)      # 1 个共享专家
model = MiniMindForCausalLM(config)

# 2. 手动复现 get_model_params 的逻辑
total = sum(p.numel() for p in model.parameters()) / 1e6
n_routed = config.n_routed_experts          # = 8
n_active = config.num_experts_per_tok        # = 2
n_shared = config.n_shared_experts           # = 1

# 单个路由专家参数量
expert = sum(p.numel() for n, p in model.named_parameters()
             if 'mlp.experts.0.' in n) / 1e6
# 单个共享专家参数量
shared_expert = sum(p.numel() for n, p in model.named_parameters()
                    if 'mlp.shared_experts.0.' in n) / 1e6

base = total - (expert * n_routed) - (shared_expert * n_shared)
active = base + (expert * n_active) + (shared_expert * n_shared)

# 3. 打印计算过程
print("=" * 60)
print("📊 MoE 参数拆解计算")
print("=" * 60)
print(f"总路由专家数 n_routed     = {n_routed}")
print(f"激活路由专家数 n_active     = {n_active}")
print(f"共享专家数 n_shared         = {n_shared}")
print(f"单个路由专家参数量 expert   = {expert:.4f} M")
print(f"单个共享专家参数量 shared   = {shared_expert:.4f} M")
print(f"基础参数量 base             = {base:.4f} M")
print(f"总参数量 total              = {total:.4f} M")
print(f"激活参数量 active           = {active:.4f} M")
print("-" * 60)

# 4. 验证：差值应该正好等于 (n_routed - n_active) 个专家的参数
diff = total - active
expected_diff = expert * (n_routed - n_active)  # 8-2=6 个专家的参数
print(f"total - active 差值          = {diff:.4f} M")
print(f"专家数差 × 单个专家参数      = {expert:.4f} × ({n_routed}-{n_active}) = {expected_diff:.4f} M")
print(f"两者相等吗？                 = {abs(diff - expected_diff) < 1e-6}  ✓")
print("-" * 60)
ratio = total / active if active > 0 else 0
print(f"总参数是激活参数的 {ratio:.2f} 倍！（但计算量只用 {1/ratio:.2f}）")
print("\n🎉 实验B完成！MoE 的省钱魔法你亲眼见证了 ✨")
```

---

## 6. ❓ 检查问题（附答案）

先自己想，再看答案！

---

### Q1：为什么 save 权重的时候是 `half().cpu()`，load 的时候 `map_location=device`？（提示：节省磁盘空间）

**💡 答案**：

这里涉及两个优化技巧：

**① `half()`：用 FP16 半精度保存，省一半磁盘空间**
- 默认模型参数是 FP32（32位浮点数，4字节/元素）
- `half()` 转成 FP16（16位浮点数，2字节/元素）
- 文件大小直接减半！而且 FP16 的精度对推理和继续训练完全够用

**② `.cpu()`：先搬到 CPU 内存再保存**
- 如果不加 `.cpu()`，模型在 GPU 上的话，`torch.save` 存的是"CUDA 张量"
- 别人拿到这个文件，电脑没 GPU 或者 GPU 型号不一样，`torch.load` 会报错
- 先 `.cpu()` 存成 CPU 张量，任何电脑都能读，通用性拉满

**③ 加载时 `map_location=device`：按需搬到目标设备**
- 读出来是 CPU 张量，用 `map_location='cuda'` 可以直接搬到 GPU 上
- 或者你想在 CPU 上调试，就 `map_location='cpu'`
- 灵活自由！

总结口诀：**存的时候 half+cpu 省空间又通用，读的时候 map_location 想去哪就去哪。**

---

### Q2：`from_weight='none'` 时进入哪个分支？这时模型参数是随机初始化的对吗？

**💡 答案**：

完全正确！✅

- L135 的判断是 `if from_weight != 'none'`，所以当 `from_weight='none'` 时，**条件不成立**，整个 if 块（L135-L139）都跳过
- 此时模型保持 L133 `MiniMindForCausalLM(lm_config)` 创建出来的状态——所有参数都是 PyTorch 默认初始化方式随机生成的
- 这时你开始训练，就是完全从头学，模型一开始什么都不会，输出全是乱码

**什么时候用 `'none'`？**
- 第一次预训练一个全新架构的模型，没有任何旧权重可用
- 你想做消融实验，验证"从零训到收敛需要多少步"

---

### Q3：strict=False 加载时 unexpected_keys 还在内存里吗？会影响模型吗？

**💡 答案**：

分两部分回答：

**① unexpected_keys 还在内存里吗？——在 `weights` 这个字典变量里还在，但不会自动消失**
```python
weights = torch.load(weight_path, ...)      # 所有 key 都在 weights 里
model.load_state_dict(weights, strict=False) # 模型只挑匹配的 key 用
# 此时 weights 变量里的 unexpected_keys 还占用内存，
# 但只要之后你不再用 weights 这个变量，Python 的垃圾回收会自动释放它
```

**② 会影响模型吗？——完全不会！❌ 0 影响**
- `load_state_dict` 的逻辑是：遍历 weights 字典里的每个 key，如果模型里正好有同名参数，就把值拷过去
- 如果模型里没有这个 key（unexpected），就**直接跳过**，什么都不做
- 模型的行为只由它自己的 state_dict 决定，unexpected_keys 根本没进模型，所以不会有任何影响

> 类比：你搬家时旧衣服里有个口袋装了旧发票（unexpected_keys），新衣服没有这个口袋。你把能穿的都穿上了，那些旧发票被你留在了旧衣服口袋里（在 weights 变量里），但它们不会出现在你身上（模型里）。

---

### Q4：MoE 推理时为什么实际用的是 active params 而不是 total？一个 token 只激活 2 个专家不激活 8 个

**💡 答案**：

这是 MoE（混合专家）的**核心思想**，也是它又大又快的秘密！

**先理解激活流程**（参考 model_minimind.py L303-L326 的 MOEFeedForward.forward）：

1. token 进来，先过 `MoEGate`（L308）：门控网络给 8 个专家打分，挑出**分数最高的 2 个**
2. 这 2 个被选中的专家，才会真正运行 forward 计算（L314-L317 的 for 循环里，只有匹配到的专家才有输入）
3. 其余 6 个没被选中的专家？——**完全跳过，什么计算都不做！**
4. 最后把 2 个专家的输出按权重加权求和

**为什么 active 不乘 8 而乘 2？**
```
active = base    # Attention、Embedding 这些每层都要算
       + expert × 2  # 只有 2 个专家真的跑了
       + shared × 1  # 共享专家 token 必走
```

**打个吃饭的比方**：
- 你去有 8 个窗口（8 个专家）的美食广场吃饭
- 虽然菜单上有 8 个窗口（total params，都在那里占位置）
- 但你一次只买 2 个窗口的饭（active params，只让 2 个窗口给你做菜）
- 其余 6 个窗口虽然存在，但没给你干活，你也不用等它们

**MoE 的 tradeoff（权衡）**：
| | 普通 Dense | MoE |
|---|---|---|
| 总参数 | 小（比如 1B） | 大（比如 4B） |
| 实际计算量 | 1B 全部都要算 | 只算激活的那部分（比如 1B） |
| 效果 | 一般 | 更好（因为总容量大，学的知识多） |
| 速度 | 和计算量成正比 | 计算量和 Dense 一样，速度差不多 |

所以 MoE 是"用更多的参数存储空间，换同样计算量下更好的效果"！✨

---

## 7. 📝 今日总结

### 📋 总结表一：init_model 六步流程

| 步骤 | 代码行 | 做了什么 | 为什么要做 |
|---|---|---|---|
| ① 路径解析 | L130-L131 | `_resolve_path` 把 tokenizer_path 和 save_dir 转绝对路径 | 避免从不同目录运行找不到文件 |
| ② 加载分词器 | L132 | `AutoTokenizer.from_pretrained(tokenizer_path)` | 把文本转成 token id 才能喂给模型 |
| ③ 创建模型 | L133 | `MiniMindForCausalLM(lm_config)` | 按照配置搭好网络结构（此时参数是随机的） |
| ④ 加载权重 | L135-L139 | 非 none 模式：拼路径 → torch.load → load_state_dict(strict=False) | 把已有知识灌进模型，不用从零学 |
| ⑤ 统计参数 | L141-L142 | `get_model_params` + Trainable Params 打印 | 确认模型大小对不对，有没有漏冻结参数 |
| ⑥ 搬设备返回 | L143 | `model.to(device)` 后返回 model, tokenizer | GPU 才能跑快，返回给训练循环用 |

---

### 📋 总结表二：strict=False 的两种容忍

| 类型 | 含义 | 谁有谁没有 | 怎么处理 | MiniMind 例子 |
|---|---|---|---|---|
| **missing_keys** | 漏掉的参数 | **模型有**，权重文件**没有** | 模型里保持随机初始化，训练时再学 | Dense 权重加载到 MoE 模型：MoE 的 gate 参数、expert 参数在旧权重里没有 → 保持随机，慢慢学 |
| **unexpected_keys** | 多余的参数 | 权重文件**有**，模型**没有** | 直接丢弃，不影响模型 | MoE 权重加载到 Dense 模型：旧权重里的 expert 参数在 Dense 里用不上 → 丢掉不管 |

> 记住口诀：**漏的留着学，多的直接扔**。

---

### 📋 总结表三：MoE active / total 参数公式

| 符号 | 含义 | 默认值例子 |
|---|---|---|
| `n_routed` | 路由专家总数 | 4（或8） |
| `n_active` | 每个 token 激活的路由专家数 | 2 |
| `n_shared` | 共享专家数（所有 token 必走） | 1 |
| `expert` | 单个路由专家参数量 | 因 hidden_size 而异 |
| `shared_expert` | 单个共享专家参数量 | 因 hidden_size 而异 |
| `base` | 基础参数量（Attention / Embedding / Norm 等） | total - 所有专家参数 |

**公式**：
```
total  = base + expert × n_routed + shared_expert × n_shared
active = base + expert × n_active + shared_expert × n_shared

差值 = total - active = expert × (n_routed - n_active)
```

**直觉理解**：总参数是把所有专家都算上，激活参数只算真的被选中干活的那些专家。差值就是"虽然存在但这次偷懒没干活的专家们"，MoE 靠这个实现了"又大又快"！

---

🎉 **恭喜你学完 init_model 和 get_model_params！**
下节课我们会学训练循环里的数据加载和 loss 计算，敬请期待~
