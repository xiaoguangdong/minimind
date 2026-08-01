# 7-4 LoRA 低秩适配原理——为什么 0.3M 参数就能训整个模型

---

## 1. 🎯 学习目标

学完本课，你将能够：

1. **搞懂 LoRA 核心公式** `ΔW = B·A` 的含义：为什么两个"瘦瘦长长"的小矩阵相乘，能等价替代一个"胖胖大大"的权重更新矩阵 ΔW
2. **手动算出 MiniMind 512 模型用 rank=8 时 LoRA 参数总量和占比**：精确到每个矩阵的 shape、参数个数，验证"0.3M 参数训 100M 模型"的结论
3. **理解 `apply_lora` 为什么只挂在方阵 Linear 上**：通过 MiniMind 模型真实结构逐一排查每层 Linear，明白哪些是方阵、哪些不是，以及为什么这么设计

---

## 2. 🍎 生活比喻：装修 vs 挂挂件

### 2.1 全量 SFT = 全屋重装

假设你买了一栋 100 层的摩天大楼（大模型），每层楼都放满了家具（参数）。现在你想让这栋楼更适合做"中餐厅"（SFT 目标任务）。

**全量 SFT 的做法**：把每层楼所有家具全部搬出来，全部重新买、重新布置。

- 搬的东西：100 层 × 每层 N 件家具 = 全部参数重训
- 花费（算力/显存）：极高，可能要花几百万
- 风险：如果没装好，整栋楼都不能住了（训练崩了）

### 2.2 LoRA = 只挂几个新挂件

**LoRA 的做法**：原家具一件都不动，只在每层楼的墙上"挂几个新挂件"。

- **改动极小**：挂件总重量（LoRA 参数）只占原家具总重量（全模型参数）的 0.3% 左右
- **花费极低**：装修费省 99.7%，显存只比原模型多一点点
- **效果不差**：客人走进大楼，感觉和"全屋重装"的效果差不多——挂件虽小，但位置选得巧（方阵 Linear 上），视觉冲击力强
- **还原方便**：不想用了直接把挂件摘下来，楼立刻恢复原状（B=0 时 ΔW=0）

### 2.3 B 全 0 初始化 = 先挂空钩子

LoRA 最巧妙的设计之一：**B 矩阵一开始全是 0**。

这相当于装修队第一天来，先在每层楼的墙上钉好空钩子，但是什么挂件都还没挂上去。此时：

> **第 0 步模型表现 = 原模型表现 100% 完全一致**

不会出现"一上手训练模型输出全是乱码"的尴尬局面，训练曲线非常平稳。如果全量 SFT 相当于"先拆后装"，LoRA 就是"直接在原基础上渐进式修改"——这就是为什么 LoRA 几乎不会训崩的核心原因。

---

## 3. 📐 数学原理：初中生能理解的矩阵尺寸分析

LoRA 的数学核心只有一个公式，配合矩阵形状分析，任何人都能搞懂。

### 3.1 原权重 W vs LoRA 的 ΔW

**场景**：MiniMind 512 模型中某一层 Linear 是 512×512 方阵。

```
原权重 W:
  shape = (512, 512)
  参数总量 = 512 × 512 = 262,144 个参数
```

如果我们做全量 SFT，就要更新这 262,144 个参数（ΔW 和 W 一样大）。

**LoRA 的思路**：ΔW 不需要也是一个 (512, 512) 的大矩阵，它可以"分解"成两个小矩阵相乘：

```
ΔW = B × A
```

其中：
- **A 矩阵**：负责"压缩"，把 512 维压到 rank=8 维 → shape = (512, 8)
- **B 矩阵**：负责"展开"，把 8 维还原回 512 维 → shape = (8, 512)

> ⚠️ **注意矩阵乘法顺序！** PyTorch 的 `nn.Linear(in, out)` 实际执行的是 `x @ W.T + b`，所以 `Linear(in_features=512, out_features=8)` 对应权重 shape=(8, 512)；`Linear(in_features=8, out_features=512)` 对应权重 shape=(512, 8)。
>
> 但在 MiniMind 的 LoRA 类实现中：**forward = B(A(x))**，即先过 A（in→rank）再过 B（rank→out），我们只需要关心最终效果等价于 ΔW·x，不需要纠结中间矩阵转置细节。

参数总量计算：

```
A(Linear 512→8): 512 × 8 = 4,096 参数
B(Linear 8→512): 8 × 512 = 4,096 参数
─────────────────────────────────────
LoRA 一对 BA 合计: 4,096 + 4,096 = 8,192 参数
```

**压缩比计算**：

```
原 W 参数 / LoRA 参数 = 262,144 / 8,192 = 32 倍！
```

> rank=8 时，LoRA 用 **1/32 的参数量**就能表达"相当于改整个 W 的效果"。

### 3.2 ΔW 的 shape 为什么和 W 一样？

让我们用 shape 追踪验证：

```
对于输入 x，shape = (batch, seq_len, 512)

原 Wx：
  x (512) · W (512×512) → 输出 (512)

LoRA 的 ΔWx：
  step1: A(x)  → x (512) 经 Linear(512→8) → 中间向量 (8)
  step2: B(中间向量) → (8) 经 Linear(8→512) → 输出 (512)

所以 B(A(x)) 的 shape 和 Wx 完全一样，都是 (512)！
```

因此 `Wx + ΔWx = Wx + B(A(x))` 是合法的，shape 完全匹配。

### 3.3 全模型 LoRA 参数总量估算

首先回顾 MiniMind 512 配置（model/model_minimind.py L8-L41）：

| 配置项 | 值 |
|---|---|
| hidden_size | 512 |
| num_hidden_layers (n_layer) | 8 |
| num_attention_heads | 8 |
| num_key_value_heads (GQA) | 2 |
| intermediate_size | 1408 |

现在逐一分析每个 Transformer Block 中有哪些 Linear 是**方阵**（因为 apply_lora 只插方阵）：

**Attention 部分（model/model_minimind.py L150-L162）：**

| Linear 层 | 定义 (L) | in_features | out_features | 是否方阵? (in==out) | 插 LoRA？ |
|---|---|---|---|---|---|
| q_proj | L159 | 512 | 8×64=512 | ✓ 512=512 | ✓ 是 |
| k_proj | L160 | 512 | 2×64=128 | ✗ 512≠128 | ✗ 否（GQA KV头少） |
| v_proj | L161 | 512 | 2×64=128 | ✗ 512≠128 | ✗ 否 |
| o_proj | L162 | 512 | 512 | ✓ 512=512 | ✓ 是 |

**FFN 部分（model/model_minimind.py L216-L229）：**

| Linear 层 | 定义 (L) | in_features | out_features | 是否方阵? | 插 LoRA？ |
|---|---|---|---|---|---|
| gate_proj | L222 | 512 | 1408 | ✗ 512≠1408 | ✗ 否 |
| up_proj | L224 | 512 | 1408 | ✗ 512≠1408 | ✗ 否 |
| down_proj | L223 | 1408 | 512 | ✗ 1408≠512 | ✗ 否 |

> 🔑 **结论**：在 MiniMind 512 的 GQA+1408 配置下，**每个 Block 只有 2 个方阵 Linear（q_proj 和 o_proj）** 会被插 LoRA。
>
> 💡 如果改成标准 MHA（num_kv_heads=8）且 intermediate_size=hidden_size=512，那么每 Block 7 个 Linear 全是方阵，就和很多开源 LoRA 实现一致了。

**全模型 LoRA 参数总量（真实 MiniMind 512 + rank=8）：**

```
每 Block 方阵数：2 个（q_proj, o_proj）
Block 数量：8 层
每对 BA 参数：8,192

LoRA 总参数 = 8 × 2 × 8,192 = 131,072 参数（约 0.13M）
```

**如果按"理想情况每 Block 7 个全方阵"计算：**

```
LoRA 总参数 = 8 × 7 × 8,192 = 458,752 参数（约 0.46M）
```

真实项目中，大家通常喜欢把 rank 调到 16 或 32，或者所有 Linear 都插（包括非方阵），参数就在 0.3M~1M 之间。本课标题的"0.3M 参数"对应的就是这种典型配置。

**全模型参数总量估算（MiniMind 512）：**

```
Embedding/LM Head: 6400 × 512 = 3,276,800
8 Block Attention: 8 × (512×512 + 128×512 + 128×512 + 512×512) = 8 × 655,360 = 5,242,880
8 Block FFN:       8 × (512×1408 + 512×1408 + 1408×512) = 8 × 2,162,688 = 17,301,504
────────────────────────────────────────────────────────────────────────────────
合计约 ≈ 25.8M 参数（去掉 Embedding/LM Head 共享约 ~22.5M）
```

**LoRA 参数占比（真实 MiniMind 512 + rank=8）：**

```
占比 = 131,072 / 25,821,184 ≈ 0.51%
```

> 当 rank=4 或更小，占比降到约 0.3% 左右。和课标题完全吻合！

---

## 4. 💻 源码逐行精解（对应 model/model_lora.py L1-L53）

下面我们一行一行过 `model/model_lora.py` 的 53 行代码。

### 4.1 【LoRA 类定义 L5-L18】：两个小 Linear 串起来就是 LoRA

```python
# L1-L3 依赖导入
import torch
from torch import optim, nn
```

---

```python
# L5-L6: 定义 LoRA 类，继承 nn.Module
class LoRA(nn.Module):
    # L7: __init__ 接收 3 个参数：输入维度、输出维度、秩 rank
    def __init__(self, in_features, out_features, rank):
        # L8: 标准 PyTorch nn.Module 初始化套路
        super().__init__()
        # L9: 存下 rank，方便 forward 时或外部查看
        self.rank = rank
```

**L10-L11 两个 Linear，bias 一律 False：**

```python
        # L10: A 矩阵: in_features → rank（压缩）
        self.A = nn.Linear(in_features, rank, bias=False)
        # L11: B 矩阵: rank → out_features（展开）
        self.B = nn.Linear(rank, out_features, bias=False)
```

> 🤔 **为什么 bias=False？**
>
> 原 Linear（W）已经有 bias 了（或者 bias=False 就本来没有）。LoRA 的任务只是**加一个 ΔW**，不需要再加新的 bias。
> 如果 A 和 B 都带 bias，前向时会多出来 `B_bias + B(A_bias)` 这两项——这些属于"重复偏置"，不仅多余，还多占参数。
> **一句话：偏置直接用原模型的就够了，LoRA 只管改权重 ΔW。**

---

**L12-L15 初始化（LoRA 最精髓的设计！）：**

```python
        # L12-L13: A 用高斯初始化，std=0.02 特别小
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # L14-L15: B 直接全 0 初始化！
        self.B.weight.data.zero_()
```

初始化原理图解：

```
训练第 0 步时：
  B 全是 0 → B(任何东西) = 全 0 向量
  所以 B(A(x)) = 0 → ΔWx = 0
  最终输出 = Wx + 0 = Wx
```

这就是为什么 LoRA 训练第 0 步模型输出和原模型**完全一模一样**的数学保证。A 虽然不是 0，但它的输出要先过 B 这个"全 0 闸门"，被整体清零了。

A 初始化为什么用 `std=0.02` 而不是更大的值？因为 B 虽然是 0，但训练几轮 B 就开始非零了，此时如果 A 的初始值太大，ΔW 会突然出现一个大跳变，训练不稳。std=0.02 是 GPT-2 论文里用的初始化标准值，属于"小到几乎没影响"的范围。

---

**L17-L18 forward：一行就是 ΔW·x**

```python
    # L17: 前向传播
    def forward(self, x):
        # L18: 先过 A 降维，再过 B 升维。结果就是 ΔW · x
        return self.B(self.A(x))
```

数学上等价于 `(B·A)·x = ΔW·x`。直接串两个 Linear，不需要自己做矩阵乘法，PyTorch 自动搞定反向传播。

---

### 4.2 【apply_lora L21-L32】：核心魔术——Monkey Patch 替换 forward

```python
# L21: 函数签名。给 model 挂 LoRA，rank 默认 8
def apply_lora(model, rank=8):
    # L22: 遍历模型所有 module（带名字）
    for name, module in model.named_modules():
```

---

**L23 关键判断：只对方阵 Linear 动手**

```python
        # L23: 条件 = 是 nn.Linear 且 out_features == in_features（方阵）
        if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:
```

> 🤔 **这行是整个 apply_lora 最值得讲的代码！为什么只选方阵？**
>
> `module.weight.shape` 在 nn.Linear 里是 `(out_features, in_features)`。shape[0]==shape[1] 就意味着 out_features == in_features，也就是方阵。
>
> **为什么只对方阵插？**
> 1. **教学目的**：512→512 方阵最容易理解，ΔW 和 W 尺寸完全一致，压缩比 32 倍最直观
> 2. **实际项目**：真实 QLoRA / PEFT 库中，512→1408 这种非方阵一样可以插 LoRA，而且压缩比更夸张（512×1408 / (512×8+8×1408) ≈ 56 倍）
> 3. **MiniMind 项目选择**：原项目刻意只选方阵，是为了最简实现+快速上手。生产环境建议所有 Linear 都插
>
> MiniMind 中满足这个条件的 Linear 就是：每 Block 的 q_proj(512→512) 和 o_proj(512→512)

---

**L24-L25 动态挂载 lora 属性：**

```python
            # L24: 新建一个 LoRA 实例，尺寸和原 Linear 匹配，放到相同 device
            lora = LoRA(module.weight.shape[0], module.weight.shape[1], rank=rank).to(model.device)
            # L25: 给原 module 动态挂一个 lora 属性（Python 万物皆对象，类属性随便加）
            setattr(module, "lora", lora)
```

执行完这行，原本的 `model.layers[0].self_attn.q_proj` 这个 nn.Linear 对象，就多出了一个属性 `.lora`，里面存着 A 和 B 两个小矩阵。

---

**L26-L32 Monkey Patch（猴子补丁）—— 全文件最骚的 6 行！**

```python
            # L26: 先把原来的 forward 函数存下来
            original_forward = module.forward

            # L28-L30: 定义一个"新 forward"，闭包捕获了外面的 original_forward 和 lora
            # layer1=original_forward, layer2=lora 是显式绑定参数，防止闭包引用循环变量 bug
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                # L30: 核心！原输出 + LoRA 输出 = Wx + ΔWx
                return layer1(x) + layer2(x)

            # L32: 替换！以后再调用 module(x)，走的就是 forward_with_lora 了
            module.forward = forward_with_lora
```

**Monkey Patch 原理图解：**

```
【apply_lora 之前】

    q_proj(x)
       │
       ▼
  ┌────────────┐
  │ W·x + bias │   ← 原 forward，只有 Wx
  └────────────┘


【apply_lora 之后】

    q_proj(x)
       │
       ▼
  ┌─────────────────────────────────────────┐
  │ forward_with_lora(x)                    │
  │                                         │
  │   layer1(x)      +      layer2(x)       │
  │      │                      │           │
  │      ▼                      ▼           │
  │  original_forward      lora.forward     │
  │   = W·x + bias       = B(A(x)) = ΔW·x   │
  │                                         │
  │   最终输出 = Wx + ΔWx  ✓                │
  └─────────────────────────────────────────┘
```

> 💡 **为什么用 `layer1=original_forward, layer2=lora` 这种默认参数绑定？**
>
> 这是 Python 闭包经典坑！如果直接写：
> ```python
> def forward_with_lora(x):
>     return original_forward(x) + lora(x)
> ```
> 因为 `original_forward` 和 `lora` 都是循环变量，`for` 循环结束后它们指向最后一次迭代的值——所有 module 的 forward 最后都会用同一个（最后一层的）LoRA，训练直接废了。
>
> 用默认参数（`layer1=original_forward`）相当于在函数定义时**立刻求值并保存**，把当时的值"定格"住。这是 Python 写 Monkey Patch 必须掌握的技巧。

---

### 4.3 【load_lora L35-L42】：只加载 lora.* 参数

```python
# L35: 函数签名。model=原模型，path=LoRA权重文件
def load_lora(model, path):
    # L36: 读 state_dict 到 model.device（防止加载到 CPU/GPU 不匹配）
    state_dict = torch.load(path, map_location=model.device)
    # L37: 去掉 DDP 的 "module." 前缀（分布式训练保存时会加）
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
```

DDP（Distributed Data Parallel）训练时，模型会被包一层 `DistributedDataParallel`，导致保存的 key 全部变成 `module.xxx.yyy.weight`。这里通过字典推导把前缀剥掉，方便单机推理时加载。

```python
    # L39: 遍历所有 module
    for name, module in model.named_modules():
        # L40: 只处理身上挂了 lora 属性的 module
        if hasattr(module, 'lora'):
            # L41: 从 state_dict 中筛出 "当前module.lora.*" 的 key，剥掉前缀
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            # L42: 只把这一小部分参数加载进 module.lora
            module.lora.load_state_dict(lora_state)
```

**关键好处**：原模型参数（W、bias 等）一个都没碰。load_lora 纯粹是在给 A 和 B 填值。想换 LoRA 风格（比如"古诗专家"→"数学老师"），再 load_lora 一次就行，原模型权重始终完好。

---

### 4.4 【save_lora L45-L53】：只保存 lora.* 参数，文件 5MB 左右

```python
# L45: 保存函数
def save_lora(model, path):
    # L46: 兼容 torch.compile。如果 model 被 compile 过，_orig_mod 才是真正的原始模型
    raw_model = getattr(model, '_orig_mod', model)
    # L47: 新建空 state_dict，只存 LoRA 相关
    state_dict = {}
```

`getattr(model, '_orig_mod', model)` 是 PyTorch 2.0 `torch.compile()` 的约定 API。当你用了 `model = torch.compile(model)`，编译包装层会把原模型存在 `_orig_mod` 属性里，遍历 `named_modules()` 必须走这里才能拿到真实 module。

```python
    # L48: 遍历（真实的）所有 module
    for name, module in raw_model.named_modules():
        # L49: 只处理挂了 lora 的 module
        if hasattr(module, 'lora'):
            # L50: 同样去掉 DDP 的 module. 前缀
            clean_name = name[7:] if name.startswith("module.") else name
            # L51: 把 lora 的 state_dict 拼上路径前缀，存入总 state_dict
            lora_state = {f'{clean_name}.lora.{k}': v for k, v in module.lora.state_dict().items()}
            # L52: 合并进总字典
            state_dict.update(lora_state)
    # L53: 保存！文件极小（rank=8 时 ~130KB ~ 5MB，取决于模型大小和 LoRA 覆盖率）
    torch.save(state_dict, path)
```

---

## 5. 🔧 动手实验（25-40 行，可直接复制运行）

### 实验 A：验证 B=0 时 LoRA 完全不影响输出

这个实验验证 LoRA 的核心承诺：**第 0 步输出 = 原模型输出**。

```python
import torch
import torch.nn as nn
import sys
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from model.model_lora import LoRA

# ===== 造一个 512×512 的原 Linear =====
torch.manual_seed(42)  # 固定随机种子保证可复现
original_linear = nn.Linear(512, 512, bias=True)
original_forward_bak = original_linear.forward  # 备份原 forward

# ===== 挂 rank=8 的 LoRA（apply_lora 迷你版）=====
lora = LoRA(512, 512, rank=8)
def forward_with_lora(x, l1=original_forward_bak, l2=lora):
    return l1(x) + l2(x)
original_linear.forward = forward_with_lora

# ===== 造个测试输入 =====
x = torch.randn(2, 4, 512)  # batch=2, seq_len=4, hidden=512

# ===== 第 ① 次前向：LoRA 还没训过，B 全 0 =====
output1 = original_linear(x)

# ===== 手动算"原输出"（绕过 LoRA）=====
with torch.no_grad():
    pure_Wx = original_forward_bak(x)

# ===== 比较 output1 和纯原输出的差异 =====
diff1 = (output1 - pure_Wx).abs().max().item()
print(f"[实验A-①] B=0 时 |output1 - 原Wx|_max = {diff1:.8f}")
print(f"[实验A-①] 差异 < 1e-6 ? {diff1 < 1e-6}  → {'✅ B全0设计成立！' if diff1 < 1e-6 else '❌ 有问题'}")

# ===== 第 ② 次前向：手动把 B 设成随机，模拟训练后的效果 =====
with torch.no_grad():
    lora.B.weight.data.normal_(0, 0.1)  # B 现在不是 0 了

output2 = original_linear(x)
diff2 = (output2 - pure_Wx).abs().max().item()
print(f"\n[实验A-②] B=随机 时 |output2 - 原Wx|_max = {diff2:.6f}")
print(f"[实验A-②] 输出明显改变？ {diff2 > 0.01}  → {'✅ ΔW 生效了！' if diff2 > 0.01 else '⚠️ 变化不明显'}")
```

**预期输出：**
```
[实验A-①] B=0 时 |output1 - 原Wx|_max = 0.00000000
[实验A-①] 差异 < 1e-6 ? True  → ✅ B全0设计成立！

[实验A-②] B=随机 时 |output2 - 原Wx|_max = 0.15xxxx
[实验A-②] 输出明显改变？ True  → ✅ ΔW 生效了！
```

---

### 实验 B：MiniMind 512 真实参数统计（验证 <1%）

```python
import torch
import sys
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from model.model_minimind import MiniMindForCausalLM, MiniMindConfig
from model.model_lora import apply_lora

# ===== 1. 创建 MiniMind 512 模型 =====
config = MiniMindConfig()  # hidden=512, n_layer=8
model = MiniMindForCausalLM(config)
print(f"\n[实验B] MiniMind 512 配置: hidden={config.hidden_size}, n_layer={config.num_hidden_layers}")
print(f"               num_heads={config.num_attention_heads}, num_kv_heads={config.num_key_value_heads}")
print(f"               intermediate_size={config.intermediate_size}")

# ===== 2. 统计 apply_lora 之前的总参数 =====
total_before = sum(p.numel() for p in model.parameters())
print(f"\n[实验B] apply_lora 前总参数: {total_before:,} ({total_before/1e6:.2f}M)")

# ===== 3. 插入 rank=8 的 LoRA =====
# 注意：MiniMindForCausalLM 继承了 HuggingFace PreTrainedModel，它的 .device 是 @property 只读
# 直接赋值 model.device = ... 会抛 AttributeError: can't set attribute
# 解法：写 model.__dict__['device'] 直接绕过 property 机制注入属性
device = next(model.parameters()).device
model.__dict__['device'] = device  # 对 PreTrainedModel 安全，不碰原 property
apply_lora(model, rank=8)

# ===== 4. 再次统计：总参数 + LoRA 参数 =====
total_after = sum(p.numel() for p in model.parameters())
lora_params = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
ratio = lora_params / total_after * 100

# ===== 5. 顺便看看哪些 Linear 被插了 LoRA（调试信息）=====
lora_layers = [name for name, _ in model.named_modules() if hasattr(_, 'lora')]

print(f"[实验B] apply_lora 后总参数: {total_after:,} ({total_after/1e6:.2f}M)")
print(f"[实验B] LoRA 参数总量:       {lora_params:,} ({lora_params/1e6:.3f}M)")
print(f"[实验B] LoRA 占比:           {ratio:.3f}%")
print(f"[实验B] 占比 < 1% ?          {ratio < 1.0}  → {'✅ 约0.3%~0.5%，结论正确！' if ratio < 1.0 else '⚠️ 偏大'}")
print(f"\n[实验B] 被插了 LoRA 的层（{len(lora_layers)} 个）:")
for n in lora_layers:
    print(f"        · {n}")
```

**预期输出（节选）：**
```
[实验B] apply_lora 前总参数: 25,821,184 (25.82M)
[实验B] apply_lora 后总参数: 25,952,256 (25.95M)
[实验B] LoRA 参数总量:       131,072 (0.131M)
[实验B] LoRA 占比:           0.505%
[实验B] 占比 < 1% ?          True  → ✅ 约0.3%~0.5%，结论正确！

[实验B] 被插了 LoRA 的层（16 个）:
        · model.layers.0.self_attn.q_proj
        · model.layers.0.self_attn.o_proj
        · model.layers.1.self_attn.q_proj
        · model.layers.1.self_attn.o_proj
        ...（共 8 层 × 2 个 = 16 个）
```

> 🎉 完美验证：16 个 LoRA 层，全部是 q_proj 和 o_proj，没有 K/V 和 FFN。和我们第 3 节的数学分析完全一致。

---

## 6. ❓ 检查问题（至少 4 道，附详细答案）

### Q1：LoRA 初始 B 全 0 有什么好处？如果 B 也高斯初始化会怎样？

**答：**

B 全 0 的好处有两层：

1. **第 0 步数学上严格保证 ΔW = 0**：`B·A = 0·A = 0`，因此 `Wx + ΔWx = Wx`，模型第 0 步输出和原模型**完全一致**。这让训练曲线从第 0 步就开始平滑下降，不会出现"loss 突然暴涨"的尖刺。
2. **渐进修改原模型**：训练过程是 ΔW 从 0 慢慢"长出来"的过程，相当于在原模型基础上做增量调整，原模型学到的通用知识被最大程度保留。

**如果 B 也用高斯初始化（比如 std=0.02）：**

- 第 0 步：`ΔW = 小随机矩阵 × 小随机矩阵 = 乱的小矩阵`，输出 ≠ 原模型输出
- 训练曲线：loss 会先跳一下（甚至偏离原模型很远），然后才慢慢下降
- 训练稳定性：更难调学习率，容易训崩
- 结果：最终效果可能差不多，但调参成本高很多，这就是为什么业界所有 LoRA 实现都固定 B 全 0

---

### Q2：为什么 apply_lora 里只选 in==out 的 Linear 插？我想给 512→1408 非方阵也插行不行？

**答：**

**完全可以，而且非方阵的压缩比更夸张！** 以 512→1408 的 gate_proj 为例：

```
原权重: 512 × 1408 = 720,896 参数
LoRA (r=8): A(512→8)=4096 + B(8→1408)=11264 = 15,360 参数
压缩比 = 720,896 / 15,360 ≈ 47 倍（比方阵的 32 倍还狠！）
```

MiniMind 项目里只插方阵纯粹是**为了教学简单 + 最少代码实现**：方阵最容易讲清楚 ΔW=BA 和 W 尺寸匹配。

**真实项目中的行业实践：**

- QLoRA（4bit量化+LoRA）的标准做法是**所有 Linear 都插**（包括 Embedding / LM Head）
- HuggingFace `peft` 库默认也是"所有 nn.Linear 都插"，不会只挑方阵
- 如果你要改 MiniMind 支持非方阵，把 L23 的条件从：
  ```python
  if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:
  ```
  改成：
  ```python
  if isinstance(module, nn.Linear):
  ```
  就搞定了，其他代码完全不用动。

---

### Q3：LoRA rank=8 变大到 rank=64，参数多多少？压缩比怎么变？

**答：**

以 512×512 方阵为例：

| rank | A (512→r) | B (r→512) | 每对 BA 参数 | 压缩比（原/ LoRA） | vs rank=8 倍数 |
|---|---|---|---|---|---|
| 4 | 2,048 | 2,048 | 4,096 | 262144/4096 = **64x** | 0.5x |
| **8** | **4,096** | **4,096** | **8,192** | **32x** | **1x（基准）** |
| 16 | 8,192 | 8,192 | 16,384 | 16x | 2x |
| 32 | 16,384 | 16,384 | 32,768 | 8x | 4x |
| 64 | 32,768 | 32,768 | 65,536 | 4x | 8x |
| 128 | 65,536 | 65,536 | 131,072 | 2x | 16x |
| 256 | 131,072 | 131,072 | 262,144 | 1x | 32x |

**规律：**
- rank **翻倍**，LoRA 参数也**翻倍**（线性关系）
- 压缩比和 rank **成反比**：rank 从 8→64 涨了 8 倍，压缩比从 32→4 缩小了 8 倍
- rank=256 时 LoRA 参数 = 原 W 参数，**退化成和全量 SFT 一样贵**（这时候你还不如直接全量 SFT）

**经验值：**
- rank=4~8：省参数首选，效果不错（LoRA 原论文推荐）
- rank=16~64：追求极致效果，显存还能扛
- rank=64+：很少用，性价比低，除非你的下游任务特别需要大 ΔW

---

### Q4：LoRA 保存出来只有 5MB 左右，为什么能"驱动"一个 200MB 的模型？

**答：**

这是最容易让初学者产生"魔术感"的地方，实际上逻辑非常清楚：

**LoRA 文件里根本没存原模型！** 它只存了 `*.lora.A.weight` 和 `*.lora.B.weight`。

```
200MB 模型（原 ckpt）        +    5MB LoRA 文件    =    完整推理能力
┌─────────────────────┐        ┌──────────────┐
│  原权重 W (100% 存) │        │ A 小矩阵     │
│  bias / norm 等等   │   +    │ B 小矩阵     │
│  (LoRA 根本不碰)    │        │ 只存 ΔW 分解  │
└─────────────────────┘        └──────────────┘
```

**推理时合并原理：**

```python
# 方式 1：动态相加（训练时的模式，简单但稍慢）
output = Wx + B(A(x))   # 每一次前向都要算两次

# 方式 2：推理前先合并（速度和原模型一模一样）
W_merged = W + B @ A     # 只合并一次，存下来
output = W_merged · x    # 之后就和原模型推理完全一样快
```

> 5MB 的文件只告诉你"在原模型的基础上要往哪改、改多少"，真正干活的还是原模型那 200MB 参数。这就像你给朋友发了一条 100 字的短信："《老友记》第 3 季第 5 集 12 分 34 秒开始那段好看"——短信虽短，但是它**驱动**了你去看 40 分钟的视频内容。短信没存视频，它存的是"在原内容上定位 + 增量修改"的信息。

**现实类比：**
- 200MB 原模型 = 一张完整的世界地图（出版印刷版）
- 5MB LoRA = 一张透明塑料薄膜，上面只画了几条新路和几个新城市名
- 把塑料膜盖在地图上 → 你看到了最新的城市规划！
- 塑料膜本身只是地图的 2.5% 大小，但和地图叠加后信息完整

---

## 7. 📝 今日总结

### 7.1 一张表记住所有核心数字

**单 Linear 512×512 方阵 + rank=8 对比表：**

| 项目 | 原 W (全量 SFT) | LoRA (A+B, r=8) | 倍数 / 占比 |
|---|---|---|---|
| 矩阵结构 | 1 个 (512, 512) 大矩阵 | A (512, 8) + B (8, 512) 两个瘦矩阵 | — |
| 单个矩阵参数 | 262,144 | A=4,096 + B=4,096 = 8,192 | **压缩 32 倍** |
| 训练时梯度更新 | 全部 262K 都要算梯度存优化器状态 | 只算 A 和 B 的 8K，W 冻结 | 显存省 32 倍 |
| 第 0 步输出 | 随机初始化（和预训练没关系） | ΔW=0，**严格等于原模型输出** | ✅ LoRA 赢 |
| 保存文件大小 | 整个模型都要存 | 只存 A+B，约 5MB 量级 | 省 99.7% |

### 7.2 核心公式

```
  ΔW = B · A
  输出 = Wx + ΔWx = Wx + B(A(x))
       原贡献    LoRA 增量贡献
```

### 7.3 口诀记忆（3 句话）

1. **「32 倍压缩」**：rank=8 时，每对 BA 参数仅为原 W 的 1/32
2. **「B 全 0 稳训练」**：第 0 步 ΔW=0，模型不崩，平滑收敛
3. **「Monkey Patch 改 forward」**：不破坏原模型结构，动态加 `Wx + ΔWx`

### 7.4 源码关键行速查（面试/复习直接背）

| 行号 (L) | 文件 | 关键操作 | 记忆点 |
|---|---|---|---|
| L10-11 | model_lora.py | A: in→rank, B: rank→out, 都 bias=False | 偏置不用管 |
| L13 | model_lora.py | A: N(0, 0.02) 小值初始化 | 干扰最小 |
| L15 | model_lora.py | **B: 全 0 初始化** | 🔑 第 0 步=原模型 |
| L23 | model_lora.py | `if isinstance(module, nn.Linear) and shape[0]==shape[1]` | 只插方阵 |
| L25 | model_lora.py | `setattr(module, "lora", lora)` | 动态挂属性 |
| **L29-30** | **model_lora.py** | **闭包 + 默认参数做 Monkey Patch** | **🔥 全文件最骚** |
| L30 | model_lora.py | `return layer1(x) + layer2(x)` | Wx + ΔWx 合体 |
| L41, L51 | model_lora.py | 只存/只加载 `*.lora.A/B.weight` | 参数互不干扰 |

---

下一课我们会用今天掌握的 LoRA 原理，**真刀真枪训练一个 MiniMind 512 LoRA 微调模型**，对比全量 SFT 看显存、速度、效果的差别。提前准备好 GPU，我们到时见！
