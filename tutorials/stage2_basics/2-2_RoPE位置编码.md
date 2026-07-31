# 第2阶段 第2课：RoPE 位置编码 —— 给每个字"盖时间戳"

> 📍 源码位置：
> - 预计算频率：[model_minimind.py#L109-L128](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L109-L128)
> - 应用位置编码：[model_minimind.py#L131-L137](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L131-L137)

---

## 1. 🎯 学习目标

1. 什么是位置编码？为什么模型需要知道"第几个字"？
2. RoPE（旋转位置编码）是怎么工作的？和乘 sin/cos 有什么关系？
3. 代码里的 `precompute_freqs_cis` 和 `apply_rotary_pos_emb` 分别在做什么？

---

## 2. 🍎 生活比喻

想象你让AI"完形填空"：

> "小明给小红送了一束花，__ 很开心。"

横线上应该填"小红"对吧？因为"花是送给小红的"。

但如果没有位置信息，模型看到的只是一堆词的**集合**（袋模型）：
{小明, 给, 小红, 送了, 一束, 花, 很开心}

它分不清是"小红收花开心"还是"小明送花开心"！

**位置编码就是：给每个字的向量"加点料"，让模型一眼能看出"这个字在第几位"。**

---

### 传统位置编码 vs RoPE

- **传统做法（最早的Transformer）**：位置信息直接"加"到词向量上，就像在身份证上印"座位号"
- **RoPE（旋转位置编码，现在主流）**：不对词向量加东西，而是**把向量"旋转"一个角度**——第0号位转0°，第1号位转θ₁°，第10号位转10×θ₁°……

RoPE 的优点：**天生支持外推**（训练时最多看512个字，推理时看10000字也能用）。这也是 MiniMind 用它的原因。

---

## 3. 📐 数学原理

先忘掉代码，直觉上理解一件事：

> 对于任意一个二维向量 (a, b)，如果我想把它在平面上**逆时针旋转 θ 角**，新坐标是：
>
> ```
> new_a = a·cosθ - b·sinθ
> new_b = a·sinθ + b·cosθ
> ```
>
> 旋转不改变向量长度，只改变方向！

RoPE 的核心想法就是：**把每个 token 的向量看成"一组二维小向量"，每个小向量根据位置旋转不同角度，就带上位置信息了。**

---

### 具体怎么干？

假设我们有一个 token 的 Query 向量 q，维度是 dim（比如64）：

1. **切成 dim/2 对**：`[q₁,q₂], [q₃,q₄], ..., [q_{d-1},q_d]`，每对就是一个二维向量。
2. **给每一对分配一个频率**：第 i 对的频率是 `θ_i = 10000^(-2i/dim)`，越后面的对，变化越慢。
3. **第 pos 个位置的第 i 对**：旋转 `pos × θ_i` 角度。
4. 用旋转公式乘一下，得到带位置的向量。

---

### 为了代码高效，旋转公式重写一下

原公式：
```
new_a = a·cosθ - b·sinθ
new_b = a·sinθ + b·cosθ
```

如果你把 `[a, b]` 拼成 `[a, b, a, b]` 这种（后面会知道为啥），等价于：

```
new = [a,b] * [cosθ, cosθ] + rotate_half([a,b]) * [sinθ, sinθ]
其中 rotate_half([a,b]) = [-b, a]
```

这就是代码里看到的形式！

---

## 4. 💻 源码逐行精解

### 4.1 `precompute_freqs_cis`：先把 sin/cos 算好存起来

```python
# L109: 函数名：precompute 预先计算，freqs 频率，cis = cos+i·sin（工程术语）
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6,
                         rope_scaling: Optional[dict] = None):

    # L111: 计算每一对的"基础频率"
    # torch.arange(0, dim, 2) → 取偶数下标 [0, 2, 4, ..., dim-2]
    # [: (dim // 2)]         → 取前 dim/2 个（防止边界情况）
    # .float() / dim         → 变成 0 到 1 的比例
    # rope_base ** (...)     → 10000^(-比例) = 越靠后频率越低
    # 结果 freqs 是长度 dim//2 的向量，后面每个位置都用这组频率乘
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0

    # L112-L122: rope_scaling（YaRN）是进阶外推技巧：训练时2048，推理时32768要用的
    #             先跳过，等你进阶再研究，注释已经写了公式
    if rope_scaling is not None:
        ...  # 暂时先不管，后面讲推理再讲

    # L124: t = [0, 1, 2, ..., end-1]，这是"所有可能的位置"（最多 end 个位置）
    t = torch.arange(end, device=freqs.device)

    # L125: outer 外积！每一行就是一个位置 pos
    #       第 pos 行 = [pos×f0, pos×f1, ..., pos×f_{d/2-1}]
    #       也就是这个位置每一对要旋转的角度 θ！
    freqs = torch.outer(t, freqs).float()

    # L126-L127: 关键小技巧 —— "复制一份cos/sin"
    # 每对我们有 cosθ 和 sinθ，代码里把它们复制两份堆起来：
    #   freqs_cos = [cosθ₀, cosθ₁, ..., cosθ, cosθ₀, cosθ₁, ...]  （长度变 dim）
    #   freqs_sin = [sinθ₀, sinθ₁, ..., sinθ, sinθ₀, sinθ₁, ...]
    # 这样后面 apply 的时候就不用切片配对了，直接逐元素乘！
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor

    return freqs_cos, freqs_sin
```

### 4.2 `apply_rotary_pos_emb`：把位置编码"旋"到 Q、K 上

```python
# L131: 函数名：apply 应用，rotary 旋转，pos 位置，emb 编码
#       q/k 是注意力里的Query/Key，cos/sin就是刚才预计算的
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):

    # L132-L133: 定义 rotate_half 辅助函数
    # 对一个向量 x=[a,b,c,d]（两对），输出 [-c,-d, a,b]
    # 为什么？因为：
    #   原两对        = [a,b] 和 [c,d]
    #   rotate half后  = [-b,a] 和 [-d,c] → 这就是"每对的后半放前面加负号"
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    # L135: q * cos + rotate_half(q) * sin
    #       对照前面的公式：new = q·cosθ + rot_half(q)·sinθ
    #       完美对应旋转公式的"重写版"！
    # cos.unsqueeze(unsqueeze_dim)：把 cos 从 [seq_len, dim] 变 [seq_len, 1, dim]
    #   因为 q 的形状是 [batch, seq_len, num_heads, head_dim]，要让它能广播到每个头
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))

    # L136: k 和 q 完全一样的旋转
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))

    return q_embed, k_embed
```

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import precompute_freqs_cis, apply_rotary_pos_emb

# 1. 假设有一个超小的注意力头，head_dim=4（就是2对）
freqs_cos, freqs_sin = precompute_freqs_cis(dim=4, end=10, rope_base=10)

print("预计算好的 cos（前5个位置）：")
print(freqs_cos[:5])  # 每行是一个位置的 [cos0,cos1,cos0,cos1]
print("预计算好的 sin（前5个位置）：")
print(freqs_sin[:5])

# 2. 造一个超简单的 Query：2个token，每个4维
#    故意让两个 token 的向量相同，看看位置编码后有什么区别
q = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]],    # 第0号位：横着的单位向量
                  [[[1.0, 0.0, 1.0, 0.0]]]])   # 第1号位：一样的向量

k = q.clone()  # K 也一样
q = q.transpose(1, 2)  # 调整维度符合函数要求 [batch, seq, heads, dim]
k = k.transpose(1, 2)

# 3. 应用 RoPE
cos = freqs_cos[0:2]  # 取前2个位置的cos/sin
sin = freqs_sin[0:2]
q_pe, k_pe = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=0)

print("\n原始 q（两个位置一样）：")
print(q.squeeze())
print("RoPE 后 q（两个位置不一样了！）：")
print(q_pe.squeeze())
print("\n你看！相同的向量在不同位置，旋转后方向不一样了，位置信息就融入了！")

# 4. 验证一个很酷的性质：相对位置不变性
#    pos=m 的向量 和 pos=n 的向量 做点积
#    = 和 pos=0 的向量 和 pos=n-m 的向量 做点积
#    （这个是 RoPE 能做"注意力"数学上保证相对位置的关键！）
```

---

## 6. ❓ 检查问题

**Q1**：为什么位置编码只应用在 Q 和 K 上，不应用在 V（Value）上？

> 答：因为注意力的"打分"是 Q 和 K 做点积出来的（Q×Kᵀ），只要 Q 和 K 带了位置，打分里就包含了相对位置信息。V 是"内容"本身，不参与打分，不用加位置。

**Q2**：`precompute_freqs_cis` 为什么要预先算好存成 `register_buffer`，而不是 forward 时每次算？

> 答：因为 sin/cos 和输入数据没关系，只跟位置和维度有关。先算好存起来，每次 forward 直接索引取就行，省时间！

**Q3**：如果输入长度超过 `end=32768` 会怎样？

> 答：会越界报错。所以 MiniMind 的 `max_position_embeddings` 要和 `end` 对应上。进阶用法可以用 `rope_scaling`（YaRN）技巧外推，但那是后续内容。

---

## 7. 📝 今日总结

```
文字"小明很开心"
    ↓ 分词+Embedding
token向量： [v_明, v_很, v_开, v_心]    （每个向量只知道"字义"，不知道位置）
    ↓ RoPE 旋转
位置0 v_明 × cos0 + rot(v_明) × sin0   （转了0°）
位置1 v_很 × cos1 + rot(v_很) × sin1   （转了θ₁）
位置2 v_开 × cos2 + rot(v_开) × sin2   （转了2θ₁）
位置3 v_心 × cos3 + rot(v_心) × sin3   （转了3θ₁）
    ↓
每个向量的方向不同 → 模型从方向就能读出第几个字！
```

**一句话**：RoPE = 把每个词向量按位置"旋转"一个角度，旋转角的大小编码了位置信息。和加法式位置编码相比，旋转天生支持更长上下文，是现在的主流方案。
