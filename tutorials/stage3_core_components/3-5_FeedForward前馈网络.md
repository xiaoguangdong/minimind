# 第3阶段 第5课：FeedForward 前馈网络 —— Attention 听完就到它来"想"

> 📍 源码位置：[model_minimind.py#L216-L229](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L216-L229)

---

## 1. 🎯 学习目标

1. Transformer Block 里 Attention 和 FFN 分别做什么？为什么要两个都有，只留一个不行吗？
2. FFN 的形状为什么是 `H → 4H → H`（在 MiniMind 里是 8/3H）？中间搞这么大一层图啥？
3. **SwiGLU 激活函数**：`act_fn(gate_proj(x)) * up_proj(x)` 比普通 ReLU 的 FFN 强在哪？

---

## 2. 🍎 生活比喻

### Transformer Block 的分工

每一层 Transformer = 两个模块轮流上，像一个**双人工作流**：

```
上一层输出
    ↓
┌──────────────────────────────┐
│ 1️⃣ Attention（注意力层）       │
│   做什么："听大家说话"        │
│   输入：多个token的向量       │
│   做：token之间互相看、交换信息 │ ← token-token 之间的交互
│   输出：每个token都"融合了上下文"的新向量
└──────────────────────────────┘
    ↓   （残差连接：加上输入本身）
┌──────────────────────────────┐
│ 2️⃣ FeedForward（前馈网络层）   │
│   做什么："自己独立思考"      │
│   输入：每个token的向量（独自处理） │ ← **逐token独立，互不干扰！**
│   做：把信息从512维升到更大的维度 →
│        非线性激活 → 降回512维
│   输出：每个token"深度思考后"的向量
└──────────────────────────────┘
    ↓   （残差连接：加上输入）
下一层输入
```

### 类比：一个"团队做项目"

- **Attention = 开会讨论**：大家把信息汇总、你说我听，各自的理解都融合了
- **FFN = 会后各自写报告**：每个人拿到开会后的信息，各自关起门来加工、整理、产出
- 只开会不写报告（没 FFN）= 信息交流了但没人做深度加工
- 只写报告不开会（没 Attention）= 每个人闭门造车，不知道别人有什么信息

两者配合才能既"有全局视野"又"有深度加工"。

---

### FFN 的三明治结构

FFN 长这样（SwiGLU 版，MiniMind 用的）：

```
x（512维）
  │
  ├→ gate_proj（线性层）→ 512 → 1365 维（中间大）
  │                        ↓
  │                      SiLU 激活（非线性，负数压扁一点）
  │                        ↓
  └→ up_proj（线性层）  → 512 → 1365 维
                            ↓
                    逐元素相乘（⊙）← 这是"门控"：
                                    gate 大的地方让 up 信息通过，
                                    gate 小的地方把 up 信息压没
                            ↓
                    down_proj（线性层）→ 1365 → 512 维
                            ↓
                    + dropout
                            ↓
                    输出（512维，和输入形状一样！）
```

**为什么中间要放大到 8/3×H ≈ 2.666H？**
- 维度越高，FFN 能记住的"小规则/小知识"越多（每个维度像一个小槽位）
- 经典 Transformer 用 4H，但 LLaMA/现在流行 8/3H（配合 SwiGLU，效果更好、参数量略少）
- MiniMind 默认就是 8/3H，然后再对齐到 64 的整数倍（GPU 计算更高效）

---

## 3. 📐 数学原理

### 普通 FFN（原 Transformer 论文版）

```
FFN(x) = max(0, x·W₁ + b₁) · W₂ + b₂
       = ReLU(x·W₁) · W₂    ← dropout 省略
         H→4H        4H→H
```

问题：ReLU 把负数直接砍成 0，信息损失大；而且没有"门控"概念。

### SwiGLU 版（现在业界主流，MiniMind 用的）

```
SiLU(z) = z · σ(z)   ← Swish / SiLU 激活：不像ReLU砍死负数，是"平滑软版"
                     σ=sigmoid，把 z 缩放到 0~1 的门

SwiGLU(x) = ( SiLU(x·W_gate)  ⊙  (x·W_up) )  · W_down
                H → 8/3 H           H → 8/3 H         8/3 H → H
```

三个线性层（gate / up / down），参数量：

```
W_gate: H × (8/3 H) =  8/3 H²
W_up:   H × (8/3 H) =  8/3 H²
W_down: (8/3 H) × H =  8/3 H²
────────────────────────────
= 8 H²

对比原版（4H + bias版约 8 H²+b）：参数量差不多，但效果提升明显！
```

LLaMA 论文证明：SwiGLU 显著优于 ReLU/GeLU FFN，现在几乎所有新模型都用这个结构。

---

## 4. 💻 源码逐行精解

```python
# L216: FeedForward 类，继承 nn.Module
class FeedForward(nn.Module):

    # L217-L226: __init__，参数是 MiniMindConfig
    def __init__(self, config: MiniMindConfig):
        super().__init__()

        # L219-L221: 自动算 intermediate_size（中间放大的维度）
        if config.intermediate_size is None:
            # 默认按 8/3 × hidden_size 来，这是 SwiGLU 最佳比例
            intermediate_size = int(config.hidden_size * 8 / 3)
            # 然后向上取整到 64 的倍数（GPU 的 TensorCore 算矩阵乘法时，64倍数更高效！）
            # (a + 64 - 1) // 64  =  ceil(a / 64)
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)

        # L222-L224: 三个线性层，全部 bias=False（Transformer 惯例）
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

        # L225: dropout
        self.dropout = nn.Dropout(config.dropout)

        # L226: 激活函数（从 config 取，默认 silu = SiLU/Swish）
        # ACT2FN 是 transformers 库的字典：字符串 → 实际函数
        # 比如 "silu" → F.silu，"relu" → F.relu
        self.act_fn = ACT2FN[config.hidden_act]

    # L228-L229: forward！一句话写完
    def forward(self, x):
        # 拆解：
        # 1. self.gate_proj(x)              → [B, T, H] → [B, T, intermediate]
        # 2. self.act_fn(...)               → SiLU 激活（平滑门控）
        # 3. * self.up_proj(x)              → 和 up_proj 的输出逐元素相乘（Gate！）
        # 4. self.down_proj(...)            → [B, T, intermediate] → [B, T, H]
        # 5. self.dropout(...)              → 最后 dropout
        return self.dropout(
            self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        )
```

### 💡 为什么 3 个 proj 的名字这么怪？

- `gate_proj`：门控投影，输出经过 SiLU 变成 0~1 范围的"门"
- `up_proj`：上采样/上升投影，把 H 放大到 intermediate（Up = H → 更大）
- `down_proj`：下采样投影，把大维度降回 H（Down = 大 → H）

这是 LLaMA 系列的命名风格，大家沿用的。

### 💡 形状不匹配会不会乘错？

不会。`*` 是逐元素乘法（哈达玛积），只要两个张量形状一样就行：
- gate_proj(x) 形状：`[B, T, intermediate]`
- up_proj(x) 形状：`[B, T, intermediate]`
- `*` 之后还是 `[B, T, intermediate]`，然后给 down_proj

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, FeedForward

torch.manual_seed(42)
config = MiniMindConfig(hidden_size=12, hidden_act="silu")  # 超小H=12
ffn = FeedForward(config)
print("📋 FFN 结构信息：")
print(f"  hidden_size = {config.hidden_size}")
print(f"  intermediate_size = {config.intermediate_size}")
print(f"  gate_proj 权重: {list(ffn.gate_proj.weight.shape)}")
print(f"  up_proj   权重: {list(ffn.up_proj.weight.shape)}")
print(f"  down_proj 权重: {list(ffn.down_proj.weight.shape)}")
total_params = sum(p.numel() for p in ffn.parameters())
print(f"  总参数量: {total_params}（≈ 3×12×{config.intermediate_size}={3*12*config.intermediate_size}）")

# 1. 手动模拟 forward 过程
B, T = 1, 3
x = torch.randn(B, T, config.hidden_size)
print(f"\n输入 x: 形状={list(x.shape)}")

# Step 1: gate + up
g = ffn.gate_proj(x)
u = ffn.up_proj(x)
print(f"gate_proj(x) shape = {list(g.shape)}")
print(f"up_proj(x)   shape = {list(u.shape)}")

# Step 2: SiLU(gate) × up
silu_g = torch.nn.functional.silu(g)
after_gate = silu_g * u
print(f"SiLU(gate) * up: min={after_gate.min():.3f}, max={after_gate.max():.3f}")
print("   → 因为 SiLU 把负数压到<0，正数保留，所以 gate≈0 的位置 up信息被压没了！")

# Step 3: down + dropout
with torch.no_grad():  # 这里要eval模式避免dropout随机
    ffn.eval()
    official_out = ffn(x)
manual_out = ffn.down_proj(after_gate)  # eval时dropout=identity
diff = (manual_out - official_out).abs().max().item()
print(f"\n✅ 手动和官方forward差的max: {diff:.8f}（≈0就对了！）")

# 2. 验证：FFN 是逐 token 独立的！
#    改 x 的第一个 token，看输出是不是只有第一个 token 变了
x2 = x.clone()
x2[0, 0] += 100.0  # 只改第0个token
with torch.no_grad():
    out1, out2 = ffn(x), ffn(x2)
diff_tokens = (out1 - out2).abs().sum(dim=-1)
print(f"\n🔍 验证FFN逐token独立：改了第0个token后，各token的变化量：")
for t in range(T):
    print(f"  token{t}: 变化量总和 = {diff_tokens[0,t].item():.4f} {'（变化了 ✓' if diff_tokens[0,t]>1e-6 else '（没变，正确！逐token独立 ✓')}")
print("   如果只有 token0 变了，其他没变 → 证明 FFN 处理各 token 是独立的，不互相看！")
```

---

## 6. ❓ 检查问题

**Q1**：FFN 会不会出现"不同 token 之间信息交流"？为什么？

> 答：不会。FFN 的三个 Linear 层都只对**最后一维（feature 维）**做变换，token 之间（dim=1）完全独立。
>
> 这就是 Transformer 的设计分工：
> - **Attention** = 跨 token 的信息融合
> - **FFN** = 每个 token 内部的知识加工
>
> 两者配合，每一层都先"看全局"再"自己想"。

**Q2**：如果把 FFN 的 intermediate_size 改小一半（比如 4/3 H），会怎样？改大呢？

> 答：
> - 改小 → 参数量减少，FFN 装不下那么多"小知识"，模型能力下降
> - 改大 → 参数量暴涨，过拟合风险、显存占用、计算速度都变差
>
> 8/3 H 是论文里广泛验证过的"甜点"。

**Q3**：为什么 gate_proj 和 up_proj 不合并成一个更大的 Linear，输出 2×intermediate 再切半？

> 答：可以！很多实现（比如 FlashAttention2 的 FFN 融合核）就是这么干的。分开写只是可读性好，逻辑清晰。性能上 fused 版会略快（少一次 kernel launch）。

---

## 7. 📝 今日总结

```
Transformer 每个 Block 的分工：
     ╱  Attention：token 之间"开会"，交换上下文信息（跨 token）
Block
     ╲  FeedForward：每个 token "独立思考"，加工学到的知识（独立 token）

           FeedForward 的数据流：
   x [B,T,H]
       ├─────────────┐
       ↓ gate_proj    ↓ up_proj
   [B,T,8/3H]     [B,T,8/3H]
       ↓ SiLU         │
  平滑后的"门"         │
    0~1 之间          │
       ↓              │
       × ← 逐元素相乘（门控：不重要的信息被压成0附近）
       │
       ↓ down_proj
   [B,T,H] + dropout
       ↓
   输出（和输入形状相同，可以安全加残差！）
```

**一句话**：FFN 是每个 token 独立的"知识加工大脑"，用 SwiGLU（SiLU门控 + 双线性层 + 降维投影）结构，把 512 维先放大 8/3 倍装知识，非线性加工后再压回 512 维。和 Attention 配合，一层 Transformer 既融合上下文又深度加工信息。
