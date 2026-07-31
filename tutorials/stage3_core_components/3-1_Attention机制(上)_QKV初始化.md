# 第3阶段 第1课：Attention 机制（上）—— Q、K、V 三兄弟与初始化

> 📍 源码位置：[model_minimind.py#L150-L166](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L150-L166)

---

## 1. 🎯 学习目标

1. 为什么叫"注意力"？它解决了什么问题（不用它会怎样？）
2. Q、K、V 三个字母分别代表什么？生活中对应的角色是谁？
3. 代码里 4 个 Linear 层（q_proj、k_proj、v_proj、o_proj）分别在干什么？
4. **GQA（分组查询注意力）**的 num_attention_heads 和 num_key_value_heads 有什么关系？

---

## 2. 🍎 生活比喻

### 不用 Attention 会怎样？

你在做**英语阅读理解**：一篇文章有 10 个句子，后面有一道题：

> "第 3 句提到的小明，最后去了哪里？"

如果是**老模型（RNN/LSTM）**处理方式：
- 从第1句读到第10句，最后压缩成一个**固定长度的向量**（相当于考试时不允许翻试卷，只凭脑子记住全部内容）
- 文章一长，信息全忘了！

如果是**Attention**的处理方式：
- 题目（Query）问什么，就回文章里找**相关的句子**（Key），把**最相关句子的内容**（Value）摘出来读
- 文章再长也没关系，相关的信息不会丢！

这就是 **Attention = 根据查询，从一堆信息里挑最相关的来看**。

### Q、K、V 三兄弟是谁？

用**图书馆找书**的比喻：

| 字母 | 名字 | 图书馆类比 | 任务 |
|------|------|-----------|------|
| **Q** | Query 查询 | 你想问的问题，比如"关于深度学习的书" | 我现在在找什么？ |
| **K** | Key 键 | 每本书封面上的**标签/索引**（分类、书名关键词） | 每个位置有什么？ |
| **V** | Value 值 | 书里的**具体内容** | 每个位置的实质是什么？ |

流程：
1. 你拿着 Q（问题）去和每个书的 K（标签）**做相似度**（打分）
2. 分高的书（最相关）**权重高**，分低的权重低（softmax 归一化）
3. 按权重把每本书的 V（内容）**加权求和** → 得到你需要的答案！

---

### 多头（Multi-Head）又是什么？

还是找书，你现在有**8个小助手**（8个头）同时找：
- 第1个小助手：找"历史类"的相关内容
- 第2个小助手：找"数学类"的相关内容
- 第3个小助手：找"图+表"的内容
- ……
- 最后把 8 个人的结果**拼起来（concat）+ 过一个线性层融合（o_proj）**

多头 = 让模型同时从**多个不同角度**关注相关信息。

---

## 3. 📐 数学原理（简化版）

### Self-Attention 的数学公式（一步步看）

输入：一句话的所有 token 的向量 `X = [x₁, x₂, ..., x_T]`（形状 `[T, H]`，T是token数，H是hidden_size）

```
Step 1: 投影，得到 Q, K, V
  Q = X × Wq    → [T, H] × [H, H] = [T, H]
  K = X × Wk    → [T, H] × [H, H] = [T, H]
  V = X × Wv    → [T, H] × [H, H] = [T, H]
  （这里每个token的Q/K/V都从自己的x向量投影出来，所以叫"自注意力"——自己问自己）

Step 2: Q 和 K 做相似度打分（点积）
  Scores = Q × Kᵀ / √d_head    → [T, H] × [H, T] = [T, T]
  （除以√d_head是"缩放点积注意力"，防止数值太大）
  Scores[i][j] = 第i个token应该花多少注意力在第j个token上

Step 3: Causal Mask（因果掩码）— 大模型特有！
  "第i个token只能看前面 i 个token，不能看后面的"
  （因为模型在预测"下一个词"，作弊偷看后面就没意义了）
  把 Scores 的右上三角（j > i 的位置）全部设为 -∞

Step 4: Softmax 归一化，每一行和为 1
  Attn_Weight = softmax(Scores, dim=-1)   → [T, T]
  第i行：第i个token对每个位置j花的"注意力比例"

Step 5: 用权重把 V 加权求和
  Output = Attn_Weight × V     → [T, T] × [T, H] = [T, H]
  第i行输出 = Σ Attn_Weight[i][j] × V_j
```

### Multi-Head 的形状变化

假设 `H=512`, `heads=8`, 那么每个头的维度 `head_dim = 512/8 = 64`：

```
Q 的形状 [T, 512]
   ↓ 切成8个头
Q 的形状 [T, 8, 64]   （每个头拿到 [T, 64] 的 Q）
   ↓ 每个头独立做上面5步注意力
每个头输出 [T, 64]
   ↓ concat 拼起来
最终输出 [T, 8*64=512]
   ↓ o_proj 线性层融合
最终输出 [T, 512]   ← 回到原来的维度，可以继续丢给下一层
```

---

## 4. 💻 源码逐行精解（初始化部分）

```python
# L150: Attention 类，继承 nn.Module，是 Transformer 的核心组件
class Attention(nn.Module):

    # L151-L166: __init__ 初始化，需要传入 MiniMindConfig
    def __init__(self, args: MiniMindConfig):
        super().__init__()

        # L153: 确定 KV 头数（MiniMind 用的是 GQA，不是 MHA）
        # - 如果 config 没指定 num_key_value_heads，就和 Q 头数一样（标准MHA）
        # - 否则就用 config 指定的（MiniMind默认 Q头8个, KV头2个 → GQA！）
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )

        # L154: 断言！Q头数必须能被 KV头数整除
        # 因为：8个Q头 / 2个KV头 = 4 → 每4个Q头共享同一组KV（下节课细讲 repeat_kv）
        assert args.num_attention_heads % self.num_key_value_heads == 0

        # L155-L156: 保存头数信息，forward要用
        self.n_local_heads = args.num_attention_heads           # Q头数 = 8
        self.n_local_kv_heads = self.num_key_value_heads        # KV头数 = 2
        self.n_rep = self.n_local_heads // self.n_local_kv_heads  # 复制倍数 = 4

        # L158: 每个头的维度。hidden_size=512, 头数=8 → 每头64维
        self.head_dim = args.hidden_size // args.num_attention_heads

        # L159-L161: 3个线性层（投影层），把输入X投影到Q、K、V
        # 注意：它们都是 bias=False（不加分度偏移，Transformer 的常见设置）
        #
        # q_proj: 输入 [H] → 输出 [n_local_heads × head_dim] = H
        #         （8头×64维=512维，和hidden_size一样）
        self.q_proj = nn.Linear(args.hidden_size,
                                args.num_attention_heads * self.head_dim,
                                bias=False)
        # k_proj: 输入 [H] → 输出 [n_local_kv_heads × head_dim] = 2×64=128
        #         （KV头少，所以参数量也少！这就是GQA省显存的关键）
        self.k_proj = nn.Linear(args.hidden_size,
                                self.num_key_value_heads * self.head_dim,
                                bias=False)
        # v_proj: 和 k_proj 形状完全一样
        self.v_proj = nn.Linear(args.hidden_size,
                                self.num_key_value_heads * self.head_dim,
                                bias=False)

        # L162: o_proj（Output Projection）—— 多头结果融合层
        # 输入 = 所有头concat后的维度 = n_local_heads × head_dim = H
        # 输出 = hidden_size，和输入Attention之前的维度一样
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim,
                                args.hidden_size,
                                bias=False)

        # L163-L165: Dropout（训练时随机丢弃一部分神经元，防过拟合）
        self.attn_dropout = nn.Dropout(args.dropout)   # 对注意力权重 dropout
        self.resid_dropout = nn.Dropout(args.dropout)  # 对输出 dropout
        self.dropout = args.dropout

        # L166: Flash Attention 开关！（PyTorch 2.0+ 的 CUDA 核优化）
        # 满足3个条件就用：
        #   1) PyTorch 有 scaled_dot_product_attention 函数（≥2.0）
        #   2) config.flash_attn = True（默认开）
        # flash_attn 比手动实现快 2-4 倍，显存少一半！
        self.flash = (hasattr(torch.nn.functional, 'scaled_dot_product_attention')
                      and args.flash_attn)
```

### 💡 小问题：MiniMind 默认配置下，Attention 的参数量是多少？

```
hidden_size=512, num_heads=8, kv_heads=2, head_dim=64

q_proj: 512 × 512        = 262,144
k_proj: 512 × (2×64) = 512×128 = 65,536
v_proj: 512 × 128        = 65,536
o_proj: 512 × 512        = 262,144
─────────────────────────────────────
合计: 655,360 参数 ≈ 65.5万
```

如果是标准 MHA（KV头也是8个），k_proj、v_proj 各多 4 倍，总共多 3×65536×3 = 589,824 参数。这就是 GQA 省参数的地方！

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, Attention

# 1. 造一个超小配置，好算
config = MiniMindConfig(
    hidden_size=16,          # 隐藏层16维
    num_attention_heads=4,   # 4个Q头
    num_key_value_heads=2,   # 2个KV头（GQA 4:2）
    dropout=0.0,
    flash_attn=False,        # 不用flash，方便我们看手动计算流程
)
attn = Attention(config)

print("📋 Attention 结构信息：")
print(f"  Q头数: {attn.n_local_heads}, KV头数: {attn.n_local_kv_heads}")
print(f"  每个头维度: {attn.head_dim}")
print(f"  复制倍数n_rep: {attn.n_rep}")
print(f"  q_proj 形状: {attn.q_proj.weight.shape}")
print(f"  k_proj 形状: {attn.k_proj.weight.shape}")

# 2. 造一个简单的输入：batch=1, seq_len=3, hidden=16
#    3个 token："我 爱 你"，每个向量16维
x = torch.randn(1, 3, 16)  # [B, T, H]

# 3. 手动计算 Q, K, V 投影过程
xq = attn.q_proj(x)  # [1, 3, 16]（4头×4维=16）
xk = attn.k_proj(x)  # [1, 3, 8] （2头×4维=8）
xv = attn.v_proj(x)  # [1, 3, 8]
print(f"\n🧮 投影后：")
print(f"  Q 形状: {xq.shape}（= batch × seq × 头数×维度）")
print(f"  K 形状: {xk.shape}")
print(f"  V 形状: {xv.shape}")

# 4. 变形：把最后一维拆成 头数+维度
xq = xq.view(1, 3, attn.n_local_heads, attn.head_dim)     # [1,3,4,4]
xk = xk.view(1, 3, attn.n_local_kv_heads, attn.head_dim)  # [1,3,2,4]
xv = xv.view(1, 3, attn.n_local_kv_heads, attn.head_dim)  # [1,3,2,4]
print(f"  reshape后Q: {xq.shape}（batch, seq, 头数, 维度）")
print(f"  reshape后K: {xk.shape}")
print(f"  哦！K比Q少了2个头的维度，这就是GQA的本质！")

# 5. 验证：如果换成标准 MHA（KV头=4个）
config_mha = MiniMindConfig(
    hidden_size=16, num_attention_heads=4, num_key_value_heads=4,
    dropout=0.0, flash_attn=False
)
attn_mha = Attention(config_mha)
xk_mha = attn_mha.k_proj(x)
print(f"\n📊 MHA vs GQA：")
print(f"  MHA K 参数量：{attn_mha.k_proj.weight.numel():>6}")
print(f"  GQA K 参数量：{attn.k_proj.weight.numel():>6}")
print(f"  省了 {100 - attn.k_proj.weight.numel()/attn_mha.k_proj.weight.numel()*100:.0f}% 参数！")
```

---

## 6. ❓ 检查问题

**Q1**：为什么叫"自注意力"（Self-Attention）？和"交叉注意力"（Cross-Attention）有什么区别？

> 答：
> - **自注意力**：Q、K、V 全都来自同一个输入 X（自己注意自己）。语言模型里用这个，让句子里每个字和其他字建立关系。
> - **交叉注意力**：Q 来自输入 A，K、V 来自输入 B（A 去注意 B）。比如 Stable Diffusion 里，"文本提示词"去注意"图像特征"。

**Q2**：`Wq, Wk, Wv` 为什么不合并成一个大矩阵？为什么一定要分开？

> 答：其实可以！很多实现（比如原 Transformer 论文）就是合并的。分开写只是更清楚。分开的好处是：Q/K/V 的输出维度可能不同（比如 GQA 这里 KV 头数少，维度就小），合并不方便。

**Q3**：`o_proj` 是做什么的？如果没有它会怎样？

> 答：o_proj 把多头的结果**融合**回原来的维度。如果没有它，多头的结果虽然维度对（concat后正好是H），但"各头各干各的"，没有一个线性组合让模型学会"怎么综合不同头的信息"。

---

## 7. 📝 今日总结

```
输入 x（形状 [B, T, 512]）
    │
    ├───────────────┬───────────────┐
    ↓ q_proj        ↓ k_proj        ↓ v_proj   ← 3个线性层投影
 [B,T,8×64]     [B,T,2×64]      [B,T,2×64]    ← GQA：KV头比Q少！
    │                │               │
    └──────┬─────────┴───────────────┘
           ↓
   （下节课 forward 里：变形 → RoPE → 打分 → softmax → 加权V → concat → o_proj）
```

**一句话**：Attention = 输入经过 Q、K、V 三个线性层投影，变成 "我在找什么/有什么/内容是什么" 三份信息。GQA 让 KV 头数比 Q 少，节省显存和参数，几乎不损失效果。初始化就是把这 4 个线性层（+dropout+flash开关）准备好，等 forward 里用。
