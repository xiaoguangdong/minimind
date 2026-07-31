# 第3阶段 第3课：GQA 分组查询注意力 —— 省显存不丢效果的魔法

> 📍 源码位置：
> - repeat_kv 函数：[model_minimind.py#L140-L147](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L140-L147)
> - 使用处（Attention init & forward）：[model_minimind.py#L153-L157](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L153-L157) 和 [model_minimind.py#L191-L193](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L191-L193)

---

## 1. 🎯 学习目标

1. MHA / MQA / GQA 三种注意力方案分别是什么？有什么进化脉络？
2. 为什么减少 KV 头数量能省显存？KV 头的瓶颈在推理还是训练？
3. `repeat_kv` 函数具体怎么把 2 组 KV 扩展成和 Q 头一样多的？"共享KV"是什么意思？

---

## 2. 🍎 生活比喻

想象一个**班级辩论赛**：

- 班上有 **8 个辩手（Q 头，8个不同的问题角度）**要去查资料
- 辩论队有一个**资料库（V 的内容）**和一套**卡片索引（K 的标签）**

### 方案 A：MHA（Multi-Head Attention，原始 Transformer）

每个辩手**自己的私人资料柜 + 自己的卡片索引**：
- 8 个辩手 = 8 套独立的 KV
- 好处：每个人的资料都量身定做，发挥最好
- 坏处：要存 8 套资料柜，超级占地方（内存爆炸！）

### 方案 B：MQA（Multi-Query Attention，PaLM 提出）

**全班级共享 1 套公共资料柜 + 1 套索引**：
- 8 个辩手都去翻同 1 套 KV
- 好处：省翻了！显存只要原来的 1/8
- 坏处：大家都挤一套资料，找起来不精准，效果可能稍微降一点

### 方案 C：GQA（Grouped-Query Attention，LLaMA2 提出）⭐ MiniMind 用的

**分成 2 组，每组 4 个辩手共用 1 套 KV**：
- 总共有 2 套 KV（比 MHA 少，比 MQA 多）
- 辩手1-4 共享 KV组A，辩手5-8 共享 KV组B
- 好处：省 75% 显存，质量几乎和 MHA 一样
- 这就是"折中方案"，工业界现在的主流！

```
MHA:  Q Q Q Q Q Q Q Q     每个Q头配一组KV
      │ │ │ │ │ │ │ │
      K K K K K K K K
      V V V V V V V V

MQA:  Q Q Q Q Q Q Q Q     所有Q头共享一组KV
      └─┴─┴─┴─┴─┴─┴─┘
                │
                K
                V

GQA:  Q Q Q Q   Q Q Q Q   分成2组，每组4个Q共享一组KV（LLaMA2方案！）
      └──┬──┘   └──┬──┘
         K          K
         V          V
```

---

## 3. 📐 显存/参数对比

假设：hidden_size=512, head_dim=64

| 方案 | Q头 | KV头 | k_proj参数 | v_proj参数 | 相对MHA比例 |
|------|-----|------|-----------|-----------|------------|
| **MHA** | 8 | 8 | 512×512=262K | 262K | 100% |
| **GQA** | 8 | 2 | 512×128=65K | 65K | 25% |
| **MQA** | 8 | 1 | 512×64=32K | 32K | 12.5% |

> 💡 **关键：KV Cache 的显存才是大头！**
>
> 训练时 KV 投影的参数省得不算多，但**推理时的 KV Cache** 是真正吃显存的地方：
> - 每生成 1 个 token，要保存每个层的 K、V 矩阵
> - 上下文 T=4096，L=80层，B=1，KV Cache 总量 ≈ 2×L×B×T×(kv_heads×d)
> - MHA(8头): 2×80×1×4096×512 ≈ 335M 元素
> - GQA(2头): 2×80×1×4096×128 ≈ 84M 元素  → **省 75%！**
> - 这就是为什么 LLaMA2/LLaMA3 都切换到 GQA！

---

## 4. 💻 源码逐行精解

### 4.1 `repeat_kv` 函数：让 KV "假装"有 8 个头

```python
# L140: repeat_kv —— 把 KV 的头数从 n_local_kv_heads 复制到 n_local_heads
# x 的形状：[batch, seq_len, num_kv_heads, head_dim]
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""

    # L142: 拆形状，bs=batch, slen=seq_len, ...
    bs, slen, num_key_value_heads, head_dim = x.shape

    # L143-L144: 如果 n_rep=1（就是 MHA 的情况，KV头=Q头），啥也不用做
    if n_rep == 1:
        return x

    # L145-L146: 关键魔法 —— 不靠实际复制数据（repeat），靠 expand 广播"假装"有更多头
    # Step 1: x[:, :, :, None, :] → [bs, slen, num_kv_heads, 1, head_dim]
    #         插入一个新维度（复制倍数的维度）
    # Step 2: .expand(..., n_rep, ...) → [bs, slen, num_kv_heads, n_rep, head_dim]
    #         expand 不复制数据，只是在逻辑上让这个维度看起来有 n_rep 个一样的值
    # Step 3: .reshape(..., num_kv_heads*n_rep, head_dim) → [bs, slen, n_local_heads, head_dim]
    #         把 "KV头×倍数" 压平成"Q头数"
    #
    # 举例：num_kv_heads=2, n_rep=4 → 最终变成 8 个头
    #   原始头0 → 新的头0,1,2,3（都是一样的数据！共享）
    #   原始头1 → 新的头4,5,6,7（都是一样的数据！共享）
    return (
        x[:, :, :, None, :]                          # [B, T, 2, 1, 64]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)  # [B, T, 2, 4, 64]
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim) # [B, T, 8, 64]
    )
```

### 4.2 为什么用 `expand + reshape`，不用 `repeat_interleave`？

注释里已经写了：`"""torch.repeat_interleave(x, dim=2, repeats=n_rep)"""`

两种方式**逻辑结果完全一样**，但：
- `repeat_interleave`：真的复制数据，占用更多内存，写数据花费时间
- `expand + reshape`：`expand` 只是**视图（view）**，不复制实际数据（都是引用同一块内存），更省更快！

> 但要注意：expand 不复制的前提是"你只做读操作"。这里后面会做矩阵乘法（只读），所以没问题。

### 4.3 GQA 在 Attention 里的完整链路

回顾一下：

```python
# __init__ 里：
self.n_rep = self.n_local_heads // self.n_local_kv_heads   # 8 // 2 = 4

# forward 里（打分前）：
xq, xk, xv = (
    xq.transpose(1, 2),                       # [B, 8, T, 64]
    repeat_kv(xk, self.n_rep).transpose(1, 2),# xk原本 [B, T, 2, 64] → repeat → [B, T, 8, 64] → transpose → [B, 8, T, 64]
    repeat_kv(xv, self.n_rep).transpose(1, 2) # 同上
)
# 现在 Q/K/V 全都是 [B, 8, T, 64]，形状匹配！
# 后面的 Attention 计算就和 MHA 完全一样了
```

### 4.4 在 Flash Attention 里也能省显存

你可能会问：手动 Attention 我们自己调用了 repeat_kv，那 Flash Attention 内部呢？

答：Flash Attention 的 CUDA 核**原生支持 GQA 形状**，不需要提前 repeat，传入 `k/v` 形状为 `[B, 2, T, 64]`，它内部在计算时会高效地处理每组共享的逻辑，**比手动 repeat 更省**！这也是 Flash Attention 快的另一个原因。

（但 MiniMind 手动实现里为了代码简单，在进入 Flash Attention 之前也 repeat 了，不是最优，但不影响理解。）

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import repeat_kv

torch.manual_seed(42)
# ============= 实验1：repeat_kv 的实际效果 =============
# 造一个 K：batch=1, seq=2, kv_heads=2, dim=3
# 故意让每个头的数不一样，看怎么复制
x = torch.tensor([[[[ 1,  2,  3],     # seq0, kv头0
                    [10, 20, 30]],    # seq0, kv头1
                   [[ 4,  5,  6],     # seq1, kv头0
                    [40, 50, 60]]]])  # seq1, kv头1
print("原始 K 形状:", x.shape)   # [1, 2, 2, 3]
print("原始 K:")
print(x)

# 重复 3 倍（模拟 6Q头，2KV头，n_rep=3）
x_rep = repeat_kv(x, n_rep=3)
print(f"\nrepeat_kv(×3) 后形状: {x_rep.shape}  （kv头从2 → 2×3=6）")
print(f"seq0的6个头:")
for h in range(6):
    print(f"  头{h}: {x_rep[0, 0, h].tolist()}   {'← 来自原始KV头0' if h<3 else '← 来自原始KV头1'}")

# 验证：头0-2应该完全相同（都是KV头0的复制），头3-5也相同
assert torch.equal(x_rep[0, 0, 0], x_rep[0, 0, 1]) == True
print("\n✅ 验证：同组的Q头确实共享同一组KV！")

# ============= 实验2：expand 真的不复制数据吗？ =============
a = torch.tensor([1.0, 2.0])
b = a.expand(3, 2)  # 3行2列，每行都是 [1,2]
print(f"\nexpand后: \n{b}")
print(f"expand后的元素是不是和原a共用内存？ storage偏移都是0？")
print(f"  a.data_ptr() = {a.data_ptr()}")
print(f"  b.data_ptr() = {b.data_ptr()}  {'相同！没复制' if a.data_ptr()==b.data_ptr() else '不同'}")

# ============= 实验3：三种方案的 KV Cache 显存估算 =============
print("\n📊 KV Cache 显存对比（T=4096, layers=8, batch=1, hidden=512, head=64）")
T, L, B, H, d = 4096, 8, 1, 512, 64
bytes_per_element = 2  # bf16/fp16 = 2字节
def calc_kv_cache_mb(kv_heads):
    # 2 for K and V
    total_elements = 2 * L * B * T * (kv_heads * d)
    return total_elements * bytes_per_element / 1024 / 1024
for name, h_kv in [("MHA", 8), ("GQA", 2), ("MQA", 1)]:
    mb = calc_kv_cache_mb(h_kv)
    print(f"  {name:>5} (KV头={h_kv}): {mb:>8.1f} MB，相对MHA节省 {100-mb/calc_kv_cache_mb(8)*100:.0f}%")
```

---

## 6. ❓ 检查问题

**Q1**：GQA 为什么能"几乎不丢效果"？4 个 Q 头真的共用同一组 KV 也 OK？

> 答：实验（LLaMA2 论文）发现，不同 Q 头学到的注意力模式有些是**冗余/相似的**，特别是"关注语法结构"的头、"关注标点"的头——它们的 KV 可以共用。所以分组共享能省显存，质量下降非常少（远好于直接缩小 hidden_size 来省参数）。

**Q2**：repeat_kv 是在"训练时"也调用，还是只在"推理时"用？

> 答：训练和推理时都调用。GQA 的 KV 头少是**架构本身的设计**，不是推理时的优化。训练时 k_proj 和 v_proj 输出的就是少头的 K/V，所以 forward 里每次都要 expand 到和 Q 头一样多才能矩阵乘法。

**Q3**：MQA（1 组 KV）比 GQA 还省，为什么 LLaMA2 用 GQA 不用 MQA？

> 答：MQA 效果确实掉得比 GQA 多。LLaMA2 论文对比了：GQA 在大多数 benchmark 上和 MHA 只差 0.1%~0.5%，MQA 能差 1%+。GQA 是"省得多 + 掉得少"的甜点区间，现在是业界主流。

---

## 7. 📝 今日总结

```
GQA 核心 = 共享 KV 分组

           Q Q Q Q  Q Q Q Q     （8个Q头，各有各的问法）
           └──┬──┘  └──┬──┘
    组0共用  ↓          ↓  组1共用
             K          K        （2组KV，省显存！）
             V          V

实现方式：
  1. k_proj/v_proj 输出就是少头的 [B,T,2,64]（训练/推理都省参数）
  2. Attention打分前，repeat_kv 把 KV 头从 2 "逻辑扩展"到 8
       expand 不复制数据，靠广播视图实现 → 高效！
  3. 后面 Q·Kᵀ 打分和标准 MHA 完全一样
```

**一句话**：GQA = 把 Q 头分成几组，每组共享同一套 KV。MiniMind 默认 8Q/2KV，省 75% KV 显存，效果几乎和 MHA 一样，是现在大模型推理效率的标准配置。
