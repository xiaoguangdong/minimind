# 第3阶段 第4课：KV Cache 推理加速 —— 生成时不要"重复做旧题"

> 📍 源码位置：[model_minimind.py#L184-L188](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L184-L188)（Attention 层的 KV 处理）
> 和 [model_minimind.py#L399-L401](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L399-L401)（MiniMindModel 的 cache 起始位置计算）

---

## 1. 🎯 学习目标

1. 大模型"逐字生成"的流程是什么？不用 KV Cache 会多做多少无用功？
2. `past_key_value` 是什么东西？形状长什么样？每层一个吗？
3. `start_pos` 怎么来的？和 RoPE 取 `cos[start_pos:start_pos+seq_len]` 什么关系？

---

## 2. 🍎 生活比喻

### 逐字生成的过程（不用 KV Cache）

你写作文是**一个字一个字写**的，每写一个新字之前都要**重读整篇已经写的内容**：

```
第1步：""             → 脑子想第一个字 → 写下"我"
第2步：重读"我"       → 脑子想下一个字 → 写下"在"
第3步：重读"我在"     → 脑子想下一个字 → 写下"学"
第4步：重读"我在学"   → 脑子想下一个字 → 写下"习"
第5步：重读"我在学习" → ...
...
```

写到第 100 个字，你已经把"我"字重新读了 99 遍！**超级浪费时间**。

### 用了 KV Cache 就变成

```
第1步："" → 写"我"    → 把"我"的 K/V 存进小本子（cache）
第2步：看小本子里"我"的 K/V + 新写的"在"的 K/V → 生成下一个字"学"
       → 顺手把"在"的 K/V 补进小本子（不用重算"我"的！）
第3步：本子里有"我+在"的 K/V + 新"学" → 生成下一个字
       → 补"学"进小本子
...
```

**每个历史 token 的 K/V 只算一次，存起来下次用。** 写到第 N 个字，计算量从 O(N²) 变成 O(N)，快 N 倍！

---

## 3. 📐 形状追踪

假设：8 层 Transformer，每层 KV 形状是 `[B, T_kv, kv_heads=2, head_dim=64]`

### 不用 Cache（Prefill 阶段）

输入 Prompt："今天天气真好"（6个token）→ 一次性生成 6 个位置的 K/V：

```
每层 K: [1, 6, 2, 64]   V: [1, 6, 2, 64]
（然后丢掉，下一轮白算了）
```

### 用 Cache（Decode 阶段，生成第 1 个新字）

1. 第 1 步：Prefill，把 Prompt 6 个 token 的 K/V 一次性算好，存起来：

```
past_key_values = [None, None, ...]（8层，每层一个None）
↓ Prefill 之后变成：
past_key_values[0] = (K0: [1,6,2,64], V0: [1,6,2,64])
past_key_values[1] = (K1: [1,6,2,64], V1: [1,6,2,64])
...
past_key_values[7] = (K7, V7)
```

2. 第 2 步：生成新字，输入只有 1 个新 token（前一步的输出），但要把 cache 里旧的 K/V 带上：

```
forward(input_ids = [新token x], past_key_values = ↑上面的8层cache)
  ↓
Attention 层内：
  先算新 token 的 K_new, V_new   → 形状 [1, 1, 2, 64]
  把旧的拼上：K = cat([past_K, K_new]) → [1, 6+1=7, 2, 64]
             V = cat([past_V, V_new]) → [1, 7, 2, 64]
  Q 只有 [1, 1, 8, 64]（新来的1个token）
  打分 Q·K^T：[1,8,1,64] × [1,8,64,7] → [1,8,1,7]  （只算1行！）
  ↓
输出：1 个新 token 的预测
  ↓
返回 presents：每层新的 (K: [1,7,...], V: [1,7,...])，下次接着用！
```

### 生成速度对比（T 是 prompt 长度，L 是层数）

| 方案 | 第1字计算 | 第m字计算 | 总m个字的复杂度 |
|------|----------|----------|----------------|
| 不用Cache | ~ O(T²L) | ~ O((T+1)²L) | O(m·(T+m)²L) 慢死！ |
| 用 KV Cache | ~ O(T²L) 第一次慢 | ~ O(T·L) 每次加1行 | **O(T²L + m·T·L)** 快N倍！ |

生成 1000 个字、prompt=2048 时，能快上百倍！这就是为什么所有大模型推理都必须用 KV Cache。

---

## 4. 💻 源码逐行精解

### 4.1 Attention 层内处理 KV Cache

```python
# L184: 注释已经写了：kv_cache实现
if past_key_value is not None:

    # L186: K_new 形状 [B, new_token_len, kv_heads, dim]
    #        past_key_value[0] 形状 [B, old_len, kv_heads, dim]
    #        在 dim=1（seq_len 维）拼接 → 总长度 = old + new
    xk = torch.cat([past_key_value[0], xk], dim=1)

    # L187: V 同理，完全一样
    xv = torch.cat([past_key_value[1], xv], dim=1)

# L188: 如果 use_cache=True（推理模式），就把"当前层这次算完的完整K/V"返回出去
#         外面的 MiniMindModel 会把每层的 present 收集起来，下次再当 past_key_values 传进来
past_kv = (xk, xv) if use_cache else None
```

### 4.2 MiniMindModel 顶层：presents 收集 + start_pos 计算

（提前看看第4阶段会详细讲的代码，这里只讲和 KV Cache 相关的）

```python
# L399: 特殊判断：如果传进来的 past_key_values 是 huggingface 的 Cache 类对象
#        我们这里简化，只接受 list/tuple，为了保险把它置 None
if hasattr(past_key_values, 'layers'): past_key_values = None

# L400: 如果 past_key_values 没传（第一次 prefill），就造 8 个 None 当占位
#        8个，对应每层一个
past_key_values = past_key_values or [None] * len(self.layers)

# L401: 关键！算 start_pos —— "这次输入的第一个 token 在序列中的实际位置"
#        如果有 cache，cache 里 past_key_values[0][0] 就是第0层的K，
#        形状 [B, old_len, kv_heads, dim]，old_len 就是已经生成过的长度！
#        所以 start_pos = old_len，后面 RoPE 就从这个位置开始取编码
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

# L405-L408: RoPE 从 start_pos 取，不是永远从 0 取！
position_embeddings = (
    self.freqs_cos[start_pos : start_pos + seq_length],  # 注意切片！
    self.freqs_sin[start_pos : start_pos + seq_length]
)

# L410-L419: 遍历每层，把该层的 past_kv 传进去，收集该层的 present
presents = []
for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
    hidden_states, present = layer(
        hidden_states, position_embeddings,
        past_key_value=past_key_value, use_cache=use_cache,
        attention_mask=attention_mask
    )
    presents.append(present)   # 每层的 (K, V) 都存起来
# 最后 presents 会通过 return 返回出去，下次调用再传进来当 past_key_values
```

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

torch.manual_seed(42)

# 1. 造一个超小模型方便测
config = MiniMindConfig(
    hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    vocab_size=500, max_position_embeddings=256,
)
model = MiniMindForCausalLM(config)
model.eval()

# 2. 造一个 prompt：[10, 20, 30]（假装是 3 个 token 的输入）
prompt_ids = torch.tensor([[10, 20, 30]])  # [B=1, T=3]
print(f"Prompt token IDs: {prompt_ids.tolist()}, 长度={prompt_ids.shape[1]}")

# ========== 方式 A：不用 KV Cache，逐字生成 ==========
generated_a = prompt_ids.clone()
with torch.no_grad():
    for _ in range(3):  # 生成 3 个字
        out = model(generated_a, use_cache=False)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_a = torch.cat([generated_a, next_tok], dim=1)
print(f"\n不用Cache，生成3字后的完整序列: {generated_a.tolist()}")

# ========== 方式 B：用 KV Cache，逐字生成 ==========
generated_b = prompt_ids.clone()
past_kv = None
with torch.no_grad():
    # 第1次：prefill 整个 prompt，拿到 cache
    out = model(prompt_ids, past_key_values=past_kv, use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_kv = out.past_key_values  # ← 把第一次算完的 2 层 K/V 都存好！
    generated_b = torch.cat([generated_b, next_tok], dim=1)
    print(f"\nPrefill后，每层KV形状：")
    for i, (k, v) in enumerate(past_kv):
        print(f"  层{i} K形状={list(k.shape)}, V形状={list(v.shape)}")

    # 第2、3次：只传新的 1 个 token，带上 cache
    for step in range(2):
        # 输入只剩 1 个新token！不是整段重算！
        out = model(next_tok, past_key_values=past_kv, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_kv = out.past_key_values  # 每层的KV长度又加了1
        generated_b = torch.cat([generated_b, next_tok], dim=1)
        print(f"  生成第{step+2}字后，层0的K形状={list(past_kv[0][0].shape)}（seq维度又加1）")
print(f"用Cache，生成3字后的完整序列: {generated_b.tolist()}")

# ========== 验证：两种方式结果应当完全一致 ==========
same = torch.equal(generated_a, generated_b)
print(f"\n✅ 两种方式生成结果完全相同？ {same}（True就对了！KV Cache只加速不改结果）")
```

---

## 6. ❓ 检查问题

**Q1**：训练时为什么不用 KV Cache？（train_pretrain.py 里都是一次性输入一整段 labels）

> 答：训练时是**整段都有正确答案**的，直接一次性 forward 整段 [B, T, H] 就好，根本没有"逐字生成"过程。每步都要算完整的 T×T 注意力矩阵，才能得到每个位置的 loss 和梯度。KV Cache 是**推理/生成专用**的优化。

**Q2**：KV Cache 占的显存和什么成正比？怎么估算？如果上下文很长显存不够怎么办？

> 答：占 2（K+V）× layers × batch × seq_len × (kv_heads × d_head) × bytes_per_token（bf16=2）
>
> 正比于：层数、batch、上下文长度。MiniMind 很小（8层×小hidden）所以不明显。大模型如果 T 到 128k，KV Cache 会占几十 GB。解决方案：
> 1. GQA（这节课学过，减 KV 头）
> 2. Window Attention（滑动窗口，只缓存最近 N 个 token）
> 3. 卸载/分页缓存（类似虚拟内存）

**Q3**：为什么 RoPE 要 `cos[start_pos:start_pos+seq_length]` 取切片？直接取前 seq_length 个不行吗？

> 答：不行！举个例子：
> - 第一次 prefill prompt="我 爱 学"，这3个字的位置是0、1、2，用 cos[0:3]
> - 第二次生成新 token "习"，这1个新token的**实际位置是3**，不是0！所以要取 cos[3:4]！
>
> 否则如果直接取 cos[0:1]，模型会以为"习"出现在第0位，位置错乱，预测就不准了。

---

## 7. 📝 今日总结

```
逐字生成的 2 种模式：

模式A（不用Cache，傻算）：
  prompt="我爱" → forward(2字) → 第3字
  "我爱学"     → forward(3字) → 第4字  ❌ 每次"我爱"都重算一遍！

模式B（KV Cache，高效）：
  第1步 prefill："我爱" 算2字的K/V → 缓存起来（2层×各[B,2,2,d]）
                          ↓ 拿到第3字预测
  第2步 decode：  输入"学"(1字) + 旧KV
                 → 只算"学"的K/V → 和旧KV cat([B,2,...], [B,1,...]) = [B,3,...]
                          ↓ 拿到第4字预测
  第3步 decode：  输入"习"(1字) + 长1的KV（[B,3,...]）→ 又加1个
                          ...
```

**一句话**：KV Cache = 推理时把之前 token 的 K/V 存起来，下次新 token 直接用旧的，不用重算。Attention 层用 `cat(past_K, new_K)` 拼接，外层循环把每层的 presents 存起来来回传。搭配 RoPE 的 `start_pos` 切片，保证位置编码依然正确。省时间 N 倍，结果和傻算的完全一样。
