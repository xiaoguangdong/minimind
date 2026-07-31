# 第3阶段 第2课：Attention 机制（下）—— Forward 完整计算流程

> 📍 源码位置：[model_minimind.py#L169-L213](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L169-L213)

---

## 1. 🎯 学习目标

1. 把 Attention 的 forward 拆成 8 步，每步都能讲清楚形状怎么变的
2. 因果掩码（Causal Mask）具体怎么加？为什么是上三角设为 -inf？
3. Flash Attention 和手动计算有什么区别？什么时候走 Flash 分支？

---

## 2. 🍎 生活比喻

上节课我们准备了 Q、K、V（查询、索引、内容）。这节课就是**实际去图书馆找书的完整过程**：

1. **拆人头**：把大部队分成 8 个小组，每组自己干
2. **盖位置戳**：给 Q、K 加 RoPE 位置编码（上一阶段学过！）
3. **缓存老内容（可选）**：如果之前已经找过一次了，直接把上次的书拿来，不全重翻
4. **换队形**：方便矩阵乘法的形状排列
5. **KV复制**：因为 KV 头只有 2 组，复制 4 份配给 8 个 Q 头（GQA）
6. **打分挑书**：Q×Kᵀ（相似度）→ 除 √d → 遮掉后面的书 → softmax 得到权重
7. **加权拿内容**：Attn × V 得到每个小组的结果
8. **合体**：8 个小组的结果拼起来，最后一个线性层总结输出

---

## 3. 📐 数学+形状追踪（重点！）

假设：`B=2, T=5, H=512, heads=8, kv_heads=2, head_dim=64`

```
输入 x: [2, 5, 512]

Step 1: Q/K/V 投影（上节课学的）
  Q = x·Wq → [2, 5, 512]   （8×64）
  K = x·Wk → [2, 5, 128]   （2×64，KV头少）
  V = x·Wv → [2, 5, 128]

Step 2: reshape 成 头+维度
  Q → [2, 5, 8, 64]    （每个头一个小Q）
  K → [2, 5, 2, 64]
  V → [2, 5, 2, 64]

Step 3: 应用 RoPE（调用第2阶段学的 apply_rotary_pos_emb）
  Q, K ← 按位置旋转 Q 和 K（V 不旋转！）

Step 4: 如果有 past_key_value（KV Cache，下节课学），就把过去的K/V拼上
  K = cat([past_K, K]) → [2, 5+past_len, 2, 64]
  V = cat([past_V, V])

Step 5: 把 seq_len 维和 头维 换位置，方便矩阵乘法
  Q.permute([0,2,1,3]) → Q: [2, 8, 5, 64]
  K.permute([0,2,1,3]) → K: [2, 2, 5, 64]   ← 头数还是2！
  V.permute([0,2,1,3]) → V: [2, 2, 5, 64]

Step 6: repeat_kv：把 KV 头复制成和 Q 头一样多（GQA的关键）
  repeat 4倍 → K: [2, 8, 5, 64], V: [2, 8, 5, 64]
  （8个Q头现在有匹配的8个KV头了！）

Step 7: Scaled Dot-Product Attention（核心）
  7a. Q × K^T / √64  →  Scores: [2, 8, 5, 5]   （每个头一张5×5的打分表）
  7b. Causal Mask:    →  对每个头的5×5表，上三角 j>i 的位置设为 -∞
  7c. Softmax(行)     →  Attn_Weight: [2, 8, 5, 5]  每行和=1
  7d. Attn × V        →  Output_per_head: [2, 8, 5, 64]

Step 8: 复原形状 + 融合
  8a. transpose 回去 → [2, 5, 8, 64]
  8b. reshape 合头   → [2, 5, 512]   （8×64=512）
  8c. o_proj 线性融合 → [2, 5, 512]   ← 输出，和输入形状一模一样！
  8d. residual dropout → 同上，随机丢一点输出，完成！
```

---

## 4. 💻 源码逐行精解

```python
# L169: forward 函数，接收5个参数（第1个self是类本身）
def forward(self,
            x: torch.Tensor,                          # 输入 [B, T, H]
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # (cos, sin) from RoPE
            past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # KV缓存
            use_cache=False,                          # 要不要返回KV给下次用
            attention_mask: Optional[torch.Tensor] = None):  # 额外mask（padding等）

    # L175: 提取 batch_size 和 seq_len，后面经常用
    bsz, seq_len, _ = x.shape

    # ====================== Step 1：投影 + 拆头 ======================
    # L176: 一次做完三个投影。x 形状 [B, T, H]
    xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    # 此时：
    #   xq: [B, T, n_local_heads * head_dim]      = [B, T, 512]  for default
    #   xk: [B, T, n_local_kv_heads * head_dim]   = [B, T, 128]
    #   xv: [B, T, n_local_kv_heads * head_dim]   = [B, T, 128]

    # L177-L179: 把最后一维"拆"成 [头数, head_dim] 两维
    # .view 不会复制数据，只是改变形状（类似 reshape）
    xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)       # [B, T, 8, 64]
    xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)    # [B, T, 2, 64]
    xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)    # [B, T, 2, 64]

    # ====================== Step 2：应用 RoPE 位置编码 ======================
    # L181-L182: 还记得第2阶段学的 apply_rotary_pos_emb 吗？
    # cos/sin 形状 [T, head_dim]，已经是当前位置对应的了
    # 注意！只对 Q、K 加 RoPE，V 不加！（经典结论：V不需要位置，QK打分里已经融入了位置）
    cos, sin = position_embeddings
    xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

    # ====================== Step 3：KV Cache（下节课细讲） ======================
    # L185-L188: 如果有 past_key_value（之前的K、V缓存）
    #   就把"过去的KV"和"现在新增的KV"在 seq_len 维度拼起来
    #   比如前4个token已经算过K/V了，这次新来了1个token，就拼在一起是5个
    if past_key_value is not None:
        xk = torch.cat([past_key_value[0], xk], dim=1)  # 沿seq_len维度cat
        xv = torch.cat([past_key_value[1], xv], dim=1)
    # 如果 use_cache=True（推理阶段用），就把新的KV返回出去，下次还能用
    past_kv = (xk, xv) if use_cache else None

    # ====================== Step 4：换形状 + repeat_kv ======================
    # L190-L194: 换顺序 + 复制 KV
    # 矩阵乘法要求：最后一维要和对方的倒数第二维一样
    # Q 要乘 K^T，所以形状排列为 [batch, heads, seq, dim]，这样每头内的 [seq, dim] 能直接乘
    xq, xk, xv = (
        xq.transpose(1, 2),                                       # [B, 8, T, 64]
        repeat_kv(xk, self.n_rep).transpose(1, 2),                # [B, 2, T, 64] → repeat4次 → [B, 8, T, 64]
        repeat_kv(xv, self.n_rep).transpose(1, 2)                 # 同上
    )

    # ====================== Step 5：打分（两种实现：Flash / 手动） ======================
    # L196: 用 Flash Attention 的条件（同时满足）：
    #   1) flash开  2) 新token>1  3) 没用cache  4) 没自定义mask
    if self.flash and (seq_len > 1) and (past_key_value is None) and \
       (attention_mask is None or torch.all(attention_mask == 1)):

        # L197: 直接调用 PyTorch 官方 CUDA 核
        # dropout_p: 训练时启用dropout，推理时0
        # is_causal=True: 官方帮我们实现 causal mask（不用自己写！）
        output = F.scaled_dot_product_attention(
            xq, xk, xv,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )

    else:
        # --------------- 手动 Attention 实现（原理清楚版）---------------
        # L199: 打分 = Q · K^T / √d    [B, H, T, 64] × [B, H, 64, T_kv] → [B, H, T, T_kv]
        # 这里的 / 用 / math.sqrt(self.head_dim) 做缩放，防止数值太大softmax太尖
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # L200: 因果掩码（Causal Mask）—— 第i个token不能看到 j>i 的token
        # 注：这里写的是 scores[:, :, :, -seq_len:] += mask
        #     这是考虑到有KV cache时，T_kv可能比T大（前面是cache的，后面新的要mask）
        #     mask 本身是 [seq_len, seq_len] 的上三角
        # torch.triu(..., diagonal=1)：diagonal=1表示"主对角线以上1条"开始的上三角
        # 也就是 i=0时遮掉 j=1,2,3,4... （只能看自己）
        #       i=1时遮掉 j=2,3,4...   （能看自己和第0个）
        scores[:, :, :, -seq_len:] += torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
            diagonal=1
        )

        # L202-L205: 额外的 attention_mask（比如 padding 遮掉）
        # 形状从 [B, T] → unsqueeze两次 → [B,1,1,T]，能广播到 [B, H, T, T]
        if attention_mask is not None:
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
            scores = scores + extended_attention_mask

        # L207: softmax + 类型还原（先转float32算softmax防数值问题，再转回原精度）
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        # L208: 对注意力权重做 dropout（训练时随机丢一些"注意力通路"）
        scores = self.attn_dropout(scores)
        # L209: 权重 × V → 得到每头的输出！
        output = scores @ xv   # [B, H, T, T] × [B, H, T, 64] → [B, H, T, 64]

    # ====================== Step 6：合体 + 输出融合 ======================
    # L211: transpose 回去 [B, H, T, 64] → [B, T, H, 64]
    #       reshape → [B, T, H*64=512]
    output = output.transpose(1, 2).reshape(bsz, seq_len, -1)

    # L212: o_proj 融合所有头的信息 + dropout
    output = self.resid_dropout(self.o_proj(output))

    # L213: 返回两个东西：
    #   1) output: Attention 的最终输出，形状 [B, T, H]
    #   2) past_kv: 如果 use_cache=True 就是 (K, V) 对，推理加速用
    return output, past_kv
```

---

## 5. 🔧 动手实验

```python
import torch
import math
from model.model_minimind import MiniMindConfig, Attention

# 造一个可复现的小例子
torch.manual_seed(42)
config = MiniMindConfig(
    hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
    dropout=0.0, flash_attn=False   # 用手动版，方便我们验证每一步
)
attn = Attention(config)
attn.eval()  # eval模式，去掉dropout随机性

# 1. 造输入：T=4 个 token
B, T, H = 1, 4, 16
x = torch.randn(B, T, H)

# 2. 造假的 position_embeddings（cos/sin 形状 [T, head_dim]，这里全用零方便看注意力本身）
head_dim = H // config.num_attention_heads  # = 4
fake_cos = torch.ones(T, head_dim)    # cos0=1
fake_sin = torch.zeros(T, head_dim)   # sin0=0 → 相当于没加RoPE
pos_emb = (fake_cos, fake_sin)

# 3. 用我们学的8步，逐步追踪！
with torch.no_grad():
    # Step 1: 投影
    xq, xk, xv = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    print(f"Step1投影后: xq={xq.shape}, xk={xk.shape}, xv={xv.shape}")

    # Step 2: reshape
    xq2 = xq.view(B, T, attn.n_local_heads, head_dim)
    xk2 = xk.view(B, T, attn.n_local_kv_heads, head_dim)
    xv2 = xv.view(B, T, attn.n_local_kv_heads, head_dim)
    print(f"Step2拆头后: xq={xq2.shape}, xk={xk2.shape}")

    # Step 3: RoPE（这里fake cos/sin相当于没加）
    from model.model_minimind import apply_rotary_pos_emb
    xq3, xk3 = apply_rotary_pos_emb(xq2, xk2, fake_cos, fake_sin)

    # Step 4: 换形状 + repeat kv
    from model.model_minimind import repeat_kv
    xq4 = xq3.transpose(1, 2)
    xk4 = repeat_kv(xk3, attn.n_rep).transpose(1, 2)
    xv4 = repeat_kv(xv2, attn.n_rep).transpose(1, 2)
    print(f"Step4变形+repeat后: xq={xq4.shape}, xk={xk4.shape}（KV头已经和Q一样多了！）")

    # Step 5: 手动算注意力分数
    scores = (xq4 @ xk4.transpose(-2, -1)) / math.sqrt(head_dim)
    print(f"\n📊 注意力分数 scores（头0）形状 = {scores[0,0].shape}:")
    print(scores[0, 0])  # 第一个batch第一个头的4×4分数矩阵

    # 加因果掩码
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    scores_masked = scores.clone()
    scores_masked[:, :, :, -T:] += mask
    print("加Causal Mask后（头0）：")
    print(scores_masked[0, 0])  # 看！上三角变成 -inf 了

    # Softmax
    attn_weight = torch.softmax(scores_masked, dim=-1)
    print("Softmax后注意力权重（头0），每行和≈1：")
    print(attn_weight[0, 0])
    print(f"每行和验证: {attn_weight[0, 0].sum(dim=-1)}")

    # 乘 V
    manual_output_per_head = attn_weight @ xv4
    print(f"\n手动算的每头输出 shape: {manual_output_per_head.shape}")

    # Step 6: 合体
    manual_output = manual_output_per_head.transpose(1, 2).reshape(B, T, -1)
    manual_output = attn.o_proj(manual_output)

# 4. 和官方 forward 对比（应该完全一样！）
with torch.no_grad():
    official_output, _ = attn(x, pos_emb)
print(f"\n✅ 手动计算和官方 forward 差的最大绝对值: "
      f"{(manual_output-official_output).abs().max().item():.10f}（≈0就对了！）")
```

---

## 6. ❓ 检查问题

**Q1**：如果没有 causal mask，会发生什么？（训练时/推理时）

> 答：
> - 训练时：模型可以"偷看答案"——第2个token的预测可以看到第3个token的信息。Loss会很低，但模型其实没学会预测下一个词的能力，推理时完全不行。
> - 推理时：逐字生成，没有未来token，所以其实无所谓，但为了一致一般都开。

**Q2**：Flash Attention 为什么比手动快 2-4 倍？原理大概是什么？

> 答：手动版 Attention 做 Q×Kᵀ 会先产生一个巨大的 `[B, H, T, T]` 矩阵（T=4k时就是1600万元素/头），这个矩阵要在 GPU 的**显存（HBM）**里读写，很慢。
>
> Flash Attention 把计算拆成小块（Tiling），每次只在 GPU 的**高速缓存（SRAM）**里算一小块，算完立刻合并，**不把那个巨大矩阵写回显存**。读写 HBM 的次数少了 N 倍，速度自然暴增。

**Q3**：为什么 softmax 之前要 `scores.float()`，然后再 `.type_as(xq)` 转回去？

> 答：半精度（bf16/fp16）的数值范围小，softmax 这种"先指数再求和"的操作很容易溢出（exp 太大）或精度损失。转 fp32 算更稳，算完再转回原精度省显存。

---

## 7. 📝 今日总结

```
输入 x [B, T, H]
  │
  ├→ q_proj → xq [B,T,8×64] ─┐
  ├→ k_proj → xk [B,T,2×64]  ├→ view → [B,T,头,64]
  └→ v_proj → xv [B,T,2×64]  ─┘
          ↓
      apply RoPE (只旋Q,K)
          ↓
      + past KV (if any)  ← KV Cache
          ↓
   transpose → [B,头,T,64] + repeat_kv(KV复制)
          ↓
  ┌───────打分分支（二选一）─────────┐
  │ FlashAttn: 官方核一步搞定       │
  │ 手动版: QKᵀ/√d + CausalMask +  │
  │         softmax(weights) × V    │
  └─────────────────────────────────┘
          ↓
  transpose回 → [B,T,8×64] → o_proj → dropout → 输出 [B,T,H]
```

**一句话**：Attention forward = 投影 → 拆头 → 加RoPE → （拼缓存）→ 变形状+复制KV → 打分（遮后看前→权重→乘V）→ 合头→融合线性层。其中"Causal Mask 挡住未来信息"是语言模型的灵魂，而 Flash Attention 是让这一切跑得飞快的工程魔法。
