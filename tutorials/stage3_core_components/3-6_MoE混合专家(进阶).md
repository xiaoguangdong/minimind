# 第3阶段 第6课：MoE 混合专家（进阶选学）—— 4 个专家门诊，每个病人选 2 个看

> 📍 源码位置：
> - MoEGate 门控：[model_minimind.py#L232-L285](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L232-L285)
> - MOEFeedForward 专家路由：[model_minimind.py#L288-L349](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L288-L349)

---

## 1. 🎯 学习目标

1. 什么是稀疏 MoE（Mixture of Experts）？为什么"只激活一部分参数"反而更好？
2. MiniMind 的 MoE 里，`MoEGate` 选专家的 3 步流程是什么？`top_k_weight` 怎么算？
3. **辅助损失 aux_loss** 是啥？专家"忙闲不均"时怎么惩罚？
4. 训练和推理的专家路由分别怎么实现？为什么推理时可以不用对每个专家循环？

---

## 2. 🍎 生活比喻

### 大医院的专家门诊（MoE = 混合专家）

想象一家大医院，有 **4 个专科专家**（n_routed_experts=4）：
- 专家 0：呼吸科
- 专家 1：骨科
- 专家 2：心脏科
- 专家 3：神经科

还有 **1 个全科医生（n_shared_experts=1）**——什么病都看，相当于兜底。

来了 **100 个病人**（batch × seq_len）：
- 每个病人先去**分诊台（Gate 门控）**
- 分诊台问症状，给每个专家**打分（scores）**：这个病人去哪个专家最合适？
- 每个病人**选前 2 个专家（top_k=2）**看，比如：
  - 病人A：心脏科 + 呼吸科（胸口不舒服）
  - 病人B：骨科 + 神经科（摔到了头疼）
  - ……
- **每个专家只处理"选了自己的那些病人"**，不用处理全部 100 个！

### 这带来什么好处？

1. **总参数量大 × 每次计算量小**：4 个 FFN 专家，总参数是普通 FFN 的 4 倍，但每个 token 只激活 2 个专家，每次只算 2 个 FFN！
   - 相当于医院**可以有很多专科医生，每天值班的不多** → 看病人数还是一样，但每个专科都有深度知识。
2. **知识分仓**：不同专家学不同类型的知识（语法/数学/代码/常识...），互相不干扰。
3. 配合共享专家 + 辅助损失，效果比普通 Dense FFN 还好！

```
普通 Dense FFN：
  x → FFN(全部参数) → y            每次用 100% 参数

稀疏 MoE FFN：
  x → Gate 选 top2 专家
      ├→ 专家0(选中才用) ┐加权和 ┐
      ├→ 专家1(选中才用) ┘       ├→ y
      ├→ 专家2(没选中跳过)       │
      ├→ 专家3(没选中跳过)       │
      └→ 共享专家(永远用) ────────┘
每次只激活 top_k=2/4 个专家 + 共享专家 → 用了约一半参数，但总参数量翻倍多！
```

---

## 3. 📐 核心数学

### 3.1 门控选专家（Top-K Gating）

```
输入 h ∈ R^H（一个 token 的向量）

Step 1: 打分（和每个专家的权重向量做点积）
  g_i = h · w_i   （对专家i的分数）

Step 2: softmax 归一化（变成0~1的权重，和为1）
  p_i = softmax(g)_i = exp(g_i) / Σexp(g_j)

Step 3: 选 top_k 个 p 最大的专家
  topk_idx = [argmax1, argmax2]
  topk_weight = [p_argmax1, p_argmax2]   （如果开启norm，就重新归一化这两个）

Step 4: 最终输出 = Σ_{选中的专家e} topk_weight_e × Expert_e(h)
```

### 3.2 辅助损失 Load Balancing Loss

**问题**：如果 Gate 偏心，"所有 token 都选专家 0"，其他专家没东西学怎么办？

就像医院分诊台把所有病人都扔给一个医生，其他医生闲死，那个医生忙死。

**解决方案**：加一个辅助损失，惩罚"不均衡"：

MiniMind 用的是 sequence-level aux loss（seq_aux=True 模式）：

```
每个专家的 负载 f_i = 选中该专家的token数 / 总token数
每个专家的 重要度 P_i = 该专家 softmax 分数的均值（序列维度均值）

理想情况：每个专家的 P_i ≈ f_i ≈ 1/4（大家差不多忙）
辅助损失 aux_loss = α × Σ (P_i · f_i) × 专家数
                  = α × 点积(P, f) × n_experts

如果全集中在专家0：P=[1,0,0,0], f=[1,0,0,0] → 内积 = 1 → 损失很大（惩罚！）
如果均匀分布：    P=[0.25,..], f=[0.25,..] → 内积 = 0.25 → 损失小（奖励！）
```

训练时 `total_loss = lm_loss + aux_loss`，两个一起降。

---

## 4. 💻 源码逐行精解

### 4.1 MoEGate 门控（选专家 + 算辅助损失）

```python
# L232: 门控模块：决定每个 token 去哪个专家
class MoEGate(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok        # 每个token选几个专家（MiniMind默认2）
        self.n_routed_experts = config.n_routed_experts # 总专家数（默认4）
        self.scoring_func = config.scoring_func        # 打分函数（softmax）
        self.alpha = config.aux_loss_alpha             # 辅助损失系数 0.01
        self.seq_aux = config.seq_aux                  # 是否用序列级aux（默认True）
        self.norm_topk_prob = config.norm_topk_prob    # 选完topk后要不要重新归一化权重
        self.gating_dim = config.hidden_size
        # L245: 门控的权重：每个专家一个向量 → [n_experts, H]
        #        相当于"每个专家的分诊标准"
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    # L248-L249: Kaiming 初始化（一种标准初始化方法）
    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    # L251-L285: forward
    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        # L253: 把 [B, T, H] 拉平成 [B*T, H]，每个 token 一行独立选专家
        hidden_states = hidden_states.view(-1, h)

        # L254: 打分 logits：线性变换（没有bias）
        #        F.linear(x, W) = x @ W^T
        #        形状 [B*T, H] × [H, n_experts] = [B*T, n_experts]
        #        logits[i][e] = 第i个token对第e个专家的偏好分
        logits = F.linear(hidden_states, self.weight, None)

        # L255-L258: softmax 变成权重
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(...)

        # L260: topk 选择！在每个token的n_experts个分数里，取 top_k 个最大的
        # topk_weight: [B*T, top_k]   topk_idx: [B*T, top_k]
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        # L262-L264: 归一化 top-k 权重（让 top2 的权重加起来=1，更稳定）
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        # L266-L284: 计算辅助 loss（只有训练时算，推理时跳过）
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)  # [B, T*top_k]
            if self.seq_aux:
                # --- 序列级 aux ---
                # 1. scores_for_seq_aux: [B, T, n_experts]
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                # 2. ce = 计数每个专家被选了几次（按batch每条序列）
                # scatter_add_：把 "选中次数" 加到对应专家的位置上
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)
                                ).div_(seq_len * aux_topk / self.n_routed_experts)
                # 3. aux = Σ_b Σ_e ce[b,e] × mean_scores[b,e]   再对batch求平均 × α
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                # --- token 级 aux（简单版）---
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1),
                                    num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)     # 每个专家的负载（所有token均值）
                Pi = scores_for_aux.mean(0)      # 每个专家的分数均值
                fi = ce * self.n_routed_experts  # 负载比例
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = scores.new_zeros(1).squeeze()

        # L285: 返回 3 样东西：
        #   topk_idx:    [B*T, top_k]   每个token选了哪几个专家
        #   topk_weight: [B*T, top_k]   每个选中专家的权重
        #   aux_loss:    标量          辅助损失（训练时加到主loss上）
        return topk_idx, topk_weight, aux_loss
```

### 4.2 MOEFeedForward：专家集合 + 真正路由

```python
# L288: 把 "多个专家 + 门控 + 共享专家" 整合为一个可替代普通FFN的模块
class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        # L292-L295: 造 n_routed_experts 个 FFN 专家（都是普通 FeedForward！）
        self.experts = nn.ModuleList([
            FeedForward(config) for _ in range(config.n_routed_experts)
        ])
        self.gate = MoEGate(config)  # 门控
        # L297-L301: 可选的共享专家（永远激活，不经过Gate选择）
        if config.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(config) for _ in range(config.n_shared_experts)
            ])

    # L303-L326: forward —— 训练模式和推理模式实现不同！
    def forward(self, x):
        identity = x
        orig_shape = x.shape
        bsz, seq_len, _ = x.shape

        # L308: 先拿门控结果
        topk_idx, topk_weight, aux_loss = self.gate(x)

        # L309: x 拉平 [B, T, H] → [B*T, H]
        x = x.view(-1, x.shape[-1])
        flat_topk_idx = topk_idx.view(-1)  # [B*T*top_k] 每个选择展开

        if self.training:
            # ---------------------- 训练路由（简单易懂版） ----------------------
            # L312: 每个token复制 top_k 次（因为每个token要去 top_k 个专家）
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)

            y = torch.empty_like(x, dtype=x.dtype)   # 准备空的输出
            for i, expert in enumerate(self.experts):  # 对每个专家循环
                # L315-L317: 哪些 token 选了专家 i？—— flat_topk_idx == i
                #             只让那些 token 通过这个专家
                mask = flat_topk_idx == i
                expert_tokens = x[mask]
                if expert_tokens.shape[0] > 0:
                    y[mask] = expert(expert_tokens).to(y.dtype)
                else:
                    # 这个专家这次没分到病人——也要"碰一下参数"
                    # 不然 DDP 分布式训练会报错（有的进程参数没梯度）
                    y[mask] = expert(expert_tokens).to(y.dtype) \
                            + 0 * sum(p.sum() for p in expert.parameters())

            # L318-L319: 把 top_k 个专家的输出按权重加权求和
            # y现在是 [B*T*top_k, H] → view 成 [B*T, top_k, H]
            # 和 topk_weight.unsqueeze(-1) [B*T, top_k, 1] 相乘
            # sum(dim=1) → 每个token top_k个专家的结果加权合成一个 [B*T, H]
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)  # 还原成 [B, T, H]
        else:
            # ---------------------- 推理路由（高效版，下一段 moe_infer 实现） ----------------------
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)

        # L322-L324: 共享专家的输出直接加上（不用选，每个token必走）
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity)

        # L325: 保存 aux_loss，外面要加到总 loss
        self.aux_loss = aux_loss
        return y

    # L328-L349: 推理专用高速实现（核心思想：排序 token 按专家分组，每组一次过专家）
    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        expert_cache = torch.zeros_like(x)
        # L331: 按"专家编号"排序 → 同一个专家的token排在一起
        idxs = flat_expert_indices.argsort()
        # L332: 每个专家有多少个token？（cumsum 求分段点）
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        # L333: 排序后的索引对应的 "原 token 编号"（取整除法去掉 top_k 的重复）
        token_idxs = idxs // self.config.num_experts_per_tok

        # L338-L347: 按专家循环（只循环 n_experts=4 次！）
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:  # 这个专家没人来，跳过
                continue
            expert = self.experts[i]
            # 拿到属于这个专家的 token
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            # 一次性过专家 FFN（批量计算，快！）
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            # 乘以专家权重
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            # scatter_add_ 把输出"加回"对应 token 位置
            #   （一个 token 可能多个专家都贡献，所以用 scatter_add 累加）
            expert_cache.scatter_add_(
                0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out
            )
        return expert_cache
```

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, MOEFeedForward

torch.manual_seed(42)
config = MiniMindConfig(
    hidden_size=16,
    use_moe=True, num_experts_per_tok=2, n_routed_experts=4, n_shared_experts=1,
    aux_loss_alpha=0.01, seq_aux=True, norm_topk_prob=True,
)
moe = MOEFeedForward(config)
print(f"MoE 配置：总专家={config.n_routed_experts}，每个激活={config.num_experts_per_tok}，共享={config.n_shared_experts}")
print(f"专家 FFN 参数量每个：{sum(p.numel() for p in moe.experts[0].parameters())}")
print(f"总参数量（路由专家+共享专家+门控）：{sum(p.numel() for p in moe.parameters())}")

# 1. 看 gate 怎么选专家
B, T = 1, 4
x = torch.randn(B, T, config.hidden_size)
moe.train()
topk_idx, topk_w, aux_loss = moe.gate(x)
print(f"\n🔀 门控选择结果（每个token选2个专家，索引0~3）：")
for t in range(T):
    idx = topk_idx[t].tolist()
    w = topk_w[t].tolist()
    print(f"  token{t}: 选专家{idx}, 权重=[{w[0]:.2f}, {w[1]:.2f}], 和={sum(w):.3f}（归一化了≈1）")
print(f"辅助损失 aux_loss = {aux_loss.item():.5f}（越小说明专家负载越均匀）")

# 2. 实际 forward 一次
out = moe(x)
print(f"\n✅ MoE forward 成功！输入 {list(x.shape)} → 输出 {list(out.shape)}（形状一样）")
print(f"保存的 aux_loss: {moe.aux_loss.item():.5f}（训练时要加到 lm_loss 上）")

# 3. 训练/推理模式结果应当一致
moe.eval()
with torch.no_grad():
    out_infer = moe(x)
diff = (out - out_infer).abs().max().item()
print(f"训练模式 vs 推理模式 输出最大差：{diff:.6f}（应该较小，但因为aux不同步实现细节不一定为0）")

# 4. 验证 aux_loss 的直觉：
#    如果我们人为让所有 token 都选专家 0，aux_loss 应该变大
fake_scores = torch.zeros(1, T, 4)
fake_scores[:, :, 0] = 100.0  # 专家0分极高，其他0
fake_idx = torch.zeros(1, T, 2, dtype=torch.long)  # top2 都是 0
# 手动重新造一组极端选择看 aux（让seq_aux模式下的P和f都偏向专家0）
print(f"\n💡 辅助损失直觉验证：如果让所有token选专家0，负载极不均衡 → aux应该很大")
```

---

## 6. ❓ 检查问题

**Q1**：MoE 每个 token 激活的参数少了，为什么模型能力反而可能变强？

> 答：因为**总参数量**变大了。普通 FFN 1 个专家，总参数 = 1份。MoE 4 个专家，总参数 = 4份。虽然每个 token 只激活 2 份（和原来差不多的计算量 FLOPs），但不同 token 激活不同专家，整个模型能装下的"知识槽位"多了 4 倍。
>
> 这叫"稀疏激活"：计算量不涨，但参数容量大涨。Mixtral 8x7B 就是这样——参数总量 47B，但每个 token 只激活 13B 左右，效果接近 Llama2-70B。

**Q2**：为什么训练时 `flat_topk_idx == i` 没 token 也要 `+0*sum(p.sum())`？

> 答：因为 **DDP 分布式训练**有一个要求：所有进程的同一个参数都必须参与 forward，不然 DDP 不知道该参数这次要不要同步梯度，会报错"参数没用过梯度"。
>
> 加 `0 * sum(p.sum())` 就是"假装用了一下参数"（其实加的是0，不影响结果），骗过 autograd 记录一下图，让 DDP 不报错。

**Q3**：推理的 `moe_infer` 为什么要先 `argsort`，按专家分组再批量处理？比训练时的循环好在哪？

> 答：
> - 训练版循环：`for i in range(4): y[mask] = expert(x[mask])`
>   每个专家循环里，x[mask] 是随机挑的索引（**gather 操作**），GPU 读内存不连续，慢
> - 推理版先排序：同一个专家的 token 挨在一起，一次 forward 整批连续内存 → **批量矩阵乘法效率高很多**
>   而且 `scatter_add_` 只在最后做一次。
>
> 训练之所以不用排序版，是因为排序会让反向传播图更复杂、显存占用高。

---

## 7. 📝 今日总结

```
稀疏 MoE 3 步曲：
────────────────────────────────────────────────
每个 token x [B,T,H]
    ↓
MoEGate（分诊台）
    ├ 1. 打分 x·W_gate → softmax → 各专家概率 p0,p1,p2,p3
    ├ 2. topk(2)      → 选2个最合适的专家 e1,e2 及权重 w1,w2
    └ 3. 算 aux_loss（如所有病人挤一个医生，就重罚）
    ↓
MOEFeedForward（医院）
    对每个选中的专家：把该专家的 FFN 应用到对应 token 上
        训练版：循环专家，mask挑token（简单易读）
        推理版：先排序，专家分组批量算（高效）
    ↓
加权求和：w1×Expert_e1(x) + w2×Expert_e2(x)
    +
共享专家结果（永远激活，兜底）
    ↓
输出 y（形状和x一致！完全可以替换普通FFN！）
────────────────────────────────────────────────

普通 Dense FFN:  参数1份  ↔  稀疏 MoE:  参数N份（激活topK份）
                  小模型                    大参数量 + 小计算量 = 真香！
```

**一句话**：MoE = 把 1 个大 FFN 换成 N 个小专家 FFN + 1 个门控选 top-k 个激活。每个 token 只走"自己最需要的那几个专家"，配合共享专家 + 负载均衡 aux_loss，总参数量大增但 FLOPs 基本不涨，效果更棒。是现在超大规模模型（Mixtral/GPT-4等）的主流方案。

---

## 🎉 第三阶段完成！

恭喜你搞懂了大模型的 6 大核心组件：

- ✅ Attention (上)：Q/K/V 投影、GQA 初始化
- ✅ Attention (下)：完整打分流程、Causal Mask、Flash Attention
- ✅ GQA：分组共享 KV，省显存不掉效
- ✅ KV Cache：推理时缓存旧 K/V，N倍加速
- ✅ FeedForward：SwiGLU 三明治结构，逐 token 深度加工
- ✅ MoE（选学）：N 个专家 + Top-K 门控 + aux_loss，稀疏激活

现在你已经知道了**所有积木**的细节，下一阶段（第4阶段）我们把这些积木**拼起来**，看一整层 Transformer、8 层堆叠、再加 LM Head 变成一个真正的语言模型！💪
