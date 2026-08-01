# 第9阶段第6课 PPO 最完整四人组——Actor/OldActor/Ref/Critic 四模型 + Clip 裁剪

---

## 1. 🎯 学习目标

学完本课，你必须能做到以下 3 件事：

### 🎯 目标1：说出 PPO 4 个模型各自的名字和职责
PPO 不是 1 个模型，也不是 2 个，而是 **4 个模型 + 2 个优化器 + 2 个 scheduler** 的豪华阵容：

| 模型名 | 全称 | 参数是否可训练 | 核心职责 |
|--------|------|----------------|----------|
| **Actor** | 当前策略模型 | ✅ 可训练 | 当前正在学习的学生，负责生成答案（写作文） |
| **OldActor** | 旧策略快照模型 | ❌ 冻结 | 每 N 步拍一张 Actor 的"快照照片"，做 ratio 裁剪的分母基线 |
| **Ref** | SFT 参考模型 | ❌ 冻结 | 永远是 SFT 学霸，全程不学习，做 KL 锚点防止孩子说话不像人 |
| **Critic** | 价值评估模型 | ✅ 可训练 | 不写答案，只点评"每一句话值多少分"，减少 Actor 梯度方差 |

**为什么要 4 个？不能省吗？** 后面检查问题 Q1 会详细讲——答案是：4 个不多不少，一个都不能省。

---

### 🎯 目标2：能手算 L169-L172 的 Clip 裁剪四行

拿到任何一组数值，你要能不看代码，像小学生算算术一样算出来：

```
L169: ratio = exp(actor_logp - old_logp)
L170: surr1 = ratio * advantages          # 不裁剪版本
L171: surr2 = clamp(ratio, 1-ε, 1+ε) * advantages  # 裁剪版本
L172: policy_loss = -min(surr1, surr2).mean()      # 取更小的那个！
```

**核心难点（初中生最懵的点）**：为什么是 `min()` 而不是 `max()`？为什么 `min()` 能实现 **双向保护**？本课会给你讲透。

---

### 🎯 目标3：说出 L222-L227 为什么"每 4 步才同步一次 OldActor"

```
L222: if (step + 1) % args.update_old_actor_freq == 0:  # 默认 4
L223-L226: 把 Actor 的权重拷贝到 OldActor
L227: old_actor_model.to(args.device)
```

- 如果 **同步太快**（每步都同步）→ ratio ≡ 1 → 裁剪永远等于没裁剪，学歪了也不知道
- 如果 **同步太慢**（每 100 步才同步）→ OldActor 太旧了，和 Actor 差太远，ratio 经常跑出 [0.9, 1.1] 区间，`min()` 永远取 surr2，裁剪锁死，policy 学不动
- **4 步刚刚好**：学术界跑了 10 年的经验值，先拿默认值跑别瞎改

---

## 2. 🍎 生活比喻（4 模型 = 一家四口家教天团）

把 PPO 想象成 **一个学生 + 三个监工/帮手** 的家庭教育天团：

### 👦 Actor = 孩子（当前正在学习的学生）
- 特点：**参数可训练，每天都在变**
- 职责：努力写好作文（生成好的 response），希望拿到高分
- 对应代码：L311 `actor_model = init_model(...)`，有 optimizer 管它

### 📸 OldActor = 上周的孩子（每周一早上拍一张快照）
- 特点：**eval 模式，requires_grad=False，不学习**
- 职责：留一张"上周你长什么样"的照片，和"今天的你"做对比
- 比喻细节：
  - 比如孩子写作文，"上周写的概率是 30%"，"这周写的概率是 33%"，进步了 10% → ratio=1.1
  - 如果这周写的概率突然变成 60%（翻了一倍，进步太快 = 学歪了，比如为了拿分把"好"字写 100 遍）→ ratio=2.0
  - 这时候家教就说："不行，进步太快了，我只认你进步了 10%（ratio=1.1），多的不算"
- 同步频率：每周日晚上更新照片（每 4 step），**不是每天都拍**

### 🎓 Ref = 学霸同桌（永远的 SFT 优等生）
- 特点：**eval 模式，requires_grad=False，永远不同步，永远是最初的 SFT 模型**
- 职责：防止孩子为了讨好老师（拿 reward 高分）而说"人话都不会说了"
- 比喻细节：
  - 孩子为了拿高分，可能会说"所有问题的答案都是 '我爱学习我爱学习我爱学习...'"（重复）
  - 这时候把孩子说的话和学霸同桌比一下（KL 散度），差太远就惩罚："你这说话风格和正常人差太远了，扣分！"
- **关键区别**：OldActor 每 4 步更新一次，Ref **一辈子都不更新**，永远是 SFT 锚点

### 👨‍🏫 Critic = 家庭教师（不写答案，只估分）
- 特点：**参数可训练，但只学"估分"这件事**
- 职责：看到一篇作文，提前预估"这篇能拿多少分"（value estimate）
- 为什么需要？：
  - 没有 Critic 之前，孩子考完才知道分数，梯度方差巨大（REINFORCE）
  - 有了 Critic：考完 = 实际得分，考完前 = Critic 预估得分
  - Adv = 实际得分 - 预估得分
    - 如果 Adv > 0 → "考得比预期好！下次继续！"
    - 如果 Adv < 0 → "考得比预期差，下次改进！"
  - Adv 会围绕 0 上下浮动，**方差大大降低，学习更稳定**
- 对应代码：L325 `CriticModel(lm_config)`，有自己独立的 optimizer 和 scheduler

---

### ✂️ Clip 裁剪 = 家教规定"每周进步速度不能超过 10%"

家教定了个规矩（clip_epsilon=0.1）：
- 这周作文的"好概率"，最多只能是上周的 **1.1 倍**（进步太快 = 学歪了，夹回到 1.1）
- 这周作文的"差概率"，最多只能是上周的 **0.9 倍**（退步太多，夹回到 0.9）

**双向保护**：
| 情况 | ratio 范围 | 裁剪动作 | 含义 |
|------|-----------|----------|------|
| Adv > 0（要奖励） | ratio > 1.1 | clamp 到 1.1 | 最多奖 1.1×Adv，超了不算（防止学歪） |
| Adv > 0（要奖励） | ratio < 0.9 | clamp 到 0.9 | 这时候 ratio<1 说明"概率反而降低了"，和 Adv>0 矛盾，少奖点（0.9×Adv）但也正常奖 |
| Adv < 0（要惩罚） | ratio < 0.9 | clamp 到 0.9 | 最多罚 0.9×Adv（因为 Adv 是负的，0.9×负数 = 惩罚更多），防止突然写差了还不重罚 |
| Adv < 0（要惩罚） | ratio > 1.1 | clamp 到 1.1 | 这时候 ratio>1 说明"概率反而升高了"，和 Adv<0 矛盾，1.1×负数 = 惩罚少点 |

看到没？**`min(surr1, surr2)` 不是瞎取的，是两个方向都做了保护！**

---

### ⏱️ update_old_actor_freq=4 = 每周日晚上更新 OldActor 照片

| 同步频率 | 后果 | 为什么不好 |
|---------|------|-----------|
| 每步都同步（freq=1） | ratio ≡ 1 | surr1=surr2，min 等于没取，裁剪完全失效，学歪了也不知道 |
| 每 100 步才同步（freq=100） | OldActor 太旧 | 训练了 100 步 Actor 已经变了很多，ratio 经常跑飞，min 永远取 surr2，裁剪锁死，policy 学不动 |
| **每 4 步同步（freq=4）✅** | 刚刚好 | Actor 有一定变化但还没跑太远，裁剪区间 [0.9, 1.1] 有效，学的同时又不会学歪 |

---

## 3. 📐 原理

### PPO 完整公式

PPO 的总 loss 由 **3 项** 组成（对应 train_ppo.py L174）：

```
L_total = E[ min( ratio·Adv, clip(ratio, 1-ε, 1+ε)·Adv ) ]   ← ① Actor 策略损失
        - β · KL(π_ref || π_actor)                            ← ② KL 散度惩罚
        + c · MSE(V_critic, R_reward)                         ← ③ Critic 价值回归损失
```

对应代码 L174：
```python
L174: loss = (policy_loss + args.vf_coef * value_loss + args.kl_coef * kl_ref + aux_loss) / args.accumulation_steps
```

| 代码变量 | 公式符号 | 默认系数 | 作用 |
|---------|---------|---------|------|
| `policy_loss` | 第①项 min(...) | 1.0 | 优化策略，夹在近端 |
| `kl_ref` | 第②项 KL | `args.kl_coef=0.02` | 别放飞自我，离 SFT 学霸别太远 |
| `value_loss` | 第③项 MSE | `args.vf_coef=0.5` | 让 Critic 估分能力越来越准 |
| `aux_loss` | MoE 辅助 loss | 视情况 | MoE 架构用的负载均衡 loss，普通 Transformer=0 |

---

### ① Actor 策略损失（Clipped Surrogate Objective）

```
ratio = π_actor(a|s) / π_oldactor(a|s)   = exp(actor_logp - old_logp)
surr1 = ratio · Adv                      （不裁剪）
surr2 = clamp(ratio, 1-ε, 1+ε) · Adv     （裁剪，ε=0.1）
L_policy = -E[ min(surr1, surr2) ]       （取更小的那个，再取负 = 最大化 min 的 reward）
```

**为什么叫 Proximal（近端）？**
- "近端" = 限制新 policy（Actor）和旧 policy（OldActor）的距离不能太远
- 距离用 ratio 衡量，强制 ratio ∈ [0.9, 1.1] 这个"近端区间"
- 在这个区间内，policy gradient 的理论近似才是准的
- 超出这个区间？**不奖励也不额外惩罚**（裁剪机制），保证优化稳定

---

### ② KL 散度惩罚项（Anchor）

```
KL(π_ref || π_actor) = E[ log π_ref - log π_actor ]  ≈  (ref_logp - actor_logp).mean()
```

- **为什么和 Ref 比，不和 OldActor 比？**
  - OldActor 每 4 步同步一次，它自己也在慢慢"漂"
  - 如果和 OldActor 比 KL → 就像"昨天的你和今天的你比"，两个人一起歪，KL 永远不大，等于没罚
  - Ref 永远是 SFT 学霸，是 **不动的锚点**，和它比才能保证"说话风格还是人类"

---

### ③ Critic 价值回归损失

```
L_value = MSE(V_critic(s), R_reward)
```

**Critic 为什么要训？**
- 没有 Critic（纯 REINFORCE）：`梯度 ∝ R · ∇logπ`，R 可能是 [5, 3, -2, 10, ...]，均值不一定是 0，梯度方差巨大
- 有 Critic 当 baseline：`Adv = R - V(s)`，`梯度 ∝ Adv · ∇logπ`
  - 因为 Critic 是对 R 的无偏估计（训出来的），Adv 的均值 ≈ 0
  - 方差大大降低 → 学习更稳定，收敛更快

**直觉理解**：
- 没 Critic：考完才知道分数，可能考 10 分也可能考 100 分，心情大起大落
- 有 Critic：考前家教估分 80，实际考 82 → Adv=+2（比预期好一点），心态稳

---

## 4. 💻 源码逐行精解

源码路径：`trainer/train_ppo.py`，共 L1-L381。

---

### 【块1】CriticModel 类 L29-L41 ⭐

```python
L29:  class CriticModel(MiniMindForCausalLM):
L30:      def __init__(self, params):
L31:          super().__init__(params)
L32:          # 替换lm_head为输出单一价值的线性层
L33:          self.value_head = nn.Linear(params.hidden_size, 1)
L34:
L35:      def forward(self, input_ids=None, attention_mask=None, **kwargs):
L36:          # 使用基础模型获取隐藏状态
L37:          outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
L38:          hidden_states = self.model.norm(outputs[0])
L39:          # 使用value_head获取价值估计
L40:          values = self.value_head(hidden_states).squeeze(-1)
L41:          return values
```

#### 逐行精解：

**L29**：`CriticModel(MiniMindForCausalLM)` —— Critic 继承自 **MiniMindForCausalLM**（也就是 Actor 的基类）。

> 💡 **设计意图**：Actor 和 Critic **完全共用底层 Transformer 结构**！只是最后一层 head 不一样：
> - Actor 的 head：`lm_head = Linear(hidden_size → vocab_size)` → 输出每个位置的词概率
> - Critic 的 head：`value_head = Linear(hidden_size → 1)` → 输出每个位置的价值打分（标量 0~1）

**L33**：把原本的 `lm_head`（L29 继承来的）**替换**成 `value_head`。注意这里只是**新增**了 value_head，原来的 lm_head 其实也继承过来了，只是 Critic forward 里不用它。

**L35-L41 forward 流程**：
```
input_ids [B, T]
    ↓ self.model (底层 Transformer 抽特征)
outputs[0] [B, T, hidden_size]
    ↓ self.model.norm (LayerNorm)
hidden_states [B, T, hidden_size]
    ↓ self.value_head (Linear hidden→1)
[B, T, 1]
    ↓ .squeeze(-1)  去掉最后一维
values [B, T]   ← 每个 token 位置一个价值分数！
```

> 🧠 **为什么可以共用 model 权重？**
> 
> 就像人脑学会了知识，既能"答题"（Actor 生成），也能"估分"（Critic 评估）——底层特征抽取是一样的，只是最后输出头不同。训 SFT 的时候 Transformer 已经学会了"语言理解"，直接拿来给 Critic 用（warm start，L326），不用从零训。

---

### 【块2】主流程 5 号步骤 L308-L343 四模型初始化

```python
L308: # ========== 5. 初始化模型和数据 ==========
L309: base_weight = "reason" if args.reasoning == 1 else "full_sft"
L310: # Actor模型
L311: actor_model, tokenizer = init_model(lm_config, base_weight, device=args.device)
L312: if args.use_compile == 1:
L313:     actor_model = torch.compile(actor_model)
L314:     Logger('torch.compile enabled')
L315: # Old Actor模型
L316: old_actor_model, _ = init_model(lm_config, base_weight, device=args.device)
L317: old_actor_model = old_actor_model.eval().requires_grad_(False)
L318: # Reference模型
L319: ref_model, _ = init_model(lm_config, base_weight, device=args.device)
L320: ref_model = ref_model.eval().requires_grad_(False)
L321: # Critic模型
L322: moe_suffix = '_moe' if lm_config.use_moe else ''
L323: ckp = f'{args.save_dir}/{base_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
L324: state_dict = torch.load(ckp, map_location=args.device)
L325: critic_model = CriticModel(lm_config)
L326: critic_model.load_state_dict(state_dict, strict=False)
L327: critic_model = critic_model.to(args.device)
L328: # Reward模型
L329: reward_model = AutoModel.from_pretrained(
L330:     args.reward_model_path, torch_dtype=torch.float16, trust_remote_code=True
L331: )
L332: reward_model = reward_model.to(args.device).eval().requires_grad_(False)
L333: reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_path, trust_remote_code=True)
L334: # 数据和优化器
L335: train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=(args.max_seq_len + args.max_gen_len))
L336: train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
L337: actor_optimizer = optim.AdamW(actor_model.parameters(), lr=args.learning_rate)      # lr=8e-8
L338: critic_optimizer = optim.AdamW(critic_model.parameters(), lr=args.critic_learning_rate)  # lr=8e-8
L339: loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
L340: iters = len(loader_for_count)
L341: total_optimizer_steps = (iters // args.accumulation_steps) * args.epochs
L342: actor_scheduler = CosineAnnealingLR(actor_optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)
L343: critic_scheduler = CosineAnnealingLR(critic_optimizer, T_max=total_optimizer_steps, eta_min=args.critic_learning_rate / 10)
```

#### 逐行精解：

**L311 Actor**：加载 SFT 权重，**参数可训**（默认就是 train 模式 + requires_grad=True）。有 optimizer 管它。

**L316-L317 OldActor**：也加载 SFT 权重，但立刻 `.eval().requires_grad_(False)`。
> 🔍 **表面上和 Ref 一模一样！** 但后续行为完全不同：
> - OldActor：每 4 step 被 Actor 覆盖一次（L222-L227）
> - Ref：**一辈子都不更新**，永远是 L319 加载的 SFT 初始权重

**L319-L320 Ref**：和 OldActor 两行代码完全一样，但命运不同——Ref 是 SFT 锚点，永远不动。

**L322-L327 Critic 初始化（重点！）**：
```
L323: 拼 SFT 权重文件路径
L324: 把 SFT 的 state_dict 读进来
L325: 新建 CriticModel（此时 value_head 是随机初始化的）
L326: load_state_dict(state_dict, strict=False)  ← ⭐ 关键！ strict=False
L327: 搬到 device
```

> 💡 **为什么 strict=False？**
> 
> SFT 权重里有 `lm_head.weight`（hidden→vocab），但 Critic 里的是 `value_head.weight`（hidden→1），**名字不匹配**，少加载一层没关系。
> 
> strict=False 就是说："能加载的就加载（Transformer 层、norm 层等全部加载），加载不了的就跳过（value_head 随机初始化慢慢训）"。
> 
> 这就是 **warm start**：Critic 的底层 Transformer 直接用 SFT 训好的"语言理解能力"，只需要最后一层 value_head 从 0 学起，训起来飞快。

**L329-L333 Reward 模型**：外部独立的打分模型（InternLM2-1.8B-Reward），和 Actor/Critic 不是一个架构。`trust_remote_code=True` 因为它有自定义 forward。

**L337-L338 两个独立的 AdamW**：
- `actor_optimizer` 只优化 Actor 的参数，lr=8e-8（很小，RLHF 学习率要比 SFT 小 100×）
- `critic_optimizer` 只优化 Critic 的参数，lr=8e-8
- **两个优化器各学各的，互不干扰**

**L342-L343 两个独立的 CosineAnnealingLR**：Actor 和 Critic 各自的学习率调度，都是余弦下降到初始 lr 的 1/10。

---

### 【块3】ppo_train_epoch 核心 L119-L249 ⭐⭐⭐

这是整个 PPO 训练的 **心脏**，一个 batch 的完整训练流程。

#### L129-L135：生成 response
```python
L129: with torch.no_grad():
L130:     model_for_gen = actor_model.module if isinstance(actor_model, DistributedDataParallel) else actor_model
L131:     gen_out = model_for_gen.generate(
L132:         input_ids=enc.input_ids, attention_mask=enc.attention_mask,
L133:         max_new_tokens=args.max_gen_len, do_sample=True, temperature=0.8,
L134:         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
```
- 用 **当前的 Actor** 生成答案，`torch.no_grad()` 是因为 generate 不需要算梯度（后面算 logp 会再 forward 一次算梯度）
- `num_gen=1`：PPO 每个 prompt 只生成 **1 条** response，这是和 GRPO 的核心区别（GRPO 生成多条做组内归一化）

#### L137-L138：算奖励
```python
L137: responses_text = [...]
L138: rewards = calculate_rewards(prompts, responses_text, reward_model, reward_tokenizer)  # shape [B]
```
- rewards 是标量 tensor，每个样本一个总分，shape `[B]`

---

#### ⭐ L140-L145：Critic 估值 + 算 Adv
```python
L140: full_mask = (gen_out != tokenizer.pad_token_id).long()  # [B, P+R]
L141: values_seq = critic_model(input_ids=gen_out, attention_mask=full_mask)  # [B, P+R]
L142: last_indices = (full_mask * torch.arange(full_mask.size(1), device=gen_out.device)).argmax(dim=1)
L143: values = values_seq[torch.arange(values_seq.size(0), device=values_seq.device), last_indices]  # [B]
L144: advantages = rewards - values.detach()  # [B]
```

**逐行拆解 shape：**
- `gen_out`：整个序列（prompt + response），shape `[B, P+R]`
- `L140 full_mask`：非 pad 位置是 1，shape `[B, P+R]`
- `L141 values_seq`：Critic 给每个位置打分，shape `[B, P+R]`，每个 token 一个 V 值
- `L142 last_indices`：找到每个样本 **最后一个非 pad token 的 index**（也就是 response 末尾位置）
  - 技巧：`full_mask * 位置序号` → pad 的位置乘 0=0，非 pad 的乘自己的序号 → argmax 取最大的那个序号就是最后一个非 pad
- `L143 values`：从 `[B, P+R]` 里取出每个样本最后一个位置的 value，shape `[B]`
  - 直觉："整道题答完了，估一个总分"，不是每个 token 估分的平均，是**最后一个位置的 V 作为整题 V**
- `L144 advantages = rewards - values.detach()`：Adv = 实际得分 - Critic 预估得分
  - **`values.detach()`**：Critic 的参数不应该通过 Adv 流梯度进 Actor，Actor 把 Critic 当固定 baseline 用
  - Critic 自己的 loss 在 L173 单独训（MSE(values, rewards)），那条路径才有梯度回传给 Critic

---

#### ⭐ L146-L165：三段 logp 计算

```python
# ===== Actor logp（有计算图，可导）=====
L146: with autocast_ctx:
L147:     res = actor_model(input_ids=gen_out, attention_mask=full_mask)
L148:     logits = res.logits  # [B, P+R, V]
...
L152: logp_tokens = F.log_softmax(logits[:, :-1], dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1)  # [B, P+R-1]
L153: seq_len = gen_out.size(1) - 1
L154: resp_mask = torch.arange(seq_len, device=gen_out.device).unsqueeze(0) >= prompt_length - 1
L155: final_mask = resp_mask & (~labels.eq(tokenizer.pad_token_id))
L156: actor_logp = (logp_tokens * final_mask).sum(dim=1)  # [B]

# ===== OldActor logp（无梯度，ratio 分母）=====
L158: with torch.no_grad():
L159:     old_logits = old_actor_model(...).logits
L160:     old_logp_tokens = F.log_softmax(...)....
L161:     old_logp = (old_logp_tokens * final_mask).sum(dim=1)  # [B]

# ===== Ref logp（无梯度，KL 锚点）=====
L163:     ref_logits = ref_model(...).logits
L164:     ref_logp_tokens = F.log_softmax(...)....
L165:     ref_logp = (ref_logp_tokens * final_mask).sum(dim=1)  # [B]
```

**三段 logp 对比表：**
| 项目 | actor_logp | old_logp | ref_logp |
|------|-----------|----------|----------|
| 用哪个模型 | Actor | OldActor | Ref |
| torch.no_grad？ | ❌ 有梯度（L146 autocast） | ✅ 无梯度（L158） | ✅ 无梯度（L158 同一个块里） |
| 用途 | ratio 分子，策略梯度回传 | ratio 分母，裁剪基线 | KL 锚点，惩罚放飞 |
| 更新频率 | 每步 optimizer.step | 每 4 步拷贝 | 永远不更新 |

> 💡 三段 logp 的计算**流程完全一样**，只是换了不同的模型 forward。logp 的计算只算 **response 部分**（prompt_length 之后的 token），因为 prompt 是给定的，不是模型选的。

---

#### ⭐⭐⭐ L167-L174：PPO 核心损失（Clip 裁剪双向保护详解）

```python
L167: kl = (actor_logp - old_logp).mean()          # scalar，监控用（和 OldActor 的 KL）
L168: kl_ref = (actor_logp - ref_logp).mean()      # scalar，实际用的 KL 惩罚项（和 Ref 的 KL）
L169: ratio = torch.exp(actor_logp - old_logp)     # [B]，正常在 1.0 附近
L170: surr1 = ratio * advantages                   # [B]，不裁剪版本
L171: surr2 = torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon) * advantages  # [B]，裁剪版本
L172: policy_loss = -torch.min(surr1, surr2).mean()   # scalar，⭐ 取 min，再取负
L173: value_loss = F.mse_loss(values, rewards)     # scalar，Critic 估分回归
L174: loss = (policy_loss + args.vf_coef * value_loss + args.kl_coef * kl_ref + aux_loss) / args.accumulation_steps
```

---

### ✨ L169-L172 Clip 裁剪双向保护逐行手算（初中生最懵的点，讲透！）

**设定**：ε=0.1，所以裁剪区间 `[0.9, 1.1]`。我们分 4 种情况讨论 `min(surr1, surr2)` 为什么是双向保护。

---

#### 🟢 情况1：Adv > 0（应该奖励），ratio > 1.1（进步太快，学歪了嫌疑）

| 变量 | 数值例子 | 说明 |
|------|---------|------|
| ratio | 1.5 | 这周概率是上周的 1.5 倍，进步 50%，太快了 |
| Adv | +1.0 | 这篇作文实际比预期高 1 分，应该奖励 |
| **surr1**（不裁剪） | 1.5 × 1.0 = **1.5** | 不裁剪就奖 1.5 分 |
| **clamp(ratio)** | clamp(1.5, 0.9, 1.1) = **1.1** | 家教说"我只认你进步了 10%" |
| **surr2**（裁剪） | 1.1 × 1.0 = **1.1** | 裁剪后奖 1.1 分 |
| **min(surr1, surr2)** | min(1.5, 1.1) = **1.1** | 取更小的那个 surr2！ |
| 最终 -min = 损失项 | **-1.1** | 最小化 -1.1 = 最大化 1.1 分奖励 |

**保护效果**：Adv>0 时，**奖励封顶 1.1×Adv**。即使 ratio=1.5 进步飞快，也只奖 1.1 倍的钱，**防止为了拿分学歪**（比如重复"好"字 100 遍）。

---

#### 🟡 情况2：Adv > 0（应该奖励），ratio < 0.9（概率反而降低，奇怪但可能）

| 变量 | 数值例子 | 说明 |
|------|---------|------|
| ratio | 0.8 | 这周概率反而降到上周的 80%，和 Adv>0 矛盾 |
| Adv | +1.0 | 应该奖励 |
| **surr1** | 0.8 × 1.0 = **0.8** | 不裁剪只奖 0.8 分 |
| **clamp(ratio)** | clamp(0.8, 0.9, 1.1) = **0.9** | 夹上去一点 |
| **surr2** | 0.9 × 1.0 = **0.9** | 裁剪后奖 0.9 分 |
| **min(surr1, surr2)** | min(0.8, 0.9) = **0.8** | 取更小的 surr1（不裁剪版本） |
| 最终 -min | **-0.8** | 最大化 0.8 分 |

**保护效果**：Adv>0 但 ratio<1，说明"概率反而降低但得分比预期高"（可能是采样运气好），这时候 `min()` 取了更小的 surr1=0.8，**没有因为裁剪而多给奖励**，按实际比例 0.8 奖，保守。

---

#### 🔴 情况3：Adv < 0（应该惩罚），ratio < 0.9（写差了，概率暴跌）

| 变量 | 数值例子 | 说明 |
|------|---------|------|
| ratio | 0.8 | 这周概率跌到上周的 80%，差动作概率降低（好事） |
| Adv | -1.0 | 这篇作文比预期低 1 分，应该惩罚 |
| **surr1** | 0.8 × (-1.0) = **-0.8** | 不裁剪：惩罚 -0.8（因为 0.8 倍的负数 = 惩罚更少） |
| **clamp(ratio)** | clamp(0.8, 0.9, 1.1) = **0.9** | 夹上去到 0.9 |
| **surr2** | 0.9 × (-1.0) = **-0.9** | 裁剪后：惩罚 -0.9（更重的惩罚！） |
| **min(surr1, surr2)** | min(-0.8, -0.9) = **-0.9** | 取更小的 surr2！（-0.9 比 -0.8 更小 = 更惩罚） |
| 最终 -min | **-(-0.9) = +0.9** | 最小化 +0.9 = 让这个差动作概率再降低 |

**保护效果**：Adv<0 时，**惩罚封顶 0.9×Adv**（因为 Adv 是负的，0.9×负数 = 惩罚更多）。即使 ratio=0.8 已经降了不少，也按 0.9 算（更重的惩罚），**防止"突然写差了还不重罚"**，鼓励继续降低差动作的概率。

---

#### 🟠 情况4：Adv < 0（应该惩罚），ratio > 1.1（写差了，概率反而暴涨，最危险！）

| 变量 | 数值例子 | 说明 |
|------|---------|------|
| ratio | 1.5 | 这周差动作概率翻了 1.5 倍，和 Adv<0 完全矛盾，学歪了！ |
| Adv | -1.0 | 应该惩罚 |
| **surr1** | 1.5 × (-1.0) = **-1.5** | 不裁剪：惩罚 -1.5（超狠） |
| **clamp(ratio)** | clamp(1.5, 0.9, 1.1) = **1.1** | 夹下来到 1.1 |
| **surr2** | 1.1 × (-1.0) = **-1.1** | 裁剪后：惩罚 -1.1（比 -1.5 温和） |
| **min(surr1, surr2)** | min(-1.5, -1.1) = **-1.5** | 取更小的 surr1（不裁剪版本） |
| 最终 -min | **-(-1.5) = +1.5** | 最小化 +1.5 = 超狠地把这个差动作概率打下来 |

**保护效果**：Adv<0 但 ratio>1，说明"差动作概率反而升高"（学歪了的典型表现），这时候 `min()` 取了更小的 surr1=-1.5，**没有因为裁剪而减轻惩罚**，反而按实际比例 1.5× 给了更狠的惩罚！**发现学歪了立刻重拳出击**。

---

#### 📊 四种情况总结表：Clip 双向保护全景

| 情况 | Adv 符号 | ratio 范围 | min 取谁 | 效果 | 保护方向 |
|------|---------|-----------|---------|------|---------|
| 🟢 情况1 | Adv > 0 奖 | ratio > 1.1 进步太快 | surr2（裁剪） | 奖励封顶 1.1×Adv | ✅ 防学歪，奖励不无限 |
| 🟡 情况2 | Adv > 0 奖 | ratio < 0.9 概率反降 | surr1（不裁剪） | 按实际比例奖，不额外加奖 | ✅ 保守奖励 |
| 🔴 情况3 | Adv < 0 罚 | ratio < 0.9 写差了 | surr2（裁剪） | 惩罚加重到 0.9×Adv（更多惩罚） | ✅ 差动作继续打 |
| 🟠 情况4 | Adv < 0 罚 | ratio > 1.1 学歪了 | surr1（不裁剪） | 按实际比例狠罚 | ✅ 发现学歪立刻重拳 |

**看懂这张表，PPO Clip 你就真的懂了！** `min()` 不是随便取的，是 **Adv>0 封顶奖励 + Adv<0 封顶惩罚 = 双向保护**，四个角都覆盖到了。

---

#### L173-L174：Critic loss + 总 loss 组装
```
L173: value_loss = MSE(values, rewards)     → 让 Critic 估分越来越准
L174: total_loss = policy_loss                          (权重 1.0)
                   + 0.5 * value_loss                   (vf_coef=0.5，Critic 别太主导)
                   + 0.02 * kl_ref                      (kl_coef=0.02，KL 惩罚小系数)
                   + aux_loss                            (MoE 专用，普通=0)
```

---

#### L222-L227：每 4 步同步一次 OldActor
```python
L222: if (step + 1) % args.update_old_actor_freq == 0:  # 默认 4
L223:     raw_actor = actor_model.module if isinstance(actor_model, DistributedDataParallel) else actor_model
L224:     raw_actor = getattr(raw_actor, '_orig_mod', raw_actor)  # torch.compile 兼容
L225:     state_dict = raw_actor.state_dict()
L226:     old_actor_model.load_state_dict({k: v.detach().cpu() for k, v in state_dict.items()})
L227:     old_actor_model.to(args.device)
```
- L226 `v.detach().cpu()`：先 detach 断梯度，再搬到 CPU 临时存一下，防止计算图残留
- L227 立刻 `.to(device)` 搬回 GPU，下一次 forward 用最新快照

---

### 【块4】保存 L239-L242（PPO 存的东西多一倍！）

```python
L239: lm_checkpoint(lm_config, weight=args.save_weight, model=actor_model, optimizer=actor_optimizer, 
L240:              epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints',
L241:              scheduler=actor_scheduler, critic_model=critic_model, 
L242:              critic_optimizer=critic_optimizer, critic_scheduler=critic_scheduler)
```

对比 DPO/GRPO：DPO 只存 Actor 的 `model + optimizer + scheduler`（3 个状态）。

PPO 要存 **6 个状态**（多了 Critic 的一组）：
| 组 | 内容 |
|----|------|
| Actor 组（3 个） | actor_model + actor_optimizer + actor_scheduler |
| Critic 组（3 个） | critic_model + critic_optimizer + critic_scheduler |

> OldActor 和 Ref 不用存：OldActor 每 4 步从 Actor 拷贝，Ref 是 SFT 权重，下次训练直接重新加载即可。

---

## 5. 🔧 动手实验（CPU 可跑，35-45 行）

直接打开 Python 粘贴运行，手算 PPO L169-L172，和"不裁剪"对比。

```python
import torch

# ============================================================
# 构造最小 PPO 数值例子：B=3，模拟 3 个样本
# ============================================================
B = 3
epsilon = 0.1  # clip_epsilon，和 train_ppo.py L272 默认一致

# 3 个样本的优势函数 Adv：第0个写差了，第1个差不多，第2个写得超棒
advantages = torch.tensor([-1.0,   0.2,   1.2])
#                            ↓      ↓      ↓
#                        写差了   略好   突飞猛进

# 3 个样本的 ratio（Actor / OldActor）：
#  第0个：写差了的概率变 0.8×（差动作概率降了，好事）
#  第1个：差不多 1.05×
#  第2个：突飞猛进 1.5×（可能学歪了）
ratio = torch.tensor([0.8,  1.05,  1.5])

# ============================================================
# L170 surr1：不裁剪版本
# ============================================================
surr1 = ratio * advantages
print("surr1 (不裁剪):", surr1)
# tensor([-0.8000,  0.2100,  1.8000])
#          ↑          ↑         ↑
#    0.8*(-1.0)   1.05*0.2  1.5*1.2

# ============================================================
# L171 surr2：裁剪版本 clamp(ratio, 0.9, 1.1) * Adv
# ============================================================
clamped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)
print("clamped_ratio:", clamped_ratio)
# tensor([0.9000, 1.0500, 1.1000])
#          ↑          ↑         ↑
#   0.8→0.9(夹上)   1.05不变   1.5→1.1(夹下)

surr2 = clamped_ratio * advantages
print("surr2 (裁剪):", surr2)
# tensor([-0.9000,  0.2100,  1.3200])
#          ↑          ↑         ↑
#   0.9*(-1.0)  1.05*0.2  1.1*1.2

# ============================================================
# L172 policy_loss = -min(surr1, surr2).mean()
# ============================================================
# 先逐样本取 min
per_sample_min = torch.min(surr1, surr2)
print("per_sample min:", per_sample_min)
# tensor([-0.9000,  0.2100,  1.3200])
#          ↑          ↑         ↑
#  min(-0.8,-0.9)=-0.9  相同  min(1.8,1.32)=1.32

policy_loss = -per_sample_min.mean()
print(f"\n✅ PPO 裁剪 policy_loss = {policy_loss.item():.4f}")
# 计算过程：
# per_sample_min 求和 = -0.9 + 0.21 + 1.32 = 0.63
# mean = 0.63 / 3 = 0.21
# policy_loss = -0.21 → 这就是 L172 的输出！

# ============================================================
# 和"不裁剪"做对比：policy_loss_no_clip = -surr1.mean()
# ============================================================
policy_loss_no_clip = -surr1.mean()
print(f"❌ 不裁剪 policy_loss  = {policy_loss_no_clip.item():.4f}")
# 计算过程：
# surr1 求和 = -0.8 + 0.21 + 1.8 = 1.21
# mean = 1.21 / 3 ≈ 0.4033
# policy_loss_no_clip ≈ -0.4033

# ============================================================
# 数值对比总结
# ============================================================
print("\n" + "=" * 60)
print("📊 Clip 裁剪 vs 不裁剪 对比")
print("=" * 60)
print(f"裁剪版 loss:   {policy_loss.item():.4f}  → 优化目标更温和（-0.21 往 0 走）")
print(f"不裁剪版 loss: {policy_loss_no_clip.item():.4f}  → 优化目标激进（-0.403 往 0 走，步子大）")
print(f"差别原因：第2个样本（Adv=1.2, ratio=1.5）")
print(f"  · 不裁剪奖 1.8 分 → 比例太大学歪风险高")
print(f"  · 裁剪版只奖 1.32 分 → 封顶 1.1×，更稳")
print(f"第0个样本（Adv=-1.0, ratio=0.8）")
print(f"  · 不裁剪惩罚 -0.8  → 惩罚不够重")
print(f"  · 裁剪版惩罚 -0.9  → 更重的惩罚，继续降低差动作概率")
```

**运行输出应和注释一致**。这个实验在 CPU 上秒跑，强烈建议自己改几个 ratio 数值（比如把第2个样本 ratio 改成 0.8，模拟 Adv>0 但 ratio<1 的矛盾情况），看看 `min()` 会取谁，体会双向保护。

---

## 6. ❓ 检查问题（4 道 + 答案）

学完本课，遮住答案自己先答，答不出来回去重看对应章节。

---

### Q1：OldActor 和 Ref 两个都是冻结模型，区别在哪？可以只留一个吗？

**🔑 正确答案：不能只留一个！两个作用完全不同，合并会导致训练崩溃。**

| 维度 | OldActor | Ref |
|------|----------|-----|
| **用途** | ratio 分母，Clip 裁剪的基线 | KL 散度的锚点，防止放飞自我 |
| **更新频率** | 每 4 step 从 Actor 拷贝一次（L222-L227） | **永远不更新**，永远是 SFT |
| **比喻** | 上周的孩子（定期新照片） | 学霸同桌（永远是那个学霸） |

**如果强行合并成一个（把 Ref 当 OldActor 用）会怎样？**
- ratio = Actor / Ref，而 Ref 永远是 SFT → 训练越久 Actor 离 SFT 越远 → ratio 越来越大（比如跑到 2.0、5.0）
- 这时候 clamp(ratio, 0.9, 1.1) 永远取 1.1 → surr2 = 1.1 × Adv
- `min(surr1, surr2)`：当 Adv>0 时 surr1=大 ratio×大 Adv 总是 > surr2=1.1×Adv → **min 永远取 surr2**
- 结果：裁剪完全锁死！policy_loss = -1.1·Adv.mean()，等于"没有裁剪机制的 REINFORCE + 一个固定缩放系数 1.1"，学不动也不稳定。

**OldActor 必须定期同步 Actor，保证 ratio 在 1.0 附近，裁剪区间 [0.9, 1.1] 才有意义。**

---

### Q2：Critic 的 value_head 初始化是随机的，刚开始训 value_loss 巨大，怎么办？

**🔑 正确答案：正常现象，不用慌！warm start 机制 + 耐心训就行。**

具体分析：
1. **warm start 已经帮了大忙（L326）**：Critic 的底层 Transformer 是 SFT 训好的，已经会"理解语言"了，不是从零开始。只有 value_head（hidden→1）这一层是随机初始化。
2. **初始 value_loss 多大算正常？**：
   - reward 通常在 [-3, +3] 左右（L98-99 scale=3.0）
   - value_head 随机初始化输出大概在 0 附近
   - 初始 MSE ≈ (3 - 0)² = 9，**value_loss≈8~10 完全正常**
3. **多久会降下来？**：训 1000 步左右 value_loss 会降到 0.1~0.5 区间。如果 5000 步还在 5 以上，考虑：
   - Critic 学习率是不是太小了？（默认 8e-8，可以调到 1e-7）
   - 是不是忘了 strict=False？导致 Transformer 层没加载上 SFT 权重（检查 L326）
4. **注意**：Actor 的学习率是 8e-8 很小，所以 Actor 变化慢，Critic 有足够时间跟上 Actor 的变化，不用着急。

---

### Q3：为什么 clip_epsilon 固定 0.1？调大（=0.3）/ 调小（=0.01）各有什么后果？

**🔑 正确答案：0.1 是学术界 10 年经验的黄金默认值。先拿 0.1 跑，稳定了再调。**

| clip_epsilon | 裁剪区间 | 效果 | 适用场景 |
|-------------|---------|------|---------|
| **0.1（默认）✅** | [0.9, 1.1] | 训练速度和稳定性的最佳平衡点 | 所有场景先用这个 |
| 0.3（宽松） | [0.7, 1.3] | 裁剪≈没有，训练速度快，但容易不稳定震荡 | 数据质量极高，确定不会学歪的小实验 |
| 0.01（严格） | [0.99, 1.01] | 裁剪超严格，训练慢，但超级稳 | 在线 RL 场景（比如真人和模型交互），稳定性 > 一切 |

**直觉类比**：
- ε=0.1 = 家教规定"每周进步不能超过 10%"，正常孩子刚好
- ε=0.3 = 家教规定"每周进步不能超过 30%"，神童才受得了，普通孩子容易学歪
- ε=0.01 = 家教规定"每周进步不能超过 1%"，蜗牛速度，基本不会出错但太慢了

> 💡 调参经验：如果你发现 PPO 训着训着 reward 突然掉下来（崩溃），把 ε 调小到 0.05；如果发现 reward 涨得太慢、KL 也很小，把 ε 调大到 0.2。

---

### Q4：PPO 4 模型 + 2 优化器 + 2 scheduler，显存不够怎么办？

**🔑 正确答案：3 种方案，从易到难排列。**

#### 方案①：换 GRPO！（最省心，强烈推荐）
- PPO：4 模型（Actor + OldActor + Ref + Critic）+ 2 opt + 2 sched
- GRPO：3 模型（Actor + OldActor + Ref）+ 1 opt + 1 sched，**少了 Critic 一整套**
- 显存省 25%~35%，而且少训一个 Critic，收敛还更快
- MiniMind 有 `train_grpo.py`，直接用

#### 方案②：CPU Offload（OldActor 和 Ref 放 CPU，临时搬 GPU）
OldActor 和 Ref **不参与反向传播，只有 forward**，可以常驻 CPU：
```python
# 平时放 CPU 节省显存
old_actor_model = old_actor_model.cpu()
ref_model = ref_model.cpu()

# 每次 forward 前临时搬到 GPU，用完立刻搬回清空缓存
with torch.no_grad():
    old_actor_model = old_actor_model.to(args.device)
    old_logits = old_actor_model(...).logits
    old_actor_model = old_actor_model.cpu()
    torch.cuda.empty_cache()
    
    ref_model = ref_model.to(args.device)
    ref_logits = ref_model(...).logits
    ref_model = ref_model.cpu()
    torch.cuda.empty_cache()
```
- 缺点：CPU→GPU 搬运慢，训练速度下降 30%~50%
- 优点：省了 2 个模型的常驻显存（≈省 50% 模型显存）

#### 方案③：PPO-Lite（OldActor 懒加载，不常驻）
OldActor 只有在 "update_old_actor_freq 步" 和 "算 old_logp" 时才需要：
- 平时 OldActor 不加载，需要算 old_logp 的时候：从 Actor 临时拷贝一份到临时对象算，用完立刻销毁
- 或者干脆：把 update_old_actor_freq 设成 1（每步同步），然后 **old_logp 直接用 Actor 在 torch.no_grad() 下重算一遍**——这样 OldActor 这个模型可以直接删！
- 缺点：每步同步 = ratio=1，裁剪效果打折扣，但总比训不起来强

---

## 7. 📝 今日总结

### 4 模型角色 ASCII 图

```
                 ┌────────────────────────────────────────────┐
                 │          PPO 一家四口家教天团               │
                 └────────────────────────────────────────────┘
                        │
         ┌──────────────┼───────────────┬───────────────┐
         ▼              ▼               ▼               ▼
   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
   │  Actor   │   │ OldActor │   │   Ref    │   │  Critic  │
   │  孩子    │   │ 上周快照 │   │ 学霸同桌 │   │ 家庭教师 │
   └──────────┘   └──────────┘   └──────────┘   └──────────┘
         │              │               │               │
         │ 学习(可训)   │ 冻结/每4步更新 │ 冻结/永不更新  │ 学习(可训)
         ▼              │               │               │
   生成答案 ────────────┤ ratio 分母     │               │ 逐 token 估分
         │              │               │               │     │
         │              └───────┐       │               │     │
         ▼                      ▼       ▼               ▼     ▼
   actor_logp ────── ratio ─► clip 裁剪 ◄── KL 锚点   values  MSE 回归
                              │
                              ▼
                        policy_loss
                        (双向保护⭐)
```

**口诀：Actor 学习 OldActor 存照，Ref 锚点 Critic 评分，进步 10% 就夹一下。**

---

### L169-L172 Clip 裁剪 4 行 shape + 数值表

直接拿【动手实验】里的数值填好，看表格就会手算：

| 行号 | 代码 | shape | 数值（B=3 例子） | 含义 |
|------|------|-------|-----------------|------|
| **L169** | `ratio = exp(actor - old)` | `[B]` = `[3]` | `[0.8, 1.05, 1.5]` | Actor/OldActor 的概率比，正常在 1.0 附近 |
| **L170** | `surr1 = ratio * Adv` | `[B]` = `[3]` | `[-0.8, 0.21, 1.8]` | **不裁剪**版本，直接乘 |
| **L171** | `surr2 = clamp(ratio, 0.9, 1.1) * Adv` | `[B]` = `[3]` | `[-0.9, 0.21, 1.32]` | **裁剪**版本，ratio 先夹到 [0.9, 1.1] 再乘 |
| **L172** | `policy_loss = -min(surr1, surr2).mean()` | `scalar` | `-((-0.9+0.21+1.32)/3) = -0.21` | min 取**更小的**那个，双向保护 |

**双向保护的核心再背一遍：**
| Adv 符号 | min 取 surr2（裁剪版）的条件 | 保护效果 |
|---------|---------------------------|---------|
| Adv > 0 奖 | ratio > 1.1 时取 surr2 | **奖励封顶 1.1×**，防学歪 |
| Adv < 0 罚 | ratio < 0.9 时取 surr2 | **惩罚封顶 0.9×（更重惩罚）**，差动作继续打 |
| 其他情况 | 取 surr1（不裁剪版） | 保守/狠罚，按实际比例来 |

---

### 记忆口诀

> **一家四口盯一人，**
> **Actor 学习 OldActor 存照，**
> **Ref 锚点 Critic 评分，**
> **进步 10% 就夹一下！**

每一句对应：
1. 一家四口 = 4 个模型（Actor/OldActor/Ref/Critic）
2. Actor 可训，OldActor 每 4 步快照
3. Ref 是不动的 SFT 锚点，Critic 估分减方差
4. clip_epsilon=0.1，ratio 出 [0.9, 1.1] 就夹，双向保护不翻车
