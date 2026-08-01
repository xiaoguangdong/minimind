# 第9阶段第7课 SPO 自我改进——贝叶斯 α/β 滚动基线 & KL 自适应 rho

> 源码精讲课 · 精确对应 `trainer/train_spo.py` L27-L354
> 本课核心 3 块代码：**AutoAdaptiveValueTracker（L27-L66）** · **spo_train_epoch（L131-L242）** · **主流程初始化（L244-L354）**

---

## 1. 🎯 学习目标

学完本课后，你应当能手算以下三件事：

| 目标 | 对应源码 | 手算要点 |
|---|---|---|
| ✅ 贝塔分布 baseline | `train_spo.py` L41 | `baseline = α / (α+β)`，Beta(α,β) 的均值就是好成绩比例 |
| ✅ 归一化 + EMA 更新 | `train_spo.py` L61-L65 | `reward [-3,3] → (r+3)/6 → [0,1] → avg_p → α=rho·α+p, β=rho·β+(1-p)` |
| ✅ KL 自适应遗忘系数 rho | `train_spo.py` L49-L51 | `rho = 2^(-|Δlogp| / D_half)`，KL 每增加 0.06，旧记忆保留比例减半 |

> ⚠️ 本课没有 Critic、没有 Group，**只有两个计数器 α/β + 一个遗忘闸门 rho**，代码比 GRPO/PPO 简单 60%，稳定性却更高。

---

## 2. 🍎 生活比喻：SPO 是"只跟自己过去比"的笨办法

### 2.1 三种对齐算法的生活类比

| 算法 | 比喻 | 基线来源 |
|---|---|---|
| **GRPO** | 班级排名制：每次考试跟同班 7 个同学比排名，前 4 名奖励、后 4 名惩罚 | 组内同学平均分 `group_mean` |
| **PPO** | 家教打分制：请一位 Critic 家教预估"这道题应该得多少分"，实际分 - 预估分 = 进步/退步 | Critic 价值网络 `V(s)` |
| **SPO** | ⭐ **自我历史制**：不用同学、不用家教，就拿"自己过去 100 次考试的历史加权平均分"做基线，这次比历史高 → 奖励+，低 → 惩罚- | **贝叶斯滚动历史基线 `α/(α+β)`** |

### 2.2 贝叶斯 α/β 两个计数器

想象你大脑里有两个罐子：

```
  ┌─────────────┐     ┌─────────────┐
  │   α 罐子    │     │   β 罐子    │
  │ 好成绩计数  │     │ 差成绩计数  │
  │  (加权)     │     │  (加权)     │
  └──────┬──────┘     └──────┬──────┘
         │                   │
         └─────────┬─────────┘
                   ▼
         baseline = α / (α + β)
           = 历史好成绩比例
```

- **α** = 历史上考得好的**加权**次数（不是单纯计数，因为有遗忘系数）
- **β** = 历史上考得差的**加权**次数
- **baseline = α/(α+β)** = 贝塔分布 Beta(α,β) 的均值，也就是"你觉得自己这次应该考多少分的先验估计"

### 2.3 Rho = 遗忘闸门（大脑的"突触修剪"）

```
  模型突变期（刚换课本 / SFT 刚切 RLHF）
  ┌──────────────────────────────┐
  │  KL 大 = 变化剧烈            │
  │  rho = 0.5 → 旧记忆只留 50% │
  │  → 学得快，跟上新节奏        │
  └──────────────────────────────┘

  稳定期（模型收敛）
  ┌──────────────────────────────┐
  │  KL 小 = 变化平稳            │
  │  rho = 0.9 → 旧记忆留 90%   │
  │  → 基线稳，不被噪声带偏      │
  └──────────────────────────────┘
```

### 2.4 贝塔分布形状直觉

| 参数 | 形状 | 含义 |
|---|---|---|
| Beta(1, 1) | 完全平坦的均匀分布 | 啥都没见过，好成绩概率 0~1 都一样可能，baseline=0.5 |
| Beta(10, 10) | 较宽的钟形，peak 在 0.5 | 考过 20 次，大致一半好一半差，baseline≈0.5，波动还行 |
| Beta(1000, 1000) | **非常尖锐**的尖峰，钉在 0.5 | 考过 2000 次，baseline 极度稳定 ≈0.5，几乎不跳 |
| Beta(80, 20) | peak 在 0.8，右偏 | 历史 80% 都是好成绩，baseline=0.8，对自己有信心 |

---

## 3. 📐 原理：SPO 为什么能用"历史平均"当基线

### 3.1 三种 Adv 公式对比

```
┌─────────────────────────────────────────────────────────────────┐
│  GRPO  Adv =  R  -  group_mean(R)       ← 同学组基线             │
│  PPO   Adv =  R  -  Critic_V(s)         ← 家教估分基线           │
│  SPO   Adv =  R  -  EMA_history_mean(R) ← ⭐ 自己历史滑动基线    │
└─────────────────────────────────────────────────────────────────┘
```

**核心洞察**：SPO 的 baseline 本质上是一个"用所有历史 batch 训练出来的简化版 Critic"。Critic 需要梯度下降拟合贝尔曼方程，SPO 直接用**指数滑动平均**代替 Critic 的训练过程——牺牲一点精度，换来：

- ✅ 少 1 个 Critic 模型（省显存、省 optimizer、省 bug）
- ✅ 不需要同 prompt 多 response（不需要 num_gen=8，batch 利用率 100%）
- ✅ baseline 天然跨 batch 稳定，**不需要 batch 内白化/标准化**

### 3.2 为什么用贝塔分布建模 baseline

奖励被归一化到 `[0, 1]` 区间后，可以自然理解为"这次考得好的概率 p"。而 `Beta(α, β)` 正是"概率 p 的共轭先验分布"——更新规则极其简洁：

> 观测到一个新的好成绩比例 p → `α += p`, `β += (1-p)`

加上指数滑动（遗忘）就是：
```
α ← rho · α + p     (L64)
β ← rho · β + (1-p) (L65)
```

这就是贝叶斯"后验 = 先验 × 似然"的指数滑动版本。

### 3.3 KL 自适应 rho：2 为底的经验设计（L50）

```python
rho = 2 ** (-kl / self.D_half)   # train_spo.py L50
```

为什么是 **2 为底**而不是自然底数 e？纯粹是 **engineering 直觉友好**：

| kl 值 | rho = 2^(-kl/0.06) | 含义 |
|---|---|---|
| kl = 0 | rho = 1.0 → clip → **0.96** | 完全没变化，旧记忆留 96%（上限防止永远不更新） |
| kl = 0.06（= D_half） | rho = **0.5** | **rho 减半 = 旧记忆衰减一半** |
| kl = 0.12 | rho = 0.25 | 旧记忆只剩 1/4 |
| kl = 0.3 | rho ≈ 0.03 → clip → **0.5**（下限防止忘光） | 再大的变化也至少保留 50% 旧记忆 |

> 💡 设计哲学：**线性 KL → 指数遗忘（底数 2 → 减半直觉）**。这个设计不是数学必然，是作者经验调参，非常好用。

---

## 4. 💻 源码逐行精解

### 【块 1】AutoAdaptiveValueTracker 类 `train_spo.py` L27-L66 ⭐⭐⭐ 本课核心

```python
# L27-L66 完整类
class AutoAdaptiveValueTracker:
    def __init__(self, rho_mode='kl', rho_const=0.9, D_half=0.06, clip_lower=0.5, clip_upper=0.96):  # L29
        ...
    def get_baselines(self, batch_size):  # L40
        ...
    def compute_rho(self, cur_mean_logprob):  # L44
        ...
    def update(self, rewards, cur_logprobs=None, response_masks=None):  # L53
        ...
```

#### L29 超参数详解

| 参数 | 默认值 | 作用 |
|---|---|---|
| `rho_mode` | `'kl'` | 遗忘系数模式：`'kl'`= 用 KL 自适应，`'constant'`= 固定值 |
| `rho_const` | `0.9` | 固定模式下的 rho，或第一次/兜底 fallback 值 |
| `D_half` | `0.06` | KL 半衰距离：KL 每增加 0.06，rho 减半 |
| `clip_lower` | `0.5` | rho 下限：变化再剧烈，旧记忆**至少**保留 50%，防止瞬间清零 |
| `clip_upper` | `0.96` | rho 上限：再稳定，旧记忆**最多**保留 96%，保证新数据有 4% 注入 |

#### L35-L37 初始化：Beta(1, 1) = 均匀分布

```python
N_init = 1.0 / (1.0 - self.clip_lower)   # L35: 1/(1-0.5) = 2
self.alpha = 0.5 * N_init                 # L36: 0.5 * 2 = 1.0
self.beta  = 0.5 * N_init                 # L37: 0.5 * 2 = 1.0
```

> 为什么 N_init = 1/(1-clip_lower) = 2？
> 这是为了保证初始 "有效样本量" N = α+β = 2，这样第一次更新时旧记忆（rho=0.9）× 2 = 1.8，不会太少导致 baseline 暴跳。
> 结果就是 **α=1, β=1，baseline=1/(1+1)=0.5**——啥都没见过，先猜一半对一半错。

#### L40-L42 get_baselines：广播 baseline 到 batch

```python
def get_baselines(self, batch_size):          # L40
    baseline = self.alpha / (self.alpha + self.beta)  # L41: 标量 0~1
    return torch.full((batch_size,), baseline, dtype=torch.float32)  # L42: [B] 向量
```

baseline 是**全 batch 共享同一个标量**（不像 PPO 每个 sample 有不同的 V(s)），所以直接广播成 `[B]` 维。

#### ⭐ L44-L51 compute_rho：KL 自适应遗忘系数

```python
def compute_rho(self, cur_mean_logprob):      # L44
    if self.rho_mode == 'constant':            # L45
        return self.rho_const                  # L46: 固定模式直接返回 0.9
    if self.old_mean_logprob is None:          # L47: 第一次进来没有历史
        return self.rho_const                  # L48: 返回 0.9 fallback
    kl = abs(self.old_mean_logprob - cur_mean_logprob)  # L49: logp 差的绝对值（工程近似，非严格 KL）
    rho = 2 ** (-kl / self.D_half)             # L50: ⭐ 核心公式！
    return max(min(rho, self.clip_upper), self.clip_lower)  # L51: clip 到 [0.5, 0.96]
```

> 💡 **L49 为什么用 logp 差的绝对值代替严格 KL？**
> 严格 KL 需要逐 token 算再平均，和 backward 抢显存。这里用**整批 logp 均值的差**做近似，计算成本 O(1)，效果差不多——典型的"工程 trade-off 换速度"。

#### ⭐ L53-L66 update：归一化 + EMA 更新 α/β

```python
def update(self, rewards, cur_logprobs=None, response_masks=None):  # L53
    if cur_logprobs is not None and response_masks is not None:      # L54
        mean_logprob = ((cur_logprobs * response_masks).sum() / response_masks.sum()).item()  # L55
        rho = self.compute_rho(mean_logprob)                         # L56
        self.old_mean_logprob = mean_logprob                         # L57
    else:                                                             # L58
        rho = self.rho_const                                          # L59

    scale = 3.0                                                       # L61
    normalized_rewards = (rewards + scale) / (2 * scale)              # L62: [-3,3] → [0,1]
    avg_normalized_reward = normalized_rewards.mean().item()          # L63: 这一批的平均 p
    self.alpha = rho * self.alpha + avg_normalized_reward             # L64: ⭐ EMA α
    self.beta  = rho * self.beta  + (1 - avg_normalized_reward)       # L65: ⭐ EMA β
    return rho                                                        # L66
```

**L64-L65 用 EMA 视角理解**：

```
新 α = rho · 旧 α + (1 - rho) · [p / (1 - rho)]
        ↑ 旧记忆       ↑ 新观测的有效权重
```

当 rho=0.9 时：旧记忆占 **90%**，这一批新数据的等效权重是 **10%**——经典指数移动平均，相当于窗口约 10 个 batch 的滑动。

---

### 【块 2】spo_train_epoch `train_spo.py` L131-L242

```python
def spo_train_epoch(epoch, loader, iters, ref_model, reward_model, reward_tokenizer, value_tracker, start_step=0, wandb=None):  # L131
    for step, batch in enumerate(loader, start=start_step + 1):  # L132
        ...
```

#### L143 生成：num_return_sequences=1，一条就行

```python
outputs = model_for_gen.generate(..., num_return_sequences=1, ...)  # L143, L145
```

SPO 不需要同 prompt 多答案对比（不像 GRPO num_gen=8），所以 batch 里每条 prompt 只生成 **1 条 response**——GPU 利用率直接拉满。

#### L158-L165 policy + ref 的 per_token_logps

```python
per_token_logps     = get_per_token_logps(model,     outputs, R)  # L159: [B, R]，要梯度
ref_per_token_logps = get_per_token_logps(ref_model, outputs, R)  # L164: [B, R]，no_grad
```

和 GRPO/PPO 完全一致：需要 policy 的 logp 做梯度，需要 ref 的 logp 算 KL 惩罚。

#### L167 rewards shape [B]

```python
rewards = calculate_rewards(prompts, completions, reward_model, reward_tokenizer)  # L167: [B]
```

#### ⭐ L169-L174 baseline 反归一化 → 算 Adv

```python
baselines = value_tracker.get_baselines(len(prompts)).to(args.device)  # L169: [B]，值在 [0,1]

scale = 3.0                                                            # L171
unnormalized_baselines = baselines * (2 * scale) - scale               # L173: [0,1] → [-3,3]
advantages = rewards - unnormalized_baselines                          # L174: [B]，同刻度相减
```

> ⚠️ **L173 反归一化的必要性**：baseline 是 [0,1] 的"好成绩比例"，reward 是 [-3,3] 的原始分数——不同单位不能直接减，必须换算到同一刻度。
>
> ```
> [0,1] × 6 - 3 = [-3, 3]   ← 和 rewards 统一量纲
>   ↑baseline    ↑unnormalized_baselines
> ```

#### L177 只 clamp，不做 batch 标准化

```python
advantages = advantages.clamp(-5.0, 5.0)  # L177
```

**SPO 的核心优势体现**：GRPO 必须做 `(Adv - mean) / std` 白化，因为组内 baseline 跨 batch 不稳定；而 SPO 的 baseline 是**跨 batch 累积的历史基线**，天然稳定——**不需要白化，不需要标准分数**，直接 clamp 防止梯度爆炸就行。

#### L179-L182 completion_mask 和 GRPO/PPO 完全一致

```python
is_eos = completion_ids == tokenizer.eos_token_id  # L179
...
completion_mask = ...  # L182: [B, R]，每 token 是否是有效 completion
```

#### L184-L188 损失函数：-logp·Adv + β·KL

```python
kl_div = ref_per_token_logps - per_token_logps          # L184
per_token_kl = torch.exp(kl_div) - kl_div - 1           # L185: reverse KL（Peng D 版本）
per_token_loss = -per_token_logps * advantages.unsqueeze(1) + args.beta * per_token_kl  # L186
policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()  # L187
loss = (policy_loss + aux_loss) / args.accumulation_steps  # L188
loss.backward()                                           # L189
```

和 GRPO/PPO 的 policy loss **完全同构**，区别只在 advantages 的来源。

#### ⭐ L191-L192 value_tracker.update 时机

```python
response_masks = completion_mask.float()                # L191
rho = value_tracker.update(rewards, per_token_logps.detach(), response_masks)  # L192
```

> ⚠️ **顺序致命重要**：update 必须在 **`loss.backward()` 之后、下次 `model()` forward 之前**调用。
>
> 原因：**baseline 必须滞后一步**——如果用当前 batch 的 rewards 更新了 baseline，又用同一个 baseline 算当前 batch 的 Adv，就存在"数据泄露"（自己看答案做题）。SPO 故意让 baseline 永远是"上一步的历史估计"，保证 Adv 是**无偏**的。

---

### 【块 3】主流程 `train_spo.py` L244-L354（重点：L298-L316 四组件初始化）

```python
# ========== 5. 初始化模型（Policy, Ref, Reward）和 Value Tracker、数据 ==========  L298
base_weight = "reason" if args.reasoning == 1 else "full_sft"  # L299

# Policy 模型（要训练的）
model, tokenizer = init_model(lm_config, base_weight, device=args.device)  # L301
...

# Reference 模型（冻结，算 KL 用）
ref_model, _ = init_model(lm_config, base_weight, device=args.device)     # L306
ref_model = ref_model.eval().requires_grad_(False)                        # L307

# Reward 模型（冻结，给奖励打分）
reward_model = AutoModel.from_pretrained(args.reward_model_path, ...)     # L309-L311
...
reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_path)  # L313

# ⭐ SPO 的第 4 个独特组件：自适应价值追踪器（代替 Critic + Group）
value_tracker = AutoAdaptiveValueTracker(  # L315
    rho_mode='kl',      # 用 KL 自适应遗忘
    rho_const=0.9,      # 兜底固定 rho
    D_half=0.06,        # KL=0.06 时 rho 减半
    clip_lower=0.5,     # rho ≥ 0.5
    clip_upper=0.96     # rho ≤ 0.96
)
```

**SPO = 3 个模型 + 1 个追踪器**：

| 组件 | 类型 | 是否训练梯度 | 对应 PPO 的什么 |
|---|---|---|---|
| Policy (`model`) | MiniMind LLM | ✅ 是 | 一样的 Actor |
| Ref (`ref_model`) | MiniMind LLM（和 Policy 同架构） | ❌ 冻结 | 一样的 Reference |
| Reward Model | InternLM 1.8B Reward | ❌ 冻结 | 一样的 Reward |
| **ValueTracker** | ⭐ Python 对象（2 个 float α/β） | — | **代替 Critic 网络 + Group 排名** |

---

## 5. 🔧 动手实验：40 行 CPU 可跑，一步步手算对齐

直接复制下面的代码到 `python` REPL 或新建一个 `.py` 文件运行，**所有中间数值都打印出来，你拿纸笔可以一步步对齐**。

```python
import math

class AutoAdaptiveValueTracker:
    def __init__(self, rho_mode='kl', rho_const=0.9, D_half=0.06, clip_lower=0.5, clip_upper=0.96):
        self.rho_mode = rho_mode
        self.rho_const = rho_const
        self.D_half = D_half
        self.clip_lower = clip_lower
        self.clip_upper = clip_upper
        N_init = 1.0 / (1.0 - self.clip_lower)
        self.alpha = 0.5 * N_init
        self.beta = 0.5 * N_init
        self.old_mean_logprob = None
        print(f"[初始化] N_init={N_init}, alpha={self.alpha}, beta={self.beta}")
        print(f"[初始化] baseline = {self.alpha}/{self.alpha}+{self.beta} = {self.alpha/(self.alpha+self.beta):.6f}\n")

    def get_baselines(self, batch_size):
        baseline = self.alpha / (self.alpha + self.beta)
        return [baseline] * batch_size

    def compute_rho(self, cur_mean_logprob):
        if self.rho_mode == 'constant':
            return self.rho_const
        if self.old_mean_logprob is None:
            print(f"  compute_rho: old_mean_logprob=None → 返回 rho_const={self.rho_const}")
            return self.rho_const
        kl = abs(self.old_mean_logprob - cur_mean_logprob)
        rho_raw = 2 ** (-kl / self.D_half)
        rho = max(min(rho_raw, self.clip_upper), self.clip_lower)
        print(f"  compute_rho: |old({self.old_mean_logprob:.4f}) - cur({cur_mean_logprob:.4f})| = kl={kl:.4f}")
        print(f"    rho_raw = 2^(-{kl:.4f}/{self.D_half}) = {rho_raw:.6f}")
        print(f"    clip 到 [{self.clip_lower}, {self.clip_upper}] → rho={rho:.6f}")
        return rho

    def update(self, rewards, cur_mean_logprob=None):
        if cur_mean_logprob is not None:
            rho = self.compute_rho(cur_mean_logprob)
            self.old_mean_logprob = cur_mean_logprob
        else:
            rho = self.rho_const

        scale = 3.0
        normalized = [(r + scale) / (2 * scale) for r in rewards]
        avg_p = sum(normalized) / len(normalized)

        old_alpha, old_beta = self.alpha, self.beta
        self.alpha = rho * self.alpha + avg_p
        self.beta = rho * self.beta + (1 - avg_p)

        print(f"  rewards={rewards}")
        print(f"  归一化 [(-3,3)→(0,1)]: {[f'{x:.4f}' for x in normalized]}, avg_p={avg_p:.6f}")
        print(f"  alpha = {rho:.6f} * {old_alpha:.6f} + {avg_p:.6f} = {self.alpha:.6f}")
        print(f"  beta  = {rho:.6f} * {old_beta:.6f} + {1-avg_p:.6f} = {self.beta:.6f}")
        print(f"  新 baseline = {self.alpha:.6f} / ({self.alpha:.6f}+{self.beta:.6f}) = {self.alpha/(self.alpha+self.beta):.6f}\n")
        return rho


# ========== 读者手算起点 ==========
vt = AutoAdaptiveValueTracker(rho_mode='kl', rho_const=0.9, D_half=0.06, clip_lower=0.5, clip_upper=0.96)

# ========== 第 1 步 ==========
print("=" * 60)
print("【第 1 步】rewards = [-1.0, -0.2, 0.5, 2.0]，old_mean_logprob=None（第一次）")
print("=" * 60)
rewards1 = [-1.0, -0.2, 0.5, 2.0]
baselines1 = vt.get_baselines(4)
scale = 3.0
unnorm_baselines1 = [b * (2 * scale) - scale for b in baselines1]
adv1 = [r - b for r, b in zip(rewards1, unnorm_baselines1)]
print(f"→ 取 baseline [0,1] = {baselines1[0]:.6f}")
print(f"→ 反归一化 baseline [-3,3] = {unnorm_baselines1[0]:.6f}")
print(f"→ advantages = rewards - unnorm_baseline = {[f'{x:.4f}' for x in adv1]}")
print(f"   ✓ 检查：第4个答案(2.0) advantage={adv1[3]:.4f} 正最大，第1个(-1.0) advantage={adv1[0]:.4f} 负最大，合理\n")
rho1 = vt.update(rewards1)

# ========== 第 2 步 ==========
print("=" * 60)
print("【第 2 步】新 rewards=[1.0, 1.5, 2.0, 2.5]，old_logp=-2.48, cur_logp=-2.50 (KL=0.02)")
print("=" * 60)
rewards2 = [1.0, 1.5, 2.0, 2.5]
vt.old_mean_logprob = -2.48   # 假设第 1 步的 mean_logprob
cur_mean_logprob2 = -2.50     # 第 2 步的 mean_logprob
baselines2 = vt.get_baselines(4)
unnorm_baselines2 = [b * (2 * scale) - scale for b in baselines2]
adv2 = [r - b for r, b in zip(rewards2, unnorm_baselines2)]
print(f"→ 取 baseline [0,1] = {baselines2[0]:.6f}")
print(f"→ 反归一化 baseline [-3,3] = {unnorm_baselines2[0]:.6f}")
print(f"→ advantages = {[f'{x:.4f}' for x in adv2]}\n")
rho2 = vt.update(rewards2, cur_mean_logprob=cur_mean_logprob2)

# ========== 第 3 步（高 KL 突变场景） ==========
print("=" * 60)
print("【第 3 步】模型突变：KL=0.08（>D_half=0.06），看 rho 会 clip 到多少？")
print("=" * 60)
vt.old_mean_logprob = -2.50
cur_mean_logprob3 = -2.58   # KL = 0.08
rewards3 = [-2.0, -1.5, 0.0, 0.5]
rho3 = vt.update(rewards3, cur_mean_logprob=cur_mean_logprob3)
print(f"→ 最终 alpha={vt.alpha:.4f}, beta={vt.beta:.4f}, baseline={vt.alpha/(vt.alpha+vt.beta):.4f}")
```

**运行输出关键数字对照**（你手算应和下面一致）：

```
[初始化] baseline = 1/(1+1) = 0.500000

【第 1 步】
  归一化 avg_p = (0.3333 + 0.4667 + 0.5833 + 0.8333) / 4 = 0.554167
  rho = 0.9 （old_mean_logprob=None fallback）
  alpha = 0.9*1 + 0.554167 = 1.454167
  beta  = 0.9*1 + 0.445833 = 1.345833
  新 baseline = 1.454167 / 2.8 = 0.519345  ✓（从 0.5 往上走，这批比平均好）
  Advantages ≈ [-1.116, -0.316, +0.384, +1.884]  ✓ 第4个正最大

【第 2 步】
  kl = |-2.48 - (-2.50)| = 0.02
  rho = 2^(-0.02/0.06) = 2^(-1/3) ≈ 0.793701（<0.96 不 clip，>0.5 不 clip）
  归一化 avg_p = (0.6667 + 0.75 + 0.8333 + 0.9167) / 4 = 0.791667
  alpha = 0.793701*1.454167 + 0.791667 ≈ 1.945702
  beta  = 0.793701*1.345833 + 0.208333 ≈ 1.276309
  新 baseline = 1.9457 / 3.2220 ≈ 0.604  ✓ 继续升高（这批整体更好）

【第 3 步】（KL=0.08 > D_half=0.06）
  rho_raw = 2^(-0.08/0.06) = 2^(-4/3) ≈ 0.396850
  → clip_lower=0.5 触发！rho = 0.5  ✓（下限防止忘光）
```

---

## 6. ❓ 检查问题（4 道 + 答案）

### Q1：SPO 为什么不需要 Critic 也不需要组内排名？baseline 会不会不准？

**A**：
- **为什么不需要 Critic / Group**：SPO 用贝叶斯 α/β 历史滚动累积当 baseline，本质上是一个"用所有历史 batch 训练出来的、简化到极致的 Critic"——Critic 要用梯度下降拟合价值函数，SPO 直接用 EMA 指数滑动代替训练过程。
- **会不会不准**：确实，SPO baseline 精度不如训练充分的 Critic（毕竟只有两个 float 参数，而 Critic 是 7B 参数网络）。但这是**有意的 trade-off**：

  | 维度 | PPO（有 Critic） | SPO（贝叶斯基线） |
  |---|---|---|
  | Critic 精度 | ✅ 高（可拟合状态依赖 V(s)） | ⚠️ 中（全 batch 共享标量 baseline） |
  | 收敛速度 | ✅ 快（Critic 指方向准） | ⚠️ 慢约 20%（baseline 有滞后） |
  | 超参数量 | ❌ 多（Critic lr, coef, clip 等） | ✅**极少**（只剩 rho clip 两个超参） |
  | 代码 bug 率 | ❌ 高（Critic loss 崩、Critic-Actor 不同步） | ✅ 极低（2 个 float，没梯度） |
  | 显存占用 | ❌ 高（多一个 Critic + 其 optimizer） | ✅ 低（α/β 占 16 字节） |

  训 MiniMind 这种小模型，SPO 少 bug、少超参的收益 > 收敛慢 20% 的损失。

---

### Q2：L169 baselines 是 [0,1]，L167 rewards 是 [-3,3]，为什么 L173 要反归一化 baseline 再减？

**A**：**不同量纲的数值不能直接相减**——就像"5 美元 - 100 人民币"不能直接减，要先换算成同一种货币。

- baseline `[0,1]` 是"好成绩比例"（概率刻度）
- rewards `[-3,3]` 是 Reward Model 原始打分（分数刻度）

L173 做的就是"汇率换算"：
```
baseline（比例） × 6 - 3 = unnormalized_baseline（分数）
        0      × 6 - 3 = -3
      0.5      × 6 - 3 =  0
        1      × 6 - 3 = +3
```

换算后两者都在 `[-3, 3]` 同一刻度，`advantages = rewards - unnormalized_baselines` 才有意义。

> ❌ 典型错误：直接 `advantages = rewards - baselines`，单位错位，advantages 永远 ≈ rewards - 0.5，baseline 等于白加。

---

### Q3：如果 SPO 训练中 rewards 突然暴跌（模型退化、Reward Model bug），baseline 会不会跟着崩？

**A**：会崩，但**不会瞬间崩**——rho 的滞后性提供了缓冲。

假设现在 rho=0.9（稳定期），rewards 瞬间从 1.0 跌到 -3.0：

| step | alpha（原本≈1000） | beta（原本≈200） | baseline |
|---|---|---|---|
| 0（出事前） | 1000 | 200 | 0.833 |
| 1（暴跌后第一批） | 0.9×1000 + 0 = 900 | 0.9×200 + 1 = 181 | 0.832 → 几乎没变 |
| 5 步后 | 0.9⁵×1000 ≈ 590 | 0.9⁵×200 + (1-0.9⁵)/(1-0.9) ≈ 118+0.41=176 | 0.770 |
| 10 步后 | 0.9¹⁰×1000 ≈ 349 | 0.9¹⁰×200 + ... ≈ 70+0.65=135 | 0.721 |
| 10 步后**旧记忆残留** | 349/1000 ≈ **35%** | 70/200 ≈ **35%** | → baseline 只掉了 0.11 |

可以看到 **10 个 step 后仍有约 35% 的旧好记忆保留**（0.9¹⁰ ≈ 0.349），有充足时间发现问题。

**但**：如果不干预，50 步后 0.9⁵⁰ ≈ 0.5%，旧记忆基本流失，baseline 就会跟着崩到底。实际训 MiniMind 一般不会遇到这种情况，遇到了可以手动 reset value_tracker。

---

### Q4：GRPO 和 SPO 都比 PPO 少 Critic，选哪个？

**A**：看你的**数据形态**和**目标风格**：

| 维度 | GRPO（DeepSeek-R1 风格） | SPO（贝叶斯历史基线，本课） |
|---|---|---|
| **数据要求** | ❌ 同一 prompt 必须生成 N=8 条不同 response | ✅ 每条 prompt 生成 1 条就行，数据随意 |
| **batch 利用率** | ⚠️ 低：GPU 花 8 倍时间生成，然后一起丢掉最差的 | ✅ 满：每条生成都用来训练 |
| **baseline 稳定性** | ⚠️ 跨 batch 波动大，必须 Adv 白化 | ✅ 跨 batch 稳定，不需要白化 |
| **超参数数量** | ⚠️ 中等（num_gen、group size、白化开关） | ✅**极少**（rho clip 两个） |
| **适合场景** | 一 prompt 多答案多样性重要、追求 R1 风格推理 | batch prompt 唯一、想最稳最少 bug、GPU 紧张 |

**经验法则**：
- 数据是"一 prompt 配 8 个不同回答"的 → **GRPO**
- 数据是普通 SFT 风格（每条 prompt 唯一），想省事儿 → **SPO** ✨ 本课

---

## 7. 📝 今日总结

### 7.1 ASCII：贝叶斯基线更新流程图

```
                     ┌─────────────────────────────────────┐
                     │         新一批 rewards [B]          │
                     │   例: [-1.0, -0.2, 0.5, 2.0]         │
                     └───────────────┬─────────────────────┘
                                     │
                                     ▼
                  ┌─────────────────────────────────────────┐
                  │ L62: 归一化 (r+3)/6 → [0,1]            │
                  │      avg_p = mean(normalized_rewards)   │
                  └───────────────┬─────────────────────────┘
                                  │
        ┌─────────────────────────┼───────────────────────────┐
        │                         │                           │
        ▼                         ▼                           ▼
 ┌─────────────┐          ┌───────────────┐          ┌─────────────┐
 │   α 计数器  │  × rho   │  rho 遗忘闸门  │  × rho   │   β 计数器  │
 │  好成绩加权 │◄─────────┤ (0.5~0.96)    ├─────────►│  差成绩加权 │
 │             │          │               │          │             │
 │ L64: α=ρα+p │          │ L50:          │          │ L65: β=ρβ+(1-p)
 │             │          │ 2^(-|Δlogp|/D_half) │     │             │
 └──────┬──────┘          └───────────────┘          └──────┬──────┘
        │                                                   │
        └──────────────────────┬────────────────────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │  L41: baseline = α / (α + β)  │
               │    (贝塔分布均值 = 历史好比例) │
               │                               │
               │  L173: ×6 -3 → 反归一化       │
               │        到 [-3, 3] 同刻度      │
               └───────────────┬───────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │  L174: Adv = R - baseline     │
               │   → 只 clamp [-5,5]           │
               │   → 不需要 batch 白化         │
               └───────────────────────────────┘
```

### 7.2 三算法 Adv 对比表

| 算法 | baseline 来源 | 需要 Critic | 需要 Group 排名 | 超参数数量 | 稳定性 |
|---|---|---|---|---|---|
| **GRPO** | 组内 mean(R) | ❌ | ✅（N=8 条/组） | 中（~6 个） | ⭐⭐⭐ （依赖组多样性） |
| **PPO** | Critic V(s) | ✅（多 1 个网络） | ❌ | 多（~10 个含 Critic 超参） | ⭐⭐（Critic-Actor 易失衡） |
| **SPO** | ⭐ 贝叶斯 α/(α+β) 历史滚动 | ❌ | ❌ | **极少（~2 个）** | ⭐⭐⭐⭐⭐（天然跨 batch 稳） |

### 7.3 记忆口诀

> **"两个计数器（α好β差），一个遗忘阀（rho），每次考试跟自己历史平均分比！"**
>
> 🧠 附加记忆点：
> - **L41 baseline 公式**：α 在上，α+β 在下——"好成绩 ÷ 总次数"
> - **L50 rho 公式**：2 的负指数，KL 每多 0.06 旧记忆减半——**线性 KL → 指数遗忘**
> - **L64-L65 EMA 更新**：rho 乘旧的 + 新观测——**忘旧的，加新的**
> - **L173 反归一化**：×6 - 3 把比例换回分数——**单位统一再相减**
> - **L192 update 时机**：backward 之后 update——**baseline 永远滞后一步，防止偷看答案**
