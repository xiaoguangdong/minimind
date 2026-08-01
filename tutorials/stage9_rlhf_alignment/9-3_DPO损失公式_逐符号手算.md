# 第9阶段第3课 DPO损失公式——logits→log_probs→logratios→logsigmoid 全链路手算

> 源码位置：`trainer/train_dpo.py` L24-L30（`logits_to_log_probs`）& L33-L51（`dpo_loss`）
> 前置要求：已学 log_softmax、交叉熵、广播除法

---

## 1. 🎯 学习目标

上完本节课，你必须能独立完成以下三件事（**拿纸笔手算不看代码**）：

| 编号 | 能力要求 | 过关标准 |
|------|----------|----------|
| ✅1 | 手算 `logits_to_log_probs` 的 `gather` 操作 | 给你 shape `[1,3,6]` 的 log_probs 张量和 `[2,0,4]` 的 labels，能写出 gather 后每个位置取的是哪个数 |
| ✅2 | 手算 `dpo_loss` 完整链路 | ① seq_length 归一化（mask求和÷长度）；② 半切 chosen/rejected；③ logratios 两次相减；④ `logsigmoid(β·x)` 取负再 mean。每一步 shape 不能错 |
| ✅3 | 说出 β=0.1 的 3 个影响 | ①梯度温和不炸 ②不过度对齐不胡说 ③保留基础能力+偏好微调。能反例对比 β=0 和 β=10 的坏处 |

---

## 2. 🍎 生活比喻（把抽象符号翻译成你每天都懂的事）

### 比喻1：logits_to_log_probs + gather = 改卷只看"学生写了啥"

老师改选择题卷子，每题 ABCD 四个选项。学生每题都填了一个答案。
改卷时老师**不是看四个选项分别有多大概率**，而是**只看"学生写的那个选项"这一格的概率/得分**：

- 学生第0题写了 C（index=2）→ 就只看 C 选项那一格的概率
- 学生第1题写了 A（index=0）→ 就只看 A 选项那一格的概率
- 学生第2题写了 E（index=4）→ 就只看 E 选项那一格的概率

这就是 `gather` 的作用：**每个位置（每题）只取 labels 写的那个 index（学生填的选项）上的 log_prob（得分）**。

> 为什么要 log（对数）？
> 后面要算 "概率比 = P好 / P差"，在对数空间里就是 `logP好 - logP差`，**减法比除法稳定得多**，不会因为很多个 <1 的小数相乘导致数值下溢变 0。

### 比喻2：logratios = (我-差) - (学霸同桌我-差) = "我比学霸更会区分好坏吗？"

考试有两道题：一道"好答案"题（chosen），一道"坏答案"题（rejected）。

- `chosen_policy - reject_policy` = **我自己**（正在训练的 policy 模型）对好答案的信心 - 对坏答案的信心。越大说明我越能分好坏。
- `chosen_ref - reject_ref` = **学霸同桌**（冻结的 ref 参考模型，就是训好的 SFT 模型）的好-坏差值，作为**基线**。
- 两者相减 = **我比学霸多会区分多少？**
  - 结果 > 0 → 我比基线更能分好坏，奖励我 ✓
  - 结果 < 0 → 我还不如基线，惩罚我 ✗

### 比喻3：-logsigmoid(β·x) = 把"越大会越好"扭成"越小越好"的损失

`logsigmoid(x)` 是一个 S 型曲线的对数：
- x=+∞ 时，logsigmoid → 0（打分趋近满分）
- x=0 时，logsigmoid = log(0.5) = -0.693
- x=-∞ 时，logsigmoid → -∞（极差）

我们的优化目标是让 logits（"我比 ref 多会分多少"）**越大越好**。但损失函数是要**最小化**的，所以加个负号变成 `-logsigmoid(β·x)`：

| logits（我比ref多会分） | β·logits | logsigmoid(β·x) | -logsigmoid(β·x) = 损失 |
|------------------------|----------|-----------------|------------------------|
| +5 很会分              | +0.5     | ≈ -0.474        | ≈ 0.474（损失小✓）     |
| 0 和ref一样            | 0        | = -0.693        | = 0.693（中等）        |
| -5 还不如ref           | -0.5     | ≈ -0.974        | ≈ 0.974（损失大✗）     |

β 是放大器：β=0.1 意味着"我比 ref 多会分 10 分"才等于放大 1 倍。训练更温和。

---

## 3. 📐 原理

### 3.1 DPO 论文原始公式（一行数学式）

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[
\log \sigma \left(
\beta \cdot \left(
\log \pi_\theta(y_w | x) - \log \pi_\theta(y_l | x)
- \left( \log \pi_{\text{ref}}(y_w | x) - \log \pi_{\text{ref}}(y_l | x) \right)
\right)
\right)
\right]
$$

### 3.2 公式符号 ↔ 代码对应表

| 数学符号 | 代码变量 | 含义 |
|----------|----------|------|
| $\pi_\theta$ | `policy_log_probs`（来自 `model(x)` 的 logits） | **策略模型（我们训练的那个）**，参数 θ 会被梯度更新 |
| $\pi_{\text{ref}}$ | `ref_log_probs`（来自 `ref_model(x)`，torch.no_grad()） | **参考模型（冻结的 SFT 模型）**，参数永远不变，作为基线 |
| $y_w$（w=winning/worse？=winning 好） | `chosen_*`（batch 前半部分） | 人类偏好的好答案（chosen） |
| $y_l$（l=losing 差） | `reject_*`（batch 后半部分） | 人类不喜欢的差答案（rejected） |
| $\beta$ | `beta` 参数（MiniMind 默认 `0.1`） | **对齐强度系数**，控制"多大程度上逼模型学人类偏好" |
| $\sigma(\cdot)$ | `F.logsigmoid()` 内部先 σ 再取 log | Sigmoid 函数：把 (-∞, +∞) 压到 (0, 1) |
| 外层的负号 + 期望 | `-F.logsigmoid(...).mean()` | 负号把"最大化 logsigmoid"扭成"最小化损失"；mean 是 batch 求平均 = 期望近似 |

### 3.3 β 的直觉：为什么是 0.1 不是 0 也不是 10？

| β 值 | 效果 | 后果 |
|------|------|------|
| **β = 0** | 公式变成 `logsigmoid(0) = log(0.5)`，**损失永远=0.693** | 梯度全 0，模型**完全不学偏好**，白跑。没用。 |
| **β = 0.1** ✅ | 每次"我比 ref 多会分 10 分"才放大到 1 倍 | ① 梯度温和，训练稳定；② 不过度对齐，**保留预训练的语言能力**；③ 只在偏好方向做微调，不会为了讨好人类而胡说八道。 |
| **β = 10** | "多会分 0.1 分"就放大到 1 倍，**奖励过度** | 模型过度对齐，说话变得**只讨好人类偏好但失去事实正确性**（经典的 "对齐税" 太重）。比如你问 1+1=？它可能说"你想等于几我就说等于几"。 |

> MiniMind 默认 β=0.1（见 `train_dpo.py` L144），L144 Hidden Size 规模下刚好平衡。

---

## 4. 💻 源码逐行精解（精确到 `train_dpo.py` L24-L30 & L33-L51）

### 【函数1】`logits_to_log_probs`（L24-L30）—— 从 logits 拿"写这个 token 的信心"

源码原文（行号精确对应）：

```
L24→  def logits_to_log_probs(logits, labels):
L25→      # logits shape: (batch_size, seq_len, vocab_size)
L26→      # labels shape: (batch_size, seq_len)
L27→      # log_probs shape: (batch_size, seq_len)
L28→      log_probs = F.log_softmax(logits, dim=2)
L29→      log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
L30→      return log_probs_per_token
```

#### L28 `log_probs = F.log_softmax(logits, dim=2)`

| 项目 | 说明 |
|------|------|
| **做什么** | 对 dim=2（vocab 维，第3个维度）做 `log(softmax(x))` |
| **输入 shape** | `[B, S, V]` = `[batch, seq_len, vocab_size]` |
| **输出 shape** | `[B, S, V]`（不变） |
| **为什么 dim=2** | 因为我们想让"**同一个位置的所有候选 token 概率加起来=1**"，也就是对 vocab 这一维度归一化。dim=0 是对 batch 归一（错）、dim=1 是对 seq 归一（错）、dim=2 才是对 vocab 归一（对）。 |
| **为什么用 log** | 后面要做"概率比" = 减法（log 空间），乘多项概率 = 加 log_prob（比连乘稳定 100 倍，不会下溢成 0）。 |

**手算小例子（dim=2 的 log_softmax）**：
假设某位置 vocab_size=3，logits = [2.0, 1.0, 0.1]
- softmax = [e², e¹, e⁰·¹] / (e²+e¹+e⁰·¹) ≈ [7.389, 2.718, 1.105] / 11.212 ≈ [0.659, 0.242, 0.099]
- log_softmax = log([0.659, 0.242, 0.099]) ≈ [-0.417, -1.418, -2.312]
- 验证：sum(softmax) = 0.659+0.242+0.099 = 1 ✓；log_softmax 都是负数（因为概率<1取log变负）✓

---

#### ⭐ L29 `log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)`

**这是本课第一个最看不懂的一行！必须手算到每个数。**

##### 4.1.1 先理解每个符号的 shape

```
log_probs shape = [B, S, V]    = 3D 张量（我们手算时 B=1, S=3, V=6）
labels    shape = [B, S]       = 2D 张量
labels.unsqueeze(2) → shape = [B, S, 1] = 在最后加 1 维，变 3D
                          ↑ gather 要求 input 和 index 维度数相同！
torch.gather(..., dim=2, index=...) → 输出 shape = index 的 shape = [B, S, 1]
.squeeze(-1)  → 把最后 1 维挤掉 → [B, S]，完成！
```

##### 4.1.2 手算数值例子（拿纸笔跟着算！）

**设定**：batch=1，seq=3，vocab=6
```
log_probs (shape [1, 3, 6])：= 每格是 log P(token=k | 前序)
位置0(第1个词): [-2.1, -0.5,  0.8, -3.2, -1.7, -0.9]   （6个词的log概率）
位置1(第2个词): [-1.2, -2.0,  0.3, -0.8, -1.5, -0.1]   （6个词的log概率）
位置2(第3个词): [-0.3, -1.8, -2.5, -0.7,  0.3, -1.0]   （6个词的log概率）
 ↑注意每个位置都有6个值（vocab=6）

labels (shape [1, 3]) = [[2, 0, 4]]
意思：
位置0 → 选 index=2 的那个（C 选项）
位置1 → 选 index=0 的那个（A 选项）
位置2 → 选 index=4 的那个（E 选项）
```

##### 4.1.3 逐位置 gather 操作（拿纸笔对！）

| 位置 i | labels[i]（取哪一列） | log_probs[0, i, :] 一整行 | 取第 labels[i] 列 | 结果值 |
|--------|----------------------|---------------------------|-------------------|--------|
| i=0    | 2                    | `[-2.1, -0.5, **0.8**, -3.2, -1.7, -0.9]` | index=2 → 第3个 | **0.8** |
| i=1    | 0                    | `[**-1.2**, -2.0, 0.3, -0.8, -1.5, -0.1]` | index=0 → 第1个 | **-1.2** |
| i=2    | 4                    | `[-0.3, -1.8, -2.5, -0.7, **0.3**, -1.0]` | index=4 → 第5个 | **0.3** |

**gather 完后 squeeze 前 shape = [1, 3, 1]，数值 = [[[0.8], [-1.2], [0.3]]]**
**.squeeze(-1) 挤掉最后 1 维 → shape [1, 3]，数值 = [[0.8, -1.2, 0.3]] ✓**

> 口诀：gather(dim=2) = "**在 vocab 这一列上，按 labels 写的门牌号挨个取数**"。dim 是几就在第几维上按 index 取值。

---

### 【函数2】`dpo_loss`（L33-L51）⭐⭐⭐ 本课核心——18行把偏好变成损失

源码原文（行号精确对应）：

```
L33→  def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
L34→      # ref_log_probs 和 policy_log_probs 都是 shape: (batch_size, seq_len)
L35→      # https://github.com/jingyaogong/minimind/issues/298
L36→      seq_lengths = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
L37→      ref_log_probs = (ref_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()
L38→      policy_log_probs = (policy_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()
L39→
L40→      # 将 chosen 和 rejected 数据分开
L41→      batch_size = ref_log_probs.shape[0]
L42→      chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
L43→      reject_ref_log_probs = ref_log_probs[batch_size // 2:]
L44→      chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
L45→      reject_policy_log_probs = policy_log_probs[batch_size // 2:]
L46→
L47→      pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
L48→      ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
L49→      logits = pi_logratios - ref_logratios
L50→      loss = -F.logsigmoid(beta * logits)
L51→      return loss.mean()
```

---

#### L36 `seq_lengths = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)`

| 项目 | 说明 |
|------|------|
| **输入 mask shape** | `[2B, S]`（batch 前 B 条是 chosen，后 B 条是 rejected，合并后 = 2B） |
| **做什么** | dim=1 是 seq 维，sum 每条样本有多少个 1（有效 token 数） |
| **为什么 keepdim=True** | 保持 shape = `[2B, 1]`，后面和 `[2B]` 的 sum 做**广播除法**不踩坑 |
| **clamp_min(1e-8)** | 经典 Bug 防御！万一某个样本**全是 padding**（mask 全 0），sum=0 会导致 `x / 0 = NaN`。用 1e-8 兜底。 |

**手算**：
```
mask (shape [2, 3]) = [[1, 1, 1],    ← 样本0: 3个有效
                       [1, 1, 0]]    ← 样本1: 2个有效

sum(dim=1, keepdim=True) = [[3], [2]]   shape=[2,1] ✓
如果没有 keepdim=True → shape=[2]，后面广播容易错
```

---

#### L37 `ref_log_probs = (ref_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()`
#### L38 与 L37 完全一样，作用在 policy 上

| 项目 | 说明 |
|------|------|
| **`ref_log_probs * mask`** | padding 位（mask=0）的 log_prob 直接乘 0 变 0，不参与求和 |
| **`.sum(dim=1)`** | 每条样本的有效 token 的 log_prob **加起来**（因为对数空间，加 = 概率乘） |
| **`/ seq_lengths.squeeze()`** | **除以有效 token 数 = 求平均每个 token 的 log_prob**。squeeze() 把 `[2B,1]` 变回 `[2B]`，和分子 shape 一样可以直接除。 |
| **为什么要÷长度？** | 否则**长样本天然 sum 更小**（加 N 个负数，N 越大总和越小）。归一化后长短样本公平比较。 |

**手算（接上 L36 的 mask）**：
假设 ref_log_probs（函数输入时）=
```
[[ 0.8, -1.2,  0.3],      ← 样本0（chosen）3个token的log_prob
 [-0.5,  0.2, -0.7]]      ← 样本1（rejected）3个token的log_prob（但第3个是padding）
```

```
(ref_log_probs * mask) = [[0.8*1, -1.2*1,  0.3*1], = [[0.8, -1.2, 0.3],
                          [-0.5*1,  0.2*1, -0.7*0]]   [-0.5, 0.2,  0  ]]

sum(dim=1) = [0.8 + (-1.2) + 0.3,  -0.5 + 0.2 + 0]
           = [-0.1,  -0.3]     shape = [2]

seq_lengths.squeeze() = [3, 2]    （因为 [[3],[2]].squeeze = [3,2]）

相除 = [-0.1/3,  -0.3/2]
     = [-0.0333,  -0.15]    ← ref_log_probs（L37完后） shape = [2]
```

> 理解：样本0的平均每个token的log_prob是-0.0333（信心还不错），样本1是-0.15（信心更差）。归一化后这两条样本才能公平比大小。

---

#### L41 `batch_size = ref_log_probs.shape[0]`
#### L42 `chosen_ref_log_probs = ref_log_probs[:batch_size // 2]`
#### L43 `reject_ref_log_probs = ref_log_probs[batch_size // 2:]`
#### L44 `chosen_policy_log_probs = policy_log_probs[:batch_size // 2]`
#### L45 `reject_policy_log_probs = policy_log_probs[batch_size // 2:]`

| 项目 | 说明 |
|------|------|
| **背景** | 见 `train_epoch` L64-L66：`x = cat([x_chosen, x_rejected], dim=0)`，所以 forward 完后的 batch 维度 = `B（chosen） + B（rejected） = 2B`。前 B 条全是好答案，后 B 条全是差答案。 |
| **L41** | `batch_size = ref_log_probs.shape[0]` → 拿到的是**合并后的 2B**（注意！这个变量名容易让人误解成 B，实际是 2B） |
| **L42** | `[:batch_size // 2]` = `[:2B // 2]` = `[:B]` → 前 B 条 = chosen |
| **L43** | `[batch_size // 2:]` = `[B:]` → 后 B 条 = rejected |
| **坑点** | 如果你自己改代码时写成 `[:B]` 而 B 是合并前的 B，就会 shape 错。**必须用实际 tensor.shape[0] 除以 2**。 |

**手算（接上 L37 的结果，2B=2 所以 B=1）**：
```
ref_log_probs after L37 = [-0.0333,  -0.15]   shape=[2]
batch_size = 2
batch_size // 2 = 1

chosen_ref = [-0.0333]   ← 前1条
reject_ref = [-0.15]     ← 后1条

同理假设 policy_log_probs after L38 = [0.05, -0.2]
chosen_policy = [0.05]
reject_policy = [-0.2]
```
> 注意：policy 的 chosen=0.05（比 ref 的 -0.0333 还大！说明 policy 对好答案更有信心）；policy 的 reject=-0.2（比 ref 的 -0.15 还小！说明 policy 对坏答案更没信心）。这正是 policy 比 ref "更会区分好坏"的构造场景！

---

#### ⭐⭐ L47-L50 四行核心链路（手算数值！shape 表！）

##### 4.2.1 先看 shape 流转表（L41 完后 2B=2，B=1）

| 行号 | 变量名 | 计算式 | shape | 含义 |
|------|--------|--------|-------|------|
| L42 | chosen_ref | ref_log_probs[:1] | [1] | ref 对好答案的平均分 |
| L43 | reject_ref | ref_log_probs[1:] | [1] | ref 对坏答案的平均分 |
| L44 | chosen_policy | policy_log_probs[:1] | [1] | policy 对好答案的平均分 |
| L45 | reject_policy | policy_log_probs[1:] | [1] | policy 对坏答案的平均分 |
| **L47** | **pi_logratios** | chosen_policy - reject_policy | **[1]** | **policy 自己的好-差区分度** |
| **L48** | **ref_logratios** | chosen_ref - reject_ref | **[1]** | **ref（基线）的好-差区分度** |
| **L49** | **logits** | pi_logratios - ref_logratios | **[1]** | **"policy 比 ref 多会分多少"**（>0 有奖） |
| **L50** | **loss 每项** | `-logsigmoid(β·logits)` | **[1]** | 转成"越小越好"的损失 |
| L51 | loss 最终 | `.mean()` | **标量** | batch 维度求平均 |

##### 4.2.2 逐行手算（数值接上 L42-L45 的假设，β=0.1）

```
已知（B=1，所以每个都是单元素 1D tensor）：
chosen_policy = [0.05]     ← policy对好答案的平均分
reject_policy = [-0.2]     ← policy对坏答案的平均分
chosen_ref   = [-0.0333]   ← ref对好答案的平均分
reject_ref   = [-0.15]     ← ref对坏答案的平均分
beta = 0.1
```

---

###### ✅ L47 `pi_logratios = chosen_policy - reject_policy`

| 符号 | 代入数值 | 计算 | 结果 |
|------|----------|------|------|
| chosen_policy | 0.05 | | |
| reject_policy | -0.2 | | |
| 相减（减负=加正） | 0.05 - (-0.2) | = 0.05 + 0.2 | **= 0.25** |

```
pi_logratios = [0.25]   shape=[1]
理解：policy认为"好答案比坏答案的信心高 0.25"
```

---

###### ✅ L48 `ref_logratios = chosen_ref - reject_ref`

| 符号 | 代入数值 | 计算 | 结果 |
|------|----------|------|------|
| chosen_ref | -0.0333 | | |
| reject_ref | -0.15 | | |
| 相减（减负=加正） | -0.0333 - (-0.15) | = -0.0333 + 0.15 | **= 0.1167** |

```
ref_logratios = [0.1167]   shape=[1]
理解：ref（基线学霸）认为"好答案比坏答案的信心高 0.1167"
```

---

###### ✅⭐ L49 `logits = pi_logratios - ref_logratios`

| 符号 | 代入数值 | 计算 | 结果 |
|------|----------|------|------|
| pi_logratios | 0.25 | | |
| ref_logratios | 0.1167 | | |
| 相减 | 0.25 - 0.1167 | | **= +0.1333** |

```
logits = [+0.1333]   shape=[1]  ← 正数！⭐⭐⭐
理解：
  policy 的好坏差 (0.25)  >  ref 的好坏差 (0.1167)
  → 我比 baseline 更能区分好坏！
  → logits > 0，应该被奖励（损失小）✓
```

> 这就是 DPO 的灵魂：**不是"policy 好坏差越大越好"，而是"policy 好坏差 - ref 好坏差 > 0"才奖励**。因为你要学的是"**相对于 SFT 模型**，我在偏好方向进步了多少"，而不是无限把好答案概率推到 1（那样会过拟合）。

---

###### ✅⭐ L50 `loss = -F.logsigmoid(beta * logits)`

分步算：

**Step1：β·logits（强度系数放缩）**
```
β = 0.1
logits = +0.1333
β·logits = 0.1 × 0.1333 = +0.01333
```

**Step2：sigmoid(β·logits)（S型曲线压到 0~1）**
```
σ(x) = 1 / (1 + e^(-x))
σ(+0.01333) = 1 / (1 + e^(-0.01333))
            ≈ 1 / (1 + 0.9868)   （因为 e^0.01333 ≈ 1.0134，e^-0.01333 ≈ 0.9868）
            ≈ 1 / 1.9868
            ≈ 0.5034
```
> 因为 x 很小（0.013），所以 σ 很接近 0.5。如果 β=1 那就是 σ(0.1333)≈0.533，差距会拉开更多。

**Step3：取 log（logsigmoid）**
```
log(0.5034) ≈ -0.6863
（验证：log(0.5) = -0.6931，所以-0.6863比-0.6931略大一点，合理）
```

**Step4：取负号（"越大越好" → "越小越好"损失）**
```
loss_each = -(-0.6863) = +0.6863
```

**对比基线**：如果 logits=0（policy 和 ref 完全一样），损失 = -log(0.5) = +0.6931。
我们现在 = 0.6863 < 0.6931，**确实更小**（更好）✓

---

#### L51 `return loss.mean()`

| 项目 | 说明 |
|------|------|
| **输入 loss shape** | `[B]`（B=1 时就是 [1]，B=4 时是 [4]） |
| **做什么** | batch 维度求平均，得到一个**标量**（单数字） |
| **为什么 mean 不是 sum** | mean 的结果和 batch size 无关。换 batch size 时 learning rate 不用调。sum 会让大 batch 的梯度变大。 |

**手算**：
```
loss（L50 完后） = [0.6863]
.mean() = 0.6863
→ 最终返回标量 0.6863
```

---

## 5. 🔧 动手实验（35-45 行 CPU 可跑，直接粘 Python 里跑）

**目标**：构造一个"policy 比 ref 更会区分好坏"的场景，验证 loss < 0.693（基线）

```python
import torch
import torch.nn.functional as F

# ============================================================
# 复现 train_dpo.py L24-L30 的 logits_to_log_probs
# ============================================================
def logits_to_log_probs(logits, labels):
    log_probs = F.log_softmax(logits, dim=2)                                    # L28
    log_probs_per_token = torch.gather(
        log_probs, dim=2, index=labels.unsqueeze(2)
    ).squeeze(-1)                                                               # L29
    return log_probs_per_token                                                  # L30

# ============================================================
# 复现 train_dpo.py L33-L51 的 dpo_loss
# ============================================================
def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    seq_lengths = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)                # L36
    ref_log_probs = (ref_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()  # L37
    policy_log_probs = (policy_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()  # L38

    batch_size = ref_log_probs.shape[0]                                        # L41
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]                     # L42
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]                     # L43
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]               # L44
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]               # L45

    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs           # L47
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs                # L48
    logits = pi_logratios - ref_logratios                                      # L49
    loss = -F.logsigmoid(beta * logits)                                        # L50
    return loss.mean()                                                         # L51

# ============================================================
# 构造最小输入（batch=2 → B=1 chosen + 1 rejected，2B=2）
# ============================================================
torch.manual_seed(42)
vocab_size, seq_len = 6, 3
ref_logits = torch.randn(2, seq_len, vocab_size)   # shape [2, 3, 6]
policy_logits = ref_logits.clone()                 # 先和 ref 一样

# ------------ 让 policy "更会区分好坏" 的关键构造 ------------
# chosen = 第 0 条样本（index 0）：让 policy 在 chosen_id 位置的 logit 比 ref 大 +1.0
# rejected = 第 1 条样本（index 1）：让 policy 在 rejected 错答案位置的 logit 比 ref 小 -0.5
chosen_id_for_sample0_pos0 = 2   # 第 0 条样本第 0 个 token 的正确 id=2
wrong_id_for_sample1_pos2  = 1   # 第 1 条样本第 2 个 token 的错误 id=1
policy_logits[0, 0, chosen_id_for_sample0_pos0] += 1.0
policy_logits[1, 2, wrong_id_for_sample1_pos2]  -= 0.5

labels = torch.tensor([[2, 0, 4],    # chosen（第0条）: [2,0,4] 三个token的标签
                       [2, 0, 1]])   # rejected（第1条）: [2,0,1] 最后一个写错了
mask = torch.tensor([[1., 1., 1.],   # chosen: 3个都有效
                     [1., 1., 0.]])  # rejected: 最后1个是padding
beta = 0.1

# ============================================================
# 跑全链路
# ============================================================
ref_lp    = logits_to_log_probs(ref_logits,    labels)
policy_lp = logits_to_log_probs(policy_logits, labels)

print("=== L30 输出：每个token的 log_probs（shape [2,3]）===")
print(f"ref    log_probs per token:\n{ref_lp}")
print(f"policy log_probs per token:\n{policy_lp}")

loss_val = dpo_loss(ref_lp, policy_lp, mask, beta)
print(f"\n=== L51 最终 loss = {loss_val:.6f} ===")
print(f"    对比基线：logits=0时 loss=-log(0.5)=0.693147")
print(f"    构造场景应 loss < 0.693 → {loss_val.item() < 0.693147} ✓")

# ============================================================
# 手算对照：把 L47-L49 中间变量打出来（验证你的手算）
# ============================================================
print("\n=== L47-L49 中间变量（和你手算对答案）===")
seq_len = mask.sum(1, keepdim=True).clamp_min(1e-8)
ref_norm    = (ref_lp    * mask).sum(1) / seq_len.squeeze()
policy_norm = (policy_lp * mask).sum(1) / seq_len.squeeze()
print(f"L37 ref    归一化后 = {ref_norm}    （shape {ref_norm.shape}）")
print(f"L38 policy 归一化后 = {policy_norm}")

ch_ref,  re_ref  = ref_norm[:1],    ref_norm[1:]
ch_pol,  re_pol  = policy_norm[:1], policy_norm[1:]
pi  = ch_pol - re_pol   # L47
ref = ch_ref - re_ref   # L48
log = pi - ref          # L49
print(f"\nL47 pi_logratios  (policy好坏差)     = {pi.item():.6f}")
print(f"L48 ref_logratios (ref好坏差)        = {ref.item():.6f}")
print(f"L49 logits        (pi-ref 进步量)    = {log.item():.6f}   ← 正数=比ref更好 ✓")
print(f"L50 -logsigmoid(β·logits) β=0.1      = {-F.logsigmoid(beta * log).item():.6f}")
```

**运行后你应该看到（近似）**：
```
L47 pi_logratios  (policy好坏差)     = 某个正数
L48 ref_logratios (ref好坏差)        = 某个更小的正数
L49 logits        (pi-ref 进步量)    = +正数   ✓
最终 loss < 0.693147   ✓
```

---

## 6. ❓ 检查问题（4道 + 答案）

### Q1：为什么 `gather` 用 `index=labels.unsqueeze(2)`？为什么加 `unsqueeze`？

**答**：
`torch.gather` 的硬性要求是：**input 张量和 index 张量的维度数必须相同**（但每个维度的大小可以不同）。
- `log_probs` 是 **3D** = `[B, S, V]`（3 个维度）
- `labels` 本来是 **2D** = `[B, S]`（只有 2 个维度）
- 如果直接把 2D 的 labels 当 index 传给 3D 的 log_probs，PyTorch 直接报错维度数不匹配。
- `labels.unsqueeze(2)` = 在**第 2 个位置（最后）加 1 个大小为 1 的维度**，从 `[B, S]` 变成 `[B, S, 1]`，现在也是 3D 了 ✓，gather 才跑得动。
- gather 完之后 shape = index 的 shape = `[B, S, 1]`，所以最后再 `.squeeze(-1)` 把那个多余的 1 维挤掉，还原回 `[B, S]`。

> 记忆：**input 是几维，index 就必须是几维**。差几维就 unsqueeze 几次。

---

### Q2：为什么 `seq_lengths` 用 `keepdim=True` 之后，后面又 `.squeeze()` 直接丢？

**答**：
`keepdim=True` 是为了 L37-L38 的**广播除法安全**：
- 如果 keepdim=True：seq_lengths shape = `[2B, 1]`，分子 `(x*mask).sum(1)` shape = `[2B]`。PyTorch 广播规则是从右往左对齐：`[2B]` vs `[2B, 1]` → `[2B, 1]` 会被广播成 `[1, 2B]`？不，广播的对齐方式是**右边先对齐**，`[2B]` 被 PyTorch 视为 shape = `[1, 2B]`？不对，正确广播：标量和 shape `[N]` 都可以和 `[N, 1]` 除。
- L36 用 `keepdim=True` 的核心原因：**避免 `sum(1)` 之后维度变 1D，不小心在后续某个操作中被广播成错误的 shape**。保持 `[2B, 1]` 明确告诉所有人"这是每个样本一个长度值，2D 的"。

**后面为什么 squeeze？**
L42-L45 要切 `[:batch_size // 2]`，而 1D 张量的切片更直观。而且 L47-L49 都是 1D 减 1D，没广播问题了。所以在 L37 用的时候 `.squeeze()` 一次就够了。

> 口诀：**算除法时 keepdim（防广播坑），用完了就 squeeze（切分方便）**。

---

### Q3：β=0 时 dpo_loss 退化成多少？为什么说 β=0 没用？

**答**：
```
β = 0
β · logits = 0
F.logsigmoid(0) = log(σ(0)) = log(1 / (1+e⁰)) = log(1/2) = log(0.5) = -0.693147...
loss = -(-0.693147) = +0.693147
```

**不管 logits 是什么（不管 policy 比 ref 好还是差），loss 永远= 0.693 常数**。常数的梯度 = 0。反向传播时所有参数的 ∂L/∂θ = 0，模型**完全不更新**，白跑。所以 β=0 没用。

---

### Q4：为什么 chosen 和 rejected 分两半用的是 `ref_log_probs[:batch_size // 2]` 不是 `ref_log_probs[:B]`？（B=单 chosen 的数量）

**答**：
因为 `train_dpo.py` L64-L66 在喂进模型之前做了一次拼接：
```python
x    = torch.cat([x_chosen,    x_rejected],    dim=0)   # L64
y    = torch.cat([y_chosen,    y_rejected],    dim=0)   # L65
mask = torch.cat([mask_chosen, mask_rejected], dim=0)   # L66
```

所以进入 `dpo_loss` 函数时，`ref_log_probs.shape[0]` 拿到的 batch_size **实际是 2B**（chosen B 条 + rejected B 条 = 2B 条），而不是原来的 B。

如果你写成 `[:B]`，那 B 是函数外的变量，`dpo_loss` 这个函数里**根本不知道 B 是多少**（函数参数里没传 B）。函数只知道现在 batch 维度的总长度 = `ref_log_probs.shape[0] = 2B`。所以**必须用 `总长度 // 2` 来切**，不管外面传进来的 B 是几，内部都能对半切对。

> 经典坑：你在函数外 `B = 4`，然后拼接后 shape[0] = 8，写 `[:B]` 刚好切对。但下次你改代码把 `dpo_loss` 复用到别的地方，拼接逻辑变了，`[:B]` 就切错了但不报错，训练 silently fail，调 bug 调死你。**永远用 `tensor.shape[0] // 2` 这种**自描述**的写法。

---

## 7. 📝 今日总结

### 7.1 完整链路 ASCII 图（一张图串起所有步骤）

```
     ┌───────────────┐         ┌───────────────┐
     │  policy logits│         │  ref logits   │   ← 两个模型forward出来的 [2B,S,V]
     └───────┬───────┘         └───────┬───────┘
             │ L28 log_softmax(dim=2)  │ L28
             ▼                         ▼
     ┌───────────────┐         ┌───────────────┐
     │ log_softmax   │         │ log_softmax   │   ← 还在 [2B,S,V]
     └───────┬───────┘         └───────┬───────┘
             │ L29 gather(labels)      │ L29
             ▼                         ▼
     ┌───────────────┐         ┌───────────────┐
     │ policy lp/tok │         │ ref lp/tok    │   ← [2B,S] 每个token的log_prob
     └───────┬───────┘         └───────┬───────┘
             │ L38 *mask + ÷seq_len    │ L37
             ▼                         ▼
     ┌───────────────┐         ┌───────────────┐
     │ policy lp(1D) │         │ ref lp(1D)    │   ← [2B] 每个样本的平均
     └───────┬───────┘         └───────┬───────┘
             │ L42-45 半切 前B/后B     │ L42-45
             ▼                         ▼
┌──────────┐ ┌──────────┐   ┌──────────┐ ┌──────────┐
│chosen_pol│ │reject_pol│   │chosen_ref│ │reject_ref│  ← 各 [B]
└────┬─────┘ └────┬─────┘   └────┬─────┘ └────┬─────┘
     │ L47 减     │              │ L48 减     │
     └──────┬─────┘              └──────┬─────┘
            ▼                           ▼
   ┌────────────────┐          ┌────────────────┐
   │ pi_logratios   │          │ ref_logratios  │  ← 各 [B]
   │ (policy好坏差) │          │ (ref好坏差)    │
   └───────┬────────┘          └───────┬────────┘
           │ L49  logits = pi - ref    │
           ▼                           ▼
           ┌────────────────────────────┐
           │   logits（进步量，>0有奖）   │  ← [B]
           └──────────────┬─────────────┘
                          │ L50  -logsigmoid(β·x)
                          ▼
           ┌────────────────────────────┐
           │   loss per sample（越小越好） │  ← [B]
           └──────────────┬─────────────┘
                          │ L51  .mean()
                          ▼
           ┌────────────────────────────┐
           │   ⭐ 最终标量 DPO Loss ⭐     │
           └────────────────────────────┘
```

---

### 7.2 手算数值对照表（每一步 shape + 1个样本的具体数值）

数值就是 L47-L50 手算的那一套，整理成表方便你默写：

| 步骤（行号） | 变量名 | shape | 数值例 |
|-------------|--------|-------|--------|
| L30 policy output | policy_lp per token | `[2,3]` | `[[0.8,-1.2,0.3], [-0.5,0.2,-0.7]]` |
| L30 ref output | ref_lp per token | `[2,3]` | `[[0.7,-1.3,0.2], [-0.4,0.1,-0.6]]` |
| mask L36 输入 | mask | `[2,3]` | `[[1,1,1], [1,1,0]]` |
| L36 seq_lengths | | `[2,1]` | `[[3], [2]]` |
| L38 policy 归一化后 | policy_norm | `[2]` | `[0.05, -0.2]`（举例） |
| L37 ref 归一化后 | ref_norm | `[2]` | `[-0.0333, -0.15]`（举例） |
| L42 chosen_policy | | `[1]` | `[0.05]` |
| L45 reject_policy | | `[1]` | `[-0.2]` |
| **L47 pi_logratios** | chosen_pol - reject_pol | **[1]** | **0.05 - (-0.2) = 0.25** |
| L42 chosen_ref | | `[1]` | `[-0.0333]` |
| L43 reject_ref | | `[1]` | `[-0.15]` |
| **L48 ref_logratios** | chosen_ref - reject_ref | **[1]** | **-0.0333 - (-0.15) = 0.1167** |
| **L49 logits** | pi - ref | **[1]** | **0.25 - 0.1167 = +0.1333** |
| β·logits β=0.1 | | `[1]` | 0.01333 |
| σ(β·logits) | | `[1]` | ≈ 0.5034 |
| log(σ) | | `[1]` | ≈ -0.6863 |
| **L50 -log(σ)** | loss per sample | **[1]** | **≈ 0.6863** |
| **L51 .mean()** | final loss | **标量** | **≈ 0.6863（< 0.693基线 ✓）** |

> 自测：拿张白纸把"数值例"那列盖住，看 shape 和变量名你能不能把数值手算出来。能算对就过关。

---

### 7.3 口诀（14 字串起所有步骤，默写 3 遍就记牢）

> **"先取对数软，再按标签集，归一好分切，差值logsβ"**

拆解对应：
- **先取对数软** = L28 `F.log_softmax(logits, dim=2)`
- **再按标签集** = L29 `gather(..., index=labels)` 按 labels 的门牌号取值
- **归一好分切** = L36-L38 mask 归一化（÷seq_len）+ L42-L45 半切 chosen/rejected
- **差值logsβ** = L47-L49 两次相减（差值）+ L50 `-F.logsigmoid(β·x)` + L51 mean

**恭喜你，DPO 损失公式全链路已打通！下节课我们讲如何把这套 loss 接进 train_epoch 和真正的 DPO 数据集。**
