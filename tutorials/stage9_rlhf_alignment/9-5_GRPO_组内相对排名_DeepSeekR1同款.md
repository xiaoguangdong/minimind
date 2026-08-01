# 第9阶段第5课 GRPO 组内相对排名——8 份作业互评比高低，DeepSeek-R1 同款算法

---

## 1. 🎯 学习目标

完成本课学习后，你应该能：

1. **能手算 GRPO 的核心公式**：组内 advantages = (R_i - mean(R)) / std(R)，不看源码手算 L133-L136 每一步的 shape 和数值
2. **能一句话解释 GRPO 为什么不需要 Critic 模型**：PPO 配个"家庭辅导老师"（Critic）逐句点评，费钱；GRPO 用"组内排名"代替 Critic 做减基线，少一个模型=省 1/3 显存
3. **能说出 GRPO 为什么是 3 模型结构**：policy（训练中，AdamW 更新）+ ref_model（冻结，KL 锚点，防止走歪）+ reward_model（冻结，AutoModel 打分）——DPO 是 2 模型（没有 RM），PPO 是 4 模型（多了 Critic），GRPO 折中取 3 个

---

## 2. 🍎 生活比喻：班级 8 人小组考试

### 核心比喻（拍大腿级）

想象一个**高三小班，8 个人一组**，老师出了一道数学大题让大家做：

| 角色 | 对应 GRPO | 做什么 |
|------|----------|--------|
| 👩‍🏫 **老师** | `reward_model`（L262） | 给 8 份作业各自打一个分（0~3 分） |
| 📝 **8 个学生** | `num_generations=8`（L216） | 同一道题（同一个 prompt），各自写一份答案（生成 8 条 response） |
| 📊 **排名榜** | `advantages = (R - mean) / std`（L136） | **不看绝对分数，看相对排名**——高于小组平均分的人奖励「+」，低于平均分的人惩罚「-」 |

**GRPO 最妙的地方**：假设这道题特别难，全班 8 个人都做得不好，最高分才 0.5 分（绝对分数都很低）。但 GRPO 不管——它会把 0.5 分那个学生算成「好学生」给他正 advantage，把 0.1 分那个算成「差学生」给他负 advantage。**只要你在小组里是相对好的，就奖励；相对差的，就惩罚。**

这就解释了为什么组内标准化能消除「题目难度差异」——简单题全班 2.5~3.0 分，难题全班 0~0.5 分，但各自组内排名后，两道题的 advantages 都围绕 0 上下波动，不会因为简单题全体分高就全体拿正 advantage。

---

### 和 PPO 的对比：家教 VS 小组排名

| 算法 | 额外模型 | 比喻 | 显存成本 | 稳定性 |
|------|---------|------|---------|--------|
| **PPO** | 多一个 **Critic（价值网络）** | 给每个学生配**一对一家庭辅导老师**，逐字逐句点评「这句话写得好 +0.3，那句话不好 -0.5」 | 4 个模型（Actor/Critic/RM/ref）→ 贵 | Critic 和 Actor 要一起训，容易崩 |
| **GRPO** | ❌ **没有 Critic** | 8 人小组**自己排名次**，超过平均就奖、低于平均就罚，不需要家教点评 | 3 个模型（policy/RM/ref）→ 省 1/4 | 少一个模型训练，超参少、稳定多了 |

> 🌰 DeepSeek-R1 就是用的 GRPO + num_generations=8。人家 671B 参数的模型都不敢训 Critic（训 4 个 671B？疯了），就靠「8 人小组排名」这招跑通了万亿级 RLHF。

---

### num_generations 直觉：一个人没法排名

| num_generations | 效果 | 为什么 |
|-----------------|------|--------|
| 1 | ❌ **完全学不动** | mean=自己，rewards - mean = 0 → advantages=0 → policy_loss=0 → 梯度全 0，白训 |
| 2 | ⚠️ 勉强能跑 | 只有两个人比，方差极大（赢的那个永远 +1，输的那个永远 -1，样本太少了） |
| 4 | ✅ 最低可用 | 4 个人排名，统计开始有点意义了 |
| **8** | 🌟 **推荐值**（DeepSeek-R1 同款） | 8 个人排名，分布比较平滑，group mean/std 比较靠谱 |
| 16 | 💸 更贵但更好 | 16 人排名更准，但生 16 条的时间是 8 条的 2 倍，性价比开始下降 |

---

## 3. 📐 原理：GRPO 算法 5 步核心

### 5 步流程（一行一个 shape）

假设 `B=2`（batch 里 2 道题），`num_generations=8`（每道题 8 份答案）：

| 步骤 | 操作 | 输出 shape | 源码位置 |
|------|------|-----------|---------|
| ① | 同一 prompt 采样 N=8 份 response，B 道题共 **B×8 条** | `completion_ids: [16, R]` | L104-L109 generate |
| ② | 每条用 Reward Model 打分 → rewards | `rewards: [16]`（16 个标量） | L131 calculate_rewards |
| ③ | **组内白化**（本课核心）：先 view 回 `[B, 8]`，每行减掉自己的 mean，除自己的 std | `advantages: [16]` | L133-L136 |
| ④ | **全局再白化一次**：整个 batch 的 advantages 再做一次 (x - mean) / std，跨组稳定训练 | `advantages: [16]` | L137 |
| ⑤ | policy_loss = - E[ per_token_logps × advantages + β · KL(ref‖policy) ]，按有效 token 平均 | `loss: scalar` | L144-L148 |

---

### 为什么一定要在 group 内做标准化？

这是 GRPO 论文的灵魂。假设有两道题：

| 题目 | 8 份答案的 reward | 组内 mean |
|------|------------------|----------|
| 🌟 **简单题**（1+1=?） | `[3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.5, 2.4]` | ~2.675 |
| 😭 **难题**（黎曼猜想证明） | `[0.5, 0.4, 0.4, 0.3, 0.2, 0.2, 0.1, 0.0]` | ~0.2625 |

**如果不做组内标准化（直接把 rewards 当 advantages）**：
- 简单题的 3.0 分学生 advantage=+3.0，难题的 0.5 分学生 advantage=+0.5
- 梯度信号会被简单题完全主导——模型只会学会"把简单题写得更好"，难题直接放弃

**做了组内标准化（(r - group_mean) / group_std）**：
- 简单题第一名 3.0 → (3.0-2.675)/0.22 ≈ **+1.47**
- 难题第一名 0.5 → (0.5-0.2625)/0.18 ≈ **+1.32**
- 两个第一名拿到的 advantage 差不多大！模型会同时学会"简单题做得更极致 + 难题也别放弃"

这就是**消除 prompt 难度差异带来的 reward 分布 shift**。

---

### KL 项（L144-L146 per_token_kl）：和 DPO 的 ref 一模一样

L144-L145 的代码：
```python
kl_div = ref_per_token_logps - per_token_logps
per_token_kl = torch.exp(kl_div) - kl_div - 1
```

这是离散 KL 散度的「反向 KL KL(π_ref ‖ π_policy)」的逐 token 形式。作用和 DPO 的 ref_model **完全相同**：

> policy 你可以学 reward，但**不许离 SFT 太远**。每偏离 ref 一个 token，就加 beta=0.02 的惩罚。beta 越大越保守（不敢偏离 SFT），越小越放飞。

**为什么 GRPO 的 beta=0.02 比 DPO 的 beta=0.1 小？**
- DPO 是离线训练（pair 标注是固定的，policy 再放飞也飞不出 pair 的范围）
- GRPO 是**在线生成**（policy 每一步自己瞎编 response，如果 beta 太大会直接放飞自我输出乱码）
- 所以 GRPO 反而需要更小的 beta？不——等一下：GRPO 的 beta 是**每个 token 额外加惩罚**，DPO 的 beta 是**在 log ratio 上乘系数**，两者量纲不同。经验值：GRPO beta=0.01~0.05，DPO beta=0.05~0.2。

---

## 4. 💻 源码逐行精解（精确行号 + 每行 shape）

### 【块1 主流程 5 号步骤 L251-L274：GRPO 三模型结构】

L251-L274 是 `if __name__ == "__main__"` 里的「步骤 5：初始化模型和数据」，这 24 行定义了 GRPO 的三个模型：

```python
# ========== 5. 初始化模型和数据 ==========
base_weight = "reason" if args.reasoning == 1 else "full_sft"

# L254：模型① policy（训！AdamW 更新它）
model, tokenizer = init_model(lm_config, base_weight, device=args.device)
if args.use_compile == 1:
    model = torch.compile(model)
    Logger('torch.compile enabled')

# L259-L260：模型② ref_model（冻结！KL 锚点，和 DPO 的 ref 100% 一样）
ref_model, _ = init_model(lm_config, base_weight, device=args.device)
ref_model = ref_model.eval().requires_grad_(False)   # eval 模式 + 不许要梯度，双重冻结

# L262-L266：模型③ reward_model（冻结！打分用的 AutoModel）
reward_model = AutoModel.from_pretrained(
    args.reward_model_path, torch_dtype=torch.float16, trust_remote_code=True
)
reward_model = reward_model.to(args.device).eval().requires_grad_(False)
reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_path, trust_remote_code=True)

# L268-L274：数据 + 优化器 + scheduler
train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)  # ← 只优化 policy！
loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
iters = len(loader_for_count)
total_optimizer_steps = (iters // args.accumulation_steps) * args.epochs
scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)
```

**三模型对比表：**

| 模型 | 源码位置 | 初始化权重 | 是否训练 | 优化器管不管它 | 作用 |
|------|---------|-----------|---------|--------------|------|
| policy（演员） | L254 | reason / full_sft | ✅ 训 | ✅ AdamW 管 | 学 reward，生成更好的答案 |
| ref_model（SFT 锚点） | L259-L260 | reason / full_sft（和 policy 初始完全相同！） | ❌ 冻结 eval + nograd | ❌ 不管 | KL 惩罚的参考，防止 policy 学 reward 学歪了 |
| reward_model（打分老师） | L262-L266 | 外部 Reward 模型（InternLM2-1.8B-Reward） | ❌ 冻结 eval + nograd | ❌ 不管 | 给每个生成的答案打一个 reward 分数 |

---

#### 主流程里的关键超参（一行一行看）

| 行号 | 代码 | 值 | 为什么这么取 |
|------|------|----|------------|
| L202 | `--learning_rate` | **8e-8** | 比 DPO 的 4e-8 **大 2 倍**。为什么？GRPO 是在线 RL，reward 信号噪声比 DPO 的 pair 标注大得多（DPO 是人标注的确定对，GRPO 是 RM 打分有误差 + 采样随机性），噪声大需要 lr 大一点才学得动。但也不能太大，否则放飞。 |
| L216 | `--num_generations` | **8** | DeepSeek-R1 同款。1 个人没法排名（advantages=0），4 个人方差大，8 个人性价比最高（生成 8 条的时间 + 显存都可接受）。 |
| L217 | `--beta` | **0.02** | KL 惩罚系数。GRPO 是在线生成，beta 太小会放飞（输出乱码/胡话），太大就学不动 reward。0.02 是比较稳的经验值。 |

---

### 【块2 calculate_rewards L27-L92：三个奖励项加起来】

这是奖励函数，把「格式奖励 + RM 打分 + answer 内容二次打分」三项加起来。返回 shape `[B*num_gen]` 的一维张量。

```python
def calculate_rewards(prompts, responses, reward_model, reward_tokenizer):
    """整合所有奖励函数计算总奖励"""
    def reasoning_model_reward(rewards):
        # --- 格式检查第 1 部分：整体格式正则匹配（L29-L41） ---
        pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
        pattern2 = r"^<think>\n.*?\n</think>\n\n<answer>\n.*?\n</answer>$"
        matches_pattern = [re.match(pattern, response, re.S) for response in responses]
        matches_pattern2 = [re.match(pattern2, response, re.S) for response in responses]
        format_rewards = []
        for match_pattern, match_pattern2 in zip(matches_pattern, matches_pattern2):
            if match_pattern or match_pattern2:
                format_rewards.append(0.5)      # 整体格式对了 +0.5
            else:
                format_rewards.append(0.0)
        rewards += torch.tensor(format_rewards, device=args.device)

        # --- 格式检查第 2 部分：四个标记各算 0.25（L43-L52） ---
        def mark_num(text):
            reward = 0
            if text.count("<think>") == 1: reward += 0.25
            if text.count("</think>") == 1: reward += 0.25
            if text.count("<answer>") == 1: reward += 0.25
            if text.count("</answer>") == 1: reward += 0.25
            return reward
        mark_rewards = [mark_num(response) for response in responses]
        rewards += torch.tensor(mark_rewards, device=args.device)
        return rewards

    # L55：⭐ 奖励总和 0 初始化！shape [len(responses)] = [B*num_gen]
    rewards = torch.zeros(len(responses), device=args.device)

    # L56-L57：第①项奖励 = 格式奖励（总共 +1.5 封顶）
    if args.reasoning == 1:
        rewards = reasoning_model_reward(rewards)

    # L59-L90：第②+③项奖励 = Reward Model 打分（clamp [-3, 3]）
    with torch.no_grad():
        reward_model_scores = []
        batch_size = len(prompts)
        scale = 3.0   # L62：经验值，reward 绝对值超过 3 的都 clamp 掉，防止异常打分主导梯度

        for i in range(batch_size):
            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                prompt = prompts[i]
                # L70-L75：把 prompt 的 system/user/assistant 解析成 messages 格式
                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [{"role": role, "content": content.strip()} for role, content in matches]
                tmp_chat = messages + [{"role": "assistant", "content": response}]
                score = reward_model.get_score(reward_tokenizer, tmp_chat)
                score = max(min(score, scale), -scale)   # L76：⭐ clamp [-3, 3]

                # L78-L85：第③项 = reasoning 模式下，<answer> 标签里的内容再单独打一次分
                if args.reasoning == 1:
                    answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
                    if answer_match:
                        answer_content = answer_match.group(1).strip()
                        tmp_chat = messages + [{"role": "assistant", "content": answer_content}]
                        answer_score = reward_model.get_score(reward_tokenizer, tmp_chat)
                        answer_score = max(min(answer_score, scale), -scale)
                        # L85：⭐ 加权！整体格式分 × 0.4 + 答案内容分 × 0.6
                        # 直觉：<think> 里写得再好看，最后 <answer> 答案不对也没用
                        score = score * 0.4 + answer_score * 0.6

                reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores   # L90：三项加完了

    return rewards   # shape [B*num_gen]，每个元素范围大约 [-3, 4.5]（-3~3 RM + 0~1.5 格式）
```

---

### 【块3 grpo_train_epoch 核心 L95-L194 ⭐⭐⭐ 本课重点】

这是 GRPO 的心脏。每一步都写清楚 shape 流转，假设 `B=2, num_gen=8, R=response_len=100`：

---

#### L104-L109：生成 8 倍 response（shape 从 [B, P] → [B×8, P+R]）

```python
# L96-L102：取 batch，tokenize prompts → prompt_inputs shape [B=2, P]
prompts = batch['prompt']  # list[str], length B=2
prompt_inputs = tokenizer(prompts, return_tensors="pt", padding=True, ...).to(args.device)

# L104-L109：⭐ generate！关键参数 num_return_sequences=8
with torch.no_grad():
    model_for_gen = model.module if isinstance(model, DistributedDataParallel) else model
    outputs = model_for_gen.generate(
        **prompt_inputs, max_new_tokens=args.max_gen_len, do_sample=True, temperature=0.8,
        num_return_sequences=args.num_generations, ...)
# outputs shape: [B*num_gen=16, P+R]
# 解释：原来的 prompt_inputs 是 [2, P]，num_return_sequences=8 之后
# 每道题复制 8 份各自独立采样生成，所以 batch 维度从 2 → 2×8=16
# 每一行是 [prompt token | response token] 拼接

completion_ids = outputs[:, prompt_inputs["input_ids"].size(1):]  # L111: [16, R]，只取 response 部分
```

**shape 流转第 1 步**：`prompt_inputs [2, P]` → `outputs [16, P+R]` → `completion_ids [16, R]`

---

#### L113-L128：两次 forward 拿 per_token_logps（policy 录图，ref 冻结）

```python
# L113-L120：工具函数 get_per_token_logps（和 SPO/PPO 100% 一样）
def get_per_token_logps(mdl, input_ids, n_keep):
    input_ids = input_ids.detach().clone() if input_ids.is_inference() else input_ids
    logits = mdl(input_ids, logits_to_keep=n_keep + 1).logits[:, :-1, :]  # [B, T-1, V]
    per_token_logps = []
    for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
        ids_row = ids_row.detach().clone() if ids_row.is_inference() else ids_row
        # gather：从 V 维 log_softmax 结果中取出「实际生成的那个 token」的 log_prob
        per_token_logps.append(torch.gather(logits_row.log_softmax(dim=-1), 1, ids_row.unsqueeze(1)).squeeze(1))
    return torch.stack(per_token_logps)  # [B, n_keep] = [16, R]

# L122-L125：policy forward，录计算图（要反向！）
with autocast_ctx:
    per_token_logps = get_per_token_logps(model, outputs, completion_ids.size(1))
    # ↑↑ shape: [16, R]，每个值是「policy 生成这个 token 的 log 概率」，带 grad_fn！
    res = model(outputs) if lm_config.use_moe else None
    aux_loss = res.aux_loss if res is not None else torch.tensor(0.0, device=args.device)

# L127-L128：ref forward，no_grad 冻结！
with torch.no_grad():
    ref_per_token_logps = get_per_token_logps(ref_model, outputs, completion_ids.size(1))
    # ↑↑ shape: [16, R]，和上面数值一样（训练初期），但没有 grad_fn！
```

---

#### L131-L137：⭐⭐⭐ GRPO advantages 计算（shape 流转 + 手算数值！）

这是本课最核心的 7 行。我们用一个**真实数值例子**跟着跑一遍：

> 🧮 设定：B=2（两道题），num_gen=4（每道题 4 份答案，方便手算，不是 8 了）
> - 题1（简单）rewards = `[3.0, 2.8, 2.5, 1.0]`
> - 题2（困难）rewards = `[0.5, 0.4, 0.2, 0.1]`
> - 拼 flat 的 rewards = `[3.0, 2.8, 2.5, 1.0, 0.5, 0.4, 0.2, 0.1]` shape=`[8]`

**每一行 shape 流转表（6 行，必须背下来）：**

| 行号 | 代码 | 操作 | shape 变化 | 本例数值 |
|------|------|------|-----------|---------|
| L131 | `rewards = calculate_rewards(...)` | RM + 格式打总分 | `[B*num_gen] = [8]` | `[3.0, 2.8, 2.5, 1.0, 0.5, 0.4, 0.2, 0.1]` |
| **L133** | `grouped_rewards = rewards.view(-1, args.num_generations)` | **拉回 2D，每行一道题** | `[8] → [B=2, num_gen=4]` | `[[3.0,2.8,2.5,1.0], [0.5,0.4,0.2,0.1]]` |
| **L134** | `mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)` | 每行求均值 → 再展开回 flat | `[2,4] → mean [2] → repeat [8]` | 题1均值=2.325，题2均值=0.3 → `[2.325,2.325,2.325,2.325, 0.3,0.3,0.3,0.3]` |
| **L135** | `std_r = grouped_rewards.std(dim=1).repeat_interleave(args.num_generations)` | 每行求标准差 → 再展开回 flat | `[2,4] → std [2] → repeat [8]` | 题1std≈0.921，题2std≈0.178 → `[0.921,0.921,0.921,0.921, 0.178,0.178,0.178,0.178]` |
| **L136** | `advantages = torch.clamp((rewards - mean_r) / (std_r + 1e-4), -10, 10)` | **⭐ 组内白化！减组均值除组标准差** | `[8]`（逐元素） | 题1：`[+0.733, +0.516, +0.190, -1.438]`<br>题2：`[+1.124, +0.562, -0.562, -1.124]` |
| **L137** | `advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)` | 全局再标准化一次，跨 batch 稳定 | `[8]`（整个 batch 的 mean/std） | 这 8 个的 mean≈-0.1，std≈0.95 → 缩放完还是围绕 0 波动，数值和上面差不多 |

**读表要点（3 条）：**

1. **L133 view(-1, 4) 是灵魂前提**：必须把 16 个 flat 的 reward 拉回 `[B, 8]`，让每一行是「同一道题的 8 个答案」，才能做「组内排名」。如果不 view，直接全局 mean/std，那题1 全体 reward 高会被当成「全体好学生」，难题的 reward 低会被当成「全体差学生」——完全错！

2. **L134-L135 的 repeat_interleave 是为了广播**：mean 和 std 算出来是 `[B]`（每行一个标量），要变回 `[B*8]` 才能和 rewards 逐元素相减。`repeat_interleave(8)` 的意思是「每个元素重复 8 次，依次展开」——`[m1, m2]` → `[m1,m1,...m1(8次), m2,m2,...m2(8次)]`，正好和 rewards 的排列顺序一致。

3. **L136 和 L137 两次标准化的区别**：
   - L136：**组内**标准化 → 消除「同一 batch 里不同题目的难度差异」（简单题/难题各自排名）
   - L137：**全局**标准化 → 消除「不同 batch 之间 reward 尺度的漂移」（比如某一批数据整体 reward 偏高，另一批偏低，训练更稳定）

---

#### L139-L142：completion_mask（EOS 之后不算分，和 SPO/DPO 完全一样）

```python
is_eos = completion_ids == tokenizer.eos_token_id  # L139: [16, R] bool
eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=args.device)  # L140: [16]
eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]  # L141: 找到每条第一次出现 EOS 的位置
completion_mask = (torch.arange(R, device=args.device).expand(16, -1) <= eos_idx.unsqueeze(1)).int()
# completion_mask shape: [16, R]，每行是 [1,1,...,1,0,0,...,0]
# EOS 位置之前是 1（算 loss），EOS 位置及之后是 0（pad 部分不算 loss）
```

---

#### L144-L156：policy_loss 计算 + backward + optimizer

```python
# L144-L145：逐 token KL（ref→policy 的反向 KL）
kl_div = ref_per_token_logps - per_token_logps
per_token_kl = torch.exp(kl_div) - kl_div - 1  # [16, R]，KL(p‖q) 形式，policy 离 ref 越远值越大

# L146：⭐ policy_loss 核心公式
per_token_loss = -(torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1) - args.beta * per_token_kl)
#               ↑ 负号因为我们要「最大化 reward」，PyTorch 是最小化 loss ↑
#               |                                                          |
#               +---- 第一项：REINFORCE 项：高 advantage 的 token 增大概率 ----+---- 第二项：KL 惩罚：离 ref 太远就扣分 ----+
#
# shape: [16, R]

# L147：按有效 token 数平均每条序列的 loss → 再 batch 平均
policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
#            ↑ 每条：sum(per_token_loss * 1_or_0) / num_valid_tokens → 每条一个标量 [16]
#            然后 .mean() 对 16 条平均 → scalar

# L148-L156：加 aux_loss + backward + clip_grad + step
loss = (policy_loss + aux_loss) / args.accumulation_steps
loss.backward()
if (step + 1) % args.accumulation_steps == 0:
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()   # 只更新 policy！ref 和 RM 都冻结
    scheduler.step()
    optimizer.zero_grad()
```

---

**⚠️ L146 的小彩蛋**：`torch.exp(per_token_logps - per_token_logps.detach())` 这一项难道不是恒等于 1？

**对！就是恒等于 1。** 数学上：exp(x - x.detach()) = exp(0) = 1（x 和 x.detach() 数值完全一样）。那为什么不直接写 `1 * advantages`？

代码作者这么写的原因：**和 PPO 的 ratio 形式统一，代码好看。** PPO 的 ratio 是 `exp(logp_new - logp_old)` 做 clamp 裁剪；GRPO 没有 old_policy（不做 PPO 的 clip），所以直接用自己减自己 detach 当 ratio=1。你把这一项换成 `1.0` 数值上完全等价，训练结果一模一样。不信你动手改改试试 👀。

---

## 5. 🔧 动手实验（35-45 行 CPU 可跑）

这实验**不需要 GPU**，只要有 torch。目标：手算 + 代码验证 L133-L137 这 5 行的 GRPO advantages，特别是「组内白化消除难度差异」的效果。

```python
import torch

# ============================================================
# 实验 1：B=1, num_gen=8，单个小组 8 人分数，手算 + 代码对比
# ============================================================
print("=" * 60)
print("实验 1：B=1, num_gen=8，单个小组")
print("=" * 60)

# 一个小组 8 人的 rewards（随便编的，对应 L131 输出）
rewards = torch.tensor([2.1, 1.8, 2.5, 1.2, 0.8, 1.5, 2.9, 2.3])  # shape [8]
num_gen = 8

# ---- 手算部分（你拿计算器算！） ----
# 8 个数求和：2.1+1.8+2.5+1.2+0.8+1.5+2.9+2.3 = 15.1
mean_hand = 15.1 / 8
print(f"手算 mean = {mean_hand:.6f}")  # 1.8875

# 方差 = Σ(xi-mean)² / (n-1)，注意 torch.std 默认 ddof=1（样本标准差）
diffs = [r - mean_hand for r in [2.1, 1.8, 2.5, 1.2, 0.8, 1.5, 2.9, 2.3]]
var_hand = sum(d**2 for d in diffs) / (8 - 1)
std_hand = var_hand ** 0.5
print(f"手算 std  = {std_hand:.6f}")  # ≈ 0.676

# 好学生 2.5：(2.5 - 1.8875) / 0.676 ≈ +0.906
# 差学生 0.8：(0.8 - 1.8875) / 0.676 ≈ -1.609
print(f"手算：好学生(2.5) advantage ≈ {(2.5 - mean_hand)/std_hand:.4f}")
print(f"手算：差学生(0.8) advantage ≈ {(0.8 - mean_hand)/std_hand:.4f}")
print()

# ---- 代码部分（完全对应 train_grpo.py L133-L137） ----
grouped_rewards = rewards.view(-1, num_gen)                  # L133: [8] → [1, 8]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(num_gen)  # L134: [1] → [8]
std_r = grouped_rewards.std(dim=1).repeat_interleave(num_gen)    # L135: [1] → [8]
advantages = torch.clamp((rewards - mean_r) / (std_r + 1e-4), -10, 10)  # L136: 组内白化
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # L137: 全局白化

print(f"L133: grouped_rewards shape {tuple(grouped_rewards.shape)} = \n{grouped_rewards}")
print(f"L134: mean_r = {mean_r}  （和手算 {mean_hand:.6f} 对得上吗？{'✅' if abs(mean_r[0].item()-mean_hand) < 1e-4 else '❌'}）")
print(f"L135: std_r  = {std_r}  （和手算 {std_hand:.6f} 对得上吗？{'✅' if abs(std_r[0].item()-std_hand) < 1e-3 else '❌'}）")
print(f"L136: 组内 advantages （好学生 2.5 位置下标 2） = {advantages[2].item():.4f}")
print(f"L136: 组内 advantages （差学生 0.8 位置下标 4） = {advantages[4].item():.4f}")
print(f"L137: 全局标准化后因为只有 1 组，数值几乎不变（验证：mean={advantages.mean().item():.6f} ≈ 0，std={advantages.std().item():.6f} ≈ 1）")
print()

# ============================================================
# 实验 2：B=2, num_gen=4，两道题难度不同，验证「难度消除」效果
# ============================================================
print("=" * 60)
print("实验 2：B=2, num_gen=4，难题+简单题对比")
print("=" * 60)

# 题1（简单）：reward 都高 [2.5~3.0]
# 题2（困难）：reward 都低 [0.0~0.5]
rewards_easy = torch.tensor([3.0, 2.9, 2.7, 2.5])   # 简单题 4 人
rewards_hard = torch.tensor([0.5, 0.3, 0.2, 0.0])   # 难题 4 人
rewards = torch.cat([rewards_easy, rewards_hard])    # shape [8]，对应 B=2 num_gen=4
num_gen = 4

print(f"flat rewards shape {tuple(rewards.shape)} = {rewards.tolist()}")
print(f"  简单题 4 人：{rewards_easy.tolist()}  （绝对分都高）")
print(f"  难题 4 人  ：{rewards_hard.tolist()}  （绝对分都低）")
print()

# ---- 按源码 L133-L137 计算 ----
grouped_rewards = rewards.view(-1, num_gen)  # [8] → [2, 4]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(num_gen)
std_r = grouped_rewards.std(dim=1).repeat_interleave(num_gen)
advantages = torch.clamp((rewards - mean_r) / (std_r + 1e-4), -10, 10)
# 注意：这里先不做 L137 全局标准化，方便对比组内效果
advantages_group_only = advantages.clone()
# 再做 L137
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

print(f"L133: grouped_rewards shape {tuple(grouped_rewards.shape)} =")
print(grouped_rewards)
print()
print(f"【关键对比】组内第一名（两道题各自最好的那个学生）：")
print(f"  简单题第一名 reward=3.0，组内 advantage = {advantages_group_only[0].item():.4f}")
print(f"  难题第一名  reward=0.5，组内 advantage = {advantages_group_only[4].item():.4f}")
print()
print(f"【关键对比】组内最后一名（两道题各自最差的）：")
print(f"  简单题最后一名 reward=2.5，组内 advantage = {advantages_group_only[3].item():.4f}")
print(f"  难题最后一名  reward=0.0，组内 advantage = {advantages_group_only[7].item():.4f}")
print()
print("✅ 观察结论：")
print("   虽然简单题绝对分都 >> 难题，但组内白化之后：")
print("   · 两道题的 第一名 advantage 都在 +1.0~+1.5 左右（差不多大）")
print("   · 两道题的 最后一名 advantage 都在 -1.0~-1.8 左右（差不多大）")
print("   这就是组内标准化「消除题目难度差异」的核心！")
print()
print(f"L137 全局标准化后：mean={advantages.mean().item():.6f}, std={advantages.std().item():.6f}")
print(f"  简单题第1：{advantages[0].item():.4f}，难题第1：{advantages[4].item():.4f}")
print(f"  简单题倒1：{advantages[3].item():.4f}，难题倒1：{advantages[7].item():.4f}")
print("  跨组标准化后数值更稳定，方便不同 batch 之间的学习率一致。")
```

**运行预期输出（关键片段）：**
```
实验 1：...
手算 mean = 1.887500
手算 std  = 0.675865
L136: 好学生(2.5) advantage ≈ +0.906
L136: 差学生(0.8) advantage ≈ -1.609

实验 2：...
【关键对比】组内第一名：
  简单题第一名 advantage = +1.2xx
  难题第一名  advantage = +1.3xx   ← 差不多大！✅
【关键对比】组内最后一名：
  简单题最后一名 advantage = -1.0xx
  难题最后一名  advantage = -1.4xx   ← 差不多大！✅
✅ 观察结论：组内标准化消除了难度差异。
```

> 🧠 思考题：如果实验 2 **不做组内标准化**，直接把 rewards 当 advantages 会怎样？
> → 简单题第一名 advantage=+3.0，难题第一名 advantage=+0.5。梯度会被简单题占满，难题那题学得再好也只有 1/6 的梯度信号，模型直接放弃难题。这就是 GRPO 论文要解决的核心问题。

---

## 6. ❓ 检查问题（4 道 + 答案）

---

### Q1：为什么 GRPO 不需要 Critic 模型？PPO 要 Critic 干什么？

**答：**

| 问题 | PPO | GRPO |
|------|-----|------|
| **Policy Gradient 的固有问题** | PG 原始形式 `∇J = E[∇logπ · R]` 方差大，训练不稳定 | 问题一样，都要想办法减方差 |
| **减方差的手段** | **Critic = 价值函数 V(s) 做基线**：把 R 换成 `A = R - V(s)`，V(s) 是"当前状态下的期望价值"，减去之后期望不变、方差小很多 | **组内 mean 做基线**：把 R 换成 `A = (R - group_mean) / group_std`，group_mean 就是"当前 prompt 下 N 次采样的平均 reward"——**等价于做了一次减基线！** |
| **代价** | 多训一个 Critic 网络（≈ actor 大小）：显存 +1/3、训练不稳定（Actor/Critic 容易不同步崩） | ❌ 不需要额外模型！只要 N≥4，组内 mean/std 就是很稳的基线估计。DeepSeek-R1 671B 参数训不起 Critic，就靠这招。 |

**数学上的对应关系**（一句话）：
> Critic 做的是「V(s) 基线减」= `A = R - V(s)`
> GRPO 做的是「group mean 基线减」= `A = R - E[R | same prompt, N samples]`

两者都是**减基线（baseline subtraction）**的 Policy Gradient 方差缩减技术，只是基线估计方法不同。GRPO 的基线是「同 prompt 多采样的经验均值」，PPO 的基线是「Critic 网络学出来的 V(s)」。

---

### Q2：num_generations=1 行不行？为什么？

**答：完全不行，梯度全 0 白训。**

我们用 L133-L136 的公式直接推：

```
num_generations=1，所以：
  L133: grouped_rewards = rewards.view(-1, 1)  → 每行 1 个元素
  L134: mean_r = grouped_rewards.mean(dim=1) = rewards 自己！
  L135: std_r = grouped_rewards.std(dim=1) = 0（一行 1 个元素的样本标准差是 0，ddof=1 时分母=0）
  L136: advantages = clamp((rewards - mean_r) / (std + 1e-4), -10, 10)
                   = clamp(0 / (0 + 1e-4), ...)
                   = 0！
  L147: policy_loss = -E[ per_token_logps * 0 - beta * KL ]
                     （第一项 0，只剩 KL 惩罚）
  → 模型只会学到「和 ref_model 一模一样」，完全不学 reward，白跑。
```

**结论**：num_generations 至少 4，推荐 8。

---

### Q3：GRPO 和 SPO 的区别？（L133-L136 vs SPO L169-L177）

**答：SPO 和 GRPO 都是「用基线减方差的 REINFORCE」，不需要 Critic。区别在于**基线是怎么来的**：

| 算法 | 基线（baseline）是怎么来的 | 比喻 | 和谁比 |
|------|-------------------------|------|--------|
| **GRPO** | **同一批 N=8 个同学的相对排名**（group mean） | 班级小组排名：和今天考试的 8 个同学比 | 自己 ↔ 同一批的其他人 |
| **SPO** | **自己历史积累的 Beta 分布 α/β 参数**（Bayesian 均值 α/(α+β)） | 和自己的历史平均分比：这次考试超过你过去 100 次考试的平均分就奖 | 自己 ↔ 过去的自己 |

**源码对应行号对比（同一位置的逻辑）：**

| | GRPO train_grpo.py | SPO train_spo.py |
|-|-------------------|------------------|
| baseline | L134 `grouped_rewards.mean(dim=1)` 组内均值 | SPO L173 `alpha / (alpha + beta)` 历史 Beta 均值 |
| 标准差 | L135 `grouped_rewards.std(dim=1)` 组内 std | SPO L174 用 Beta 分布的解析方差 |
| advantages 公式 | L136 `(R - group_mean) / (group_std + eps)` | SPO L176 `(R - beta_mean) / (beta_std + eps)` |

**一句话总结**：SPO 「自己和过去比」，GRPO「自己和同学比」。两者效果接近，但 GRPO 不需要维护 α/β 历史统计，代码更简单，适合大规模分布式（DeepSeek-R1 这种）。

---

### Q4：L146 里的 `torch.exp(per_token_logps - per_token_logps.detach())` 难道不是恒等于 1？为什么不直接写 `1`？

**答：数学上恒等于 1，数值上完全等价。**

证明：设 `x = per_token_logps`，则 `x.detach()` 和 `x` **数值完全相同**（只是 detach 切断了梯度链）。所以：

```
exp(x - x.detach()) = exp(0) = 1   ← 恒等式
```

**那为什么代码作者要多写这么一坨？答案：为了和 PPO 的代码形式统一。**

PPO 的 ratio 项是这样的（回忆 PPO 公式）：
```python
# PPO 的 ratio（old_logp 是上一轮的 policy 记下来的，和现在的 policy 不一样）
ratio = torch.exp(current_logp - old_logp)          # 一般不是 1！要 clamp 到 [0.8, 1.2]
per_token_loss = -torch.clamp(ratio, 0.8, 1.2) * Adv
```

GRPO 没有「上一轮的 old_policy」（不做 Importance Sampling Ratio 裁剪），是纯 REINFORCE 版本。但为了**代码形式上和 PPO 对齐**（方便从 PPO 改到 GRPO 的人一眼看懂），作者故意写成：
```python
# 表面像 PPO ratio，实际恒等于 1
torch.exp(per_token_logps - per_token_logps.detach())
```

**实验**：你把 L146 的 `torch.exp(per_token_logps - per_token_logps.detach())` 直接改成 `1.0`，训练结果完全一样，loss 曲线也一样。大胆改 😎。

---

## 7. 📝 今日总结

### ASCII GRPO 6 步全流程图（含 shape）

假设 B=2, num_gen=8：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  GRPO 单步训练 6 步全流程（train_grpo.py L95-L156）          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ① Prompt [B=2]        ② generate (L104-109) num_return_sequences=8        │
│  两道中文题目    ───▶  ┌──────────────────────────┐                         │
│                        │ outputs shape [16, P+R] │                         │
│                        │ 每道题 ×8 份答案 flat 拼 │                         │
│                        └───────────┬──────────────┘                         │
│                                    │                                        │
│                  ┌─────────────────┴─────────────────┐                      │
│                  ▼                                   ▼                      │
│  ③ twice forward (L122-128)            ④ calculate_rewards (L27-92, L131)  │
│     policy 录图 [16,R] ✅grad            RM + 格式 + answer 加权            │
│     ref 冻结  [16,R] ❌grad            rewards shape [16] 标量             │
│                  │                                   │                      │
│                  └─────────────────┬─────────────────┘                      │
│                                    ▼                                        │
│                  ┌───────────────────────────────────┐                      │
│                  │  ⑤ ⭐⭐⭐ advantages (L133-L137)  │                      │
│                  │   [16] view → [2,8]               │                      │
│                  │   每行 mean/std 组内白化          │                      │
│                  │   (R - group_mean)/group_std      │                      │
│                  │   再全局标准化一次                │                      │
│                  │   → advantages shape [16]         │                      │
│                  └───────────┬───────────────────────┘                      │
│                              ▼                                              │
│  ⑥ policy_loss + backward (L144-L156)                                       │
│     loss = -(ratio≡1 * Adv - beta*KL) * mask                                │
│     → backward → clip → optimizer.step() 只更新 policy                      │
│                                                                             │
│  ❌ 全程没有 Critic！只有 3 模型：policy(训) + ref(冻) + RM(冻)             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 关键公式 + 行号速记表（必背 10 行）

| 行号 | 代码 / 公式 | shape（B=2, N=8） | 一句话记忆 |
|------|------------|------------------|-----------|
| L216 | `num_generations=8` | 超参 | 一组 8 个人，DeepSeek-R1 同款 |
| L217 | `beta=0.02` | 超参 | KL 惩罚，防放飞 |
| L202 | `lr=8e-8` | 超参 | 比 DPO 大 2 倍，RL 噪声大 |
| L109 | `num_return_sequences=8` generate | `[2,P]→[16,P+R]` | 每道题生 8 份 |
| L133 | `rewards.view(-1, num_gen)` | `[16] → [2, 8]` | **拉回 2D，每行一道题** |
| L134 | `.mean(dim=1).repeat_interleave(N)` | `[2] → [16]` | 每行均值展开 |
| L135 | `.std(dim=1).repeat_interleave(N)` | `[2] → [16]` | 每行标准差展开 |
| L136 | `clamp((R-mean)/(std+1e-4), -10, 10)` | `[16]` | **组内白化**（本课核心） |
| L137 | `(A - A.mean()) / (A.std() + eps)` | `[16]` | 全局再白化，跨组稳定 |
| L146 | `-(exp(x-x.detach())*Adv - beta*KL)*mask` | `[16, R] → scalar` | 恒等于 `-(Adv - beta*KL)*mask` |

---

### 一句话毕业口诀

> **"一群考生 8 个人，考同一张卷子打分，按排名奖优罚差，不需要家教少花钱"**

拆解：
- **"一群考生 8 个人"** → L216 `num_generations=8`，L109 generate 一 prompt 生 8 条
- **"考同一张卷子打分"** → L131 `calculate_rewards`，reward_model 给 8 份作业各自打分
- **"按排名奖优罚差"** → L133-L136 `(R - group_mean) / group_std`，组内标准化，高于平均 + 低于平均 -
- **"不需要家教少花钱"** → ❌ 没有 Critic 模型！只有 policy + ref + RM 三个，比 PPO 少一个 Critic，省显存、好训练（DeepSeek-R1 就是这么跑通 671B 的）
