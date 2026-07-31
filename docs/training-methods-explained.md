# MiniMind 训练方式全景解析

这份文档不是泛泛讲 LLM 训练概念，而是专门解释 **MiniMind 这个项目里实际存在的训练方式、它们的目标函数、数据格式、前后依赖关系，以及源码层面的实现取舍**。

覆盖的训练入口来自 `trainer/`：

- `train_tokenizer.py`
- `train_pretrain.py`
- `train_full_sft.py`
- `train_distillation.py`
- `train_lora.py`
- `train_reason.py`
- `train_dpo.py`
- `train_ppo.py`
- `train_grpo.py`
- `train_spo.py`

核心数据集定义在 [dataset/lm_dataset.py](/Users/dongxg/SourceCode/minimind/dataset/lm_dataset.py:1)，模型与训练初始化逻辑主要在 [trainer/trainer_utils.py](/Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py:1)。

---

## 1. 先给结论：这些训练方式到底在解决什么问题

如果把一个小语言模型的成长过程压缩成一句话，可以概括为：

1. **Pretrain** 负责“往脑子里灌知识”
2. **SFT** 负责“把知识变成对话能力”
3. **Distillation** 负责“向更强老师学行为或学分布”
4. **LoRA** 负责“低成本打补丁学垂域能力”
5. **Reason** 负责“学会推理输出格式和思维链风格”
6. **DPO** 负责“让回答更符合偏好”
7. **PPO / GRPO / SPO** 负责“在线试错，用奖励把行为继续推向更优”

它们不是互斥关系，而是面向不同问题的不同阶段。

一个典型链路通常是：

`Tokenizer -> Pretrain -> Full SFT -> DPO -> Reason / RL`

也可以走轻量路线：

`Pretrain -> Full SFT -> LoRA`

也可以走蒸馏路线：

`Pretrain -> Full SFT -> 黑盒蒸馏(SFT on teacher data)`  
或  
`Pretrain -> Full SFT -> 白盒蒸馏(KL + CE)`

---

## 2. 这个项目的共同底座

理解各训练方式前，先看几个项目级共性。

### 2.1 同一个 tokenizer 与聊天协议贯穿多数阶段

MiniMind 默认 tokenizer 从 `../model` 加载，见 [trainer/trainer_utils.py](/Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py:119)。

这个 tokenizer 的几个关键特殊 token 是：

- `<|endoftext|>` -> `0`
- `<|im_start|>` -> `1`
- `<|im_end|>` -> `2`

聊天训练依赖 `tokenizer.apply_chat_template(...)`。这意味着：

- **SFT、DPO、Reason、RLAIF** 都不是直接喂自然文本
- 而是先被渲染成带 role 边界的 prompt
- 因此 **chat template 本身就是训练行为的一部分**

这也是为什么“同一套权重，在不同推理包装下行为可能不同”。

### 2.2 权重命名是“阶段语义”的

这个项目大量通过 `from_weight` 串联阶段。常见命名：

- `pretrain_512.pth`
- `full_sft_512.pth`
- `dpo_512.pth`
- `reason_512.pth`
- `ppo_actor_512.pth`
- `grpo_512.pth`
- `spo_512.pth`
- `lora_xxx_512.pth`

这不是单纯命名问题，而是项目作者把“训练阶段”直接编码进了权重流转。

### 2.3 大多数训练本质上都还是“语言模型损失”的变体

哪怕名字叫 RLHF / RLAIF，落到代码里，核心依旧是在调整：

- 哪些 token 位置参与优化
- 每个 token 的权重是多少
- 是否引入 teacher / ref / reward / critic
- 是否在线生成样本

也就是说，这些训练方式不是彼此割裂的“不同世界”，而是在同一语言模型骨架上换损失函数与数据来源。

---

## 3. Tokenizer 训练：不是主线训练，但决定了语言接口

对应脚本：[trainer/train_tokenizer.py](/Users/dongxg/SourceCode/minimind/trainer/train_tokenizer.py:1)

### 3.1 它在做什么

它从预训练文本中训练一个 BPE tokenizer，词表大小默认 `6400`。

核心流程：

- 使用 `ByteLevel` 预分词
- 训练 `BPE`
- 固定三个特殊 token
- 同时写出 `tokenizer.json` 和 `tokenizer_config.json`

### 3.2 底层原理

Tokenizer 不学习“世界知识”，它学习的是：

- 文本如何切成 token
- 哪些子词要合并
- 特殊控制标记如何编码

它是模型输入输出的“离散化接口”。

### 3.3 为什么项目里说“不建议再训 tokenizer”

因为 tokenizer 一旦变，下面全部都会变：

- 相同文本会被切成不同 token
- 原先权重学习到的 token 统计失效
- 社区里的已有权重不再兼容

所以 `train_tokenizer.py` 更像教学脚本，不是复现 MiniMind 主流程的推荐起点。

---

## 4. Pretrain：把模型变成一个会续写的语言模型

对应脚本：[trainer/train_pretrain.py](/Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py:1)

### 4.1 它解决什么问题

Pretrain 解决的是：

- 模型还没有世界知识
- 还不会组织自然语言统计规律
- 还不具备基础续写能力

它的目标不是“聊天”，而是“让模型掌握语言分布”。

### 4.2 数据格式

使用 `PretrainDataset`，数据样本格式是：

```json
{"text": "..."}
```

数据处理逻辑见 [dataset/lm_dataset.py](/Users/dongxg/SourceCode/minimind/dataset/lm_dataset.py:49)：

- 文本 tokenize
- 前面加 `bos_token_id`
- 后面加 `eos_token_id`
- pad 到固定长度
- pad 位置 label 置为 `-100`

### 4.3 底层原理

这是标准的 **因果语言模型 next-token prediction**：

给定前文 `x_1, x_2, ..., x_t`，预测 `x_{t+1}`。

目标本质是最小化交叉熵：

\[
\mathcal{L}_{LM} = - \sum_t \log p_\theta(x_t \mid x_{<t})
\]

### 4.4 这个项目里怎么实现

在 [trainer/train_pretrain.py](/Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py:26)：

- `res = model(input_ids, labels=labels)`
- `loss = res.loss + res.aux_loss`

这里说明：

- 主损失是语言模型 logits loss
- 如果是 `MoE`，还会额外加专家路由辅助损失 `aux_loss`

### 4.5 Pretrain 的本质

你可以把它理解成：

- **学语言统计**
- **学常识共现**
- **学 token 到 token 的转移结构**

但它不保证：

- 会聊天
- 会听指令
- 会拒答
- 会遵守格式

所以 Pretrain 后通常还不能直接拿来当助手。

---

## 5. Full SFT：把“会续写”变成“会对话”

对应脚本：[trainer/train_full_sft.py](/Users/dongxg/SourceCode/minimind/trainer/train_full_sft.py:1)

### 5.1 它解决什么问题

SFT 解决的是：

- 模型虽然会续写，但不会按聊天协议工作
- 不知道哪些内容是 user，哪些内容是 assistant
- 不知道什么时候该结束回答

换句话说，SFT 是把 base LM 对齐成 assistant 的第一步。

### 5.2 数据格式

使用 `SFTDataset`，数据格式是：

```json
{
  "conversations": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

本项目后来为兼容更脏数据，手工实现了 `load_chat_jsonl()`，见 [dataset/lm_dataset.py](/Users/dongxg/SourceCode/minimind/dataset/lm_dataset.py:31)。

这一步很关键，因为它不仅读取：

- `role`
- `content`

还可能读取：

- `reasoning_content`
- `functions`

但真正进入训练 prompt 的主字段仍然是 `role/content`。

### 5.3 底层原理

SFT 仍然是交叉熵训练，但不再是“整段文本都监督”，而是：

- prompt 里 user / system 部分作为条件
- **只对 assistant 输出部分计算 loss**

也就是“条件语言建模”：

\[
\mathcal{L}_{SFT} = - \sum_t \log p_\theta(y_t \mid x, y_{<t})
\]

其中：

- `x` 是上下文和指令
- `y` 是 assistant 回复

### 5.4 这个项目里怎么实现“只训 assistant”

见 [dataset/lm_dataset.py](/Users/dongxg/SourceCode/minimind/dataset/lm_dataset.py:91) 的 `generate_labels()`。

它会：

- 找到 `bos_id = tokenizer(f'{bos}assistant\\n')`
- 找到 `eos_id = tokenizer(f'{eos}\\n')`
- 只把 assistant span 内的 token 写入 labels
- 其他位置全部设为 `-100`

所以这个项目的 SFT，不是“整段聊天文本全监督”，而是 **assistant-only supervised loss**。

### 5.5 为什么 SFT 对 chat template 极度敏感

因为 `create_chat_prompt()` 直接调用了：

- `tokenizer.apply_chat_template(...)`

这意味着模型学到的不是抽象的“聊天能力”，而是：

- 在某种模板下看到 `<|im_start|>user`
- 然后在 `<|im_start|>assistant` 后继续输出

模板一旦污染，SFT 学到的行为也会污染。

### 5.6 SFT 的上限与局限

SFT 很强，因为：

- 能快速把模型塑成助手
- 能通过 teacher 数据做黑盒蒸馏
- 对小模型很友好

但 SFT 的本质仍然是“模仿已有答案”，不是在线探索，所以它不会天然学会：

- 真正的偏好权衡
- 复杂试错
- 环境交互中的策略改进

---

## 6. Distillation：同一个词在这个项目里有两种意思

MiniMind 里的“蒸馏”有两种完全不同的含义，必须分开。

### 6.1 黑盒蒸馏：本质就是 SFT on teacher outputs

作者在 README 里明确说明：

- 如果你拿更强模型产出的对话数据
- 再用 `train_full_sft.py` 去训学生模型

这就是黑盒蒸馏。

也就是说：

- **数据像 SFT**
- **训练也像 SFT**
- 区别只在于数据来源不是人工，而是老师模型

例如：

- `sft_1024.jsonl`
- `sft_2048.jsonl`

就属于这种“teacher 产数据，student 做 SFT”的蒸馏路线。

### 6.2 白盒蒸馏：直接对齐 teacher logits 分布

对应脚本：[trainer/train_distillation.py](/Users/dongxg/SourceCode/minimind/trainer/train_distillation.py:1)

#### 它解决什么问题

相比黑盒蒸馏只学老师“最后写出来的答案”，白盒蒸馏还学：

- 每个 token 上老师的概率分布
- 哪些 token 是第一候选
- 哪些 token 也是可接受的第二、第三候选

这比硬标签更细。

#### 底层原理

项目实现的是：

- `CE loss`：对真实标签做交叉熵
- `KL loss`：对 teacher softmax 分布做 KL

见 [trainer/train_distillation.py](/Users/dongxg/SourceCode/minimind/trainer/train_distillation.py:19)。

总损失：

\[
\mathcal{L} = \alpha \cdot \mathcal{L}_{CE} + (1-\alpha)\cdot \mathcal{L}_{KD}
\]

其中：

\[
\mathcal{L}_{KD} = T^2 \cdot KL\left(
\log softmax(z_s / T), softmax(z_t / T)
\right)
\]

这里：

- `alpha` 控制硬标签与软标签权重
- `temperature` 控制 teacher 分布的平滑度

#### 这个项目里怎么实现

在 [trainer/train_distillation.py](/Users/dongxg/SourceCode/minimind/trainer/train_distillation.py:69)：

- 学生模型前向得到 `student_logits`
- 教师模型前向得到 `teacher_logits`
- CE 只在有效 label token 上计算
- KL 也只在有效 token 上计算

这个实现是比较标准、也比较干净的白盒蒸馏。

### 6.3 黑盒蒸馏 vs 白盒蒸馏

黑盒蒸馏：

- 只需要老师生成的数据
- 不需要访问老师 logits
- 最易复现
- 更像“模仿答案”

白盒蒸馏：

- 需要真实 teacher model
- 显存与算力成本更高
- 更像“模仿老师分布”
- 对小模型通常更精细

---

## 7. LoRA：不是换训练目标，而是换“可训练参数集合”

对应脚本：[trainer/train_lora.py](/Users/dongxg/SourceCode/minimind/trainer/train_lora.py:1)  
LoRA 实现见 [model/model_lora.py](/Users/dongxg/SourceCode/minimind/model/model_lora.py:1)

### 7.1 它解决什么问题

LoRA 解决的是：

- 我不想改整个模型
- 我只想给模型打一个低成本能力补丁
- 我希望显存更低、训练更快、能叠加多个垂域适配

### 7.2 底层原理

对于原始线性层：

\[
W x
\]

LoRA 不直接更新 `W`，而是加一个低秩增量：

\[
W x + BAx
\]

其中：

- `A: d -> r`
- `B: r -> d`
- `r` 很小

所以需要训练的参数量从 `d*d` 降成 `2*d*r`。

### 7.3 这个项目里怎么实现

`apply_lora()` 见 [model/model_lora.py](/Users/dongxg/SourceCode/minimind/model/model_lora.py:18)。

实现方式非常直接：

- 遍历所有 `nn.Linear`
- 只对“输入输出维度相等”的线性层加 LoRA
- 保存原 `forward`
- 新 `forward = original(x) + lora(x)`

LoRA 模块本身：

- `A` 高斯初始化
- `B` 全零初始化

这是常见做法，因为这样一开始不改变原模型输出。

### 7.4 训练目标其实还是 SFT

LoRA 容易让人误解成“另一种训练范式”，其实不是。

它在这个项目里：

- 数据还是 `SFTDataset`
- 损失还是 `res.loss + res.aux_loss`
- 变化只是：**冻结大部分参数，只更新 LoRA 参数**

见 [trainer/train_lora.py](/Users/dongxg/SourceCode/minimind/trainer/train_lora.py:146)。

所以 LoRA = **参数高效 SFT**，不是新算法目标。

### 7.5 适用场景

特别适合：

- 身份设定
- 垂域知识补丁
- 语气风格
- 小数据集快速适配

不适合指望它：

- 从零建立强通用能力
- 替代完整 pretrain / SFT

---

## 8. Reason：本质是“带格式约束的推理蒸馏”

对应脚本：[trainer/train_reason.py](/Users/dongxg/SourceCode/minimind/trainer/train_reason.py:1)

### 8.1 它解决什么问题

Reason 阶段不是单纯追求“更聪明”，而是追求：

- 输出带 `<think> ... </think>` 和 `<answer> ... </answer>`
- 学会推理模型风格的回复结构
- 让小模型模仿 teacher 的 reasoning format

### 8.2 它和普通 SFT 的关系

它本质上仍然是 SFT 类训练：

- 数据格式还是 `SFTDataset`
- 目标仍是 token-level cross entropy

区别不在“训练范式变了”，而在“loss weighting 变了”。

### 8.3 底层原理

普通 SFT 的问题是：

- 结构 token 比如 `<think>`、`</answer>` 占比很小
- 小模型很容易学不会稳定闭合标签

所以这个项目在 Reason 阶段做了一个简单但有效的技巧：

- 找到特殊标签 token
- 给这些位置更大的损失权重

见 [trainer/train_reason.py](/Users/dongxg/SourceCode/minimind/trainer/train_reason.py:37)。

关键实现：

- `loss_mask = (shift_labels != -100).float()`
- 特殊 token 位置 `loss_mask_flat[sp_ids] = 10`

也就是说：

- 普通 assistant token 正常算 loss
- reasoning structure token 给 10 倍权重

### 8.4 这背后的真实含义

Reason 训练的重点不是让模型突然“获得深层推理能力”，而是：

- 先学会 **推理输出协议**
- 再在 teacher reasoning data 上模仿 **链式展开风格**

所以它更准确的名字应该是：

- **reasoning-format-distillation**

而不是“模型靠这一阶段凭空学会推理”。

---

## 9. DPO：偏好优化，但仍然是离线训练

对应脚本：[trainer/train_dpo.py](/Users/dongxg/SourceCode/minimind/trainer/train_dpo.py:1)

### 9.1 它解决什么问题

SFT 学的是“老师给出的标准答案”。  
DPO 学的是“在两个答案里，哪个更好”。

也就是说，DPO 解决的是：

- 回答是否更符合偏好
- 是否更安全
- 是否更像人喜欢的风格

而不是原始知识注入。

### 9.2 数据格式

使用 `DPODataset`，样本包含：

- `chosen`
- `rejected`

也就是同一个 prompt 下：

- 一个偏好更好的答案
- 一个偏好更差的答案

### 9.3 底层原理

DPO 的核心思想是：

- 不显式训练 reward model
- 不显式训练 critic
- 直接比较 policy 与 ref 在 `chosen/rejected` 上的对数概率差

项目实现里，先分别算：

- `chosen_policy_log_probs`
- `reject_policy_log_probs`
- `chosen_ref_log_probs`
- `reject_ref_log_probs`

然后构造：

\[
\Delta = (\log \pi_\theta(y_w|x) - \log \pi_\theta(y_l|x)) - (\log \pi_{ref}(y_w|x) - \log \pi_{ref}(y_l|x))
\]

损失：

\[
\mathcal{L}_{DPO} = -\log \sigma(\beta \Delta)
\]

### 9.4 这个项目里实现上的一个细节

见 [trainer/train_dpo.py](/Users/dongxg/SourceCode/minimind/trainer/train_dpo.py:25)：

- 先对每条样本按 mask 求 token 平均 log prob
- 再把 batch 前半当 chosen，后半当 rejected

所以这个实现是 **sequence-level preference optimization**，不是逐 token 奖励。

### 9.5 DPO 的本质位置

它通常接在 `full_sft` 后，因为：

- 如果连基本回答都不会，谈不上偏好优化
- 它更像“第二次对齐”

它本质是：

- **离线**
- **静态数据**
- **无在线探索**

所以适合做：

- 风格对齐
- 偏好对齐
- 安全与礼貌

不太适合单独指望它显著提升通用解题能力。

---

## 10. PPO：经典 RLHF/RLAIF 形式，但这个项目实现是“简化版 token RL”

对应脚本：[trainer/train_ppo.py](/Users/dongxg/SourceCode/minimind/trainer/train_ppo.py:1)

### 10.1 它解决什么问题

PPO 解决的是：

- 模型不再只模仿静态答案
- 而是自己生成答案
- 再根据奖励信号在线更新策略

这和 SFT / DPO 最大不同是：

- **on-policy**
- 数据由当前模型现场生成

### 10.2 这个项目里 PPO 用到哪些模型

当前实现里有 4 个角色：

- `actor_model`：当前策略
- `old_actor_model`：旧策略，用于 ratio
- `ref_model`：参考策略，用于 KL 约束
- `critic_model`：价值估计器

此外还有：

- `reward_model`

所以训练成本明显高于 SFT / DPO / GRPO。

### 10.3 奖励从哪来

奖励函数见 [trainer/train_ppo.py](/Users/dongxg/SourceCode/minimind/trainer/train_ppo.py:42)。

总奖励是混合型的：

1. **规则奖励**
   - reasoning 模式下检查 `<think>` / `<answer>` 格式
   - 统计标签完整性

2. **奖励模型分数**
   - 用 `internlm2-1_8b-reward`
   - 对整个 assistant 回复打分
   - reasoning 模式下还会额外对 `<answer>` 内容单独打分

所以它不是纯 rule-based，也不是纯 model-based，而是混合奖励。

### 10.4 底层原理

标准 PPO 核心是：

- 当前策略与旧策略做比值
- 用 advantage 控制更新方向
- 用 clip 防止更新过猛
- 用 KL 防止偏离参考模型太远

在这个项目里，核心量包括：

- `ratio = exp(actor_logp - old_logp)`
- `advantages = rewards - values.detach()`
- `policy_loss = -min(ratio*A, clip(ratio)*A)`

### 10.5 一个重要事实：当前实现并没有真正做 GAE

README 里提到 GAE，但从当前代码看，实际优势函数是：

\[
A = R - V
\]

见 [trainer/train_ppo.py](/Users/dongxg/SourceCode/minimind/trainer/train_ppo.py:130)。

它没有展开成多步时间差分的 GAE 序列，而是：

- 对整条生成结果给一个 reward
- 取末位置 value
- 做一个标量 advantage

所以更准确说，这是：

- **LLM PPO 风格的简化实现**

不是教科书意义上的完整 trajectory-level GAE PPO。

### 10.6 PPO 的优缺点

优点：

- 有 actor + critic，理论上更稳
- 能表达在线探索
- 是 RL 常用基线

缺点：

- 训练最复杂
- 显存开销大
- critic 质量会直接影响 actor
- 在小模型上经常收敛慢

---

## 11. GRPO：去掉 Critic，用组内相对优势替代价值函数

对应脚本：[trainer/train_grpo.py](/Users/dongxg/SourceCode/minimind/trainer/train_grpo.py:1)

### 11.1 它解决什么问题

GRPO 解决的是 PPO 的两个痛点：

- critic 太贵
- critic 不稳会拖累 policy

所以 GRPO 不再训练 value network，而是：

- 对同一 prompt 采样 `num_generations` 个回答
- 用组内相对奖励构造 baseline

### 11.2 底层原理

同一问题下得到一组奖励：

\[
R_1, R_2, ..., R_n
\]

然后构造组内标准化优势：

\[
A_i = \frac{R_i - \mu_{group}}{\sigma_{group} + \epsilon}
\]

也就是：

- 比组平均好，就鼓励
- 比组平均差，就抑制

### 11.3 这个项目里怎么实现

见 [trainer/train_grpo.py](/Users/dongxg/SourceCode/minimind/trainer/train_grpo.py:130)：

- `grouped_rewards = rewards.view(-1, num_generations)`
- `mean_r`
- `std_r`
- `advantages = (rewards - mean_r) / (std_r + 1e-4)`

然后再做一次全局标准化：

- `advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)`

### 11.4 为什么它不需要 old_actor

这个实现里没有 PPO 那样的 `old_actor_model`。

而是用了一个常见的 policy-gradient trick：

- `exp(per_token_logps - per_token_logps.detach())`

它前向值等于 1，但梯度保留，相当于只用当前 policy 的 log prob 做 REINFORCE 样式更新。

再叠加：

- token-level KL 到 `ref_model`

所以它更轻。

### 11.5 GRPO 的核心风险

它非常依赖“同组样本有差异”。

如果一个 prompt 下 8 个回答：

- 全都很差
- 奖励都接近

那优势接近 0，训练信号几乎消失。

这就是 README 里强调的 **degenerate groups**。

对小模型尤其明显，因为它在难题上经常整组一起崩。

### 11.6 实际定位

GRPO 很适合：

- 你有在线奖励
- 你不想养 critic
- 你希望比 PPO 更轻一些

但它很吃：

- 奖励分辨率
- prompt 难度分布
- 组内多样性

---

## 12. SPO：不做分组，改用自适应基线追踪器

对应脚本：[trainer/train_spo.py](/Users/dongxg/SourceCode/minimind/trainer/train_spo.py:1)

### 12.1 它解决什么问题

SPO 针对的是 GRPO 的“组退化”问题。

GRPO 需要同一个问题下一组回答互相比较。  
SPO 的想法是：

- 一条样本就该能独立形成训练信号
- 不应该强依赖同组其他样本

### 12.2 这个项目的核心实现

关键部件是 `AutoAdaptiveValueTracker`，见 [trainer/train_spo.py](/Users/dongxg/SourceCode/minimind/trainer/train_spo.py:20)。

它不是训练一个 critic 网络，而是维护一个：

- 基于 Beta 分布参数 `alpha/beta`
- 再结合 KL 变化自适应衰减 `rho`

的 **持久化 baseline tracker**。

### 12.3 底层原理

SPO 在这里做的是：

- 当前 reward `R`
- baseline tracker 给出 `B`
- 优势 `A = R - B`

然后直接做：

- `-log pi * A`
- 再加 KL 正则

即：

\[
\mathcal{L}_{SPO} \approx -\log \pi_\theta(a|s)\cdot (R-B) + \beta KL
\]

### 12.4 它和 GRPO 的本质差异

GRPO 的 baseline 是：

- 同组即时统计量

SPO 的 baseline 是：

- 跨 batch 持续更新的自适应追踪器

所以：

- GRPO 更像横向比较
- SPO 更像纵向跟踪

### 12.5 在这个项目里的现实评价

从作者 README 和当前代码状态看，SPO 是实验性实现。

也就是说：

- 思想是先进的
- 但在小模型上是否稳定有效
- 以及当前 tracker 超参是否最优

都还没有完全定型。

所以把它理解成：

- **前沿实验路线**

比理解成“当前最推荐的实战路径”更准确。

---

## 13. 这些训练方式之间最容易混淆的几组关系

### 13.1 SFT vs 黑盒蒸馏

从训练代码看，几乎可以视为同一件事。

区别只在：

- 普通 SFT：答案来自人工或清洗后的普通对话
- 黑盒蒸馏：答案来自更强老师模型

所以很多人嘴里的“蒸馏”，在工程上只是 **teacher-generated SFT**。

### 13.2 Full SFT vs LoRA

它们的损失函数在本项目里本质一致。

区别是：

- Full SFT：全参数更新
- LoRA：只更新增量低秩参数

所以 LoRA 是参数效率方案，不是训练目标革新。

### 13.3 DPO vs PPO / GRPO / SPO

DPO：

- 离线
- 不在线生成
- 不需要 reward model
- 不需要环境交互
- 更像 preference fitting

PPO / GRPO / SPO：

- 在线
- 当前模型自己生成
- 依赖 reward
- 本质是 policy optimization

所以：

- DPO 更像“用偏好样本再训一遍”
- RL 更像“边做边改”

### 13.4 Reason vs RL 推理训练

Reason 脚本：

- 仍然是离线蒸馏式训练
- 学的是 reasoning 格式和 teacher 行为

RLAIF 推理训练：

- 是在线生成
- 通过格式奖励和 reward model 奖励推动推理行为

所以：

- `train_reason.py` 是 **reasoning distillation**
- `train_grpo.py --reasoning 1` / `train_ppo.py --reasoning 1` 才是 **reasoning RL**

---

## 14. 从“优化目标”角度重排一遍所有方法

### 14.1 纯语言建模类

- `train_pretrain.py`
- `train_full_sft.py`
- `train_reason.py`

共同点：

- 都是 CE 主导
- 差异在监督数据与 mask/权重策略

### 14.2 模仿更强老师类

- 黑盒蒸馏：`train_full_sft.py` + teacher-generated data
- 白盒蒸馏：`train_distillation.py`

共同点：

- 都是在“逼近 teacher”

差异：

- 一个学答案
- 一个学分布

### 14.3 参数高效适配类

- `train_lora.py`

它不改变训练目标，只改变参数更新范围。

### 14.4 偏好对齐类

- `train_dpo.py`

它不在线试错，而是对静态 chosen/rejected 做相对优化。

### 14.5 在线策略优化类

- `train_ppo.py`
- `train_grpo.py`
- `train_spo.py`

共同点：

- 当前模型生成样本
- 用 reward 更新 policy

差异：

- PPO：critic baseline
- GRPO：group baseline
- SPO：adaptive tracker baseline

---

## 15. 选型建议：如果只想把项目跑明白，应该怎么选

### 15.1 想最低成本做出一个能聊天的小模型

推荐链路：

- `Pretrain`
- `Full SFT`

这是最基本闭环。

### 15.2 想做一个垂域补丁模型

推荐链路：

- `Full SFT` 基座
- `LoRA`

适合身份、医疗、客服语气、公司内部知识补丁。

### 15.3 想模仿更强模型行为

推荐链路：

- `Full SFT`
- 黑盒蒸馏数据继续 `Full SFT`

如果有 teacher logits 与足够算力，再尝试白盒蒸馏。

### 15.4 想让输出更“像人喜欢的答案”

推荐链路：

- `Full SFT`
- `DPO`

这是偏好对齐最稳的起点。

### 15.5 想做 reasoning 风格模型

推荐顺序：

- `Full SFT`
- `DPO`
- `Reason`
- 再视情况上 `GRPO/PPO`

原因是小模型直接冷启动 RL 很容易奖励稀疏。

### 15.6 想试 RL

从当前项目状态看：

- 入门理解：先看 `PPO`
- 实战尝试：优先 `GRPO`
- 前沿实验：再看 `SPO`

因为：

- PPO 最经典但重
- GRPO 在这个项目里更像当前主推的 RL 实验路线
- SPO 仍然偏探索性

---

## 16. 最后用一张表把所有训练方式压平

| 训练方式 | 主要目标 | 数据来源 | 是否在线生成 | 额外模型 | 主要损失/信号 | 适合解决的问题 |
|---|---|---|---|---|---|---|
| Tokenizer | 定义 token 切分接口 | 纯文本 | 否 | 无 | BPE 统计 | 词表与特殊 token 设计 |
| Pretrain | 学知识与续写能力 | `text` 语料 | 否 | 无 | Next-token CE | 基础语言能力 |
| Full SFT | 学聊天与指令遵循 | `conversations` | 否 | 无 | Assistant-only CE | 把 base LM 变成助手 |
| 黑盒蒸馏 | 学老师行为 | teacher 生成对话 | 否 | 无 | 本质仍是 SFT CE | 模仿强模型输出 |
| 白盒蒸馏 | 学老师分布 | 对话 + teacher logits | 否 | teacher | `alpha*CE + (1-alpha)*KL` | 更细粒度模仿 teacher |
| LoRA | 低成本适配 | `conversations` | 否 | 无 | 与 SFT 相同，但只训 LoRA | 垂域补丁、身份设定 |
| Reason | 学 reasoning 格式 | reasoning 对话 | 否 | 无 | 加权 CE | `<think>/<answer>` 风格 |
| DPO | 偏好对齐 | chosen/rejected | 否 | ref | preference logistic loss | 更符合偏好 |
| PPO | 在线策略优化 | prompt 数据 | 是 | old actor + ref + critic + reward | clipped PG + value loss + KL | 在线探索、通用 RL 基线 |
| GRPO | 无 critic 的在线 RL | prompt 数据 | 是 | ref + reward | group-relative PG + KL | 更轻量的在线 RL |
| SPO | 单样本自适应 baseline RL | prompt 数据 | 是 | ref + reward + tracker | `-logpi*A + KL` | 避免 group 退化的实验路线 |

---

## 17. 一句话总括

MiniMind 这个项目并不是“堆很多训练脚本”，而是把一个小模型从：

- **会分词**
- **会续写**
- **会聊天**
- **会模仿老师**
- **会打补丁**
- **会按偏好修正**
- **会在线试错**

这整条成长路径都拆成了可单独实验的阶段。

最重要的理解不是记住缩写，而是记住三件事：

1. **Pretrain / SFT / Reason** 本质还是语言模型监督学习
2. **Distillation / LoRA / DPO** 是在不同维度上继续对齐
3. **PPO / GRPO / SPO** 才是真正进入“在线策略优化”的世界

如果你已经明白这三件事，再回头看这些脚本名，基本就不会混了。
