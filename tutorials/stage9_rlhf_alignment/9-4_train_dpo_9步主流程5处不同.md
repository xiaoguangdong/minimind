# 第9阶段第4课 train_dpo.py 9步主流程全解 & 和 SFT 的 5 处大不同

---

## 1. 🎯 学习目标

完成本课学习后，你应该能：

1. **独立画出 train_dpo 的 9 步主流程**：不看源码，凭记忆画出 `if __name__` 里的 9 个步骤，知道每一步大概做什么
2. **能说出和 train_full_sft 的 5 处关键不同**：随口说出 5 条不同，并能指出每一条对应源码哪一行
3. **能解释为什么 lr=4e-8 比 SFT 还小 25 倍**：理解 DPO 的"微调中的微调"定位，知道 lr 过大会导致灾难性遗忘

---

## 2. 🍎 生活比喻

### 从 SFT 到 DPO：高中学习 → 高三复读

| 阶段 | 对应训练 | 做什么 | 特点 |
|------|----------|--------|------|
| 高一高二 | **Pre-train**（预训练） | 学基础知识（语文数学英语物理化学） | 广撒网，学知识面 |
| 高三上学期 | **SFT**（监督微调） | 学答题格式、学怎么把知识写成答案 | 学"怎么说" |
| 高三下学期复读 | **DPO**（偏好对齐） | 调答题偏好：哪种表达更拿分、更讨阅卷老师喜欢 | 学"说什么更讨喜" |

**为什么 DPO 的步子（lr）要更小？**

复读的时候，你已经会做 80% 的题了（SFT 模型已经有完整语言能力）。现在要做的是"微调答题偏好"：比如数学大题原来写 3 步，现在老师说"最好写 5 步更清楚"，或者作文原来用这个词，现在老师说"换这个词分更高"。

如果你这时候步子迈太大（lr=1e-6 和 SFT 一样），就像复读生突然换了一套全新的学习方法——**把原来的基础知识忘干净了**（灾难性遗忘），最后只会说"老师喜欢的讨好话"，但连基本的数学题都不会做了。

所以 DPO 的 lr 是 SFT 的 **1/25**（1e-6 → 4e-8），保证在**不丢基础知识**的前提下，缓慢调整答题偏好。

---

## 3. 📐 原理：5 处大不同

### 5 处不同对比表（6 行表）

| # | 对比维度 | train_full_sft.py | train_dpo.py | 差异说明 |
|---|---------|-------------------|--------------|---------|
| ① | **数据集** | `SFTDataset`（L129） | `DPODataset`（L186） | SFT 是单条 `{prompt, response}`；DPO 是成对 `{prompt, chosen, rejected}`（好坏答案一对） |
| ② | **模型数** | 1 个 model（L125） | 2 个：policy + ref_model（L175+L181） | policy 训练中；ref_model 是 SFT 快照**永久冻结**（L182-L183：`.eval()` + `requires_grad_(False)`） |
| ③ | **forward 次数** | 1 次 forward（SFT L33） | 2 次 forward + 4 份 log_probs（DPO L73-L80） | `ref_model(x)` 在 `torch.no_grad()` 里不录图；`model(x)` 正常录图；各自算 chosen/rejected 两份 log_probs |
| ④ | **损失函数** | CrossEntropyLoss（SFT L33-L34，模型内部算 `res.loss`） | `-logsigmoid(β·(π_logratio - ref_logratio))`（DPO L50，`dpo_loss` 函数） | SFT：和 Label 比交叉熵；DPO：policy 和 ref 比**相对偏好**，不直接学 Label |
| ⑤ | **关键超参** | `lr=1e-6`（SFT L80），无 beta | `lr=4e-8`（DPO L129）= 小 25×，`beta=0.1`（DPO L144） | lr 小=防遗忘；beta=对齐强度（越大越严格追随偏好，越小越保守） |

---

## 4. 💻 源码逐行精解

### 【主流程 9 步 L123-L219】

**文件**：`trainer/train_dpo.py`，`if __name__ == "__main__"` 从 L123 开始，到 L219 结束。

---

#### 步骤 1 L150-L153：init_distributed + setup_seed（和 SFT 100% 一样）

```python
# L150-L153
local_rank = init_distributed_mode()
if dist.is_initialized(): args.device = f"cuda:{local_rank}"
setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
```

**和 SFT 对比**：SFT L100-L103 完全一样的代码。分布式初始化 + 随机种子，不需要改。

---

#### 步骤 2 L155-L158：MiniMindConfig + lm_checkpoint（和 SFT 100% 一样）

```python
# L155-L158
os.makedirs(args.save_dir, exist_ok=True)
lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
```

**和 SFT 对比**：SFT L105-L108 完全一样。配置模型结构 + 检查是否有断点。

**小细节**：DPO 的 `save_weight` 默认是 `'dpo'`（L126），SFT 是 `'full_sft'`（SFT L77），`from_weight` 默认是 `'full_sft'`（L142）——说明 DPO 是在 SFT 权重基础上训的。

---

#### 步骤 3 L160-L163：dtype autocast（和 SFT 100% 一样）

```python
# L160-L163
device_type = "cuda" if "cuda" in args.device else "cpu"
dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
```

**和 SFT 对比**：SFT L110-L113 完全一样。混合精度设置，没区别。

---

#### 步骤 4 L165-L172：wandb（只是 run_name 写 DPO，其他一样）

```python
# L165-L172
wandb = None
if args.use_wandb and is_main_process():
    import swanlab as wandb
    wandb_id = ckp_data.get('wandb_id') if ckp_data else None
    resume = 'must' if wandb_id else None
    wandb_run_name = f"MiniMind-DPO-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
    wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
```

**和 SFT 对比**：SFT L115-L122，逻辑一模一样，只是：
- SFT project=`"MiniMind-Full-SFT"`，DPO project=`"MiniMind-DPO"`（L146）
- run_name 前缀不同

---

#### ⭐ 步骤 5 L174-L189：第一处大不同！初始化 2 个模型

**这是和 SFT 最大的结构差异**。

**SFT（L124-L132）只有这些：**
```python
# SFT 步骤 5 只有 1 个 model
model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)  # L125
...
train_ds = SFTDataset(...)   # L129（SFTDataset）
scaler = ...                 # L131
optimizer = optim.AdamW(model.parameters(), lr=1e-6)  # L132，lr=1e-6
```

**DPO 步骤 5（L174-L189）内容多了一倍：**

```python
# ========== 5. 定义模型和参考模型 ==========
# L175-L178：policy model（要训练的模型）
model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
if args.use_compile == 1:
    model = torch.compile(model)
    Logger('torch.compile enabled')
Logger(f'策略模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')

# L181-L184：ref_model（参考模型，SFT 快照，永远冻结！）
ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)
ref_model.eval()                                    # ← 冻结第1招：eval 模式
ref_model.requires_grad_(False)                     # ← 冻结第2招：参数不需要梯度
Logger(f'参考模型总参数量：{sum(p.numel() for p in ref_model.parameters()) / 1e6:.3f} M')

# L186：DPODataset（第①处不同：成对标注数据集）
train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)

# L187-L189：和 SFT 一样，但 lr=4e-8（第⑤处不同）
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)  # ← lr=4e-8
```

**关键解读：**

| 代码行 | 解读 |
|--------|------|
| L175 + L181 | **两次 `init_model`**，都加载 `full_sft` 权重，初始状态完全相同。这就是 DPO 需要 **2×显存** 的原因（2 份完整模型权重）。 |
| L182-L183 | `ref_model.eval()` + `requires_grad_(False)`：**双重冻结保证**。eval 模式关闭 Dropout/BatchNorm 的训练行为；requires_grad 保证 backward 时完全不计算梯度。ref_model 永远不变，相当于 SFT 的"基准锚点"。 |
| L186 | `DPODataset`：返回的 batch 不再是 `(input_ids, labels)`，而是字典 `{x_chosen, x_rejected, y_chosen, y_rejected, mask_chosen, mask_rejected}` 共 **6 个张量**。 |
| L189 | `lr=4e-8`：SFT 是 `1e-6`，正好是 **25 倍**差异（1e-6 / 4e-8 = 25）。 |

---

#### 步骤 6 L191-L198：断点续训（和 SFT 一样，只 load policy model）

```python
# L191-L198
start_epoch, start_step = 0, 0
if ckp_data:
    model.load_state_dict(ckp_data['model'])        # 只恢复 policy
    optimizer.load_state_dict(ckp_data['optimizer'])
    scaler.load_state_dict(ckp_data['scaler'])
    start_epoch = ckp_data['epoch']
    start_step = ckp_data.get('step', 0)
```

**注意**：续训时 **ref_model 不恢复**！因为 ref_model 永远是 SFT 权重的快照，训练开始时加载一次就行，中途不需要变。

---

#### 步骤 7 L200-L203：DDP 包 policy（ref 不包）

```python
# L200-L203
if dist.is_initialized():
    model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
    model = DistributedDataParallel(model, device_ids=[local_rank])
```

**为什么 ref_model 不包 DDP？**
- DDP 是用来做**分布式训练**的：forward 时 broadcast 参数，backward 时 all-reduce 梯度
- ref_model 既不需要 backward（没梯度），也不需要更新参数（冻结了），所以 DDP 对它来说毫无意义
- 结论：`model`（policy）包 DDP，`ref_model` 裸奔就行

---

#### 步骤 8 L205-L216：训练循环 train_epoch

```python
# L205-L216
for epoch in range(start_epoch, args.epochs):
    train_sampler and train_sampler.set_epoch(epoch)
    setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
    skip = start_step if (epoch == start_epoch and start_step > 0) else 0
    batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
    loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
    if skip > 0: 
        Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
        train_epoch(epoch, loader, len(loader) + skip, ref_model, lm_config, start_step, wandb, args.beta)
    else:
        train_epoch(epoch, loader, len(loader), ref_model, lm_config, 0, wandb, args.beta)
```

**和 SFT 对比**：SFT L148-L159 的结构完全一样，只有两点不同：
1. `train_epoch` 的参数列表里多了 `ref_model` 和 `beta`
2. DataLoader 加载的是 DPODataset（batch 结构不同）

---

#### 步骤 9 L218-L219：dist.destroy（和 SFT 一样）

```python
# L218-L219
if dist.is_initialized(): dist.destroy_process_group()
```

标准清理流程，SFT L161-L162 完全一样。

---

### 【train_epoch 精解 L54-L121】

这是 DPO 的核心计算逻辑，和 SFT 的 `train_epoch`（SFT L23-L71）差异非常大。

---

#### L57-L66：6 个输入到 device + cat 拼接

```python
# L57-L66
for step, batch in enumerate(loader, start=start_step + 1):
    x_chosen   = batch['x_chosen'].to(args.device)      # 好答案的 input_ids
    x_rejected = batch['x_rejected'].to(args.device)    # 坏答案的 input_ids
    y_chosen   = batch['y_chosen'].to(args.device)      # 好答案的 labels（shift 后）
    y_rejected = batch['y_rejected'].to(args.device)    # 坏答案的 labels
    mask_chosen   = batch['mask_chosen'].to(args.device)   # 好答案的有效 token mask
    mask_rejected = batch['mask_rejected'].to(args.device) # 坏答案的有效 token mask
    x    = torch.cat([x_chosen, x_rejected], dim=0)     # 上半 chosen + 下半 rejected
    y    = torch.cat([y_chosen, y_rejected], dim=0)
    mask = torch.cat([mask_chosen, mask_rejected], dim=0)
```

**这就是 9-2 课 DPODataset 讲的"成对拼接"**：把 chosen 和 rejected 拼成一个大 batch，一次性通过模型，提高 GPU 利用率。拼接后的 `x` shape 是 `(2*batch_size, seq_len)`。

---

#### L68-L70：lr 设置（数值更小，逻辑一样）

```python
# L68-L70
lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
for param_group in optimizer.param_groups:
    param_group['lr'] = lr
```

和 SFT L28-L30 完全同逻辑，但因为 DPO 的 `args.learning_rate=4e-8`，所以实际 lr 是 SFT 的 1/25。

---

#### L72-L80：两次 forward + 两次 logits_to_log_probs（第③处不同）

```python
# L72-L80
with autocast_ctx:
    # L73-L76：ref_model forward，torch.no_grad() 包住！不录计算图！
    with torch.no_grad():
        ref_outputs = ref_model(x)
        ref_logits = ref_outputs.logits
    ref_log_probs = logits_to_log_probs(ref_logits, y)
    
    # L78-L80：policy forward，正常录计算图（no_grad 已经退出）
    outputs = model(x)
    logits = outputs.logits
    policy_log_probs = logits_to_log_probs(logits, y)
```

**这是 DPO 最核心的结构：**

| 步骤 | 模型 | 是否在 no_grad | 是否录计算图 | 产出 |
|------|------|--------------|------------|------|
| L73-L76 | ref_model | ✅ `torch.no_grad()` | ❌ 不录（不占显存） | `ref_log_probs` shape=`(2B, T)` |
| L78-L80 | model (policy) | ❌ 正常上下文 | ✅ 录（要反向） | `policy_log_probs` shape=`(2B, T)` |

为什么要 `logits_to_log_probs`？因为 DPO 损失不是 CrossEntropy，而是要比较 **policy 生成某个 token 的概率 / ref 生成同一个 token 的概率** 的比值（log ratio）。

---

#### L82-L84：dpo_loss 计算（第④处不同）

```python
# L82-L84
dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)
loss = dpo_loss_val + outputs.aux_loss
loss = loss / args.accumulation_steps
```

**SFT（L32-L35）的写法：**
```python
# SFT L33-L35
res = model(input_ids, labels=labels)    # 模型内部算 CrossEntropyLoss(ignore_index=-100)
loss = res.loss + res.aux_loss
loss = loss / args.accumulation_steps
```

**DPO 和 SFT 损失函数差异：**

| | SFT Loss | DPO Loss |
|---|---------|---------|
| **公式** | CrossEntropy(预测 logits, 真实 labels) | `-logsigmoid(β · ((π_chosen - π_rejected) - (ref_chosen - ref_rejected)))` |
| **直觉** | "和正确答案越接近越好" | "policy 比 ref 更偏好 chosen 越多越好" |
| **依赖** | 依赖 Label（-100 忽略） | 依赖 ref_model + chosen/rejected 对 |
| **忽略无效 token** | 通过 `ignore_index=-100` 自动忽略 | 通过 `mask` 手动乘 0（dpo_loss 内部实现） |

具体 dpo_loss 函数在 L33-L51，逻辑是：
1. L37-L38：把每个样本序列的 log_probs 用 mask 加权求和，再除序列长度（**归一化到"平均每个 token 的 log_prob"**，避免长序列占便宜）
2. L42-L45：把拼接的大 batch 对半切开，上半是 chosen，下半是 rejected
3. L47-L48：各自算 chosen-rejected 的 log ratio（policy 一份、ref 一份）
4. L49-L50：`logits = π_ratio - ref_ratio`（policy 比 ref 更偏好 chosen 的程度），过 `logsigmoid` 取负号作为损失

---

#### L86：除以 accumulation_steps（和 SFT 一样）

```python
# L86（其实上面 L84 已经做了）
scaler.scale(loss).backward()
```

**注意**：`loss / accumulation_steps` 已经在 L84 做完了，L86 是 `backward()`。

---

#### L88-L93：backward + clip_grad_norm_

```python
# L88-L93
if (step + 1) % args.accumulation_steps == 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 只剪 policy 参数
    scaler.step(optimizer)          # 只更新 policy 的 optimizer
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
```

**关键点**：`clip_grad_norm_(model.parameters())` 只剪 **policy model** 的参数。`ref_model` 因为 `requires_grad_(False)`，根本没有梯度，所以不影响也不需要剪。

---

#### L95-L105：log 打印（多了 dpo_loss）

```python
# L95-L105
if step % args.log_interval == 0 or step == iters - 1:
    spend_time = time.time() - start_time
    current_loss = loss.item() * args.accumulation_steps
    current_dpo_loss = dpo_loss_val.item()      # ← DPO 多打印这个！
    current_aux_loss = outputs.aux_loss.item()
    current_lr = optimizer.param_groups[-1]['lr']
    eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
    
    Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
    
    if wandb: wandb.log({"loss": current_loss, "dpo_loss": current_dpo_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})
```

**观察重点**：DPO 训练中，**`dpo_loss` 比 `total_loss` 更值得看**。因为 `total_loss = dpo_loss + aux_loss`，aux_loss 是 MoE 的 load_balancing_loss（如果不开 MoE 就是 0），不体现对齐效果。`dpo_loss` 下降才说明 policy 真的越来越"比 ref 更偏好 chosen"。

---

#### L107-L117：保存（只保存 policy，ref 扔掉）

```python
# L107-L117
if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
    model.eval()
    moe_suffix = '_moe' if lm_config.use_moe else ''
    ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    raw_model = getattr(raw_model, '_orig_mod', raw_model)
    state_dict = raw_model.state_dict()
    torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
    lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
    model.train()
    del state_dict
```

**为什么只存 policy？**
- 训练完后，用户拿到的 `dpo_512.pth` 就是 **policy 模型的权重**
- ref_model 是 SFT 的快照，训练完没用了，直接丢
- 最终推理时，只需要加载 `dpo_512.pth`，和加载 `full_sft_512.pth` 的代码完全一样（不需要 ref）

---

## 5. 🔧 动手实验（CPU 可跑，~40 行）

这个实验**不需要 GPU**，不需要训练数据，只要有 torch 就能跑。目的是手算验证 dpo_loss 的直觉：**当 policy 比 ref 更偏好 chosen 时，loss 会下降。**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

# ========== 造一个超小的 SFT 风格 Transformer（只是为了有 logits）==========
class TinyLM(nn.Module):
    """vocab=10, seq_len=3, 直接把 embedding 当 logits（为了可手算）"""
    def __init__(self, vocab_size=10):
        super().__init__()
        # lm_head.weight 直接当 token embedding + 输出层
        self.lm_head = nn.Linear(vocab_size, vocab_size, bias=False)
        # 初始化为单位矩阵附近，让 logits 好算
        nn.init.eye_(self.lm_head.weight)
        
    def forward(self, x):
        # 直接把 x (one-hot) 乘 lm_head 得到 logits，shape=(B,T,V)
        logits = self.lm_head(x)
        return type('Out', (), {'logits': logits, 'aux_loss': torch.tensor(0.0)})()

def logits_to_log_probs(logits, labels):
    log_probs = F.log_softmax(logits, dim=2)
    return torch.gather(log_probs, 2, labels.unsqueeze(2)).squeeze(-1)

def dpo_loss(ref_log_probs, policy_log_probs, mask, beta=0.1):
    seq_lengths = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
    ref_avg    = (ref_log_probs    * mask).sum(dim=1) / seq_lengths.squeeze()
    policy_avg = (policy_log_probs * mask).sum(dim=1) / seq_lengths.squeeze()
    
    chosen_ref, rejected_ref       = ref_avg[:1],    ref_avg[1:]
    chosen_policy, rejected_policy = policy_avg[:1], policy_avg[1:]
    
    pi_logratios  = chosen_policy - rejected_policy
    ref_logratios = chosen_ref    - rejected_ref
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits)
    return loss.mean(), logits.item()

# ========== 实验 1：policy 和 ref 完全一样（deepcopy）==========
torch.manual_seed(42)
policy = TinyLM(vocab_size=10)
ref_model = copy.deepcopy(policy)   # 完全相同
ref_model.eval()
ref_model.requires_grad_(False)

# 造最小 DPO batch：chosen 和 rejected 各 1 条，seq_len=3
# chosen_id=2, rejected_id=5（只是为了有两个不同的答案）
chosen_id, rejected_id = 2, 5
x_chosen   = F.one_hot(torch.tensor([[chosen_id]*3]),  num_classes=10).float()  # (1,3,10)
x_rejected = F.one_hot(torch.tensor([[rejected_id]*3]),num_classes=10).float()
y_chosen   = torch.tensor([[chosen_id]*3])
y_rejected = torch.tensor([[rejected_id]*3])
mask_chosen   = torch.tensor([[1., 1., 1.]])
mask_rejected = torch.tensor([[1., 1., 1.]])

x    = torch.cat([x_chosen, x_rejected], dim=0)
y    = torch.cat([y_chosen, y_rejected], dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)

# 两次 forward
with torch.no_grad():
    ref_log_probs = logits_to_log_probs(ref_model(x).logits, y)
policy_log_probs = logits_to_log_probs(policy(x).logits, y)

loss1, logits1 = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=0.1)
print(f"实验1（policy==ref）:")
print(f"  pi_logratio - ref_logratio = {logits1:.6f}")
print(f"  dpo_loss = {loss1.item():.6f}")
print(f"  理论值 -logsigmoid(0) = -(-ln(0.5)) = ln2 ≈ 0.69314718056")
print()

# ========== 实验 2：让 policy 更偏好 chosen（手动改权重）==========
# 把 policy.lm_head.weight[chosen_id, chosen_id] += 0.1
# 这样 policy 对 chosen 的 logit 会多 0.1 → log_prob 变大 → 更偏好 chosen
with torch.no_grad():
    policy.lm_head.weight[chosen_id, chosen_id] += 0.1

with torch.no_grad():
    ref_log_probs2 = logits_to_log_probs(ref_model(x).logits, y)
    policy_log_probs2 = logits_to_log_probs(policy(x).logits, y)
loss2, logits2 = dpo_loss(ref_log_probs2, policy_log_probs2, mask, beta=0.1)
print(f"实验2（policy 更偏好 chosen，lm_head[chosen,chosen] += 0.1）:")
print(f"  pi_logratio - ref_logratio ≈ {logits2:.6f}（应该 > 0，policy 更偏爱 chosen 了）")
print(f"  dpo_loss = {loss2.item():.6f}")
print(f"  对比实验1的 {loss1.item():.6f}：loss 下降了吗？{'✅ 下降！符合预期' if loss2 < loss1 else '❌ 异常'}")
```

**运行预期输出：**
```
实验1（policy==ref）:
  pi_logratio - ref_logratio = 0.000000
  dpo_loss = 0.693147
  理论值 -logsigmoid(0) = -(-ln(0.5)) = ln2 ≈ 0.69314718056

实验2（policy 更偏好 chosen，lm_head[chosen,chosen] += 0.1）:
  pi_logratio - ref_logratio ≈ 0.08xxx（应该 > 0）
  dpo_loss ≈ 0.6906...
  对比实验1的 0.6931：loss 下降了吗？✅ 下降！符合预期
```

**这个实验证明的直觉**：DPO 损失的下降 = policy **比 ref 更偏好 chosen 的程度在增加**，而不是 policy 本身某个绝对值在变。这就是为什么 ref_model 一定要冻结——它是"比较基准"。

---

## 6. ❓ 检查问题（4 道 + 答案）

### Q1：DPO lr 为什么比 SFT 小 25 倍（1e-6 → 4e-8）？如果我调到和 SFT 一样 1e-6 会发生什么？

**答：**

DPO 的定位是"微调中的微调"——SFT 模型已经有完整的语言能力，DPO 只是在**不改变语言能力**的前提下，缓慢调整回答的偏好风格。

如果 lr 调到 1e-6 和 SFT 一样大，会发生**典型灾难性遗忘**：
- **早期**：loss 飞快下降（因为 policy 很快和 ref 拉开差距）
- **但几天后推理发现**：模型语言能力大幅退化——原来 SFT 会算的数学题算不对了、输出语法崩坏、只会说"好的好的""没问题""是的是的"这种讨好式简短话语
- **本质**：大 lr 让 policy 偏离 SFT 太远，为了"拉开和 ref 的差距"不惜把学到的语言知识都扔了

**经验值**：DPO lr 取 SFT 的 1/10 ~ 1/50 是常见范围，MiniMind 取 1/25 = 4e-8 是比较保守安全的值。

---

### Q2：ref_model 为什么 deepcopy SFT？能直接 from_pretrain 同一个权重吗？

**答：可以！两种方式结果完全等价。**

| 方式 | 代码 | 效果 |
|------|------|------|
| deepcopy | `ref_model = copy.deepcopy(policy)` | policy 和 ref 初始权重完全相同 |
| 各自 from_pretrain | 本项目 DPO L175 `init_model(from_weight=full_sft)` + L181 `init_model(from_weight=full_sft)` | 两次都加载 full_sft.pth，初始权重也完全相同 |

**为什么 MiniMind 用"各自加载"而不是 deepcopy？**
- deepcopy 需要先加载 policy 到 GPU 再 copy，会**短暂占用 2 倍 GPU 显存**（copy 瞬间要同时存两份）
- "两次独立 from_pretrain"可以按需加载，显存占用更平滑
- 训练时 policy 会被 optimizer 更新，ref_model 因为 `requires_grad_(False)` 永远不变，所以两种初始化方式**最终训练效果完全一致**

---

### Q3：训练 DPO 显存 OOM，怎么调？（4 招）

**答：DPO 因为要同时放 policy + ref 两个模型，天生比 SFT 吃显存。按优先级排序的解决方案：**

1. **① 换 LoRA-DPO（最有效）**：policy model 只训 LoRA 低秩矩阵，其他冻结。
   - 省显存 1：不用存 full policy 的 AdamW 动量和方差（AdamW 占 2×参数量 的额外显存）
   - 省显存 2：如果 ref_model 也用同样的 frozen base，只需要在内存里存一份 backbone + 一份 LoRA，不用两份完整权重
2. **② 调小 batch_size**：DPO 的 batch 已经是 "chosen/rejected 对"，`batch_size=4` 实际是 4 对 = 8 条序列。降到 `batch_size=2` 甚至 `=1`，配合 `accumulation_steps=2/4` 补回来
3. **③ 训更小的模型**：`hidden_size=512 num_layers=8` 大约 30M 参数；如果 OOM 可以降到 `hidden_size=256 num_layers=4`（~5M 参数）先把流程跑通
4. **④ 混合精度 bf16**：DPO 默认已经是 bf16（L131），如果显存还是吃紧可以考虑 `gradient_checkpointing=True`（时间换空间，用额外一次 forward 重算换显存）

---

### Q4：为什么 DPO 不需要 Reward Model？PPO/GRPO 要？

**答：这是 DPO 最伟大的发明——**"把奖励模型的打分逻辑，隐式地合并进 pair 标注里了"**。

| 方法 | 训练范式 | 要不要 Reward Model | 数据形式 | 为什么需要 RM |
|------|---------|-------------------|---------|--------------|
| **PPO / GRPO** | 在线 RL：policy 自己生成答案 → 打分 → 更新 | ✅ 必须要 RM | 只有 prompt（没有好坏答案） | 因为模型要自己生成答案，生成完**必须有打分函数**告诉 policy "这次生成得好不好"，否则没有 reward 信号就没法更新 |
| **DPO** | 离线：用人工标注好的 pair 直接训 | ❌ 不需要 RM | 成对 `{prompt, chosen, rejected}` | 因为人工已经把"哪个好"直接标注好了（chosen = 赢，rejected = 输），DPO 的损失函数直接让 policy 学到 "chosen 要比 rejected 概率更高"，**不需要单独的打分步骤** |

**为什么 DPO 会成为目前主流？**
- PPO 要训 3 个模型（actor + critic + RM），不稳定、超参难调、容易训崩
- DPO 只要 2 个模型（policy + ref，其中 ref 是冻结的 SFT），损失函数稳定、超参少、复现简单
- 代价是 DPO 需要**人工标注成对数据**，但目前开源的 DPO 数据集（UltraChat、WebGPT_pair 等）已经足够丰富，这不是瓶颈

---

## 7. 📝 今日总结

### 一张 9 步流程图 ASCII

```
┌─────────────────────────────────────────────────────────────────────┐
│              train_dpo.py L123-L219 = 9 步主流程                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐              │
│  │ Step 1  │──▶│ Step 2  │──▶│ Step 3  │──▶│ Step 4  │              │
│  │ init_   │   │ MiniMind│   │ dtype   │   │ wandb   │              │
│  │ distrib │   │ Config  │   │ autocast│   │ init    │              │
│  │ 和SFT✅ │   │ 和SFT✅ │   │ 和SFT✅ │   │ 和SFT✅ │              │
│  │ L150-53 │   │ L155-58 │   │ L160-63 │   │ L165-72 │              │
│  └─────────┘   └─────────┘   └─────────┘   └─────────┘              │
│                                 │                                   │
│                                 ▼                                   │
│                         ┌─────────────┐                             │
│                         │   ⭐ Step 5  │ ← 第1处最大不同！           │
│                         │ 2 个模型：   │                             │
│                         │ policy +    │                             │
│                         │ ref(冻结)   │   DPODataset                │
│                         │ + DPODataset│   lr=4e-8 (小25×)           │
│                         │ L174-L189   │   beta=0.1                  │
│                         └──────┬──────┘                             │
│                                │                                    │
│                                ▼                                    │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐              │
│  │ Step 6  │──▶│ Step 7  │──▶│ ⭐Step 8 │──▶│ Step 9  │              │
│  │ ckpt    │   │ DDP包   │   │  train_ │   │ dist.   │              │
│  │ resume  │   │ policy  │   │  epoch  │   │ destroy │              │
│  │ 和SFT✅ │   │ 和SFT✅ │   │ (见下方)│   │ 和SFT✅ │              │
│  │ L191-98 │   │ L200-03 │   │ L205-16 │   │ L218-19 │              │
│  └─────────┘   └─────────┘   └────┬────┘   └─────────┘              │
│                                   │                                  │
│                                   ▼                                  │
│                        ┌────────────────┐                           │
│                        │ train_epoch    │ ← 第2、3、4处不同！        │
│                        │ L54-L121       │                           │
│                        │ 6输入cat拼接   │                           │
│                        │ ref forward    │                           │
│                        │ (no_grad)      │                           │
│                        │ policy forward │                           │
│                        │ dpo_loss       │                           │
│                        └────────────────┘                           │
│                                                                     │
│  9 步里：7 步和 SFT 完全相同（✅），只有 Step5 和 Step8 不同（⭐）      │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 5 处不同对比表（用 ✓✗ 标哪里不同）

| # | 维度 | SFT train_full_sft.py | DPO train_dpo.py | 行号对照 |
|---|------|----------------------|------------------|---------|
| ① | **数据集** | `SFTDataset` ✓单条 | `DPODataset` ✗成对(chosen/rejected) | SFT L129 → DPO L186 |
| ② | **模型数** | 1 个 model ✓ | 2 个：policy(训) + ref(冻结 eval+nograd) ✗ | SFT L125 → DPO L175+L181+L182-183 |
| ③ | **forward 数** | 1 次 forward ✓ | 2 次：ref(no_grad) + policy ✗，4 份 log_probs | SFT L33 → DPO L73-L80 |
| ④ | **损失函数** | CrossEntropyLoss(ignore_index=-100) ✓ | dpo_loss = -logsigmoid(β·(π_ratio-ref_ratio)) ✗ | SFT L33-L34 → DPO L50+L82 |
| ⑤ | **超参 lr** | `lr=1e-6` ✓ | `lr=4e-8` ✗（1/25 倍）+ `beta=0.1` ✗ | SFT L80 → DPO L129+L144 |

---

### 一句话毕业口诀

> **"DPO 两模型，好差对儿比着学，lr 再小 25 倍，忘了 SFT 你就完"**

拆解：
- **"DPO 两模型"** → 第②处不同：policy + 冻结 ref_model
- **"好差对儿比着学"** → 第①+③+④处不同：DPODataset pair 标注 + 两次 forward 算相对 log_ratio + dpo_loss 比偏好
- **"lr 再小 25 倍"** → 第⑤处不同：1e-6 → 4e-8
- **"忘了 SFT 你就完"** → DPO 是在 SFT 基础上的微调，lr 一大就灾难性遗忘，语言能力崩
