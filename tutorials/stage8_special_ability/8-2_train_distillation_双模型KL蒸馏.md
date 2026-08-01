# 第8阶段第2课 train_distillation.py 精读——学生+教师双模型 & α·CE+(1-α)·KL 损失

---

## 1. 🎯 学习目标

学完本课，你将能：

| 目标 | 检验标准 |
|---|---|
| **独立看懂每一行** | 合上课本，能从 L24 讲到 L235，说出每段的作用 |
| **说出 5 处和 full_sft 的不同** | 见第7节对比表，能闭卷默写 |
| **能手算一步 T² KL** | 给定 student_logits、teacher_logits、T=2，算出最终蒸馏损失值 |

---

## 2. 🍎 生活比喻：新老师 vs 特级老师双模型

想象一个 **"新老师拜师"** 的场景：

```
┌──────────────────────────────────────────────────────────────┐
│                     教室：一次训练 step                        │
│                                                              │
│   ┌──────────────┐         每道题：prompt → 写答案              │
│   │  新老师(学生) │──────────────────────────────────┐        │
│   │   Student     │  自己写答案 = student_logits     │        │
│   │  (可训练参数)  │                                  ▼        │
│   └──────────────┘                        ┌──────────────────┐│
│                                           │  同时对改两份答案  ││
│                                           │                  ││
│   ┌──────────────┐                        │ ① 对标准答案(硬标签)││
│   │ 特级老师(教师)│ 默默写参考答案          │   = CE Loss      ││
│   │   Teacher     │ = teacher_logits       │                  ││
│   │ (固定参数不练) │  + 详细答题思路分布     │ ② 对特级老师思路  ││
│   └──────────────┘   (每个选项给分概率)     │   = KL Loss      ││
│                                           │                  ││
│                                           │ 总分 = α·① + (1-α)·②│
│                                           └──────────────────┘│
│                                                              │
│   关键规则：特级老师不讲课、不学习、不改作业。只负责写"带思路的    │
│   参考答案"。改卷子和学习进步，全靠新老师自己（backward 只回传    │
│   学生梯度，老师完全不动）。                                    │
└──────────────────────────────────────────────────────────────┘
```

**为什么"答题思路分布"比硬标答更有价值？**
- 单选题硬标答只告诉你"C是对的"（1个信息）
- 特级老师的分布告诉你"C=0.9, B=0.08, A=0.015, D=0.005"（N个信息）
  - 说明B是"强干扰项"，A和D几乎不可能
  - 新老师不仅学会选C，还**理解了为什么 B 接近正确**
- 这就是 **"软标签比硬标签信息量大 10~100 倍"** 的直觉来源

---

## 3. 📐 核心原理

### 3.1 loss_mask（L48）：哪些 token 参与损失？

```python
# L48
loss_mask = (labels[..., 1:] != -100).float()
```

**为什么要生成这个 mask？**

和 SFT 的 label mask 逻辑完全一致：

| labels 中 token 的值 | 含义 | 是否参与损失 |
|---|---|---|
| `-100` | PAD 填充位 / System 指令位 / User 提问位 | ❌ 不参与 |
| `正常 token id (0~vocab_size-1)` | Assistant 回答的真实内容 | ✅ 参与（乘以 1） |

**为什么要 `[..., 1:]` 右移一位？**

对齐 model_minimind.py 的 causal shift 逻辑：
- 模型预测第 `i` 个位置的 token，实际上是"看了前 i 个 token 后预测下一个"
- 所以 `logits[:, :-1, :]` 对 `labels[:, 1:]`，第 0 个 logit 预测第 1 个 label

---

### 3.2 seq_lengths 归一化思想

完整 SFT 代码里有 `seq_lengths = loss_mask.sum(dim=-1)` 做逐样本归一化，当前简化版在 L75 做了全局归一化：

```python
# L75
ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
```

**原理：每个样本长度不同，除以"真实 token 数"算"平均每个 token 的损失"**

| 样本 | 长度（有效 token） | 不加权总 CE | 平均每个 token CE |
|---|---|---|---|
| 样本 A（短回答） | 10 | 23.5 | **2.35** |
| 样本 B（长回答） | 100 | 210.0 | **2.10** |

如果不除以长度，样本 B 天然损失大 10 倍，梯度被长回答主导 → 不公平。
除以长度后，**每个 token 的平均错误率才是可比的**。

---

### 3.3 ⭐ 蒸馏损失结构：α·CE + (1-α)·KL

和 DPO 的 chosen/rejected 结构不同（那是 L40-45 段的另一种算法），**蒸馏的损失是双路加权**：

```
          Hard Label (Ground Truth)
                │
                ▼
        ┌───────────────┐
        │  CE(student)  │──┐
        └───────────────┘  │  α
                           ├────► Total Loss = α·CE + (1-α)·KL
        ┌───────────────┐  │ (1-α)
        │  KL(student,  │──┘
        │   teacher, T) │
        └───────────────┘
                ▲
                │
       Soft Label (Teacher Softmax/T)
```

- **α = 0**：纯 KL，学生完全模仿教师的"软分布"，不看真实答案
- **α = 1**：纯 CE，和 full_sft 完全一样，教师白加载
- **α = 0.5（默认）**：一半看真实答案，一半看教师思路，Hinton 论文推荐

---

## 4. 💻 源码逐行精解

### 【块 1】distillation_loss（L24-L35）⭐ 核心损失函数

这 12 行是**蒸馏算法的心脏**，一行都不能错。

```python
# L24 定义函数签名
def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
```
**输入形状**：`(N, V)`，N 是"参与计算的 token 总数"（已经用 loss_mask 过滤过了），V 是 vocab。

---

```python
# L25-26 算教师的软概率分布（不参与梯度！）
with torch.no_grad():
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()
```

**⭐ 这两行有 3 层梯度封锁，层层递进：**

| 保护层 | 作用 | 如果没有会怎样？ |
|---|---|---|
| `with torch.no_grad():` | 这一块**所有操作都不录计算图** | 显存翻倍 + 多算一堆没必要的梯度节点 |
| `.detach()` | 再从计算图上**物理剪断**连接 | 双保险：防止 no_grad 上下文嵌套失效时意外泄漏 |
| `teacher_model.eval() + requires_grad_(False)`（L41-43） | 模型级别的冻结（外层锁） | 教师参数本身也不会被更新 |

**为什么 3 层保险？** 因为一旦梯度意外流回教师，就会变成"两个模型互相打架一起训"，蒸馏彻底失效（还可能显存 OOM）。

**为什么除以 temperature T？**
- T > 1 让 softmax **变软**（概率分布更平），暴露教师学到的"暗知识"
- T = 1 就是普通 softmax（和 CE 的硬标签没差多少信息）
- 项目默认 T=1.5（L161）

---

```python
# L28 算学生的 log 概率
student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
```

**⭐ 为什么是 log_softmax 不是 softmax？**

因为 PyTorch 的 `F.kl_div` 有个**最容易踩的大坑**：

> **F.kl_div 的约定：第一个参数必须是 log 概率！第二个参数是普通概率！**
>
> 签名：`F.kl_div(log_prob_input, prob_target, ...)`
>
> 写反了？直接 NaN！或者梯度完全错！

| 写法 | 结果 |
|---|---|
| ✅ `F.kl_div(log_softmax(x), softmax(y))` | 正确 KL(p‖q)，数值稳定 |
| ❌ `F.kl_div(softmax(x), softmax(y))` | 算的是错的东西，大概率 NaN |
| ❌ `F.kl_div(log_softmax(x), log_softmax(y))` | 第二个参数也要是概率，不是 log |

**配合 log_probs 的第二个好处：数值更稳**（softmax 中间值可能下溢成 0，log 空间计算避免）。

---

```python
# L30-34 算 KL 散度
kl = F.kl_div(
    student_log_probs,  # 必须是 log 概率 ⚠️
    teacher_probs,      # 必须是普通概率
    reduction=reduction # 默认 'batchmean' = 求和后除以 batch_size
)
```

**`reduction='batchmean'` 含义**：
- `none`：每个 token 一个 KL 值（形状 N×1）
- `sum`：全部加起来（对总 token 数敏感）
- `batchmean`：sum / N = **平均每个 token 的 KL**（推荐，L35 还要乘 T²）

---

```python
# L35 ⭐ Hinton 论文核心修正
return (temperature ** 2) * kl
```

**这一行 90% 的人写错！** 为什么要乘以 T²？手推梯度：

```
回忆 softmax 梯度公式（单样本）：
  z = logits / T                 （先除以 T）
  p = softmax(z)

  ∂p_i / ∂z_j = p_i * (δ_ij - p_j)   （标准 softmax 梯度）

再对原始 logits z0 = z*T 求导：
  ∂p_i / ∂z0_j = ∂p_i / ∂z_j * ∂z_j / ∂z0_j
               = p_i*(δ_ij-p_j) * (1/T)      ← 量级缩了 1/T

再经过 loss 对 p 求导，梯度整体再缩 1/T：
  总梯度量级 ∝ 1/T²

所以最后要乘 T² 把梯度量级还原回来，保证 CE 和 KL 的梯度在同一尺度！
```

**记忆口诀**：软 logits 除了两次 T，梯度就缩 T² 倍，最后必须再乘回去。

---

### 【块 2】train_epoch（L38-L134）

```python
# L38 函数签名（多了 teacher_model, alpha, temperature）
def train_epoch(epoch, loader, iters, teacher_model, lm_config_student, start_step=0, wandb=None, alpha=0.0, temperature=1.0):
```

---

```python
# L41-L43 教师模型切换到 eval + 冻结参数
if teacher_model is not None:
    teacher_model.eval()           # ① 不启用 dropout / batchnorm 训练模式
    teacher_model.requires_grad_(False)  # ② 教师所有参数不分配梯度缓存
```

**3 句话理解这两行的显存节省：**

1. `.eval()`：关闭 Dropout（推理模式不随机丢神经元），不做 BatchNorm 的 running_mean 更新
2. `.requires_grad_(False)`：PyTorch 不为教师参数分配 `grad` 张量 → 参数量 768dim 的教师，省 ~30% 显存
3. 加上后面 `torch.no_grad()`（L60）连计算图节点都不建 → 反向图节点少一半，**显存总共省 40%~50%**

---

```python
# L45-L47 取数据，搬到 GPU
for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    input_ids = input_ids.to(args.device)
    labels = labels.to(args.device)

# L48 ⭐ loss_mask：标记"哪些 token 要算损失"（Assistant 回答部分=1，其余=0）
loss_mask = (labels[..., 1:] != -100).float()
```
`labels[..., 1:]` 右移一位，和 `logits[..., :-1]` 对齐。

---

```python
# L49-L51 设置余弦退火学习率（和 SFT 一样）
lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
for param_group in optimizer.param_groups:
    param_group['lr'] = lr
```

---

```python
# L53-L56 学生模型 forward（正常建图，要算梯度）
with autocast_ctx:                       # 混合精度（bf16/fp16）
    res = model(input_ids)               # 学生前向，建完整计算图
    student_logits = res.logits[..., :-1, :].contiguous()  # 最后一个 token 不要（没 label）
```

**形状检查点**：
- `input_ids`: `(B, S)`
- `res.logits`: `(B, S, V_student)`
- `student_logits`: `(B, S-1, V_student)`

---

```python
# L58-L63 教师模型 forward（no_grad，不建图！）
if teacher_model is not None:
    with torch.no_grad():                                     # ⚡ 完全不录计算图
        teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()
        vocab_size_student = student_logits.size(-1)          # 取学生 vocab 大小
        teacher_logits = teacher_logits[..., :vocab_size_student]  # 截断对齐
```

**L62-63 的截断逻辑是什么场景？**

| 场景 | 教师 vocab | 学生 vocab | 截断结果 |
|---|---|---|---|
| 常规同构 | V=6400 | V=6400 | `[..., :6400]` = 全取，**没有任何信息损失** |
| 大词表教师 → 小词表学生 | V=15000 | V=6400 | 只取前 6400 维，丢掉低频词（假设词表前半是共享的） |

> **前提假设**：教师和学生用同一个 tokenizer 训的，词表顺序完全一致 → 前 V_student 维就是对齐的。

---

```python
# L66-L77 计算 Ground-Truth CE Loss（和 full_sft 一样）
shift_labels = labels[..., 1:].contiguous()   # (B, S-1)
loss_mask_flat = loss_mask.view(-1)           # 展平 (B*(S-1),)
ce_loss = F.cross_entropy(
    student_logits.view(-1, student_logits.size(-1)),  # (B*(S-1), V)
    shift_labels.view(-1),                             # (B*(S-1),)
    ignore_index=-100,                                 # PAD 位置不计入
    reduction='none'                                   # 每个 token 单独算，后面 mask 加权
)
# L75 加权求和归一化（除以"真实 token 数"）
ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
# L76-77 MoE 额外 aux_loss（路由负载均衡正则项）
if lm_config_student.use_moe: ce_loss = ce_loss_raw + res.aux_loss
else: ce_loss = ce_loss_raw
```

---

```python
# L79-L87 计算 Distillation Loss
if teacher_model is not None:
    distill_loss = distillation_loss(
        # ⭐ 关键：只用 loss_mask_flat == 1 的 token 算 KL
        # 和 CE Loss 完全同一组样本，保证公平
        student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],
        teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
        temperature=temperature
    )
else:
    distill_loss = torch.tensor(0.0, device=args.device)
```

**`[loss_mask_flat == 1]` 布尔索引**：把 `(B*(S-1), V)` 过滤成 `(N_valid, V)`，N_valid 就是 batch 里所有 Assistant 回答 token 总数。

---

```python
# L89-L90 ⭐ 总损失：α·CE + (1-α)·KL，最后统一除以 accumulation_steps
loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps
```

**为什么 `/accumulation_steps` 除在最后？**

数学上等价：
- `(a*CE + b*KL)/k` = `a*(CE/k) + b*(KL/k)`
- 比例不变，只做一次除法更高效
- 和 full_sft 的梯度累积逻辑**完全统一**（scaler/backward/step 代码不用改）

---

```python
# L92-L99 反向 + 梯度裁剪 + 优化器.step（和 SFT 一样）
scaler.scale(loss).backward()                     # 反向：梯度只回传到学生模型（教师requires_grad=False）

if (step + 1) % args.accumulation_steps == 0:     # 累积够 N 步再更新
    scaler.unscale_(optimizer)                    # 反缩放 fp16 梯度
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 防梯度爆炸
    scaler.step(optimizer)                        # ⚡ 只 step 学生的 optimizer！
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
```

**注意**：L205 定义的 `optimizer = optim.AdamW(model.parameters(), ...)` 只有学生参数 → 教师参数天生不更新。

---

```python
# L101-L119 日志打印 + wandb（比 SFT 多了 distill loss）
if step % args.log_interval == 0 or step == iters - 1:
    spend_time = time.time() - start_time
    current_loss = loss.item() * args.accumulation_steps
    current_ce_loss = ce_loss_raw.item()
    current_aux_loss = res.aux_loss.item() if lm_config_student.use_moe else 0.0
    current_lr = optimizer.param_groups[-1]['lr']
    eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
    
    # L109 比 SFT 多打印了 distill loss
    Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, ce: {current_ce_loss:.4f}, aux_loss: {current_aux_loss:.4f}, distill: {distill_loss.item():.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
    
    if wandb:
        wandb.log({
            "loss": current_loss,
            "ce_loss": current_ce_loss,
            "aux_loss": current_aux_loss,
            "distill_loss": distill_loss.item() if teacher_model is not None else 0.0,  # 新增
            "learning_rate": current_lr,
            "epoch_time": eta_min
        })
```

---

```python
# L121-L131 保存 checkpoint（只存学生！和 full_sft 一样）
if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
    model.eval()
    moe_suffix = '_moe' if lm_config_student.use_moe else ''
    ckp = f'{args.save_dir}/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth'
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    raw_model = getattr(raw_model, '_orig_mod', raw_model)
    state_dict = raw_model.state_dict()
    torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
    lm_checkpoint(lm_config_student, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
    model.train()
    del state_dict

# L133 清显存
del input_ids, labels, loss_mask, res, student_logits, ce_loss, distill_loss, loss
```

**教师模型从不保存**：训练结束它就是"用完的参考答案"，发布时只带学生模型。

---

### 【块 3】主流程（L136-L235）

和 full_sft 对比的 **9 步标准流程**（只有第 5 步不一样！）：

| 步骤 | full_sft | train_distillation（当前文件） |
|---|---|---|
| 1. 初始化环境 DDP + seed | ✅ 相同 | ✅ L167-L170 相同 |
| 2. 配置目录 + Config | ✅ 1 个 MiniMindConfig | ✅ L172-L176 **2 个 Config**（student + teacher） |
| 3. 混合精度 autocast | ✅ 相同 | ✅ L178-L181 相同 |
| 4. wandb | ✅ 相同 | ✅ L183-L190 相同（只是项目名不同） |
| 5. 定义模型 + optimizer | ✅ 1 个 model | ✅ **L192-L205 2 个 model，教师要 .eval()+冻结** |
| 6. 从 ckp 恢复 | ✅ 相同 | ✅ L207-L214 相同 |
| 7. DDP 包模型 | ✅ 相同 | ✅ L216-L219 相同（**只包学生，教师不包**） |
| 8. 训练循环 train_epoch | ✅ 参数少 | ✅ L221-L232 多传 teacher_model, alpha, T |
| 9. 清理 DDP | ✅ 相同 | ✅ L234-L235 相同 |

**L192-L201 "学生+教师"双模型的核心 8 行：**

```python
# L193 初始化学生模型（可训练）
model, tokenizer = init_model(lm_config_student, args.from_student_weight, device=args.device)
if args.use_compile == 1:
    model = torch.compile(model)
    Logger('torch.compile enabled')
Logger(f'学生模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')

# L198 初始化教师模型（已经训好的"大模型"，拿来当参考答案）
teacher_model, _ = init_model(lm_config_teacher, args.from_teacher_weight, device=args.device)
teacher_model.eval()                     # 推理模式
teacher_model.requires_grad_(False)      # 永久冻结
Logger(f'教师模型总参数量：{sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} M')
```

**L174-L175 两个 Config 的结构差异**：

```python
lm_config_student = MiniMindConfig(
    hidden_size=args.student_hidden_size,   # 默认 512
    num_hidden_layers=args.student_num_layers,  # 默认 8 层
    use_moe=bool(args.use_moe)
)
lm_config_teacher = MiniMindConfig(
    hidden_size=args.teacher_hidden_size,   # 默认 768（学生 1.5×）
    num_hidden_layers=args.teacher_num_layers,  # 默认 16 层（学生 2×）
    use_moe=bool(args.use_moe)
)
```

参数量估算（近似）：教师 ≈ 学生的 **3 倍**（768²/512² × 16/8 = 2.25×2 = 4.5×，取 3~4 倍合理），这才体现"大教小"。

---

## 5. 🔧 动手实验：30 行迷你蒸馏（CPU 可跑）

直接复制运行，感受 alpha 加权和 T² 修正：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ========= 1. 构造 tiny 学生和教师 =========
torch.manual_seed(42)
vocab = 6
student = nn.Linear(vocab, vocab)           # 学生：默认随机初始化
teacher = nn.Linear(vocab, vocab)           # 教师：手动把 weight 设成"更极端值"→ softmax 更尖锐

# 手动强化教师的权重（标准差 x3），让教师输出分布"更有信心"
with torch.no_grad():
    teacher.weight.mul_(3.0)
    teacher.bias.mul_(3.0)

# ========= 2. 造数据 =========
# batch=2, seq=3, embed_dim=6
x = torch.randn(2, 3, vocab)                  # (B=2, seq=3, V=6)
y = torch.randint(0, vocab, (2, 3))           # 硬标签 (2,3)
T = 2.0                                       # 蒸馏温度
alpha = 0.5                                   # CE 权重

# ========= 3. 前向 =========
student_logits = student(x)                   # (2, 3, 6)
with torch.no_grad():
    teacher_logits = teacher(x)               # (2, 3, 6)

# ========= 4. 算 CE Loss =========
ce = F.cross_entropy(
    student_logits.view(-1, vocab),           # (6, 6)
    y.view(-1)                                # (6,)
)

# ========= 5. 算 Distillation Loss（带 T² 修正） =========
def distillation_loss(s_logits, t_logits, T):
    with torch.no_grad():
        t_probs = F.softmax(t_logits / T, dim=-1).detach()
    s_log_probs = F.log_softmax(s_logits / T, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction='batchmean')
    return (T ** 2) * kl

kl_distill = distillation_loss(
    student_logits.view(-1, vocab),
    teacher_logits.view(-1, vocab),
    T
)

# ========= 6. 不同 alpha 下的总损失 =========
total_alpha_05 = alpha * ce + (1 - alpha) * kl_distill
total_alpha_0 = 0.0 * ce + 1.0 * kl_distill   # 纯 KL
total_alpha_1 = 1.0 * ce + 0.0 * kl_distill   # 纯 CE (= full_sft)

# ========= 7. 打印 5 个关键值 =========
print(f"📊 迷你蒸馏实验结果（T={T}, 默认 alpha={alpha}）：")
print(f"  ① CE Loss（学生对硬标签）           = {ce.item():.4f}")
print(f"  ② KL Distill（学生对教师软标签, T²修正） = {kl_distill.item():.4f}")
print(f"  ③ Total Loss (α=0.5)               = {total_alpha_05.item():.4f}")
print(f"  ④ Total Loss (α=0，纯模仿教师)       = {total_alpha_0.item():.4f}")
print(f"  ⑤ Total Loss (α=1，纯SFT不蒸馏)      = {total_alpha_1.item():.4f}")
print()
print("💡 观察：")
print("  - ③ 应该在 ④ 和 ⑤ 之间（加权平均的意义）")
print("  - ⑤ = ①，验证了 α=1 时确实退化成 full_sft")
print("  - 把 T 改成 1.0 再跑一遍，② KL 的尺度会变化（T 越小分布越硬）")
```

**典型输出分析**：
- ② KL 一般比 ① CE 小一点（因为 KL 是学"相对分布"，CE 是学"硬 0/1 标签"）
- ③ 总损失 ≈ 0.5×① + 0.5×②，刚好落在中间
- 读者可以改 `T=1.0` 或 `T=4.0` 看 KL 怎么变：T 越大分布越平 → KL 越小

---

## 6. ❓ 检查问题（4 道 + 答案）

### Q1：蒸馏训练时 teacher_model 为什么要双重保护（torch.no_grad() 加上 .detach()）？省显存原理是什么？

**答案**：

| 保护措施 | 作用 | 省显存的点 |
|---|---|---|
| `.requires_grad_(False)`（L43/L200） | 教师参数不存 `grad` 张量 | 省 ~30% 显存（少了一整套参数梯度） |
| `with torch.no_grad():`（L60） | 教师 forward **完全不录计算图节点** | 反向图只有学生节点 → 少一半中间激活缓存 → **再省 10%~20%** |
| `.detach()`（L26） | 物理剪断可能残留的计算图连接 | 双保险：防止上下文嵌套失效时意外泄漏梯度（保险不是性能项，但必须加） |

**总结**：反向计算图只有学生，节点数少一半 → 训练显存**总共省 40% 左右**。

---

### Q2：如果学生和教师 vocab 一样（V_student = V_teacher），L62-63 的截断会损失信息吗？

**答案**：**完全不会**。

```python
teacher_logits = teacher_logits[..., :vocab_size_student]
```
- 当 `V_student = V_teacher = 6400`，切片 `[..., :6400]` 就是取全部维度
- 等价于没切，只是做了一次"浅拷贝视图"，没有任何数值损失
- 这么写是为了兼容"大词表教师 → 小词表学生"的异构场景，同构场景下是 no-op（无操作）

---

### Q3：α=0 和 α=1 时，蒸馏分别退化成什么？真实场景推荐哪个？

**答案**：

| α 值 | 总损失公式 | 退化结果 | 真实场景推荐吗？ |
|---|---|---|---|
| **α = 0** | `loss = 0·CE + 1·KL = KL` | **纯知识蒸馏**：学生完全模仿教师的"软分布"，不看真实标准答案 | ❌ 不推荐！学生只会"照猫画虎"，容易学到老师的坏习惯（hallucination、偏见） |
| **α = 1** | `loss = 1·CE + 0·KL = CE` | **纯 Full-SFT**：和 train_full_sft.py 完全等价，教师白加载（浪费显存） | ❌ 白做蒸馏，不如直接跑 full_sft 省教师那份显存 |
| **α = 0.3~0.7（默认 0.5）** | `loss = 0.5·CE + 0.5·KL` | **CE + KL 混合**：一半跟真实答案对齐，一半学教师暗知识 | ✅ Hinton 论文推荐区间。兼顾"不犯错（看标答）+学得快（学老师）" |

**直觉**：α=0 像"抄同学作业不看课本"，α=1 像"只看课本不听课"，α=0.5 像"认真听课+课后对照课本复习"。

---

### Q4：为什么 train_distillation 不训练 teacher？也不保存 teacher 的 checkpoint？

**答案**：

这是 **Teacher-Student 蒸馏的基本设定**：

```
教师模型的身份 = "已经毕业、教了30年的特级老师"
                  ↑
        它的参数是"经过 Pretrain + SFT 完全训好的"
        （L198 from_teacher_weight 加载的就是 full_sft 的最终权重）
```

| 问题 | 解释 |
|---|---|
| **为什么不训 teacher？** | Teacher 是"参考答案的来源"，如果训练过程中它也在变 → 参考答案越改越乱，学生不知道该学啥（变成"两个模型互相对抗"，不是蒸馏） |
| **为什么不存 teacher checkpoint？** | 发布时我们只要**学生模型**（小、快、便宜）。Teacher 是训练阶段的"助教工具"，训完就扔掉。就像考完试不需要把老师一起打包带走 |

**记忆**：蒸馏是"单向知识迁移"，方向固定 Teacher → Student，绝不反着来。

---

## 7. 📝 今日总结

### 7.1 蒸馏 train_epoch 数据流转大图（ASCII）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          train_epoch 一步数据流转图                           │
│                                                                             │
│  prompt (input_ids + labels, B×S)                                           │
│         │                                                                   │
│         ├─────────────────────────────────────────────────────────────┐     │
│         │                                                             │     │
│         ▼                                                             ▼     │
│  ┌──────────────────┐      可训练建图           ┌──────────────────────┐    │
│  │ 学生 model()     │──────────────────────────▶│ student_logits       │    │
│  │ (requires_grad=T)│   autocast_ctx 混合精度    │ (B, S-1, V_student)  │    │
│  └──────────────────┘                           └───────────┬──────────┘    │
│                                                             │               │
│                                                             │               │
│  ┌──────────────────┐      冻结不建图            ┌──────────▼──────────┐    │
│  │ 教师 teacher_model│──────────────────────────▶│ teacher_logits       │    │
│  │ (requires_grad=F)│   torch.no_grad() ⚡       │ (B, S-1, V_teacher)  │    │
│  │     .eval()      │                            └──────────┬──────────┘    │
│  └──────────────────┘  【不录任何计算图！省显存 40%】          │ 截断对齐      │
│                                                             ▼               │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                         计算双路损失                                 │   │
│  │                                                                      │   │
│  │  ┌─────────────────────┐    ┌─────────────────────────────┐         │   │
│  │  │ ① Ground-Truth CE   │    │ ② KL Distillation (L24-35)  │         │   │
│  │  │                     │    │                             │         │   │
│  │  │ student_logits      │    │ teacher_probs = softmax(t/T)│         │   │
│  │  │   vs                │    │   .detach() ✂️              │         │   │
│  │  │ hard labels (y)     │    │ student_log_probs =         │         │   │
│  │  │                     │    │   log_softmax(s/T)          │         │   │
│  │  │ reduction='none'    │    │ F.kl_div(log, prob) ⚠️      │         │   │
│  │  │ * loss_mask_flat    │    │ return ⭐ T² × kl           │         │   │
│  │  │ / 真实token数       │    │   （Hinton 梯度还原修正）    │         │   │
│  │  └─────────┬───────────┘    └───────────────┬─────────────┘         │   │
│  │            │                                │                       │   │
│  │            ▼          α加权合并             ▼                       │   │
│  │     ce_loss_raw                   distill_loss                      │   │
│  │            │                                │                       │   │
│  │            └─────────────┬──────────────────┘                       │   │
│  │                          ▼                                          │   │
│  │     loss = (α·CE + (1-α)·KL) / accumulation_steps                   │   │
│  └──────────────────────────┬───────────────────────────────────────────┘   │
│                             │                                               │
│                             ▼                                               │
│                   scaler.scale(loss).backward()                             │
│                             │                                               │
│                             ▼  【梯度只回传到学生！】                        │
│                    ┌──────────────────┐                                     │
│                    │ optimizer.step()  │  只更新学生参数                    │
│                    │  (学生专属 AdamW) │  教师参数完全不动 ❄️              │
│                    └──────────────────┘                                     │
│                             │                                               │
│                             ▼                                               │
│                    保存学生 checkpoint（教师不存）                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 7.2 T² 修正口诀（3 句话背诵）

```
logits 先除 T，softmax 变软，梯度缩了 1/T²
最后乘 T²，梯度还原回来，CE 和 KL 同一尺度
```

**手算 T² 直觉题**：
> 如果 T=2，`softmax(z/2)` 的梯度是 `softmax(z)` 的几倍？
> → 1/4（= 1/T²），所以最后总损失要 ×4 还原。

---

### 7.3 和 full_sft 的 5 处核心不同对比表（闭卷考）

| 对比维度 | train_full_sft.py | train_distillation.py |
|---|---|---|
| **① 模型数量** | 1 个（可训练） | 2 个（学生可训练 + 教师冻结）|
| **② Config 数量** | 1 个 MiniMindConfig | 2 个（lm_config_student + lm_config_teacher，默认 512d8l vs 768d16l）|
| **③ 损失函数结构** | 单路：仅 `CE Loss` | 双路加权：`α·CE + (1-α)·KL(T)`，KL 带 `T²` 修正（L35）|
| **④ 教师前向模式** | 无教师 | 双重保护：`with torch.no_grad()` + 外层`.requires_grad_(False)` + `.eval()`（L41-43, L60）|
| **⑤ 日志/保存** | 只 log ce_loss，存学生模型 | **多 log 一个 distill_loss**（L109, L116），但 checkpoint **仍然只存学生**（教师用完即弃）|

---

**🎓 本课结束，你掌握了吗？**

- 能闭卷说出上表 5 处不同 = 通过
- 能手算 T=2 时 T²=4，解释为什么要乘 = 通过
- 能解释 `F.kl_div(log_probs, probs)` 第一个参数必须是 log 的坑 = 通过
- 能在动手实验里改 T 和 alpha 观察数值变化 = 通过

下一课：DPO 偏好优化（RLHF 的替代方案，用人的好恶直接训模型）。
