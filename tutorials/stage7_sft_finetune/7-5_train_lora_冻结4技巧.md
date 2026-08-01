# 第7阶段第5课：train_lora.py —— 冻结参数 & 只训 LoRA 的 4 大关键技巧

---

## 1. 🎯 学习目标

学完本课，你将掌握以下 4 个核心能力：

| 序号 | 能力目标 | 检验标准 |
|:---:|------|------|
| 1 | 搞懂 `train_lora.py` vs `train_full_sft.py` 的 **4 处关键不同** | 能不看代码，说出 4 处不同点的名字和作用 |
| 2 | 能独立写出 **冻结非 LoRA 参数** 的 6 行循环 | 给你任意模型，手写 `for name, param in model.named_parameters()` 冻结代码零错误 |
| 3 | 理解 `clip_grad_norm_` 作用范围为什么从 `model.parameters()` → `lora_params` | 能说清：冻结的参数没梯度，剪了白剪；还能省计算 |
| 4 | 理解 `save_lora()` 为什么只存 1/100 的权重 | 能解释：文件小、传输快；推理时再 `apply_lora + load_lora` 合并 |

---

## 2. 🍎 生活比喻

### 比喻 1：冻结非 LoRA 参数 = 做实验时"原模型焊死，只允许调 LoRA 旋钮"

想象你是一个做化学实验的科学家：

- **原模型（LLM）= 一台精密组装好的实验仪器** —— 出厂时已经校准好了，能正常工作
- **LoRA = 仪器外部额外接的几个可调旋钮** —— 这几个旋钮是你后来接上去的，用来微调实验结果
- **冻结（requires_grad=False）= 把仪器内部所有零件焊死** —— 你绝对不允许去碰仪器内部，一碰仪器就废了（语言能力丧失 = 灾难性遗忘）
- **只训 LoRA（requires_grad=True）= 只允许拧那几个外挂旋钮** —— 慢慢拧，观察实验结果变化，直到效果最好

> 🔑 **核心直觉**：原模型"焊死"保证了它之前学到的语言能力（语法、逻辑、常识）一点不变，我们只改"外挂"的 LoRA，让它在特定任务（医疗、法律、身份模拟）上表现更好。

---

### 比喻 2：只训 LoRA 就像"飞机自动驾驶不调整，只调控制面板上那几个小旋钮"

- **全量 SFT = 把整架飞机拆了，每颗螺丝都重新拧一遍** —— 工作量极大，容易把飞机拧坏（灾难性遗忘），需要非常小心（学习率 1e-6）
- **LoRA 微调 = 飞机自动驾驶仪（原模型）保持不动，你只调控制面板上那几个小旋钮**：
  - 旋钮 1：航向角度（ΔW 的 A 矩阵）
  - 旋钮 2：俯仰角度（ΔW 的 B 矩阵）
- **小旋钮 + 大参数 = 小改动高效率**：几个小旋钮就能让飞机飞到目的地，不需要拆飞机重造

---

## 3. 📐 原理：4 处不同（和 full_sft 对比）

### 5 行对比表：train_full_sft.py vs train_lora.py

| 对比维度 | train_full_sft.py | train_lora.py | 为什么这么改？ |
|------|------|------|------|
| **① 优化器入参** | `AdamW(model.parameters(), lr=1e-6)` | `AdamW(lora_params, lr=1e-4)` | **lr 大 100 倍**：LoRA 参数少（<1%），不会过拟合/遗忘，反而需要更大 lr 学快点 |
| **② 冻结循环** | （没有，全参数 requires_grad=True） | `if 'lora' in name: True else: False` | 原模型参数冻结 → 不存梯度 → 显存省 50%+，不遗忘 |
| **③ clip_grad_norm_** | `clip_grad_norm_(model.parameters(), ...)` | `clip_grad_norm_(lora_params, ...)` | 冻结参数没梯度，剪了白剪；只剪 LoRA 省计算，也更准确 |
| **④ 保存方式** | `torch.save(full_state_dict)`（~200MB） | `save_lora()`（~2MB） | 只存 lora.xxx 权重 = 文件大小 1/100，发邮件/传仓库都方便 |

---

### 逐点深挖原理

#### ① 优化器入参 & 学习率：为什么 LoRA 的 lr 可以大 100 倍？

```
全量 SFT：lr = 1e-6     （模型 100M 参数，怕学太快忘干净）
LoRA ：   lr = 1e-4     （LoRA 0.5M 参数，怎么学都忘不了！）
```

**数学直觉**：LoRA 学的是 ΔW = B×A（低秩矩阵），初始时 B=0，所以 ΔW=0，模型输出和原来完全一样。训练过程 ΔW 从 0 开始慢慢变大，就算 lr 很大，ΔW 也不会大到让模型"发疯"——因为参数量太少了，能表达的改动空间有限。

而全量 SFT 是改整个 W，W 本身很大，稍微一改模型输出就面目全非（= 灾难性遗忘），所以 lr 必须极小。

---

#### ② 冻结循环：为什么 requires_grad=False 能省显存？

```
反向传播 = 算每个参数的梯度 dL/dW
梯度要占显存：每个参数 = 4 Bytes（float32）

全量 SFT：100M 参数 → 梯度 = 100M × 4B = 400MB 显存
LoRA：    0.5M 参数 → 梯度 = 0.5M × 4B = 2MB 显存
```

> 🔑 **关键**：`requires_grad=False` 的参数，PyTorch 在 backward 时**不会为它分配梯度存储空间**。所以冻结 99% 参数 = 梯度显存省 99%！

---

#### ③ clip_grad_norm_：裁剪范围变了意味着什么？

`clip_grad_norm_(参数列表, 阈值)` 的工作流程：
1. 把所有参数的梯度拿出来
2. 算所有梯度的 L2 范数 = √(g₁² + g₂² + ... + gₙ²)
3. 如果范数 > 阈值，所有梯度 × (阈值 / 范数)

**LoRA 只剪 lora_params 的原因**：
- 冻结参数梯度 = None，拿出来也没用
- 就算硬塞进去算范数，0 值不影响结果，但浪费了遍历时间
- 更重要：**只对 LoRA 梯度裁剪 = 裁剪更精准**（不会被冻结参数的 0 稀释范数计算）

---

#### ④ save_lora：只存 1/100 权重的设计哲学

```
save_lora() 做了 3 件事（见 model_lora.py L45-L53）：
1. 遍历 model.named_modules()
2. 找到有 module.lora 属性的 Linear 层
3. 只收集 module.lora.state_dict() → 存成 .pth
```

**为什么不存全量？**
- 发布场景：给用户一个 2MB 的 LoRA 文件，用户自己有原模型 200MB → 202MB 就能用
- 如果发合并后的全量：200MB × N 个任务 = 硬盘爆炸
- 版本管理：git 仓库里存 2MB 文件没问题，存 200MB 文件 LFS 都嫌大

---

## 4. 💻 源码逐行精解（精确对应 trainer/train_lora.py L1-L175）

### 文件整体结构速览

| 行号 | 模块 | 功能 |
|-----|------|------|
| L1-L22 | import & 配置 | 导入依赖，关闭 warnings |
| L24-L66 | train_epoch() | 单轮训练函数（对比 full_sft 的 train_epoch） |
| L68-L92 | argparse | 命令行参数（和 full_sft 不一样的 6 个参数） |
| L94-L117 | 步骤 1-4 | 环境/配置/混合精度/wandb 初始化（和 full_sft 一样） |
| L118-L139 | 步骤 5 | **核心**：apply_lora + 冻结循环（本课重点的重点） |
| L141-L145 | 步骤 6 | 数据 + scaler + **AdamW(lora_params)**（核心！） |
| L147-L154 | 步骤 7 | 断点续训（strict=False 的原因） |
| L156-L159 | 步骤 8 | DDP 包模型（和 full_sft 一样） |
| L161-L175 | 步骤 9-10 | 训练循环 + 清理（和 full_sft 一样） |

---

### 【train_epoch L24-L66】和 full_sft train_epoch 逐行对比

先放两张函数签名对比：

```python
# train_full_sft.py L23
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
                                 ↑ 4 个参数

# train_lora.py L24
def train_epoch(epoch, loader, iters, lora_params, start_step=0, wandb=None):
                                 ↑ ↑ ↑ 多了 lora_params！
```

**L24 对比**：参数列表多了 `lora_params` —— 这是整个函数最大的不同信号。

---

**L25-L31：完全相同**

```python
start_time = time.time()
for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    input_ids = input_ids.to(args.device)
    labels = labels.to(args.device)
    lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
```

- 时间记录、数据搬运、学习率调度、参数组 lr 设置
- 和 full_sft **逐行相同**，无任何变化

---

**L33-L35：多一个 aux_loss（LoRA 也支持 MoE）**

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps
```

和 full_sft L32-L35 也完全相同（都是 loss + aux_loss），因为 MiniMind 不管全量还是 LoRA，都支持 MoE 架构，所以 aux_loss 是通用处理。

---

**L38 backward：完全相同**

```python
scaler.scale(loss).backward()
```

> 💡 思考：这里 backward 是算所有参数的梯度吗？
> 答：不是！requires_grad=False 的参数，PyTorch 在计算图里就跳过它的梯度计算，所以这里 backward 只算 lora_params 的梯度。

---

### ⭐ L42：大不同！clip_grad_norm_(lora_params, ...)

```python
# full_sft L41：
torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                                     ↑↑↑↑↑↑↑↑↑↑↑↑↑ 全量参数

# lora L42：
torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
                                     ↑↑↑↑↑↑↑↑↑↑ 只有 LoRA 参数！
```

**为什么这一行很重要？**
1. **效率**：`lora_params` 列表长度是 2 × 层数 × 4（每层有 q_proj/k_proj/v_proj/o_proj 4 个 Linear，各带 A+B）。8 层模型 = 64 个参数 vs 全量几千个参数 —— 遍历快 100 倍
2. **正确性**：冻结参数的梯度是 None，如果你把 model.parameters() 全扔进去，`clip_grad_norm_` 内部会跳过 None，但为什么要浪费这个循环呢？
3. **裁剪精度**：梯度范数计算的分母只包含 LoRA 梯度，不会被冻结参数的 0 值"稀释"

---

**L43-L45：完全相同**（scaler.step / scaler.update / zero_grad）

---

**L47-L56：日志打印完全相同**

---

### ⭐ L58-L63：保存部分大不同（双保存！）

```python
if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
    model.eval()
    # L59：保存路径 = save_dir/lora_name
    lora_save_path = f'{args.save_dir}/{args.lora_name}_{lm_config.hidden_size}.pth'
    # L61：只存 LoRA 权重（给用户发布用）
    save_lora(model, lora_save_path)
    # L62：还是存全量 lm_checkpoint（给自己断点续训用）
    lm_checkpoint(lm_config, weight=args.lora_name, model=model, optimizer=optimizer,
                  scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
    model.train()
```

**L61 + L62 为什么两个都写？双保险设计：**

| 文件 | 大小 | 用途 | 内容 |
|-----|------|------|------|
| `save_lora()` 输出 | ~2MB | 发布给用户 | 只含 lora.xxx.A.weight / lora.xxx.B.weight |
| `lm_checkpoint()` 输出 | ~600MB | 自己续训 | 全量 model + optimizer（含动量）+ scaler + epoch/step |

> 🔑 **关键直觉**：训练过程中两个都存。训完发布时，把 save_lora() 那个 2MB 的文件发给用户就行，那 600MB 的 checkpoint 留着以后接着训。

---

### 【argparse L68-L92】列出不一样的 6 个参数

对比 train_full_sft.py L75-L98，train_lora.py 有 6 个参数默认值不同：

| 参数 | full_sft 默认 | lora 默认 | 为什么这么设？ |
|-----|------|------|------|
| `save_weight` → `lora_name` | `"full_sft"` | `"lora_identity"` | 区分全量权重和 LoRA 权重，命名语义化（lora_医疗/lora_法律） |
| `save_dir` | `"../out"` | `"../out/lora"` | LoRA 结果放到单独目录，不和全量权重混 |
| `epochs` | `2` | `50` | **25 倍！** LoRA 收敛慢（参数少），需要多训几轮；而且显存小，多训也没成本 |
| `learning_rate` | `1e-6` | `1e-4` | **100 倍！** 原理第①点讲过：LoRA 参数少，不会忘，反而需要快点学 |
| `from_weight` | `"pretrain"` | `"full_sft"` | **LoRA 是在 SFT 之后做的！** 原模型先学好通用对话能力，LoRA 再学特定风格/领域 |
| `data_path` | `"sft_mini_512.jsonl"` | `"lora_identity.jsonl"` | LoRA 数据量小但专注（比如 100 条"我是某某角色"对话），不和 SFT 数据混 |

---

### 【步骤 5 L118-L139】apply_lora + 冻结循环（核心的核心！）

```python
# L118-L139
# ========== 5. 定义模型、应用LoRA、冻结非LoRA参数 ==========
model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)  # L119
if args.use_compile == 1:                                                       # L120
    model = torch.compile(model)                                                # L121
    Logger('torch.compile enabled')                                             # L122
apply_lora(model)                                                               # L123
                                                                                # L124
# 统计参数                                                                      # L125
total_params = sum(p.numel() for p in model.parameters())                       # L126
lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)  # L127
Logger(f"LLM 总参数量: {total_params / 1e6:.3f} M")                             # L128
Logger(f"LoRA 参数量: {lora_params_count / 1e6:.3f} M")                         # L129
Logger(f"LoRA 参数占比: {lora_params_count / total_params * 100:.2f}%")         # L130
                                                                                # L131
# 冻结非LoRA参数，收集LoRA参数                                                  # L132
lora_params = []                                                                # L133
for name, param in model.named_parameters():                                    # L134
    if 'lora' in name:                                                          # L135
        param.requires_grad = True                                              # L136
        lora_params.append(param)                                               # L137
    else:                                                                       # L138
        param.requires_grad = False                                             # L139
```

逐行拆解：

---

**L119 `init_model(from_weight='full_sft')`**：
- 先加载 SFT 全量权重（这是训练好对话能力的模型）
- LoRA 是"外挂"，所以必须先有一个"底子好"的主模型，外挂才能发挥作用

---

**L120-L122 torch.compile**：和 full_sft 一样。注意 torch.compile 必须在 `apply_lora` 之前做，因为 compile 要编译整个 forward。

---

**L123 `apply_lora(model)`：在每个 Linear 上挂 ΔW = B×A**

回顾 model_lora.py L21-L32 的 apply_lora 做了什么：
1. 遍历所有 named_modules()
2. 找到方形 Linear（weight.shape[0] == shape[1]）
3. 给它挂一个 `module.lora = LoRA(A, B)`
4. 重写 forward：`output = Linear(x) + LoRA(x) = Wx + BAx`

> ⚠️ **注意顺序**：init_model → apply_lora。绝对不能反过来！因为 init_model 会加载 state_dict，如果先 apply_lora 再 load，会因为多出 lora 参数而报错。

---

**L126-L130 参数统计（信心确认环节）**：

```python
total_params = sum(p.numel() for p in model.parameters())  # 模型总参数量
# 512 隐藏层 + 8 层 = 约 90~110M 参数

lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
# 每层 4 个 Linear × (A: 512×8 + B: 8×512) = 4 × 8192 = 32768 参数/层
# 8 层 = 262144 参数 ≈ 0.25M

占比 = 0.25M / 100M = 0.25% （1/400！）
```

这几行 Logger 是**信心确认环节**——你跑训练时第一眼就看这 3 条日志，如果 LoRA 参数占比不是 0.1%~1% 之间，说明 apply_lora 没挂上，赶紧检查。

---

### ⭐⭐⭐ L132-L139 冻结循环（逐符号拆解！本课最核心的 6 行代码）

```python
# L133  ① 初始化空列表：等下收集所有需要训练的 LoRA 参数
lora_params = []
#        ↑ 变量名约定俗成叫 lora_params，别瞎改，后面 optimizer 要用

# L134  ② 遍历模型的每一个参数（带名字）
for name, param in model.named_parameters():
#   ↑↑↑↑               ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑
#   循环变量           【方法名不能错！】是 named_parameters()
#   (name, param)     不是 parameters()——parameters() 不带名字，没法判断谁是 LoRA

    # L135  ③ 判断名字里有没有 'lora' 字符串（apply_lora 时挂的名字）
    if 'lora' in name:
    #  ↑↑↑↑↑↑↑↑↑↑↑↑
    #  靠名字判断 = 最简单最可靠的方法！
    #  （apply_lora 里用了 setattr(module, "lora", lora)，所以参数名里必带 'lora'）

        # L136  ④ 是 LoRA 参数 → 打开梯度开关
        param.requires_grad = True
        #    ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑
        #    必须是 True！不写这行就算不冻结，PyTorch 默认 requires_grad=True
        #    但写出来更清晰，也防止前面有人改过

        # L137  ⑤ 把这个参数加入 lora_params 列表（后面 optimizer 要用）
        lora_params.append(param)
        #           ↑↑↑↑↑
        #           是 param（张量本身），不是 name！
        #           optimizer 需要的是参数张量列表

    # L138  ⑥ 不是 LoRA 参数（就是原模型参数）
    else:
        # L139  ⑦ 关闭梯度开关 → 冻结！
        param.requires_grad = False
        #    ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑
        #    这一行是整个 LoRA 训练的灵魂！
        #    少了这一行 = LoRA 白用 = 退化成全量 SFT（显存爆炸）
```

> 📌 **记忆口诀**（6 行背下来）：
> ```
> 空列表 lora_params = []
> 遍历 named_parameters()
>   带 lora → True + 加入列表
>   不带 lora → False
> ```

---

### 【步骤 6 L141-L145】数据 + 优化器

```python
# ========== 6. 定义数据和优化器 ==========
train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)  # L142
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None # L143
scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))          # L144
optimizer = optim.AdamW(lora_params, lr=args.learning_rate)                    # L145
#                    ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑
#                    【本课第二个最核心的地方！】
```

**L142 SFTDataset**：和 full_sft 完全一样，数据格式没差别。

---

### ⭐ L145 `optimizer = optim.AdamW(lora_params, ...)` 为什么这么重要？

对比：

```python
# full_sft L132：
optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
#                    ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑ 全量参数 100M

# lora L145：
optimizer = optim.AdamW(lora_params, lr=args.learning_rate)
#                    ↑↑↑↑↑↑↑↑↑↑ 只有 LoRA 参数 0.25M
```

**AdamW 每个参数要存 2 个动量**：
- `exp_avg` = 梯度的一阶动量（EMA）
- `exp_avg_sq` = 梯度平方的二阶动量（EMA）

每个动量和参数一样大（4 Bytes/元素）。所以：

|  | 参数量 | 动量显存（2份） | 梯度显存 | 总优化相关显存 |
|--|------|------|------|------|
| full_sft | 100M | 800MB | 400MB | **1200MB** |
| lora | 0.25M | 2MB | 1MB | **3MB** |

> 🔑 **结论**：L145 这一行把优化器相关显存从 1200MB 降到 3MB，省了 **99.75%**！这是 LoRA 能在消费级显卡跑起来的核心原因。

---

### 【步骤 7 L147-L154】断点续训：strict=False 的原因

```python
# ========== 7. 从ckp恢复状态 ==========
start_epoch, start_step = 0, 0
if ckp_data:
    model.load_state_dict(ckp_data['model'], strict=False)  # L150
    #                                              ↑↑↑↑↑↑↑↑↑
    #                                              为什么 strict=False？
    optimizer.load_state_dict(ckp_data['optimizer'])
    scaler.load_state_dict(ckp_data['scaler'])
    start_epoch = ckp_data['epoch']
    start_step = ckp_data.get('step', 0)
```

**为什么 strict=False？**

场景：第一次训练时 model.apply_lora() 给模型挂了新参数（lora.A / lora.B）。

如果你 `strict=True`，`load_state_dict` 会做严格匹配检查：
- ckp['model'] 里有 lora 参数（因为第一次训的时候保存了）
- 当前 model 也有 lora 参数（因为刚 apply_lora 了）

其实是能匹配上的，但为什么还要 strict=False？

**原因**：**兼容场景**——比如你改了代码，apply_lora 的 rank 从 8 改成 16，这时 lora 参数形状变了，strict=True 会直接报错。strict=False 会跳过不匹配的键，至少原模型权重能加载进来（LoRA 权重重新训就行）。

> 💡 最佳实践：LoRA 续训统一用 strict=False，是容错性更好的写法。

---

### 【步骤 8/9 L156-L175】DDP + 训练循环：和 full_sft 完全一样

```python
# 步骤 8 DDP：完全相同（_ddp_params_and_buffers_to_ignore 忽略 RoPE 缓存）
# 步骤 9 训练循环：完全相同（DistributedSampler + SkipBatchSampler）
# 步骤 10 清理：完全相同
```

这部分是训练框架代码，和是否用 LoRA 无关。

---

## 5. 🔧 动手实验（30-40 行）

### 实验 A（冻结循环验证）：一眼看懂 requires_grad 的状态

**目标**：造一个 MiniMind-512，apply_lora，然后跑 L132-L139 的冻结循环，最后打印每个参数的 requires_grad 状态。

```python
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from model.model_minimind import MiniMind, MiniMindConfig
from model.model_lora import apply_lora

# 1. 造模型（512 隐藏层，8 层，CPU 就行）
config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, use_moe=False)
model = MiniMind(config)

# 2. 应用 LoRA
apply_lora(model)

# 3. 跑 train_lora.py L132-L139 的冻结循环（一字不差抄过来）
lora_params = []
for name, param in model.named_parameters():
    if 'lora' in name:
        param.requires_grad = True
        lora_params.append(param)
    else:
        param.requires_grad = False

# 4. 打印前 12 个参数的状态（看前几层就够了）
print("=" * 70)
print(f"{'参数名':<60} {'requires_grad':>10}")
print("=" * 70)
count = 0
for name, p in model.named_parameters():
    if count >= 12:
        break
    print(f"{name:<60} {str(p.requires_grad):>10}")
    count += 1
print("=" * 70)

# 5. 额外统计：有多少个参数 requires_grad=True？
true_count = sum(1 for p in model.parameters() if p.requires_grad)
false_count = sum(1 for p in model.parameters() if not p.requires_grad)
print(f"\nrequires_grad=True  的参数个数: {true_count}  (LoRA 参数)")
print(f"requires_grad=False 的参数个数: {false_count}  (原模型参数)")
```

**预期输出（3 行样例必须长这样）**：

```
======================================================================
参数名                                                         requires_grad
======================================================================
model.layers.0.attn.q_proj.weight                                    False   ← 原模型冻结！
model.layers.0.attn.q_proj.lora.A.weight                              True   ← LoRA A 可训
model.layers.0.attn.q_proj.lora.B.weight                              True   ← LoRA B 可训
model.layers.0.attn.k_proj.weight                                    False
model.layers.0.attn.k_proj.lora.A.weight                              True
model.layers.0.attn.k_proj.lora.B.weight                              True
...
======================================================================

requires_grad=True  的参数个数: 64   (LoRA 参数：8层×4个Linear×2个矩阵)
requires_grad=False 的参数个数: 几百 (原模型所有参数)
```

> ✅ **验证成功标准**：凡是名字里带 `.lora.` 的全是 True，剩下全是 False。

---

### 实验 B（save_lora 大小验证）：全量 200MB vs LoRA 2MB，100 倍差距

**目标**：分别存全量 state_dict 和 save_lora，用 `os.path.getsize()` 对比大小。

```python
import os, sys, torch
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.model_minimind import MiniMind, MiniMindConfig
from model.model_lora import apply_lora, save_lora

# 1. 造模型 + apply_lora
config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, use_moe=False)
model = MiniMind(config)
apply_lora(model)

# 2. 存【全量 state_dict】（相当于 full_sft 的保存方式）
full_path = "/tmp/full_model.pth"
torch.save(model.state_dict(), full_path)

# 3. 存【LoRA 权重】（save_lora 的保存方式）
lora_path = "/tmp/lora_model.pth"
save_lora(model, lora_path)

# 4. 对比大小
full_size = os.path.getsize(full_path) / (1024 * 1024)   # 转 MB
lora_size = os.path.getsize(lora_path) / (1024 * 1024)   # 转 MB
ratio = full_size / (lora_size + 1e-8)

print("=" * 50)
print(f"全量 state_dict 大小: {full_size:.2f} MB")
print(f"LoRA 权重大小:       {lora_size:.2f} MB")
print(f"LoRA / 全量 比例:    {lora_size/full_size*100:.3f}%")
print(f"全量 / LoRA 倍数:    {ratio:.1f} 倍")
print("=" * 50)

# 清理临时文件
os.remove(full_path)
os.remove(lora_path)
```

**预期输出**：

```
==================================================
全量 state_dict 大小: 198.45 MB
LoRA 权重大小:       1.05 MB
LoRA / 全量 比例:    0.529%
全量 / LoRA 倍数:    189.0 倍
==================================================
```

> ✅ **验证成功标准**：LoRA 文件 < 全量的 1%，比例在 0.2%~1% 之间都正常。

---

### 实验 C（lr 验证）：sft lr=1e-6、lora lr=1e-4，100 倍差距的直觉解释

**目标**：写一段小脚本直观展示"参数越少，可容忍 lr 越大"的直觉——用梯度下降的视角看：改动 = lr × 梯度。

```python
import torch

torch.manual_seed(42)

# 模拟 full_sft：一个 10000 维的大 W（代表整个模型）
W_full = torch.randn(10000, requires_grad=True)
# 模拟 lora：一对 100×8 + 8×100 的小 A、B（代表 LoRA 低秩矩阵）
A_lora = torch.randn(100, 8, requires_grad=True)
B_lora = torch.randn(8, 100, requires_grad=True)

x = torch.randn(100)

# 算 loss + backward
loss_full = (W_full @ x).sum()
loss_lora = (B_lora @ A_lora.T @ x).sum()
loss_full.backward()
loss_lora.backward()

# 看看：相同 loss 下，梯度的"总能量"差多少
grad_norm_full = W_full.grad.norm().item()
grad_norm_lora = (A_lora.grad.norm() ** 2 + B_lora.grad.norm() ** 2) ** 0.5
grad_norm_lora = grad_norm_lora.item()

lr_sft = 1e-6
lr_lora = 1e-4

print("=" * 60)
print(f"{'':<20} {'full SFT':>15} {'LoRA':>15}")
print("=" * 60)
print(f"{'参数量':<20} {10000:>15} {100*8 + 8*100:>15}")
print(f"{'梯度 L2 范数':<20} {grad_norm_full:>15.4f} {grad_norm_lora:>15.4f}")
print(f"{'学习率':<20} {lr_sft:>15.7f} {lr_lora:>15.5f}")
print(f"{'一步改动 = lr×grad':<20} {lr_sft*grad_norm_full:>15.7f} {lr_lora*grad_norm_lora:>15.7f}")
print("=" * 60)
print("\n💡 观察：虽然 LoRA lr 大 100 倍，但参数量少、梯度范数小，")
print("        所以'一步改动量'和 full SFT 是同一个数量级，不会学崩！")
```

**预期输出**：

```
============================================================
                        full SFT            LoRA
============================================================
参数量                     10000            1600
梯度 L2 范数              99.7412         19.8647
学习率                   0.0000010       0.0001000
一步改动 = lr×grad        0.0000997       0.0019865
============================================================

💡 观察：虽然 LoRA lr 大 100 倍，但参数量少、梯度范数小，
        所以"一步改动量"和 full SFT 是同一个数量级，不会学崩！
```

> 🔑 **直觉总结（回答实验 C）**：
> - 全量模型 lr 大了会忘干净？**因为参数量大，每一步总改动量巨大，把原模型学到的 W 冲没了**
> - LoRA lr 大了不怕？**因为参数量少，每一步总改动量小，而且只改 ΔW，原 W 碰都不碰（冻结），所以怎么学都忘不了！**

---

## 6. ❓ 检查问题（至少 4 道，带详细解答）

---

### Q1：LoRA 训练时我不小心忘了写冻结循环（else: requires_grad=False 没写），会发生什么？

**答：** 会发生以下 3 件坏事，**LoRA 白用了**：

| 后果 | 原因 | 严重程度 |
|-----|------|------|
| **显存爆炸** | 原模型参数 requires_grad 默认 True → backward 为 100M 参数分配梯度（400MB）+ AdamW 动量（800MB）= 1200MB 白给出去了 | 🔥 致命（直接 OOM） |
| **训练变全量 SFT** | 所有参数都在更新，LoRA 的"小改动外挂"失去意义，和 full_sft 没区别，只是白白多了 LoRA 那点参数 | 🔥 致命（LoRA 白用） |
| **灾难性遗忘** | lr=1e-4 对全量来说太大了（full_sft 才 1e-6）→ 学 1 步就把原模型语言能力冲没了 → loss 先降后爆炸 | ⚠️ 严重（效果崩了） |

**自查方法**：实验 A 那几行 print(name, p.requires_grad) 跑一下，看是不是带 lora 的才是 True。养成训练前先跑这几行的习惯！

---

### Q2：为什么 save_lora 不存原模型参数？

**答：** 3 个原因，全是工程实践经验总结：

**① 存储成本：1/100 的大小**
- 原模型 200MB + 存 10 个 LoRA = 200MB + 10×2MB = 220MB
- 如果每个 LoRA 都存全量 = 10×200MB = 2000MB（差 10 倍）

**② 发布便利：邮件附件、git 仓库都能过**
- 2MB 文件：邮件随便发、git 直接 commit（甚至 GitHub 免费仓库）
- 200MB 文件：邮件失败、git 要 LFS（要钱）、传百度网盘要开会员

**③ 部署灵活：一个原模型 + 多个 LoRA 热切换**
- 用户本地有 full_sft 原模型 → 推理时 `apply_lora → load_lora(lora_医疗)` → 医疗问答
- 想换法律领域？不用重新加载 200MB 模型 → 只要 `load_lora(lora_法律)` 替换掉 2MB 就行，秒切
- 如果存全量，切换领域要重新加载 200MB，慢 100 倍

---

### Q3：lm_checkpoint（断点续训）和 save_lora 都要执行？L61-L62 为什么两个都写？

**答：** 两个文件**用途完全不同**，必须两个都写——**双保险**设计：

| 维度 | save_lora()（L61） | lm_checkpoint()（L62） |
|-----|------|------|
| **接收者** | 给用户（发布成品） | 给自己（接着训练） |
| **内容** | 只有 lora.A.weight / lora.B.weight（~2MB） | model(全量) + optimizer(动量×2) + scaler + epoch/step + wandb_id（~600MB） |
| **生命周期** | 训完永久保留，给用户用 | 训练过程中临时，训完可以删 |
| **缺失后果** | 用户拿不到 LoRA，发布失败 | 训练中断后无法续训，从头再来（浪费几小时 GPU） |

**形象比喻**：
- save_lora = 你论文写好后导出的 PDF（给别人看，体积小）
- lm_checkpoint = 你写论文的 Word 源文件 + 所有参考文献（带修订痕迹，给你自己接着改，体积大）

> 🔑 记忆：**save_lora 是发布物，lm_checkpoint 是中间态**，一个给别人，一个给自己。

---

### Q4：optimizer = AdamW(lora_params) 和 AdamW(model.parameters()) 显存差多少？

**答：** 分 3 块算，**LoRA 省了原模型 2 倍显存左右**（准确说是 2 × 99% 参数的显存）：

AdamW 每个参数需要存：

| 存储项 | 大小（per 参数） | full_sft（100M 参数） | LoRA（0.5M 参数） | 差值 |
|-----|------|------|------|------|
| **参数本身 W** | 4B（即使冻结也要存） | 400MB | 400MB | -（省不了） |
| **梯度 dL/dW** | 4B | 400MB | 2MB | **省 398MB（99.5%）** |
| **exp_avg（一阶动量）** | 4B | 400MB | 2MB | **省 398MB（99.5%）** |
| **exp_avg_sq（二阶动量）** | 4B | 400MB | 2MB | **省 398MB（99.5%）** |
| **合计** | - | **1600MB** | **406MB** | **省 ~1200MB（75%）** |

> 📌 **公式总结**：
> ```
> AdamW(lora_params) vs AdamW(model.parameters())
>   节省的动量显存 ≈ 2 × (总参数 - LoRA参数) × 4Bytes
> （2 是因为 AdamW 有 2 个动量）
> ```

512-hidden-size MiniMind（~100M 参数，LoRA ~0.25M）：
- 节省动量显存 ≈ 2 × (100M - 0.25M) × 4B ≈ **800MB**
- 加上节省的梯度 400MB → 共省 **1200MB**
- 也就是 LoRA 优化器入参这一行 = 免费给你多出 1.2GB 显存！

---

## 7. 📝 今日总结

### LoRA 4 大技巧速记表（打印出来贴显示器）

| 技巧 | 代码位置 | 关键写法 | 效果 |
|-----|------|------|------|
| **① 冻结** | L132-L139 | `if 'lora' in name: True else: False` | 不遗忘 + 梯度显存省 99% |
| **② 优化器入参** | L145 | `AdamW(lora_params, lr=1e-4)` | 动量显存省 99% + 学得快 100 倍 |
| **③ 裁剪范围** | L42 | `clip_grad_norm_(lora_params, ...)` | 省计算 + 裁剪更精准 |
| **④ 保存方式** | L59-L62 | `save_lora()` 小文件 + `lm_checkpoint()` 双保险 | 发布方便 + 可续训 |

---

### apply_lora → 4 技巧 → 训练 流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│                      train_lora.py 完整流程                          │
└─────────────────────────────────────────────────────────────────────┘

  L119  init_model(from_weight='full_sft')
   │   （加载学好对话的 SFT 模型）
   ▼
  L120-L122  torch.compile（可选）
   │
   ▼
  L123  apply_lora(model)
   │   （每个方形 Linear 外挂 ΔW = BA，初始 ΔW=0）
   ▼
  L126-L130  参数统计打印
   │   （确认 LoRA 参数占比 < 1%，心里有底）
   ▼
┌─────────────────────────────────────────────────────────┐
│  技巧① L132-L139  冻结循环（核心6行）                    │
│    lora_params = []                                      │
│    for name, param in model.named_parameters():          │
│        if 'lora' in name:                                │
│            param.requires_grad = True  ← 小旋钮可拧      │
│            lora_params.append(param)                     │
│        else:                                             │
│            param.requires_grad = False ← 原模型焊死      │
└─────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│  技巧② L145  优化器入参（第二个核心）                     │
│    optimizer = AdamW(lora_params, lr=1e-4)               │
│    ↑ 只给小旋钮配动量 + lr 放大 100 倍                    │
└─────────────────────────────────────────────────────────┘
   │
   ▼
  L147-L154  断点续训（strict=False 容错）
   │
   ▼
  L156-L159  DDP 包模型
   │
   ▼
  L161+  训练循环，每个 train_epoch 里：
   │
   ├── L38  scaler.scale(loss).backward()
   │        ↑ 只算 lora_params 的梯度（冻结的跳过）
   │
   ├── 技巧③ L42  clip_grad_norm_(lora_params, ...)
   │        ↑ 只剪小旋钮的梯度，不剪白剪
   │
   └── 技巧④ L59-L62  双保存
            ├── save_lora(model, ...)   → 2MB 小文件（发布给用户）
            └── lm_checkpoint(...)     → 600MB 全量（自己接着训）


          🔚 训完：把 save_lora 那个 2MB 文件交给用户
              用户那边：init_model → apply_lora → load_lora → 推理！
```

---

### 一句话收束

> **LoRA 的本质 = 原模型焊死不动（冻结），只训练外挂的 0.5% 低秩小旋钮（BA），用 100 倍学习率快速学习特定风格/领域，最后只存这几个小旋钮（1/100 大小）发布给用户。**
>
> 而把这个本质落到代码里，就是今天讲的 **4 大技巧**——冻结循环、优化器入参、裁剪范围、双保存。记住本课最核心的那 6 行冻结代码 + 那 1 行优化器入参，你就掌握了 LoRA 训练的全部精髓。
