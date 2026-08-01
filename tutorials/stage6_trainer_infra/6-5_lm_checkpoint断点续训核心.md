# 第6阶段第5课 lm_checkpoint 保存加载双模式（最核心的一课）

> ⚠️ **重要警告**：这节课是整个 Stage6 基础设施里**最重要、最长、最核心**的一课，没有之一。
> `lm_checkpoint` 是训练系统的"心脏起搏器"——训练跑几天几夜，断电、死机、改配置后能不能无缝续上，全靠这一个函数。
> 这节课学完，你才算真正"懂"了训练基础设施。

---

## 1. 🎯 学习目标（这节课必须拿下的 3 件事）

### 目标①：真正看懂 `lm_checkpoint` 的"双向角色"

这个函数有**两种完全不同的工作模式**，靠一个参数 `model` 切换：

| 调用方式 | 模式 | 做什么 |
|---|---|---|
| `lm_checkpoint(..., model=xxx, optimizer=xxx, epoch=10, step=5000)` | **保存模式** | 把当前训练的一切状态写到硬盘文件里 |
| `lm_checkpoint(..., model=None)` （不传 model） | **加载模式** | 从硬盘文件里把之前的状态读回来 |

> 💡 初中生能懂的记忆口诀：**传了 model 就是"存"，不传 model 就是"读"**。
> 就像你进游戏：选"开始新游戏"=不传 model；选"继续游戏"=把之前的存档读回来。

### 目标②：理解为什么先写 `.tmp` 再 `os.replace`（原子写）

想象你存游戏进度时，存档文件正在写，突然电脑断电：
- ❌ **直接写原文件**：写了一半断电，文件是"半拉子"，下次读直接报错，**之前几天的训练全没了**
- ✅ **先写 .tmp 再 rename**：先完整写到 `ckp.pth.tmp`，写完确认没问题了，再用操作系统的"原子改名"把 `.tmp` 变成正式文件——要么全部成功，要么原文件纹丝不动

> ⚡ 这是工业级代码和玩具代码的**核心区别之一**。

### 目标③：理解 world_size 变化时 step 的缩放逻辑

假设：
- 昨天你用 **2 张 GPU** 训练，跑了 1000 个 step，等于训练了"2000 个 GPU·step"的算力
- 今天你换了 **4 张 GPU**，想从同样的进度继续跑

问题：step 应该从多少开始？
- ❌ 错答案：还是 1000。那你会少训练一半的数据！
- ✅ 对答案：**500**。因为 4 张 GPU 跑 500 step = 同样的 2000 GPU·step

公式：`new_step = old_step × old_world_size ÷ new_world_size`

---

## 2. 🍎 生活比喻（把抽象概念用生活场景讲透）

### 比喻一：双份存档 = 快速加载 vs 完整续玩

```
  🎮 游戏存档系统
  ├─ 📂 game_save_quick.sav  ← 对应 ckp.pth（快速存档，只有模型权重）
  │   └─ 大小：小（~200MB），加载快
  │   └─ 用途："我就想快速加载模型做推理/测试，不需要继续训练"
  │
  └─ 📂 game_save_full.sav   ← 对应 ckp_resume.pth（完整存档）
      └─ 大小：大（~2GB，因为有优化器动量！）
      └─ 内容：模型权重 + 优化器状态 + scaler + scheduler
      │        + 当前到第几关第几怪了(epoch/step) + wandb_id
      └─ 用途："断电了/重启了，我要精确地从刚才中断的地方继续训练"
```

**差多少倍？** 拿 MoE 512 模型举例：
- `ckp.pth`（只有权重 float16）：~200MB
- `ckp_resume.pth`（权重 + Adam 双动量 + scaler + scheduler）：~2GB 以上
- **相差 10 倍！** 所以必须分成两个文件，做推理的人不用下 2GB 的文件。

### 比喻二：.tmp + os.replace = ATM 存钱的"临时保险柜"

```
  🏧 你去 ATM 存 1 万元现金
  ❌ 错误做法：银行直接一张张塞进你账户
     ├─ 存到第 5000 元时，ATM 突然断电
     └─ 结果：账户里只有 5000，另外 5000 不知去向！💰💸

  ✅ 正确做法（银行就是这么干的）：
     1️⃣ 先把 1 万元全部放进 ATM 的"临时保险柜"
        └─ 对应：torch.save(state_dict, ckp_tmp)
     2️⃣ 机器点完钞，确认 1 万全在，没问题
        └─ 对应：torch.save 执行完毕，没抛异常
     3️⃣ 按下"确认转账"按钮——一瞬间，临时保险柜的钱全部转入正式账户
        └─ 对应：os.replace(ckp_tmp, ckp_path)
        └─ 这个"转账按钮"是操作系统保证的【原子操作】：
           要么 1 万全转过去（成功），要么 1 万全还在保险柜（失败），
           绝对不可能出现"5000 在账户 5000 在保险柜"的中间状态！
```

### 比喻三：world_size 缩放 = 组队打游戏的"人多进度快"

```
  🎯 场景：闯关游戏，1 关 = 1 个 batch 的数据
  ──────────────────────────────────────────────────────
  昨天（2 人组队，world_size=2）：
    用时 6 小时，闯过了 1000 关
    总"人·关"工作量 = 2人 × 1000关 = 2000 人·关
    ← 这是实际训练的数据总量

  今天（4 人组队，world_size=4）：
    同样的工作总量 2000 人·关，4 个人做
    需要多少关？ 2000 ÷ 4 = 500 关 ✅
    ← step 自动从 1000 → 500

  明天（1 人单干，world_size=1）：
    同样 2000 人·关，1 个人做
    需要多少关？ 2000 ÷ 1 = 2000 关 ✅
    ← step 自动从 1000 → 2000
  ──────────────────────────────────────────────────────
  公式：new_step = old_step × old_world_size / new_world_size
       1000 × 2 / 4 = 500   ✔
       1000 × 2 / 1 = 2000  ✔
```

> 🔑 为什么用**乘法**不是加法？
> 因为 GPU 数量和训练速度是**线性比例关系**，不是线性偏移关系。
> 2 人变 4 人 = 速度 × 2，所以 step 要 ÷ 2，这是比例不是增量。

---

## 3. 📐 原理（为什么这样设计？不这么做会怎样？）

### 原理一：原子写 —— 防止"半文件"的不可逆灾难

#### 问题：直接 `torch.save(state_dict, ckp_path)` 会怎样？

`torch.save` 内部过程（简化版）：
```
1. 打开文件 ckp_path，清空内容（此时旧文件已经没了！）
2. 写入 pickle 头部
3. 写入第 1 个 tensor 的数据
4. 写入第 2 个 tensor 的数据
5. ...（可能有几百个 tensor）
6. 写入 pickle 尾部
7. 关闭文件
```

如果在第 4 步断电：
- 文件在硬盘上，但内容是**半截的**（头部+前几个tensor，没有尾部）
- 下次 `torch.load` 时：**直接抛 UnpicklingError，且不可逆**
- 你跑了 3 天 3 夜的训练成果：**全没了** 🚨

#### 解决方案：.tmp + os.replace 的原子语义

```
┌──────────────────────────────────────────────────────────┐
│  原子写流程（trainer_utils.py L74-L76 和 L102-L104）       │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  Step 1: torch.save(state_dict, "model.pth.tmp")         │
│     ├─ 往 .tmp 文件写，写多久都没关系                      │
│     ├─ 此时原 model.pth 完好无损，还在那里                  │
│     └─ 写到一半断电？没关系，.tmp 是垃圾，下次直接覆盖      │
│                                                          │
│  Step 2: os.replace("model.pth.tmp", "model.pth")        │
│     ├─ 这是操作系统级别的【原子调用】                       │
│     ├─ 操作系统保证：要么 .tmp 成功变成 model.pth          │
│     │               要么 model.pth 保持原样                 │
│     ├─ 断电在 replace 中间？不可能！                        │
│     │   因为文件系统 rename 是修改一个目录项的指针，          │
│     │   磁头只需写一个扇区（几纳秒），不会有中间状态          │
│     └─ 失败时 .tmp 还在，删除重试即可                      │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### 原理二：world_size 缩放公式 —— 为什么是乘法不是加法

#### 核心直觉：训练的"实际进度"是 「GPU·step」总量

```
训练数据总量 = world_size（GPU数） × step（每个GPU跑了多少步）

这个总量是**客观存在**的，跟你用几张 GPU 没关系：
- 2 GPU × 1000 step = 2000 GPU·step 的数据被训练过了
- 4 GPU × 500 step  = 2000 GPU·step 的数据被训练过了
- 1 GPU × 2000 step = 2000 GPU·step 的数据被训练过了
```

三种方式训练的数据量**完全相等**！所以当你换 GPU 数量时，
要保证 "训练数据总量" 不变，就必须反方向缩放 step：

```
old_world_size × old_step = new_world_size × new_step
                    ↓  解方程得
new_step = old_step × old_world_size / new_world_size
```

> 💡 如果你忘了缩放会怎样？
> 2 卡跑了 1000 step（=2000 GPU·step），现在换 4 卡直接从 1001 step 开始继续：
> 到 step 2000 时，你实际训练了 4×(2000-1000) + 2×1000 = 6000 GPU·step
> —— 等于**把中间那一半数据跳过了**！实验结果会完全错误。

---

## 4. 💻 源码逐行精解（trainer_utils.py L63-L116）

> 这 54 行代码，是整个 trainer 基础设施里**最长、最核心、坑最多**的函数。
> 我们逐行、逐段、逐变量拆开讲。

### 🔹 L63：函数签名 —— 10 个参数的"豪华阵容"

```python
# L63
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None,
                  epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
```

**10 个参数分 3 类讲：**

| 参数 | 保存模式用？ | 加载模式用？ | 作用 |
|---|:---:|:---:|---|
| `lm_config` | ✅ | ✅ | 配置，用来拼文件名（看 L65-L67） |
| `weight` | ✅ | ✅ | 权重类型名，拼进文件名，如 `full_sft`、`lora` |
| `model` | ✅（必填！） | ❌（传 None） | **模式开关**：传了=保存模式，不传=加载模式 |
| `optimizer` | ✅ | ❌ | 优化器，保存它的 state_dict |
| `epoch` | ✅ | ❌ | 当前训练到第几个 epoch，断点续训的"第几关" |
| `step` | ✅ | ❌ | 当前训练到第几个 step，断点续训的"第几怪" |
| `wandb` | ✅（可选） | ❌ | 实验记录对象，用来保存 run_id，续训时接着之前的曲线画 |
| `save_dir` | ✅ | ✅ | 存到哪个目录 |
| `**kwargs` | ✅（可选） | ❌ | 额外要保存的东西（比如 scaler、scheduler），只要有 state_dict 就自动存 |

> 💡 为什么 `model=None` 是模式开关？这是 Python 里很巧妙的设计：
> - 保存时你必须把 model 传进来（不传你存什么？）
> - 加载时你根本不需要 model，你要从文件里把 model 的权重读出来
> - 所以同一个参数，"传不传"就天然区分了两种模式，省得再加个 `mode='save'/'load'` 参数

---

### 🔹 L64-L67：路径拼接 —— 3 个路径变量

```python
# L64
os.makedirs(save_dir, exist_ok=True)
# L65
moe_path = '_moe' if lm_config.use_moe else ''
# L66
ckp_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth'
# L67
resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'
```

**逐行解释：**
- **L64**：如果目录不存在就创建。`exist_ok=True` 意思是"已经存在也别报错"。
- **L65**：如果是 MoE 模型，文件名里加个 `_moe` 后缀。不然普通模型和 MoE 模型文件同名会互相覆盖！
  - hidden_size=512, use_moe=True → `_moe`
  - hidden_size=512, use_moe=False → ``（空字符串）
- **L66**：拼出快速存档路径。例：`../checkpoints/full_sft_512_moe.pth`
- **L67**：拼出完整存档路径。例：`../checkpoints/full_sft_512_moe_resume.pth`

> 举个完整例子（MoE 512，full_sft 权重）：
> ```
> ckp_path    = checkpoints/full_sft_512_moe.pth         ← 200MB，快速加载
> resume_path = checkpoints/full_sft_512_moe_resume.pth  ← 2GB+，完整续训
> ```

---

### 🔹 【保存分支】L69-L106：保存模式的 4 大步骤

```python
# L69
if model is not None:
    # ... 保存逻辑 ...
```

进入保存分支了！这里面有 **4 个步骤**：
1. L70-L76：存快速存档 ckp.pth（只有模型权重）
2. L77-L83：拿 wandb_id（续训时接着之前的实验画曲线）
3. L85-L100：组装 resume_data 大字典（9 个 key！）
4. L102-L106：存完整存档 resume.pth + 清缓存

---

#### Step 1：L70-L76 —— 存快速存档（只有模型权重）

```python
# L70
raw_model = model.module if isinstance(model, DistributedDataParallel) else model
# L71
raw_model = getattr(raw_model, '_orig_mod', raw_model)
# L72
state_dict = raw_model.state_dict()
# L73
state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
# L74
ckp_tmp = ckp_path + '.tmp'
# L75
torch.save(state_dict, ckp_tmp)
# L76
os.replace(ckp_tmp, ckp_path)
```

**逐行拆解（每一行都是一个坑！）：**

**L70 解 DDP 包装：**
```python
raw_model = model.module if isinstance(model, DistributedDataParallel) else model
```
- 多卡训练时，你的 model 会被 `DistributedDataParallel(model)` 包一层
- DDP 包完之后，原来的模型在 `.module` 属性里
- 直接对 DDP 对象调 `state_dict()` 其实也能用，但保存出来的 key 前面会多一个 `module.` 前缀
- 下次你用单卡加载时（没有 DDP 包装），key 对不上，load_state_dict 会全是 missing key！
- 所以**存之前一定要先 `.module` 把真正的模型掏出来**

> 🧪 小实验：你可以打印一下 `type(model)`，多卡训练时是 `<class 'torch.nn.parallel.distributed.DistributedDataParallel'>`

**L71 解 torch.compile 包装：**
```python
raw_model = getattr(raw_model, '_orig_mod', raw_model)
```
- 如果你用了 `torch.compile(model)` 加速，外层又包了一层 `OptimizedModule`
- 编译后的模块把原始模型藏在 `_orig_mod` 属性里
- `getattr(x, '_orig_mod', x)` 的意思是：有 `_orig_mod` 就取它，没有就返回原来的 x
- **这是安全解包的写法**（没有这个属性不会报错）

> 🔴 重点：L70 和 L71 的顺序不能调换！为什么？
> 因为实际代码里是 **DDP 包 torch.compile**，不是 torch.compile 包 DDP：
> ```
> 实际结构：DDP(torch.compile(原模型))
>           ↑ L70先拆这层   ↑ L71再拆这层    ↑ 才能拿到真正的state_dict
> ```
> 如果顺序调换：先找 `_orig_mod`（DDP 没这属性，跳过），再找 `.module`（拆 DDP）
> 结果你拿到的是 **compile 包装后的模型**，它的 state_dict key 也会有问题！
> **必须先拆 DDP，再拆 compile**。

**L72 取权重字典：**
```python
state_dict = raw_model.state_dict()
```
- `state_dict()` 就是把模型里所有参数（weights、biases）装成一个大 dict
- 形式大概是：`{'layers.0.attn.q_proj.weight': tensor([...]), ...}`

**L73 float16 + CPU：**
```python
state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
```
这行有 **两个操作**，每个都有讲究：
- `.half()`：float32 → float16，**体积直接减半**
  - 512 MoE 模型：float32 要 400MB，float16 只要 200MB
  - 权重保存用 float16 完全不影响精度（训练时用的就是 float16 的混合精度）
- `.cpu()`：把 tensor 从 GPU 显存搬到 CPU 内存
  - 不搬直接存也行，但显存很宝贵，存完马上释放
  - 而且多卡训练时，某个 rank 的 tensor 存在 `cuda:1` 上
  - 下次单卡加载时 `map_location='cpu'` 会转，但先 cpu() 更保险

**L74-L76 原子写（核心中的核心）：**
```python
ckp_tmp = ckp_path + '.tmp'        # L74: 文件名加 .tmp 后缀
torch.save(state_dict, ckp_tmp)    # L75: 先完整写到 .tmp 里
os.replace(ckp_tmp, ckp_path)      # L76: 原子改名，一瞬间替换
```
这就是我们"ATM 存钱"比喻的代码实现。
- `os.replace` 比 `os.rename` 更好：如果目标文件已存在，replace 会静默覆盖，
  rename 在 Windows 上会报错。跨平台更安全。

---

#### Step 2：L77-L83 —— 获取 wandb_id（续训时曲线不中断）

```python
# L77
wandb_id = None
# L78
if wandb:
    # L79
    if hasattr(wandb, 'get_run'):
        # L80
        run = wandb.get_run()
        # L81
        wandb_id = getattr(run, 'id', None) if run else None
    # L82
    else:
        # L83
        wandb_id = getattr(wandb, 'id', None)
```

这段为什么写这么复杂？因为我们**同时兼容 wandb 和 swanlab 两个实验记录工具**：

- **swanlab（国产 wandb 替代）**：它的 API 是 `wandb.get_run()` 返回一个 run 对象，run.id 才是实验ID
- **原生 wandb**：它的 API 是直接 `wandb.id` 就能拿到实验ID
- 所以这段的逻辑是：有 `get_run` 方法就走 swanlab 风格，否则走 wandb 原生风格
- 拿这个 id 存起来，下次加载时把它传给 `wandb.init(resume=..., id=...)`，曲线就会**接着上次的点继续画**，不会断成两条线

> 🔑 类比：游戏账号ID。你在网吧玩了一半，回家用自己电脑接着玩，登录同一个账号，游戏进度和成就不会丢。

---

#### Step 3：L85-L100 —— 组装 resume_data 大字典（9 个 Key！）

```python
# L85
resume_data = {
    # L86
    'model': state_dict,
    # L87
    'optimizer': optimizer.state_dict(),
    # L88
    'epoch': epoch,
    # L89
    'step': step,
    # L90
    'world_size': dist.get_world_size() if dist.is_initialized() else 1,
    # L91
    'wandb_id': wandb_id
# L92
}
# L93
for key, value in kwargs.items():
    # L94
    if value is not None:
        # L95
        if hasattr(value, 'state_dict'):
            # L96
            raw_value = value.module if isinstance(value, DistributedDataParallel) else value
            # L97
            raw_value = getattr(raw_value, '_orig_mod', raw_value)
            # L98
            resume_data[key] = raw_value.state_dict()
        # L99
        else:
            # L100
            resume_data[key] = value
```

**L85-L92：固定的 6 个核心 Key（必备！）**

| Key | 值 | 大小/类型 | 为什么要存？ |
|---|---|---|---|
| `model` | 模型 state_dict（L86） | ~200MB tensor dict | 不存这个，你续训连权重都没有 |
| `optimizer` | 优化器 state_dict（L87） | ~400MB+（Adam 有 exp_avg 和 exp_avg_sq 两个动量！） | **最容易被忽略的关键项**。Adam 每个参数都有"一阶动量"和"二阶动量"两个历史值，不存的话续训时优化器从零开始，模型会瞬间震荡发散！ |
| `epoch` | 当前训练到第几轮（L88） | int | 续训时循环从这个 epoch 开始，而不是重新从 0 开始 |
| `step` | 当前轮里到第几步了（L89） | int | 精确到"第几个 batch"，不是粗略的第几轮。不然一个 epoch 跑一半断了，续训会把前面半个 epoch 再跑一遍 |
| `world_size` | 保存时用了几张 GPU（L90） | int | **给加载时做 step 缩放用的**。不存的话，换了 GPU 数量就不知道缩放了 |
| `wandb_id` | 实验ID（L91） | str 或 None | 续训时曲线接着画，不中断 |

> ⚠️ **新手最容易犯的错：只存 model，不存 optimizer！**
> 存完加载回来，你会发现 loss 一下子从 2.5 跳到 4.0，然后好几百步都降不下去。
> 因为 Adam 的动量没了，等于"老司机换了个新手司机重新摸方向盘"。
> **没有 optimizer state_dict 的 checkpoint = 不能叫断点续训，只能叫"用预训练权重初始化重新训练"！**

**L93-L100：自动收编 kwargs 里的额外对象（神来之笔！）**

这段是让 `lm_checkpoint` 具备**无限扩展能力**的设计：

```python
for key, value in kwargs.items():
    if value is not None:
        if hasattr(value, 'state_dict'):
            # 有 state_dict 方法的 → 自动解 DDP/compile 包装，再存 state_dict
            raw_value = value.module if isinstance(value, DistributedDataParallel) else value
            raw_value = getattr(raw_value, '_orig_mod', raw_value)
            resume_data[key] = raw_value.state_dict()
        else:
            # 普通对象 → 直接存
            resume_data[key] = value
```

**为什么这样设计？举个例子：**

你调用的时候可以这样传：
```python
lm_checkpoint(
    lm_config, weight='full_sft',
    model=model, optimizer=optimizer,
    epoch=5, step=3000,
    wandb=wandb_logger, save_dir='./ckpt',
    # ↓↓↓ 下面这些 kwargs 会被自动处理 ↓↓↓
    scaler=grad_scaler,       # GradScaler，有 state_dict → 自动存
    scheduler=lr_scheduler,   # LRScheduler，有 state_dict → 自动存
    best_loss=0.987,          # 普通 float，没 state_dict → 直接存
    any_custom_thing=my_obj   # 你自定义的对象也行
)
```

存完之后 `resume_data` 里会多出：
```python
{
    ... 6 个核心 key ...,
    'scaler': {GradScaler 的 state...},      # scaler 自动解包+state_dict
    'scheduler': {LR scheduler 的 state...}, # scheduler 自动解包+state_dict
    'best_loss': 0.987,                       # 直接存
    'any_custom_thing': my_obj                # 直接存
}
```

而且 **L96-L97 跟 L70-L71 一模一样**！说明 kwargs 里的对象（比如 scheduler 被 DDP 包了？不太可能，但万一呢）也做同样的安全解包，这叫"防御性编程"。

---

#### Step 4：L102-L106 —— 存完整存档 + 清缓存

```python
# L102
resume_tmp = resume_path + '.tmp'
# L103
torch.save(resume_data, resume_tmp)
# L104
os.replace(resume_tmp, resume_path)
# L105
del state_dict, resume_data
# L106
torch.cuda.empty_cache()
```

和 L74-L76 几乎一样，还是**原子写**，不再重复讲了。

**L105-L106 清缓存：**
- `del state_dict, resume_data`：删除 Python 对象的引用，让 GC 可以回收
- `torch.cuda.empty_cache()`：把 PyTorch 在 GPU 上缓存的内存块还给 CUDA
- 因为 resume_data 有 2GB+，存完马上释放是个好习惯，不然后面训练说不定会 OOM

---

### 🔹 【加载分支】L107-L116：加载模式的 4 个操作

```python
# L107
else:  # 加载模式
    # L108
    if os.path.exists(resume_path):
        # L109
        ckp_data = torch.load(resume_path, map_location='cpu')
        # L110
        saved_ws = ckp_data.get('world_size', 1)
        # L111
        current_ws = dist.get_world_size() if dist.is_initialized() else 1
        # L112
        if saved_ws != current_ws:
            # L113
            ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
            # L114
            Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
        # L115
        return ckp_data
    # L116
    return None
```

**逐行拆解：**

**L107-L108：先判断文件存不存在**
```python
else:  # 加载模式
    if os.path.exists(resume_path):
```
- 进入加载分支（因为 `model is None`）
- 先看 resume 文件有没有。没有就返回 None（说明之前没存过，从头训练）
- **这是个"优雅降级"设计**：第一次训练没有存档文件，不会报错，直接返回 None，外层代码判断 `if ckp_data is None` 就知道从零开始。

**L109：加载到 CPU**
```python
ckp_data = torch.load(resume_path, map_location='cpu')
```
**`map_location='cpu'` 是极其重要的参数！** 为什么？

假设你在 4 卡机器（GPU0,1,2,3）上训练，存了一个 checkpoint：
- 权重 tensor 会带着 "cuda:0"、"cuda:1"、"cuda:2"、"cuda:3" 的 device 信息
- 现在你换到自己笔记本（只有 1 张 GPU）去加载
- 如果不加 `map_location='cpu'`：PyTorch 会尝试把 "cuda:1" 的 tensor 放到你笔记本的 cuda:1 上——**但你笔记本根本没有 cuda:1**，直接报错！
- 加了 `map_location='cpu'`：不管原来存在哪个 GPU 上，全部先搬到 CPU。你之后手动 `model.to('cuda:0')` 统一搬到 GPU0 就行。

> 🔴 另外一个隐藏好处：80GB 的 A100 存的 checkpoint，你在 24GB 的 3090 上加载，
> 如果直接 `map_location='cuda:0'`，很可能因为加载过程中临时需要多份拷贝而 OOM。
> 先放 CPU，再一点点搬到 GPU，就不会有这个问题。

**L110-L115：world_size 缩放逻辑**
```python
saved_ws = ckp_data.get('world_size', 1)                           # L110: 读存档里记录的当时用了几张卡
current_ws = dist.get_world_size() if dist.is_initialized() else 1 # L111: 现在用了几张卡
if saved_ws != current_ws:                                          # L112: 不一样？缩放！
    ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws  # L113: 套用公式（整数除法）
    Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}') # L114: 打日志
return ckp_data                                                     # L115: 返回给调用者
```

**几个细节：**
- L110 用了 `.get('world_size', 1)` 而不是 `['world_size']`：兼容老版本 checkpoint
  （老版本可能没存 world_size，默认是 1，不会报错）
- L113 用 `//` 整数除法：step 必须是整数，不能是 500.5
- L114 打了个日志：让用户知道 step 被缩放了，不然以为出 bug 了

**L116：没存过就返回 None**
```python
return None
```
外层调用（在 `train_distillation.py` 里）大概长这样：
```python
ckp_data = lm_checkpoint(lm_config, 'full_sft', save_dir=save_dir)
if ckp_data is not None:
    model.load_state_dict(ckp_data['model'])
    optimizer.load_state_dict(ckp_data['optimizer'])
    start_epoch = ckp_data['epoch']
    start_step = ckp_data['step']
    if 'scaler' in ckp_data:
        scaler.load_state_dict(ckp_data['scaler'])
    if 'scheduler' in ckp_data:
        scheduler.load_state_dict(ckp_data['scheduler'])
    # wandb_id 也拿过来用
else:
    start_epoch = 0
    start_step = 0  # 从零开始
```

---

## 5. 🔧 动手实验（3 个实验，40 行以内搞定）

> 先 cd 到 minimind 根目录，再运行。每个实验都可独立运行。

### 实验 A：保存和加载一条龙，断言 optimizer 状态完全一致

```python
import torch
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../..')
from trainer.trainer_utils import lm_checkpoint
from model import MiniMindConfig, MiniMindForCausalLM
import tempfile, shutil

tmpdir = tempfile.mkdtemp()
cfg = MiniMindConfig(hidden_size=64, num_heads=4, num_layers=2, vocab_size=128, use_moe=False)
model = MiniMindForCausalLM(cfg).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 跑2步假训练，让optimizer有动量
for _ in range(2):
    x = torch.randint(0, 128, (2, 16)).cuda()
    loss = model(x, x).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

# 保存
lm_checkpoint(cfg, 'test', model=model, optimizer=optimizer, epoch=1, step=100, save_dir=tmpdir)

# 取出保存前optimizer的exp_avg（Adam一阶动量）
exp_avg_before = optimizer.state_dict()['state'][0]['exp_avg'].clone()

# 加载模式：不传model！
ckp = lm_checkpoint(cfg, 'test', save_dir=tmpdir)
assert ckp is not None, "加载失败了？"

# 新建一个模型+优化器，然后加载
model2 = MiniMindForCausalLM(cfg).cuda()
opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
model2.load_state_dict(ckp['model'])
opt2.load_state_dict(ckp['optimizer'])

# ✨ 核心断言：exp_avg 必须一模一样
exp_avg_after = opt2.state_dict()['state'][0]['exp_avg']
assert torch.allclose(exp_avg_before, exp_avg_after.cuda()), "❌ optimizer动量不相等！"
print(f"✅ 实验A通过！step从文件读回来是 {ckp['step']}（应该是100）")
shutil.rmtree(tmpdir)
```

> 🎯 预期输出：`✅ 实验A通过！step从文件读回来是 100（应该是100）`
> 如果你注释掉 `opt2.load_state_dict(ckp['optimizer'])`，再跑一次，断言肯定会失败——这就是"不存 optimizer 续训会炸"的铁证。

---

### 实验 B：world_size 自动缩放（反向缩放验证）

```python
import torch, sys, os, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../..')
from trainer.trainer_utils import lm_checkpoint
from model import MiniMindConfig, MiniMindForCausalLM

tmpdir = tempfile.mkdtemp()
cfg = MiniMindConfig(hidden_size=64, num_heads=4, num_layers=2, vocab_size=128, use_moe=False)
model = MiniMindForCausalLM(cfg).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 伪造：保存时 world_size=2，step=1000
# 我们直接把 world_size 写进 resume_data，就不真的开 DDP 了
lm_checkpoint(cfg, 'test', model=model, optimizer=opt, epoch=5, step=1000, save_dir=tmpdir)

# 手动把 resume.pth 里的 world_size 改成 2（模拟2卡保存的）
resume_file = os.path.join(tmpdir, f'test_{cfg.hidden_size}_resume.pth')
ckp_raw = torch.load(resume_file, map_location='cpu')
ckp_raw['world_size'] = 2  # ← 伪造：当时用了2卡
torch.save(ckp_raw, resume_file)

# 加载时模拟 world_size=1（当前是1卡）
ckp = lm_checkpoint(cfg, 'test', save_dir=tmpdir)
# 公式：new_step = 1000 × 2 // 1 = 2000
assert ckp['step'] == 2000, f"❌ step缩放错了！期望2000，实际{ckp['step']}"
print(f"✅ 实验B通过！world_size 2→1，step 自动缩放：1000 → {ckp['step']}")
shutil.rmtree(tmpdir)
```

> 🎯 预期输出：`✅ 实验B通过！world_size 2→1，step 自动缩放：1000 → 2000`

---

### 实验 C：原子写验证（模拟断电，看原文件在不在）

```python
import torch, os, threading, time, tempfile, shutil
tmpdir = tempfile.mkdtemp()

# Step1: 先写一个"好的"原文件
good_tensor = torch.full((1000, 1000), 123.0)  # ~4MB
ckp_path = os.path.join(tmpdir, 'model.pth')
torch.save(good_tensor, ckp_path)
print(f"✅ 原文件已创建，里面全是 123.0")

# Step2: 启动一个线程，写一个很大的 tensor 到 .tmp（过程中我们会"杀"掉它）
def write_huge_tmp():
    try:
        # 100MB tensor，写得慢一点
        big = torch.randn(2500, 10000)  # 25M × 4 bytes = 100MB
        tmp_path = ckp_path + '.tmp'
        torch.save(big, tmp_path)
        time.sleep(0.01)
    except: pass

t = threading.Thread(target=write_huge_tmp)
t.start()
time.sleep(0.001)  # 等它开始写 .tmp

# Step3: 现在看看原文件 model.pth 还在不在？能不能正常读？
# ⚡ 注意：即使线程正在写 .tmp，原文件应该完好无损
if os.path.exists(ckp_path):
    loaded = torch.load(ckp_path)
    assert loaded[0, 0].item() == 123.0, f"❌ 原文件被破坏了！value={loaded[0,0]}"
    print(f"✅ 实验C通过！.tmp 还在写中，但原 ckp_path 完好无损，值={loaded[0,0].item()}")
else:
    print("❌ 原文件没了！原子写失败？")

# 验证损坏的 .tmp：等线程跑完看看 .tmp 是否存在（正常写它就存在）
t.join()
tmp_exists = os.path.exists(ckp_path + '.tmp')
print(f"ℹ️  .tmp 文件存在={tmp_exists}（正常写就存在，模拟断电就不存在）")
shutil.rmtree(tmpdir)
```

> 🎯 预期输出：
> ```
> ✅ 原文件已创建，里面全是 123.0
> ✅ 实验C通过！.tmp 还在写中，但原 ckp_path 完好无损，值=123.0
> ℹ️  .tmp 文件存在=True（正常写就存在，模拟断电就不存在）
> ```
> 这个实验证明了：**.tmp 在写的时候，原文件完全不受影响**。
> 真实断电时 torch.save 没跑完，.tmp 是坏的，但原文件还是好的。

---

## 6. ❓ 检查问题（至少 5 道，附答案）

### Q1：保存时为什么分 `ckp.pth` 和 `resume.pth` 两个文件？合成一个不行吗？

**答案：** 不行，必须分成两个。原因有三：

1. **大小差 10 倍以上**：512 MoE 模型 `ckp.pth`（只有权重 float16）约 200MB，`resume.pth`（+Adam 双动量 + scaler + scheduler）约 2GB+。
2. **使用场景完全不同**：
   - 用模型做推理/部署/测试的人：只需要权重，下 200MB 就行，**没必要也不应该**下载 2GB 的优化器状态。
   - 中断后继续训练的人：必须要有优化器动量，不然等于重新训练。
3. **加载速度差很多**：200MB 文件 0.1 秒读完，2GB 文件要 1 秒以上。快速迭代调试时用 ckp.pth 更顺手。

> 类比：你下载游戏时，"游戏本体"和"完整存档+截图+录屏"不可能打包成一个文件。

---

### Q2：解 DDP 和 torch.compile 包装的 L70-L71 顺序能调换吗？

**答案：不能调换！必须先解 DDP，再解 torch.compile。**

原因：真实代码里的包装顺序是 **DDP 包在外层，torch.compile 包在内层**：
```
model = DistributedDataParallel(torch.compile(original_model))
         ↑ 外层（L70先拆）     ↑ 内层（L71后拆）   ↑ 真正的模型
```

如果顺序调换：
```python
# ❌ 错误顺序
raw_model = getattr(model, '_orig_mod', model)  # DDP 没 _orig_mod，跳过
raw_model = raw_model.module if isinstance(raw_model, DistributedDataParallel) else model  # 拆了 DDP
# 现在拿到的是 torch.compile(original_model)，它的 _orig_mod 还没拆！
# state_dict 可能有问题
```

正确顺序（L70→L71）：
```python
# ✅ 正确顺序
raw_model = model.module if isinstance(model, DistributedDataParallel) else model  # 先拆 DDP
raw_model = getattr(raw_model, '_orig_mod', raw_model)  # 拿到 compile 包装后，再拆 compile
# 现在拿到的是 original_model，state_dict 100% 干净
```

---

### Q3：kwargs 里的 value 如果有 state_dict，为什么也要 `.module` + `_orig_mod` 两层解包？（L96-L97）

**答案：这叫"防御性编程 / 统一处理模式"。**

虽然实际场景中 `scaler`、`scheduler` 这些东西基本不可能被 DDP 或 torch.compile 包起来（它们不是 nn.Module），但：

1. **统一逻辑**：L70-L71 对 model 做了，L96-L97 对 kwargs 做同样处理，代码读起来更整齐，一看就知道"所有要存 state_dict 的对象都走同一套解包流程"。
2. **未来扩展**：万一将来你传了一个被 DDP 包装的子模块当 kwargs（比如某个 teacher model），那它就需要解包！现在提前写好，未来不会踩坑。
3. **getattr 的安全写法**：`getattr(x, '_orig_mod', x)` 没有这个属性也不报错，白赚的防护。

> 类比：你出门带伞，即使天气预报说晴天——大概率用不上，但万一变天你就不用淋雨了。

---

### Q4：`map_location='cpu'` 加载为什么更稳？多卡保存的权重在单卡读的时候直接放 GPU#0 会 OOM 吗？

**答案：非常稳，强烈建议永远加上！有 3 个理由：**

1. **跨设备兼容性**：8 卡机器存的 checkpoint 里，tensor 分别标着 `cuda:0`~`cuda:7`。你在单卡笔记本上加载，如果不加 map_location，PyTorch 会尝试把 `cuda:1` 的 tensor 放到你电脑 `cuda:1` ——但你电脑根本没有 GPU1，当场报错。
2. **防止 OOM**：举个真实场景：
   - 你在 8×A100（80GB 显存）上训练了一个大模型，每张卡上的权重+临时拷贝占了 60GB
   - 存完的 checkpoint 有 50GB
   - 你在 1×3090（24GB 显存）上加载，如果直接 `map_location='cuda:0'`：
     - 加载 50GB 到显存的过程中，PyTorch 可能需要多份临时拷贝
     - 24GB < 50GB → **直接 OOM**
   - 但先 `map_location='cpu'`（内存一般有 128GB+，够放），再手动搬一点点到 GPU，就不会炸。
3. **单加载的线程安全**：多卡 DDP 加载时，如果 rank0 先加载到 cuda:0，其他 rank 还没初始化 NCCL，可能导致设备独占冲突。先全放 CPU 再分批搬就没事。

---

### Q5：为什么权重是 `half().cpu()`？用 float32 保存不行吗？

**答案：float32 当然能存，但 float16 更好，好处全部都是"省钱省时间"：**

1. **体积减一半**（最直接的好处）：
   - 512 MoE：float32 = ~400MB，float16 = ~200MB
   - 7B 模型：float32 = ~28GB，float16 = ~14GB（这个差距就很夸张了）
2. **上传/下载时间减一半**：从 OSS 下载 28GB 和 14GB 差了好几分钟。
3. **训练实际用的就是 float16**：混合精度训练时，权重的 master copy 可能是 float32，但 forward/backward 跑的是 float16。保存 float16 不会丢精度。
4. **CPU 内存也省一半**：`map_location='cpu'` 加载时，14GB 比 28GB 更不容易 OOM。

> 🔴 那什么情况才需要存 float32？
> 只有一种情况：你要做**非常高精度的权重分析**（比如检查某个参数是否发生了非常微小的数值漂移）。
> 99% 的训练/推理/部署场景，float16 完全够用。

---

### 🌟 附加题 Q6：加载时用的是 resume_path，那 ckp_path 什么时候被用到？

**答案：ckp_path（快速存档）被单独用到的场景：**

1. **推理脚本**：`inference.py` 里只需要权重做推理，直接 `torch.load(ckp_path)` 就够了。
2. **LoRA 微调**：加载 base 模型权重做 LoRA 初始化，只需要 ckp_path。
3. **多个训练任务共享同一个预训练权重**：每个任务都从 ckp_path 初始化，不需要（也不应该）读别人的 optimizer 状态。
4. **手动检查权重**：你想 print 某个 layer 的权重均值方差，打开小文件更快。

> 简单一句话：**"续训用 resume_path，其他场景用 ckp_path。"**

---

## 7. 📝 今日总结

### 🔑 保存 9 个 Key 一张图（前 6 个核心 + 3 个常见 kwargs）

```
              resume_data 字典
     ┌──────────────────────────────────────┐
     │  model       ← 权重 state_dict       │ 必备！~200MB
     │  optimizer   ← Adam动量(state_dict)  │ 必备！~400MB+（不存=白训）
     │  epoch       ← 当前训练到第几轮       │ 必备！int
     │  step        ← 当前轮里第几步         │ 必备！int
     │  world_size  ← 当时用了几张 GPU      │ 必备！int（缩放用）
     │  wandb_id    ← 实验记录ID             │ 必备！曲线连续
     ├──────────────────────────────────────┤
     │  scaler      ← GradScaler state      │ kwargs常见（混合精度）
     │  scheduler   ← LR Scheduler state    │ kwargs常见（学习率）
     │  best_loss   ← 最佳指标               │ kwargs自定义
     │  ...         ← 任意自定义字段         │ kwargs无限扩展
     └──────────────────────────────────────┘
```

### 📐 world_size 缩放公式

```
new_step = old_step × old_world_size ÷ new_world_size
```

记忆口诀：**"老卡数乘老步数，除以新卡数得新步"**

- 2卡→4卡：new_step = 1000 × 2 / 4 = 500（步变少，因为人多干活快）
- 4卡→1卡：new_step = 1000 × 4 / 1 = 4000（步变多，因为人少干活慢）

### ⚡ 原子写两句话

```
1. 永远不要直接 torch.save 到正式文件。先写 .tmp，写完 os.replace 原子改名。
2. .tmp 写一半断电 → 原文件完好，.tmp 是垃圾下次会被覆盖 → 零风险！
```

---

### 📊 保存模式 vs 加载模式对比表

| 对比项 | 保存模式（model is not None） | 加载模式（model is None） |
|---|---|---|
| **触发条件** | 调用时传了 `model=xxx` | 调用时不传 model（或 `model=None`） |
| **主要输出** | 往硬盘写两个文件：`ckp.pth` + `ckp_resume.pth` | 从硬盘读 `ckp_resume.pth`，返回字典 |
| **需要的参数** | model、optimizer、epoch、step、wandb、kwargs 全要 | 只需要 lm_config、weight、save_dir |
| **world_size 处理** | 把当前 world_size 存进字典（L90） | 读 saved_ws，和 current_ws 比，不一样就缩放 step（L112-L114） |
| **原子写** | 用！ckp_tmp→ckp_path，resume_tmp→resume_path（×2 次） | 只读文件，不需要写，所以不用 |
| **解包装（DDP/compile）** | model 要解（L70-L71），kwargs 有 state_dict 也要解（L96-L97） | 不涉及包装（读回来就是干净的 dict） |
| **map_location** | 不涉及（save 没这个参数） | **必须** `map_location='cpu'`（L109） |
| **返回值** | None（存完就完了） | 字典 ckp_data（存过）或 None（没存过） |
| **最后操作** | del + empty_cache() 清显存（L105-L106） | 无 |

---

> 🎓 **Stage6 第 5 课毕业感言**：
> 如果你把这 54 行代码（trainer_utils.py L63-L116）的每一行为什么这么写都讲得出来，
> 那你已经超越了 90% 的只会调 `torch.save` / `torch.load` 的"调参侠"。
> 这就是**工业级训练基础设施工程师**的基本功。
> 下节课我们讲主流程怎么调用它，把断点续训真正串进训练循环里！
