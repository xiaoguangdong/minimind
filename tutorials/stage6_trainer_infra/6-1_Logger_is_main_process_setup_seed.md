# 第6阶段第1课：训练基础设施三件套 —— Logger + is_main_process + setup_seed

---

## 1. 🎯 学习目标

学完本课，你将能做到以下 3 件事：

| 编号 | 学习目标 | 检验标准 |
|:---:|---|---|
| 1 | **看懂 Logger 为什么只打印一张卡的输出** | 8 卡训练时，屏幕上不出现 8 条重复的 loss 打印，只有 rank=0 打日志 |
| 2 | **理解 is_main_process 的 rank 判断逻辑** | 能自己画出真值表，解释为什么 `not dist.is_initialized() or dist.get_rank()==0` 同时兼容单卡和多卡 |
| 3 | **自己解释 setup_seed 为什么要锁 5 个随机源 + cudnn deterministic** | 别人问你"为什么我 seed=42 了但每次训练 loss 曲线不一样"时，你能指出他漏锁了哪一个 |

---

## 2. 🍎 生活比喻

### 比喻一：is_main_process + Logger = 4人小组做实验，只有组长写报告

想象你们班分了一个化学实验小组，4 个人分工合作：

| 角色 | 对应 rank | 做什么 | 能不能写实验报告？ |
|---|:---:|---|---|
| 组长（小明） | rank=0 | 统筹全局 + 自己也做一半实验 | ✅ **可以写，而且只有他写** |
| 组员小红 | rank=1 | 配溶液 A | ❌ 安静干活，不要写 |
| 组员小刚 | rank=2 | 加热试管 | ❌ 安静干活，不要写 |
| 组员小丽 | rank=3 | 记录数据（原始数据） | ❌ 安静干活，不要写 |

如果 4 个人都去写实验报告，会发生什么？老师收作业时会收到 4 份一模一样的报告，每份都写了"溶液 A 由 10ml 盐酸组成"——既浪费纸又让老师看得头大。

**训练时完全一样的道理**：8 张卡都在跑同一个 forward+backward，每张卡算出来的 loss 都差不多（只是各自的那部分数据的 loss）。如果 8 张卡都用 `print()` 打 loss，你的屏幕上会瞬间刷 8 条一模一样的 `loss=2.3145`，根本看不清。

所以我们规定：**只有组长（rank=0）能打日志**，其他卡都闭嘴干活。`is_main_process()` 就是用来判断"你是不是组长"的函数，`Logger()` 就是"打日志前先问一下自己是不是组长"的打印函数。

> **单卡训练的特殊情况**：如果你只是一个人在家做实验（没有小组），那你自己就是组长，当然可以写报告——这就是为什么 `not dist.is_initialized()` 也返回 True：**非分布式（没组队）就默认你是主进程。**

---

### 比喻二：setup_seed = 斗地主开局大家用同一副全新的牌

你和三个朋友约好打 10 局斗地主，想比较"谁的水平更高"。但如果每局开始前的牌都是现场随机抽的：

- 第 1 局你拿到双王 + 4 个 2，赢了 → 是你水平高还是牌好？
- 第 2 局你拿到一手烂牌，输了 → 是你水平差还是运气差？

**根本无法区分水平和运气！**

科学的比法是：**每一局都用完全相同的一副牌**（比如提前打印好牌序，第 1 局牌序是 S1，第 2 局牌序是 S2……10 局打完换一个人，还是用 S1~S10 这 10 副牌）。这样最后比较总得分，才能真正反映水平差异。

setup_seed(42) 干的就是这件事：**给深度学习这个"大赌局"提前定好所有"牌序"（随机数序列）**，保证你明天、下周、下个月跑同样的代码，得到的 loss 曲线、权重初始化、数据 shuffle 顺序完全一模一样。这就叫 **实验可复现性（Reproducibility）**。

---

## 3. 📐 原理

### 3.1 is_main_process 的真值表

is_main_process 是整个训练基础设施里**最核心的判断函数**，代码只有一行，但里面藏着一个巧妙的 **短路求值（Short-circuit Evaluation）** 设计。

先上真值表，逐行解释：

| 场景 | dist.is_initialized() | not dist.is_initialized() | dist.get_rank() | or 最终结果 | 是不是主进程？ |
|---|:---:|:---:|:---:|:---:|:---:|
| **非 DDP（单卡/CPU）** | False | **True** | 不需要算（短路了） | ✅ True | 是！没组队=默认你是组长 |
| **DDP 模式 + rank=0** | True | False | **0** | ✅ True | 是！这就是组长本人 |
| **DDP 模式 + rank=1~7** | True | False | 1（或 2~7） | ❌ False | 不是！干活的组员 |

**短路求值的精妙之处**：在第一个场景（非 DDP）里，`not dist.is_initialized()` 已经是 True 了，Python 根本不会去算后面的 `dist.get_rank()==0`。这很重要——因为在 DDP 没初始化的情况下**直接调用 dist.get_rank() 会报错**！一行 or 同时解决了"兼容单卡"和"避免报错"两个问题。

---

### 3.2 setup_seed：为什么要同时固定 5 个随机源？

深度学习的训练过程里，**随机数无处不在**，而且它们来自 **5 个完全独立的随机数生成器（RNG）**，就像 5 台分别洗牌的机器。你只固定其中一台，其他 4 台还在乱洗，等于白干。

下面是 5 个随机源分别管什么、**漏掉后在哪里炸**：

| 随机源设置代码 | 管什么场景 | 漏掉后会出什么幺蛾子？ |
|---|---|---|
| `random.seed(seed)` | Python 原生的 `random.randint`、`random.choice`、`random.shuffle` | 如果你自己在 Dataset 里写了 `random.choice` 做数据增强，每次训练数据不一样 |
| `np.random.seed(seed)` | NumPy 的 `np.random.rand`、`np.random.shuffle` | 很多老版本 DataLoader 的 sampler 内部用的是 numpy，漏掉后 **DataLoader shuffle 每次不一样**（本课检查问题 Q2 就是考这个） |
| `torch.manual_seed(seed)` | **CPU 上**的 `torch.randn`、`torch.randperm`、权重初始化（Linear/Embedding 等） | 模型初始权重每次不一样，loss 起点就不同，整个曲线不可比 |
| `torch.cuda.manual_seed(seed)` | **当前这张 GPU** 上的 `torch.randn` 等 CUDA 随机算子 | 单 GPU 场景下，GPU 上的 dropout、采样等操作不可复现 |
| `torch.cuda.manual_seed_all(seed)` | **所有 GPU**（多卡训练时 8 张卡一起设置） | 多 GPU 时 rank=1~7 的卡种子没固定，每张卡初始化/ dropout 都不一样 |

> **记忆口诀**：Python 一个（random）→ NumPy 一个 → Torch CPU 一个 → Torch 单卡 CUDA 一个 → Torch 多卡 CUDA 全设一个。**一共 5 个，少一个都不行。**

---

### 3.3 cudnn deterministic vs benchmark：固定出题顺序 vs 按题型换解法

设置完 5 个种子后，还有最后两道保险：`cudnn.deterministic = True` 和 `cudnn.benchmark = False`。这两个是关于 **NVIDIA cuDNN 卷积库（以及各种矩阵乘法优化算法）** 的开关。

继续用考试比喻：

| 设置 | 含义（比喻） | 速度 | 可复现？ |
|---|---|:---:|:---:|
| `cudnn.benchmark = True` | 老师出完题，先花 1 分钟看看这道题适合用"公式法"还是"画图法"，挑最快的方法再开始做 | **快** ~10~30% | ❌ 不可复现！因为每次挑的"最快方法"可能有微小的浮点差异 |
| `cudnn.benchmark = False` | 不管什么题，一律用标准公式法做 | 慢一点点 | ✅ 相同题目步骤一样 |
| `cudnn.deterministic = True` | 不仅方法固定，还规定"草稿纸每行写几个字、小数点后保留几位"，**每一步的四舍五入方式都完全固定** | 再慢一点点 | ✅ 完全可复现！同样输入必定得到完全相同的输出 |
| `cudnn.deterministic = False` | 草稿纸随便写，四舍五入随缘 | 稍快 | ❌ 同样的输入+同样的 seed，输出可能在小数点后第 6 位开始不一样 |

> **什么时候能开 benchmark=True？** 当你做**大规模预训练/消融实验**，确定了模型结构不再改，且已经验证过"不影响收敛趋势"时，为了省电费可以开。**但做对比实验、写论文、调 bug 的时候一律关掉，老老实实 deterministic=True + benchmark=False。**

---

## 4. 💻 源码逐行精解

所有代码都来自 `trainer/trainer_utils.py` 的 L31-L61，我们逐行拆解。

---

### 4.1 is_main_process（L31-L32）—— 一行代码的艺术

```python
# trainer_utils.py L31-L32
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0
```

虽然只有 2 行，但这是整个训练框架里**调用最多、最重要**的判断。我们逐字逐句拆开讲短路求值的 3 种情况：

#### 情况 1：单卡/CPU 训练（DDP 没初始化）

```
not dist.is_initialized()   →   not False   →   True
                                                  ↑
                                            已经是 True 了！
                                            or 后面的 dist.get_rank() 根本不执行！
```

**为什么不执行后面很重要？** 因为如果 DDP 没初始化（没有 `dist.init_process_group()`），直接调 `dist.get_rank()` 会抛出 `RuntimeError: Default process group has not been initialized`。**or 的短路求值让这句代码在单卡场景下安全无报错**，这就是为什么要写 `not dist.is_initialized() or ...` 而不是先判断再加 if。

#### 情况 2：8 卡训练，当前代码跑在 rank=0 上（组长卡）

```
not dist.is_initialized()   →   not True   →   False
然后继续算后半句：
dist.get_rank() == 0        →   0 == 0     →   True
                                                  ↑
                                       False or True = True
```

✅ 返回 True，说明这张卡是主进程，可以打日志、存 checkpoint、写 wandb。

#### 情况 3：8 卡训练，当前代码跑在 rank=1（或 rank=2~7 任意一张）

```
not dist.is_initialized()   →   not True   →   False
然后继续算后半句：
dist.get_rank() == 0        →   1 == 0     →   False
                                                  ↑
                                       False or False = False
```

❌ 返回 False，这张卡是干活的组员，打日志、存 checkpoint 这些事一律跳过。

---

### 4.2 Logger（L35-L37）—— 会"挑人"的打印函数

```python
# trainer_utils.py L35-L37
def Logger(content):
    if is_main_process():
        print(content)
```

**就这么简单？对，就这么简单，而且就该这么简单。**

让我们对比一下 **裸 print** 和 **Logger** 在 8 卡训练时的区别：

| 写法 | 8 卡训练时屏幕输出 | 后果 |
|---|---|---|
| `print("loss =", loss.item())` | 8 条 `loss = 2.3145` 齐刷刷出现 | 刷屏、日志重复、wandb 可能被重复写入 |
| `Logger("loss = " + str(loss.item()))` | **1 条** `loss = 2.3145`（只有 rank=0 打了） | 清爽、干净、和单卡训练时一模一样 |

> **设计哲学**：Logger 函数里已经内置了 `if is_main_process()`，所以你在业务代码里**永远不用再写 `if is_main_process(): print(...)`**，直接无脑写 `Logger(...)` 就行——简单、不容易忘。

**进阶知识**：为什么 8 张卡 loss 一样？因为 DDP 训练时，每张卡拿到的是不同的数据分片，各自算自己的 loss，然后反向传播时梯度通过 `allReduce` 自动做了平均。所以严格来说 8 张卡的 loss 是各自分片的 loss（会略有不同），但因为梯度同步了，整体收敛趋势一致，**只看 rank=0 的 loss 就足够监控训练了**。

---

### 4.3 setup_seed（L54-L61）—— 8 行代码锁死所有随机性

```python
# trainer_utils.py L54-L61
def setup_seed(seed: int):
    random.seed(seed)                      # L55
    np.random.seed(seed)                   # L56
    torch.manual_seed(seed)                # L57
    torch.cuda.manual_seed(seed)           # L58
    torch.cuda.manual_seed_all(seed)       # L59
    torch.backends.cudnn.deterministic = True   # L60
    torch.backends.cudnn.benchmark = False      # L61
```

一行一行看每个设置到底锁了什么：

#### L55 `random.seed(seed)` —— 锁 Python 标准库
管的是 `random.random()`、`random.randint(0, 10)`、`random.choice([1,2,3])`、`random.shuffle(list)`。
- 如果你在 Dataset 的 `__getitem__` 里自己写了数据增强（比如 `random.choice` 选一种增强方式），这行没写的话，每轮 epoch 数据增强策略都不一样。

#### L56 `np.random.seed(seed)` —— 锁 NumPy
管的是 `np.random.rand()`、`np.random.randn()`、`np.random.shuffle()`。
- 很多经典的 DataLoader sampler、数据划分（比如 sklearn 的 train_test_split）底层用的是 numpy 随机。**漏这行的话，DataLoader 即使设置了 shuffle=True，每次训练的样本顺序还是不一样**——这是新手最常踩的坑。

#### L57 `torch.manual_seed(seed)` —— 锁 PyTorch CPU
管的是 CPU 上 `torch.randn(3,3)`、`torch.randperm(10)` 以及**模型权重初始化**（`nn.Linear`、`nn.Embedding` 的随机初始化权重都走这个）。
- 漏这行的话，每次运行模型初始权重完全不同，loss 从第 0 步就不一样，曲线根本没法对比。

#### L58 `torch.cuda.manual_seed(seed)` —— 锁「当前这张」GPU
管的是**当前进程绑定的那张 GPU** 上的 CUDA 随机算子，比如 CUDA 上的 dropout、`torch.randn` 放到 GPU 上之后的生成。
- 注意：这行只管「当前卡」，如果是多卡训练，rank=1~7 的卡不受影响。

#### L59 `torch.cuda.manual_seed_all(seed)` —— 锁「所有」GPU
多卡训练时，把当前进程组里的**全部 GPU** 一次性设置同一个种子。8 卡训练时 rank=0~7 每张卡都会执行这行，确保大家拿到的 CUDA 随机序列一致。

> **为什么 L58 和 L59 都写？** 因为有些老代码/特殊场景下，手动设置单卡是必须的，`manual_seed_all` 不包含 `manual_seed`（官方文档明确说这是两个独立接口）。**保险起见两个都写，反正不冲突。**

#### L60 `cudnn.deterministic = True` —— 强制 cuDNN 用确定性算法
让 cuDNN 的卷积、矩阵乘法等算子**每次都走完全一样的计算路径**，包括四舍五入方式、分块大小全部固定。
- 开了之后会慢一点点，但同样的输入 + 同样的权重 = 完全一样的输出。

#### L61 `cudnn.benchmark = False` —— 禁止 cuDNN 自动搜索最快算法
benchmark=True 时，cuDNN 会在第一次遇到某尺寸的卷积时，花几秒跑一遍所有可用算法，挑最快的那个缓存起来以后用。
- 但这个"挑最快"过程本身是启发式的，同样的尺寸在不同机器/不同 GPU 温度下可能挑的算法不一样，造成结果微小差异。所以**追求可复现时一律设为 False**。

---

## 5. 🔧 动手实验

下面两段代码可以直接复制到任意 `.py` 文件里运行，不需要 GPU 也能验证大部分结论。

---

### 实验 A：is_main_process 逻辑模拟（25 行）

**目的**：不用真的起 DDP，手动模拟 3 种场景验证 is_main_process 的返回值。

```python
"""
实验 A：is_main_process 三种场景模拟
直接运行：python experiment_a.py
预期输出：三个 assert 全部通过，没有报错
"""
import torch.distributed as dist

# ============================================
# 先把原函数抄过来，方便我们单独测试
# ============================================
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ============================================
# 场景 1：DDP 没初始化（单卡/CPU）
# ============================================
print("【场景 1】DDP 未初始化（单卡/CPU模式）")
result1 = is_main_process()
print(f"  is_main_process() = {result1}")
assert result1 == True, "❌ 场景 1 失败：非 DDP 应该是主进程！"
print("  ✅ 场景 1 通过：非 DDP 默认是主进程\n")


# ============================================
# 场景 2 & 3：我们没法真的起 DDP，但可以 mock 真值表
#   （真实多卡场景下，可以在每张卡上 print(dist.get_rank()) 验证）
# ============================================
print("【场景 2 & 3】多卡 DDP 真值表验证（逻辑推演）")

# 模拟真值表（用变量替换函数结果）
truth_table = [
    # (dist初始化?, rank, 预期结果)
    (False, "N/A", True),    # 场景1：非 DDP
    (True,  0,     True),    # 场景2：rank=0（组长）
    (True,  1,     False),   # 场景3：rank=1（组员1）
    (True,  3,     False),   # 场景3+：rank=3（组员3）
    (True,  7,     False),   # 场景3+：rank=7（组员7）
]

for i, (is_init, rank, expect) in enumerate(truth_table):
    if is_init:
        # DDP初始化后，按原函数的 or 逻辑计算
        result = (not is_init) or (rank == 0)
    else:
        # DDP未初始化时，短路求值直接返回 True
        result = (not is_init)

    status = "✅" if result == expect else "❌"
    print(f"  {status} 测试{i+1}: is_init={is_init}, rank={rank} "
          f"→ 返回={result}, 预期={expect}")
    assert result == expect, f"真值表第{i+1}行逻辑错了！"

print("\n🎉 所有 is_main_process 测试全部通过！")
```

**运行后你会看到**：5 组真值表测试全部通过。注意观察场景 1 是怎么被短路求值直接返回 True 的。

---

### 实验 B：setup_seed(42) 可复现验证（28 行）

**目的**：分两部分验证 —— ① 种子锁 5 个后随机数完全一致；② 注释掉 cudnn deterministic 后 Conv2d 输出变不稳定。

```python
"""
实验 B：setup_seed(42) 可复现性验证
直接运行：python experiment_b.py
如果有 GPU，第二部分的 Conv2d 验证会更明显；没有 GPU 第一部分也能说明问题。
"""
import random
import numpy as np
import torch


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate_5_numbers():
    """生成 5 个不同来源的随机数，拼成 tuple 方便对比"""
    t = torch.randn(5).tolist()          # torch CPU 来源
    n = np.random.rand(3).tolist()       # numpy 来源
    r = [random.randint(0, 100) for _ in range(3)]  # Python random 来源
    return (tuple(t), tuple(n), tuple(r))


# ============================================
# 第一部分：连续两次 setup_seed(42)，随机数完全一致
# ============================================
print("【第一部分】验证 5 个随机源被锁定")
setup_seed(42)
run1 = generate_5_numbers()
print(f"  第 1 次 (seed=42): {run1}")

setup_seed(42)  # ← 重新设回 42
run2 = generate_5_numbers()
print(f"  第 2 次 (seed=42): {run2}")

assert run1 == run2, "❌ 两次 seed=42 结果不一样！说明有随机源没锁住！"
print("  ✅ 两次 seed=42 输出完全一致，5 个随机源都锁好了！\n")


# ============================================
# 第二部分：注释掉 cudnn.deterministic 后 Conv2d 是否稳定
#   （没有 GPU 时这部分会自动跳过）
# ============================================
print("【第二部分】验证 cudnn.deterministic 对 Conv2d 的影响")

def conv_test(deterministic: bool):
    setup_seed(42)
    if not deterministic:
        # 模拟"注释掉 L60"的情况 —— deterministic 改回默认的 False
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True  # 顺便开开 benchmark 看差异

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
    x = torch.randn(2, 3, 32, 32).to(device)  # 固定输入
    y = conv(x)
    return y.sum().item()

if torch.cuda.is_available():
    out_det = conv_test(deterministic=True)
    out_det2 = conv_test(deterministic=True)
    print(f"  deterministic=True 两次结果: {out_det:.6f} vs {out_det2:.6f}")
    print(f"  → 差值 = {abs(out_det - out_det2):.10f}")

    out_nondet = conv_test(deterministic=False)
    out_nondet2 = conv_test(deterministic=False)
    print(f"  deterministic=False 两次结果: {out_nondet:.6f} vs {out_nondet2:.6f}")
    print(f"  → 差值 = {abs(out_nondet - out_nondet2):.10f}")

    if abs(out_det - out_det2) < 1e-8:
        print("  ✅ deterministic=True 时完全稳定")
    else:
        print("  ⚠️  deterministic=True 仍有微小差异（可能是驱动版本）")
    if abs(out_nondet - out_nondet2) > 1e-8:
        print("  ✅ deterministic=False 时确实有差异，复现实验必须开 deterministic")
    else:
        print("  ⚠️  两次碰巧一样，多跑几次通常会有差异")
else:
    print("  (没有检测到 GPU，Conv2d cudnn 部分跳过 —— 有 GPU 时再验证)")

print("\n🎉 实验 B 完成！")
```

**运行后你会看到**：

1. 第一部分两次 seed=42 生成的 5 个 torch 数、3 个 numpy 数、3 个 Python 随机整数**完全一模一样**。
2. 第二部分（有 GPU 的情况下）：`deterministic=True` 时两次 Conv2d 输出差在 `1e-10` 以下（几乎完全一致）；`deterministic=False` 时通常能看到小数点后 6~7 位开始出现差异。

---

## 6. ❓ 检查问题（附答案）

### Q1：为什么 rank=2 的卡明明做了 `loss.backward()`，但 Logger 不打印它的 loss？

**答**：因为 Logger 函数内部（trainer_utils.py L36）有一行 `if is_main_process():`。is_main_process 判断的是 `not dist.is_initialized() or dist.get_rank()==0`。rank=2 时，dist 已经初始化（`is_initialized()=True`），且 `get_rank()=2 ≠ 0`，所以 is_main_process 返回 **False**，print 那一行根本不会执行。8 张卡只有 rank=0 打日志，这是故意设计的，防止 8 条重复日志刷屏。

> **虽然 rank=2 的 loss 没打印，但它的梯度会通过 DDP 的 allReduce 参与全局梯度平均**，不影响训练——只是不打印而已，没有白算。

---

### Q2：我只写了 `torch.manual_seed(42)`，但 DataLoader 设了 `num_workers=4, shuffle=True`，每次 shuffle 出来的顺序不一样，为什么？

**答**：你漏锁了 **NumPy 随机源**（`np.random.seed(seed)`）+ **Python random 随机源**（`random.seed(seed)`）。PyTorch DataLoader 的 shuffle 和 sampler 内部以及各 worker 的子进程里，往往用的是 NumPy / Python 原生 random 来打乱索引，而不是 torch 自己的 RNG。**只锁 torch.manual_seed 等于只锁了 5 台洗牌机里的 1 台**，另外 4 台还在哗哗乱洗。

> **DataLoader num_workers 的额外坑**：即使锁了 seed，如果没设 `generator=torch.Generator().manual_seed(seed)` 传给 DataLoader，各 worker 子进程的 RNG 继承也可能出问题。**setup_seed 是基础，配合 DataLoader generator 才是双保险。**

---

### Q3：训练时 `cudnn.benchmark=True` 明明能加速 10%~30%，为什么要在 setup_seed 里关成 False？什么时候能开？

**答**：
- **为什么要关**：`benchmark=True` 会让 cuDNN 在第一次遇到某个尺寸的卷积/矩阵乘法时，**跑一套启发式搜索**（把所有可能的算法跑一遍挑最快的）。这个搜索过程结果不保证稳定——同样尺寸在不同 GPU 温度、不同驱动状态下可能挑不同算法，造成**相同输入+相同权重得到的输出在小数点后 6~7 位不一样**，破坏可复现性。
- **什么时候能开**：
  1. 做大规模预训练，模型结构彻底固定、不做 ablation 对比了，纯追求速度省电费时；
  2. 推理部署（推理本来就不需要每次都可复现对比，快就完事了）；
  3. 你已经验证过关 benchmark 对 loss 曲线和最终精度没有任何影响（比如连续跑 3 次 benchmark=True，最终精度差都在可接受范围内）。
- **什么时候绝对不能开**：写论文做消融实验（ablation study）、调 bug、对比两个不同模型/超参的性能差异——这些场景下**必须保证唯一变量是你改的那个东西**，其他一切都要锁定。

---

### Q4（附加题）：为什么 setup_seed 里既写了 `torch.cuda.manual_seed(seed)` 又写了 `torch.cuda.manual_seed_all(seed)`？只写一个不行吗？

**答**：
- `manual_seed(seed)` 只设置**当前进程绑定的那一张 GPU** 的 CUDA RNG；
- `manual_seed_all(seed)` 设置**所有可见 GPU** 的 CUDA RNG。

在绝大多数 DDP 场景下，一个进程只绑一张卡（`torch.cuda.set_device(local_rank)`），所以 `manual_seed` 和 `manual_seed_all` 的效果是等价的——因为当前进程"可见"的 GPU 就只有那一张。**但为了覆盖所有极端情况（比如有人在 rank=0 上操作多卡、或者非 DDP 多卡并行），官方最佳实践和工业代码里都是两个一起写**，反正多写一行不报错也不影响性能，属于"花 1 行代码买个万全保险"。

---

## 7. 📝 今日总结

### 流程简表：训练启动时基础设施做了什么？

| 步骤 | 调用什么 | 做了什么 | 目的 |
|:---:|---|---|---|
| ① | `setup_seed(42)` | 锁 Python random + NumPy + Torch CPU + 单卡 CUDA + 多卡 CUDA，共 5 个随机源 + cudnn deterministic | **保证可复现**：今天、下周、下个月跑同样代码，loss 曲线一模一样 |
| ② | `init_distributed_mode()` | 初始化 DDP 进程组、设置 `local_rank` 绑定 GPU | **多卡组队**：告诉 PyTorch "我们一共 8 张卡一起干活，你是第几张" |
| ③ | 代码中所有 `Logger(...)` | 内部先 `if is_main_process()` 判断，是主进程才 print | **防刷屏**：8 卡训练日志不重复 8 次，只让 rank=0 打 |

---

### 一句话口诀

> **非 DDP 就是主进程，多卡只有 rank0 打日志；随机源要一次锁全 5 个，少一个都不可复现。**

把这句话抄在你的训练代码开头当注释，下次遇到"为什么我的实验不能复现""为什么多卡日志重复 8 遍"的问题时，先回来对照这句话检查——90% 的坑都在这里面。
