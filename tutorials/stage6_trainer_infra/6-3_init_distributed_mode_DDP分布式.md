# 第6阶段第3课：init_distributed_mode —— DDP 分布式环境初始化

---

## 1. 🎯 学习目标

学完这一课，你将能：

✅ **理解 4 个核心环境变量的含义**：
- `RANK`：我是谁？（全局编号）
- `LOCAL_RANK`：我在当前机器上是几号？（本地编号）
- `WORLD_SIZE`：总共有多少个人？（全局总数）
- `MASTER_ADDR`：我们去哪儿集合？（老大概号）

✅ **能看懂 torchrun 和 NCCL 到底在做什么**：
- torchrun 就像"发号施令的教导主任"，一次启动多个进程
- NCCL 就像"英伟达 GPU 之间的高速公路"，让卡和卡之间快速说话

✅ **理解"一张卡必须绑定一个 device"这件事**：
- 就像春游前必须先确定每个人坐哪辆车，不然后果很严重
- 不绑定会出现"模型一半在卡0一半在卡1"的诡异 BUG

---

## 2. 🍎 生活比喻：学校春游

想象一下：**学校组织春游，8 个班坐 8 辆大巴车，目的地都是同一个公园。**

### 🚌 DDP = 春游的故事

| 分布式概念 | 春游比喻 | 解释 |
|-----------|---------|------|
| **DDP** | 8 辆车一起去春游 | Distributed Data Parallel，多张卡一起训练模型 |
| **每个进程** | 每个班 | 一个进程管一张 GPU 卡 |
| **RANK** | 全局班级编号（1班~8班） | 全局唯一编号，从 0 开始数 |
| **LOCAL_RANK** | 车号（1号车~8号车） | 同一台机器上的编号，从 0 开始数 |
| **WORLD_SIZE** | 总共 8 辆车 | 全局总共有多少个进程（多少张卡） |
| **MASTER_ADDR** | 集合地点：学校操场 | "老大"（rank=0）所在的地址 |
| **MASTER_PORT** | 操场的具体旗杆位置 | "老大"监听的端口号 |

### 🎯 重点：为什么分 RANK 和 LOCAL_RANK？

**如果只有 1 台机器（8 张卡）：**
- RANK = [0,1,2,3,4,5,6,7]
- LOCAL_RANK = [0,1,2,3,4,5,6,7]
- 这时它们是**一样的**！

**如果有 2 台机器（每台 4 张卡，共 8 张卡）：**
- 机器 A：RANK = [0,1,2,3]，LOCAL_RANK = [0,1,2,3]
- 机器 B：RANK = [4,5,6,7]，LOCAL_RANK = [0,1,2,3]
- 这时它们就**不一样**了！

> 💡 初中生小课堂：RANK 是"全学校的班级编号"，LOCAL_RANK 是"你坐的车号"。如果只有一栋教学楼，两者一样；如果有两栋教学楼，就不一样了。

### 🚗 torch.cuda.set_device(local_rank) = "老师告诉你坐哪辆车"

春游出发前，老师会对每个同学说："张三，你今天坐 5 号车！"
- 如果你没听到这句话，你可能会上错车
- 如果大家都乱坐车，5 号车可能坐了 100 人，3 号车一个人也没有
- **后果就是：堵车 + 车不够 + 谁都走不了**

`torch.cuda.set_device(local_rank)` 就是这句"上车指令"，告诉当前进程：
"你是负责管理第 X 号 GPU 卡的，别去碰别的卡！"

---

## 3. 📐 原理：4 个变量 + NCCL 高速公路

### 3.1 四个核心环境变量真值表

**场景：单机 2 张 3090 显卡训练**

| 环境变量 | 进程 0（第 1 张卡）的值 | 进程 1（第 2 张卡）的值 | 解释 |
|---------|----------------------|----------------------|------|
| `RANK` | `0` | `1` | 全局编号：第 0 号、第 1 号 |
| `LOCAL_RANK` | `0` | `1` | 本机编号：第 0 号卡、第 1 号卡 |
| `WORLD_SIZE` | `2` | `2` | 总共有 2 个进程（2 张卡） |
| `MASTER_ADDR` | `localhost` | `localhost` | 都在本机，所以叫"本地主机" |
| `MASTER_PORT` | `29500` | `29500` | 约好通过这个端口说话 |

> 💡 `localhost` 就是"我自己这台电脑"的意思，就像打电话拨"0"是打给自己房间一样。

### 3.2 NCCL 是什么？

**NCCL = NVIDIA Collective Communications Library**

翻译成人话：**英伟达 GPU 之间通信用的"高速公路"**。

想象一下：
- 没有 NCCL 时，GPU 之间说话就像"走路送纸条"，慢得要死
- 有了 NCCL，GPU 之间说话就像"开跑车走高速公路"，飞快！

**为什么 GPU 之间需要说话？**

因为 DDP 训练时，每张卡：
1. 各自算各自的梯度（每个班自己春游）
2. 算完后要"对答案"——把所有卡的梯度取平均（大家回到学校一起汇总游记）
3. 这个"对答案"的过程叫 `all_reduce`，需要 GPU 之间大量传数据

所以 **GPU 之间的通信速度越快，整体训练就越快！**

### 3.3 为什么 CPU 模式下走 gloo？

| Backend | 适用场景 | 比喻 |
|---------|---------|------|
| **nccl** | GPU 之间通信 | 8 车道高速公路，专门跑 GPU 的车 |
| **gloo** | CPU 之间通信 | 普通国道，CPU 之间走走足够了 |

> 💡 简单记：有 GPU 就用 nccl，没 GPU 就用 gloo。就像"有高速走高速，没高速走国道"。

---

## 4. 💻 源码逐行精解（trainer_utils.py L44-L51）

让我们一行一行来啃这段代码：

```python
def init_distributed_mode():                          # L44
    if int(os.environ.get("RANK", -1)) == -1:          # L45
        return 0  # 非DDP模式                          # L46
                                                      # L47
    dist.init_process_group(backend="nccl")            # L48
    local_rank = int(os.environ["LOCAL_RANK"])         # L49
    torch.cuda.set_device(local_rank)                  # L50
    return local_rank                                  # L51
```

---

### 🔍 L44：函数定义

```python
def init_distributed_mode():
```

**人话翻译**：定义一个叫"初始化分布式模式"的函数。
- 它不接收任何参数（所有信息从环境变量里读）
- 它会返回一个数字：当前进程应该用第几号 GPU

---

### 🔍 L45-L46：哨兵检查 —— 我是不是在分布式模式？

```python
if int(os.environ.get("RANK", -1)) == -1:
    return 0  # 非DDP模式
```

#### 🤔 什么是"哨兵"？

**哨兵 = 一个特殊值，用来表示"没找到"的情况。**

这里用 `-1` 当哨兵：
- 如果 `RANK` 环境变量**设置了**，比如值是 `0`，那 `os.environ.get("RANK", -1)` 就返回 `"0"`，转成 int 是 `0`
- 如果 `RANK` 环境变量**没设置**，`os.environ.get("RANK", -1)` 就返回默认值 `-1`

#### 🤔 为什么用 -1 当哨兵？

因为 **RANK 的合法值永远是 ≥ 0 的**（0,1,2,3,...），所以 `-1` 肯定是"非法值"，用来表示"不存在"特别安全。

> 💡 生活比喻：老师点名，没点到的人就记为"缺席=-1"，因为学号都是正数，-1 肯定不是真学号。

#### 🤔 为什么没设置 RANK 就返回 0？

如果 `RANK` 没设置，说明用户**根本没启动分布式训练**，就是普通的单卡跑脚本：
- 这时就当自己是"第 0 号卡"来用
- 外层会拿到 `args.device = f"cuda:{0}"`，也就是用第 0 张卡
- **单卡也能正常工作，兼容单卡和多卡两种情况！**

---

### 🔍 L48：初始化进程组 —— 大家先打个招呼

```python
dist.init_process_group(backend="nccl")
```

**这是整段代码最核心的第一行，必须第一个调用！**

#### 🤔 这行在做什么？

它做了以下事情：
1. 找到 `MASTER_ADDR:MASTER_PORT` 指定的"老大"（rank=0）
2. 所有进程都去老大那里"报到"
3. 老大确认"人都到齐了吗？"（应该有 WORLD_SIZE 个人）
4. 人齐了，老大给每个人发一个"通信手册"（建立 NCCL 连接）
5. 从此以后，大家就可以互相说话了（all_reduce、broadcast 等）

#### 🤔 为什么要第一个 init？

因为 **PyTorch 的其他分布式函数必须等进程组初始化完成后才能调用**！

| 函数 | 调用时机 |
|------|---------|
| `dist.init_process_group()` | ✅ 必须第一个 |
| `dist.get_rank()` | ❌ 必须在 init 之后 |
| `dist.get_world_size()` | ❌ 必须在 init 之后 |
| `dist.all_reduce(...)` | ❌ 必须在 init 之后 |

> 💡 生活比喻：春游出发前，老师必须先"集合所有人点个名"，确认人到齐了才能开始。没点名就出发，肯定会有人走丢！

---

### 🔍 L49：读取 LOCAL_RANK —— 我在本机是几号？

```python
local_rank = int(os.environ["LOCAL_RANK"])
```

#### 🤔 谁往环境变量里塞的 LOCAL_RANK？

两种方式会自动塞：

1. **torchrun 启动（最常用）：**
   ```bash
   torchrun --nproc_per_node=2 train.py
   ```
   torchrun 会自动启动 2 个进程，给每个进程设置好 RANK、LOCAL_RANK、WORLD_SIZE 等环境变量。

2. **mp.spawn 启动（代码里手动开多进程）：**
   PyTorch 的 multiprocessing.spawn 也会自动设置这些变量。

#### 🤔 为什么用 `os.environ["LOCAL_RANK"]` 而不是 `os.environ.get(...)`？

因为 **L45 已经确认是分布式模式了**，如果是分布式模式，LOCAL_RANK 一定存在！
如果不存在，那说明环境有问题，让它直接报错更好（快速暴露问题）。

> 💡 编程小技巧：确定一定存在的东西，就不用 get，直接拿。这样写错了会立刻报错，而不是悄悄用默认值然后出诡异 BUG。

---

### 🔍 L50：绑定 device —— ⚠️ 这行非常关键！

```python
torch.cuda.set_device(local_rank)
```

**这是整段代码最容易被忽略但最重要的一行！**

#### 🤔 这行到底做了什么？

它告诉 PyTorch：**"从现在开始，这个进程默认操作的 GPU 就是 local_rank 这张卡。"**

之后你写：
```python
model.cuda()        # 自动放到 local_rank 那张卡上，而不是默认的 cuda:0
tensor = torch.randn(10).cuda()  # 同上
```

#### 🤔 为什么必须绑定 device？

**如果不绑定，所有进程都会默认去用 cuda:0（第 0 张卡）！**

想象 2 张卡的情况：

| 没绑定 device 时会发生什么 | 后果 |
|--------------------------|------|
| 进程 0 的模型 → 放到 cuda:0（正确） | 卡 0 压力正常 |
| 进程 1 的模型 → 也放到 cuda:0（错误！） | 卡 0 内存爆炸 OOM |
| 进程 1 的卡 1 呢？ | 闲置，完全没用上！ |

更恐怖的情况——**"模型一半在卡 0 一半在卡 1"**：
- 第一层参数创建时默认 cuda:0
- 中间某段代码 `.to(f"cuda:{rank}")` 把一部分移到 cuda:1
- 最后做 forward 时：输入在卡 0，参数一半在卡 0 一半在卡 1
- **报错：RuntimeError: Expected all tensors to be on the same device**

> 💡 生活比喻：如果没说清楚谁坐哪辆车，8 个班都去挤 1 号车，1 号车压爆了，其他 7 辆车空着没人坐。春游彻底泡汤！

---

### 🔍 L51：返回 local_rank

```python
return local_rank
```

#### 🤔 返回给谁用？

外层训练脚本会这么用：
```python
local_rank = init_distributed_mode()
args.device = f"cuda:{local_rank}"
```

然后整个训练过程中，所有东西都 `.to(args.device)`，确保全部在正确的卡上。

> 💡 为什么返回 local_rank 而不是 rank？
> 因为 **device id 是本机的 GPU 编号**，和全局 rank 无关。
> 比如机器 B 的 rank=4，但它在本机是第 0 号卡，所以 device 是 cuda:0 不是 cuda:4！

---

## 5. 🔧 动手实验

### 实验 A：模拟单进程走一遍函数

**伪代码模拟 RANK=0 的情况：**

```python
import os

# 模拟 torchrun 帮我们设置的环境变量
os.environ["RANK"] = "0"
os.environ["LOCAL_RANK"] = "0"
os.environ["WORLD_SIZE"] = "2"
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "29500"

# 走一遍 L45
rank_val = int(os.environ.get("RANK", -1))
print(f"L45 检查: RANK={rank_val}, 不是 -1, 继续分布式模式")

# 跳过 L48（需要真实多进程，这里模拟不出来）
# 走 L49
local_rank = int(os.environ["LOCAL_RANK"])
print(f"L49 读 LOCAL_RANK: {local_rank}")

# 走 L50（真实环境会执行）
print(f"L50 执行 torch.cuda.set_device({local_rank})")

# 走 L51
print(f"L51 返回: {local_rank}")
```

**再模拟 RANK=1 的情况，把上面的 RANK 和 LOCAL_RANK 都改成 "1"，看看输出。**

### 实验 B：故意去掉 L50，看会报什么错

**伪代码模拟"没设置 device"的后果：**

```python
# 假设 2 个进程，都没执行 set_device

# 进程 0：
model.cuda()           # 默认去 cuda:0
optimizer.cuda()       # 也去 cuda:0
data.cuda()            # 也去 cuda:0
# 目前没问题

# 进程 1：
model.cuda()           # 也去 cuda:0（错了！应该去 cuda:1）
# ❌ cuda:0 的内存不够了！
# 报错：torch.cuda.OutOfMemoryError: CUDA out of memory

# 更惨的情况——有的代码手动指定了 rank：
model.to(f"cuda:{rank}")  # rank=1, 去 cuda:1
# 但有的代码没指定，还是默认去 cuda:0
# 然后 NCCL 通信时：
RuntimeError: NCCL tensors must be on GPUs, but found tensor on CPU
# 或者
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!
```

> 🚨 **见过这个坑以后就知道修哪里了！** 看到 "NCCL tensors must be on GPUs" 或者 "found at least two devices"，先去检查 `init_distributed_mode` 里有没有那行 `torch.cuda.set_device(local_rank)`。

### 实验 C：torchrun 启动时 4 个 env 变量的真值表

**启动命令：**
```bash
torchrun --nproc_per_node=2 trainer/train_pretrain.py
```

**启动后，2 个进程读到的值：**

| 环境变量 | 进程 0 读到的值 | 进程 1 读到的值 |
|---------|---------------|---------------|
| `RANK` | `0` | `1` |
| `LOCAL_RANK` | `0` | `1` |
| `WORLD_SIZE` | `2` | `2` |
| `MASTER_ADDR` | `127.0.0.1`（或 localhost） | `127.0.0.1`（或 localhost） |

**如果是多机：2 机 4 卡，每台 2 卡**

| 环境变量 | 机器A进程0 | 机器A进程1 | 机器B进程0 | 机器B进程1 |
|---------|-----------|-----------|-----------|-----------|
| `RANK` | `0` | `1` | `2` | `3` |
| `LOCAL_RANK` | `0` | `1` | `0` | `1` |
| `WORLD_SIZE` | `4` | `4` | `4` | `4` |
| `MASTER_ADDR` | `192.168.1.100`（机器A的IP） | `192.168.1.100` | `192.168.1.100` | `192.168.1.100` |

> 💡 观察上表：多机时 RANK 全局递增（0-3），但 LOCAL_RANK 每台机器都从 0 开始数（0-1）。这就是为什么要分两个变量！

---

## 6. ❓ 检查问题（附答案）

### Q1：单机 4 卡训练，MASTER_ADDR 为什么是 localhost，不用写公网 IP？

**答：**
因为 4 个进程都在**同一台电脑内部**说话，不需要出门去互联网。
- `localhost` = 我自己这台电脑（相当于打电话拨"内线 0"）
- 公网 IP = 从外面找进来的地址（相当于"北京市朝阳区XX号"）

单机训练时，4 个进程都是"自己家人说话"，用内线 localhost 足够了，又快又安全。

---

### Q2：RANK 和 LOCAL_RANK 什么时候不一样？

**答：多机训练的时候不一样！**

举个具体的例子：**2 台机器，每台 4 张卡，共 8 张卡**

| | 机器 1（IP: 192.168.1.100） | 机器 2（IP: 192.168.1.101） |
|---|---|---|
| 第 1 张卡 | RANK=0, LOCAL_RANK=0 | RANK=4, LOCAL_RANK=0 |
| 第 2 张卡 | RANK=1, LOCAL_RANK=1 | RANK=5, LOCAL_RANK=1 |
| 第 3 张卡 | RANK=2, LOCAL_RANK=2 | RANK=6, LOCAL_RANK=2 |
| 第 4 张卡 | RANK=3, LOCAL_RANK=3 | RANK=7, LOCAL_RANK=3 |

观察：
- RANK：0~7 全局唯一，不重复（全学校班级编号）
- LOCAL_RANK：两边都是 0~3，各自独立（每栋楼的教室号）

**单机训练时，两者是一样的。**

---

### Q3：初始化了 DDP，但没走 L50 set_device，最常见的报错长什么样？

**答：最常见的报错有三类：**

**报错 1：OOM 内存爆炸（80% 的人踩的坑）**
```
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 200.00 MiB
(GPU 0; 23.69 GiB total capacity; 20.00 GiB already allocated...)
```
原因：所有进程都往 cuda:0 上塞东西，卡 0 撑爆了，其他卡闲着。

**报错 2：设备不匹配（15% 的人踩的坑）**
```
RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cuda:1!
```
原因：有的代码用了默认 cuda:0，有的代码手动指定了 cuda:rank，模型被拆到两张卡上了。

**报错 3：NCCL 找不到 GPU（5% 的人踩的坑）**
```
RuntimeError: NCCL tensors must be on GPUs, but found tensor on CPU
```
原因：有的张量根本没放到 GPU 上，还在 CPU 内存里，NCCL 通信就会炸。

> ✅ 看到这些报错，第一反应：检查 `init_distributed_mode` 有没有那行 `set_device`！

---

### Q4：单卡跑脚本时，RANK env 没设置——为什么这时返回 0 是合理的？

**答：**

单卡跑的场景（没有用 torchrun，直接 `python train.py`）：
- 用户就是想用一张卡训练
- 没有"多进程"、"分布式"这些事
- 最常用的就是第 0 号卡（cuda:0）

所以 L45-L46 的设计非常聪明：
- 如果没设置 RANK → 当作单卡模式 → 返回 0 → 用 cuda:0
- 如果设置了 RANK → 当作分布式模式 → 走完整初始化流程

**一份代码，同时兼容单卡和多卡两种用法！** 用户不用改代码，改启动方式就行：
```bash
# 单卡：直接跑
python train.py

# 多卡：用 torchrun
torchrun --nproc_per_node=4 train.py
```

> 💡 这就是"良好的接口设计"——让简单的事情简单，让复杂的事情也可能。

---

## 7. 📝 今日总结

### 🖼️ 4 变量一图记

```
全局视角 (WORLD_SIZE = 8)
┌───────────────────────────────────────────────┐
│  RANK=0  RANK=1  RANK=2  RANK=3  RANK=4 ...  │  ← 全局编号，不重复
└───────────────────────────────────────────────┘

机器 1 视角                    机器 2 视角
┌──────────────────────┐     ┌──────────────────────┐
│ LOCAL=0 LOCAL=1 ...  │     │ LOCAL=0 LOCAL=1 ...  │  ← 本机编号，独立
│  (GPU0)  (GPU1)      │     │  (GPU0)  (GPU1)      │
└──────────────────────┘     └──────────────────────┘
         ↑                            ↑
         └──────── MASTER_ADDR ────────┘
              (老大的地址，所有人都要知道)
```

### 🔄 init_distributed_mode 四步流程

```
L45 检查 RANK 环境变量
   │
   ├─ 没设置（=-1）→ return 0  (单卡模式，直接用 cuda:0)
   │
   └─ 设置了 → 继续往下走
         │
         ▼
L48 dist.init_process_group("nccl")  ← 所有人集合点名，建 NCCL 高速路
         │
         ▼
L49 读 LOCAL_RANK = int(os.environ["LOCAL_RANK"])  ← 知道自己本机是几号
         │
         ▼
L50 torch.cuda.set_device(local_rank)  ← ⚠️ 绑定 GPU！告诉进程用哪张卡
         │
         ▼
L51 return local_rank  ← 返回给外层当 device 用
```

### ✨ 三个金句

1. **RANK 是全局编号，LOCAL_RANK 是本机编号；单机一样，多机不一样。**
2. **init_process_group 必须第一个调用，不然其他分布式函数都没法用。**
3. **torch.cuda.set_device 是灵魂！不绑定 device = 所有人挤一辆车 = 必炸。**

---

下节课我们将进入 DDP 模型包装的学习，看看模型是怎么被"包上一层"变成分布式模型的。🚀
