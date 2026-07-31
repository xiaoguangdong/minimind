# 第5阶段 第2课：DDP 分布式训练 —— 多张 GPU 组队刷副本

> 📍 源码位置：
> - 初始化：[trainer_utils.py#L44-L51](file:///Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py#L44-L51)
> - 主流程使用：[train_pretrain.py#L100-L101](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L100-L101)
> - DDP 包装：[train_pretrain.py#L142-L145](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L142-L145)
> - 数据分割 DistributedSampler：[train_pretrain.py#L129](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L129)
> - 收尾：[train_pretrain.py#L161](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L161)

---

## 1. 🎯 学习目标

1. 什么是 DDP（DistributedDataParallel）？它解决什么问题？多卡训练比单卡快多少？
2. `torchrun` 启动的多进程环境变量 RANK/LOCAL_RANK/WORLD_SIZE 各代表什么？
3. DDP 三步流程：初始化 → 数据分卡 → 包装模型 → 收尾 destroy；每步在代码里怎么写？
4. `_ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}` 是为什么？

---

## 2. 🍎 生活比喻：小组做值日 / 组队刷副本

### 单卡训练 = 一个人做大扫除

1 个人要打扫 8 个房间：每个房间 10 分钟 → 总共 80 分钟。

### DDP 多卡训练 = 4 个人组队大扫除

**启动：** 4 个人同时进场，每人拿一个编号（LOCAL_RANK=0~3）。
**分工（DistributedSampler）：** 任务列表 8 个房间，分给 4 个人各扫 2 个房间。
**干活（Forward+Backward）：** 4 个人同时扫各自的 2 个房间，只花 20 分钟就扫完。
**同步梯度（AllReduce 核心魔法）：** 扫完后 4 个人聚在一起开个短会，互相告诉对方"我学到了啥梯度"，大家取平均 → 每个人都有全部数据的平均梯度。
**更新：** 4 个人用**同一个平均梯度**更新各自的模型副本（更新后 4 个模型还是完全一样的，保证下一轮从同一起点出发）。
**收尾：** 大扫除结束，集体撤场。

### 关键：数据并行 vs 模型并行

```
数据并行（DDP，本文用的）：
  每张卡 = 完整模型副本 + 1/N 的数据
  梯度跨卡 AllReduce 同步
  适用：模型能装下 1 张卡，想加速训练

模型并行（Pipeline/Tensor Parallel，大模型才需要）：
  模型太大 1 张卡装不下，每层拆到多张卡上
  每步需要跨卡通信传递激活值
  适用：70B+ 超大模型
```

MiniMind 很小（~25M 参数），连 8G 显卡都能装下，用 DDP 数据并行就够了，4 张卡接近 3.7× 加速（有通信开销，不是线性4×）。

---

## 3. 📐 DDP 的环境变量字典

| 环境变量名 | 含义 | 例子 4 卡训练 |
|-----------|------|-------------|
| `RANK` | **全局进程号**（所有机器所有卡的唯一编号） | 0, 1, 2, 3（单机=LOCAL_RANK） |
| `LOCAL_RANK` | **本机进程号**（当前机器内的GPU编号） | 0, 1, 2, 3 |
| `WORLD_SIZE` | **总进程数（总卡数）** | 4 |
| `MASTER_ADDR` | 主节点 IP（单机一般 localhost） | 127.0.0.1 |
| `MASTER_PORT` | 主节点通信端口（任意空闲端口） | 29500 |

用 `torchrun` 启动时这些环境变量**会自动设好**，不用你手动 export：

```bash
# 单卡（其实就是普通训练，不DDP）：
python trainer/train_pretrain.py

# 4 卡 DDP：
torchrun --nproc_per_node=4 trainer/train_pretrain.py
# torchrun 会启动 4 个独立的 python 进程，每个进程拿到不同的 LOCAL_RANK
```

---

## 4. 💻 源码逐行精解

### 4.1 `init_distributed_mode()`：要不要进 DDP 模式？

```python
# trainer_utils.py L44-L51
def init_distributed_mode():
    # L45-L46: 关键判断！环境变量里有没有 RANK？
    #   如果你是 torchrun 启动的 → RANK 已设好（比如0），走 DDP 模式
    #   如果你是直接 python xxx.py → 没有 RANK 环境变量 → 返回 0，表示单卡模式
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式，返回个假local_rank=0

    # L48-L50: 走 DDP 分支
    # 1) 初始化进程组：让 N 个进程互相认识
    #    backend="nccl" = NVIDIA Collective Communications Library
    #    （GPU之间通信的专用库，最快）
    dist.init_process_group(backend="nccl")

    # 2) 读 LOCAL_RANK（当前进程绑哪个 GPU）
    local_rank = int(os.environ["LOCAL_RANK"])

    # 3) 让当前进程只看到/用自己的那张卡
    #    避免进程0误占用了GPU1的显存
    torch.cuda.set_device(local_rank)

    return local_rank  # 把 GPU 号返回给外面存到 args.device 里
```

### 4.2 主流程中怎么用（train_pretrain.py）

```python
# train_pretrain.py L99-L102（步骤1：初始化环境）
# ========== 1. 初始化环境和随机种子 ==========
local_rank = init_distributed_mode()  # 返回 GPU 号（单卡=0，多卡=0~N-1）
# 如果已经初始化了 DDP，就把 device 改成对应的 GPU
if dist.is_initialized():
    args.device = f"cuda:{local_rank}"
# 设置随机种子（每个进程种子稍微不同，避免数据顺序一样；42 + rank，保证不同进程数据不一样）
setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

# ...

# train_pretrain.py L128-L129（数据分割）
train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
# DistributedSampler：把数据按卡数切片，每张卡只拿 1/N 的数据
#   4 张卡：数据集 10000 条，每张卡只处理 2500 条（不重复）
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None

# ...

# train_pretrain.py L142-L145（DDP 包装模型）
if dist.is_initialized():
    # L144: 告诉 DDP 有些 buffer 不需要跨进程同步（因为它们在所有卡上完全一样）
    # freqs_cos / freqs_sin 是预计算的RoPE常数，所有卡算出来完全相同，
    # 不需要浪费通信带宽去同步它们，节省启动时间
    model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
    # L145: 核心一行：把原始模型用 DistributedDataParallel 包起来
    #   包装后：
    #     - model(input) 正向照常跑
    #     - loss.backward() 反向时，DDP 自动插入 AllReduce 操作，
    #       把所有进程的梯度算平均写到各个参数的 .grad 上
    #     - optimizer.step() 用的就是"全数据平均梯度"
    model = DistributedDataParallel(model, device_ids=[local_rank])

# ... 训练循环 ...

# train_pretrain.py L161（收尾）
# 训练完销毁进程组，释放通信资源
if dist.is_initialized():
    dist.destroy_process_group()
```

### 4.3 配套的小工具函数：is_main_process 和 Logger

```python
# trainer_utils.py L31-L37
def is_main_process():
    # 只有 rank=0 的进程才是"主进程"
    # 单卡模式：dist没初始化 → 默认 True
    return not dist.is_initialized() or dist.get_rank() == 0

def Logger(content):
    # 只有主进程打印日志！
    # 不然 4 张卡会打印 4 条一样的日志，屏幕上刷屏
    if is_main_process():
        print(content)
```

---

## 5. 🔧 动手实验

```python
import os
import torch
import torch.distributed as dist
import sys
sys.path.append('/Users/dongxg/SourceCode/minimind')

# （不用真的 DDP 跑，手动模拟一下）
from trainer.trainer_utils import init_distributed_mode, is_main_process, Logger

# 1. 单卡模式（没设 RANK 环境变量）
print("="*60)
print("【1】模拟单卡模式：")
os.environ.pop('RANK', None)  # 确保没设
result = init_distributed_mode()
print(f"   init_distributed_mode 返回值 local_rank = {result}")
print(f"   dist.is_initialized() = {dist.is_initialized()}（False=单卡）")
print(f"   is_main_process() = {is_main_process()}")
Logger("   这行日志应该能打印出来（主进程能打）✅")

# 2. 检查 MiniMind 的 DDP 参数忽略项：为什么 freqs_cos/freqs_sin 可以不同步？
print("\n【2】验证 freqs_cos/freqs_sin 跨进程相同（不需要同步）：")
from model.model_minimind import MiniMindConfig, MiniMindModel
cfg = MiniMindConfig(max_position_embeddings=128, hidden_size=64, num_attention_heads=4)
m1 = MiniMindModel(cfg)
m2 = MiniMindModel(cfg)
# 两个不同初始化的模型，freqs_cos 应该相同吗？
same = torch.allclose(m1.freqs_cos, m2.freqs_cos)
print(f"   两个独立初始化模型的 freqs_cos 相同？ {same}")
print(f"   → 因为 freqs_cos = f(max_position_embeddings, head_dim, rope_theta) 是确定函数，所以不需要跨卡同步！✅")

# 3. 梯度累积 & DDP 的等效 batch_size 计算
print("\n【3】等效 batch_size 速算：")
bs, accum, n_gpu = 32, 8, 4
eff = bs * accum * n_gpu
print(f"   batch_size={bs}, accumulation_steps={accum}, n_gpu={n_gpu}")
print(f"   → 等效总 batch_size = {bs}×{accum}×{n_gpu} = {eff} 个样本 / optimizer.step()")

# 4. DistributedSampler 怎么切数据？
print("\n【4】DistributedSampler 数据切分原理（手动模拟 4 卡，数据集12条）：")
N = 12
indices = list(range(N))  # 0..11
WORLD_SIZE = 4
for rank in range(WORLD_SIZE):
    # DistributedSampler 基本逻辑：按 stride=WORLD_SIZE 取
    my_slice = indices[rank::WORLD_SIZE]
    print(f"   GPU{rank}: 拿到样本ID = {my_slice}（共{len(my_slice)}条，每人{N//WORLD_SIZE}条！）")
```

---

## 6. ❓ 检查问题

**Q1**：DDP 训练时，4 张卡上的模型参数在训练过程中会保持一致吗？如果一张卡突然断电了会怎样？

> 答：会保持一致。每次 `backward()` 所有卡的梯度都 AllReduce 平均，然后各自的 optimizer 用同一个梯度更新，所以每步更新完参数都一模一样。
>
> 一张卡断电的话，NCCL 通信会死锁（AllReduce 要等所有进程都到齐），其他几张卡会卡住报错。实际使用中一般要用监控工具（比如 torchrun 的 elastic 模式）自动重启。

**Q2**：DDP 包装后，保存权重时为什么要取 `model.module`？

> 答：因为 `DistributedDataParallel` 把你的**原始模型包在一层 wrapper 里**：
> ```
> 包装前：model = MiniMindForCausalLM()
> 包装后：model = DDP(  mini_model=MiniMindForCausalLM()  )
>                              ↑ 这个才是真正的模型，存在 .module 属性里
> ```
>
> 直接 `model.state_dict()` 也能拿到但 key 前面会多一层 `module.xxx` 的前缀，加载回非 DDP 模型时会报错。所以 MiniMind 用 `model.module if isinstance(model, DDP) else model` 把原始模型取出来再存（见 train_pretrain.py#L62 和 trainer_utils.py#L70）。

**Q3**：`DistributedSampler(train_ds)` 和 DataLoader 的 shuffle=True 有什么关系？为什么还要 `train_sampler.set_epoch(epoch)`？

> 答：
> - **shuffle=True 的问题**：每张卡各自 shuffle，会拿到重复的数据 → 浪费算力！
> - **DistributedSampler**：保证"全局 shuffle + 各卡不重复"。但它的 shuffle 是**用 epoch 当随机种子**的，所以：
>
>   ```python
>   for epoch in range(epochs):
>       train_sampler.set_epoch(epoch)  # ← 每个 epoch 换一个 shuffle 种子
>       loader = DataLoader(..., sampler=train_sampler)  # 不用再设 shuffle！
>   ```
>
> 不调 `set_epoch`：每个 epoch 数据顺序完全一样，模型过拟合更快。

---

## 7. 📝 今日总结

```
DDP（数据并行）完整流程：

  torchrun --nproc_per_node=4 train_pretrain.py
          │
          ▼ 启动 4 个 python 进程，每个设好 LOCAL_RANK / RANK / WORLD_SIZE
      ┌───┴──────────────────────────────────────┐
      ▼            ▼            ▼            ▼
   进程0 GPU0   进程1 GPU1   进程2 GPU2   进程3 GPU3
      │            │            │            │
      ├ init_process_group（nccl 通信组建立完成）
      │            │            │            │
      ├ 各拿 1/4 数据（DistributedSampler 切分）
      │            │            │            │
      ├ forward + backward 各自算各自数据的梯度
      │            │            │            │
      └─────── AllReduce（梯度平均）─────────┘
                   │ 每个进程拿到相同的平均梯度
                   ▼
              optimizer.step() 同步更新（4个模型仍保持一致）
                   │
                   ▼
              下一个 batch 重复
```

**一句话**：DDP = 多张卡各拿 1/N 的数据同时算梯度，用 NCCL 求平均后再统一更新。MiniMind 用 `init_distributed_mode` 初始化、`DistributedSampler` 数据切分、`DistributedDataParallel` 包装模型、`is_main_process` 控制日志/保存、`_ddp_params_and_buffers_to_ignore` 跳过不需要同步的常数 buffer，实现了**单卡/多卡同一份代码无缝切换**。
