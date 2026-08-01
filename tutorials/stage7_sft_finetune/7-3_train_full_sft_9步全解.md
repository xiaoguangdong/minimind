# 第7阶段第3课：train_full_sft.py 9步全解 & 和 Pretrain 的 3 处关键不同

---

## 1. 🎯 学习目标

学完本课，你将能够：

1. ✅ **能独立画出 `train_full_sft.py` 的 9 步主流程**（和 pretrain 的 9 步高度相似！）
2. ✅ **能一口说出 SFT 和 Pretrain 的 3 处关键区别**：数据不同、权重起点不同、学习率不同
3. ✅ **理解为什么 SFT 的 lr 比 pretrain 低 500 倍**：pretrain 是从零"学认字"，SFT 是在好基础上"调语气"，步子大了会把之前学会的东西冲没（灾难性遗忘）

---

## 2. 🍎 生活比喻

### Pretrain → Full SFT 就像：

```
📚 小学 6 年苦读（Pretrain）
   ↓ 学了识字、组词、造句、阅读、写作全部基础
   ↓ 花了 6 年时间 + 海量教材（几亿条数据）
   ↓ 大脑里建立了完整的"语言能力底座"

🎓 大学专业 2 周突击复习（Full SFT）
   ↓ 基础已经很好了，不用再学识字
   ↓ 只需要学"专业问题怎么答"、"答题格式怎么写"
   ↓ 只需要少量高质量复习题（几千条 SFT 数据）
   ↓ 只需要小幅度调整大脑（很小的学习率）
   ↓ 看完 1-2 遍就能考个不错的分数
```

**一句话总结**：之前基础打好了，SFT 只需要 **少量数据 + 很小的学习率** 调一调，就能对准专业领域。

---

## 3. 📐 原理：SFT vs Pretrain 3 大不同

### 6 行对比表

| 对比维度 | Pretrain（预训练） | Full SFT（全参数微调） | 本质原因 |
|---------|-------------------|----------------------|---------|
| **① 数据集类** | `PretrainDataset`（全位置学预测） | `SFTDataset`（只学 Assistant 回答部分） | Pretrain 教"什么是语言"，SFT 教"怎么当好助手" |
| **② 权重起点** | `from_weight='none'`（从零开始） | `from_weight='pretrain'`（加载预训练好的权重） | 从零学 SFT 数据不够，会学成乱码 |
| **③ 学习率 lr** | `5e-4`（大步学新词） | `1e-6`（小步微调语气） | 差 **500 倍**！步子大会把预训练语言能力冲没 |
| **④ epochs 轮数** | `1`（数据太多看不完） | `2`（小数据集可以过两遍） | SFT 每条都是精品问答，看 1-2 遍就会 |
| **⑤ batch_size** | `32`（大 batch） | `16`（小 batch 够用） | SFT 数据小，不需要大 batch 稳定梯度 |
| **⑥ accumulation_steps** | `8`（需要梯度累积模拟大 batch=256） | `1`（不用累积） | SFT batch=16 已经够了，不需要模拟更大 |

---

## 4. 💻 源码逐行精解（精确对应 L74-L162）

> 🔴 **标红的行** = 和 pretrain 对不上的关键差异行
> ⚪ **没标红** = 和 pretrain 完全一样，可以跳过细看

### 先讲 argparse（L74-L98）：真正不一样的 5 个参数行

```python
L74  if __name__ == "__main__":
L75      parser = argparse.ArgumentParser(description="MiniMind Full SFT")
L76      parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
🟥L77  parser.add_argument('--save_weight', default='full_sft', type=str, ...)    # 不是'pretrain'
🟥L78  parser.add_argument("--epochs", type=int, default=2, ...)                # 不是1，是2
🟥L79  parser.add_argument("--batch_size", type=int, default=16, ...)           # 不是32，是16
🟥L80  parser.add_argument("--learning_rate", type=float, default=1e-6, ...)    # 不是5e-4！小了500倍
L81      parser.add_argument("--device", type=str, default="cuda:0" ...)
L82      parser.add_argument("--dtype", type=str, default="bfloat16", ...)
L83      parser.add_argument("--num_workers", type=int, default=8, ...)
🟥L84  parser.add_argument("--accumulation_steps", type=int, default=1, ...)    # 不是8，是1
L85      parser.add_argument("--grad_clip", type=float, default=1.0, ...)
L86      parser.add_argument("--log_interval", type=int, default=100, ...)
L87      parser.add_argument("--save_interval", type=int, default=1000, ...)
L88      parser.add_argument('--hidden_size', default=512, ...)
L89      parser.add_argument('--num_hidden_layers', default=8, ...)
L90      parser.add_argument('--max_seq_len', default=340, ...)
L91      parser.add_argument('--use_moe', default=0, ...)
🟥L92  parser.add_argument("--data_path", type=str, default="../dataset/sft_mini_512.jsonl", ...)  # 不是pretrain_hq
🟥L93  parser.add_argument('--from_weight', default='pretrain', type=str, ...)  # 不是'none'！关键！
L94      parser.add_argument('--from_resume', default=0, ...)
L95      parser.add_argument("--use_wandb", action="store_true", ...)
L96      parser.add_argument("--wandb_project", type=str, default="MiniMind-Full-SFT", ...)
L97      parser.add_argument("--use_compile", default=0, ...)
L98      args = parser.parse_args()
```

**argparse 和 pretrain 对比：真正的差异只有 5 行默认值 + 2 个名字**

| 参数行 | SFT 值 | Pretrain 值 | 差多少 |
|--------|--------|------------|--------|
| L77 save_weight | `full_sft` | `pretrain` | 名字不同 |
| L78 epochs | `2` | `1` | ×2 |
| L79 batch_size | `16` | `32` | ÷2 |
| L80 learning_rate | `1e-6` | `5e-4` | **÷500** |
| L84 accumulation_steps | `1` | `8` | ÷8 |
| L92 data_path | `sft_mini_512.jsonl` | `pretrain_hq.jsonl` | 文件名不同 |
| L93 from_weight | `pretrain` | `none` | **关键开关** |
| L96 wandb_project | `MiniMind-Full-SFT` | `MiniMind-Pretrain` | 名字不同 |

---

### 步骤 1：初始化环境和随机种子（L100-L103）

```python
L100  # ========== 1. 初始化环境和随机种子 ==========
L101  local_rank = init_distributed_mode()
L102  if dist.is_initialized(): args.device = f"cuda:{local_rank}"
L103  setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
```

✅ **这一步和 train_pretrain.py L99-L102 完全一样**，没有任何区别。

---

### 步骤 2：配置目录、模型参数、检查 ckp（L105-L108）

```python
L105  # ========== 2. 配置目录、模型参数、检查ckp ==========
L106  os.makedirs(args.save_dir, exist_ok=True)
L107  lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
L108  ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
```

✅ **这一步和 train_pretrain.py L104-L107 完全一样**，只是 `args.save_weight` 默认是 `full_sft` 不是 `pretrain`（来自 argparse 默认值，逻辑代码不变）。

---

### 步骤 3：设置混合精度（L110-L113）

```python
L110  # ========== 3. 设置混合精度 ==========
L111  device_type = "cuda" if "cuda" in args.device else "cpu"
L112  dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
L113  autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
```

✅ **这一步和 train_pretrain.py L109-L112 完全一样**，没区别。

---

### 步骤 4：配 wandb（L115-L122）

```python
L115  # ========== 4. 配wandb ==========
L116  wandb = None
L117  if args.use_wandb and is_main_process():
L118      import swanlab as wandb
L119      wandb_id = ckp_data.get('wandb_id') if ckp_data else None
L120      resume = 'must' if wandb_id else None
L121      wandb_run_name = f"MiniMind-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
L122      wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
```

✅ **这一步和 train_pretrain.py L114-L121 逻辑代码 100% 一样**，只有 run_name 字符串写的是 `Full-SFT` 不是 `Pretrain`（来自 f-string 的 `args.epochs` 等默认值不同）。

---

### 步骤 5：定义模型、数据、优化器 ⭐ 关键区别（L124-L132）

```python
L124  # ========== 5. 定义模型、数据、优化器 ==========
🟥L125  model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
L126      if args.use_compile == 1:
L127          model = torch.compile(model)
L128          Logger('torch.compile enabled')
🟥L129  train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
L130      train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
L131      scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
🟥L132  optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
```

❌ **这一步和 train_pretrain.py L123-L131 有 3 处真变化！**

| 行号 | SFT | Pretrain | 为什么重要 |
|------|-----|----------|-----------|
| L125 | `init_model(..., from_weight='pretrain')` | `init_model(..., from_weight='none')` | **SFT 加载预训练好的权重开始调**，不是从零 |
| L129 | `SFTDataset(...)` | `PretrainDataset(...)` | **SFTDataset 只让模型学 Assistant 回答部分**，User 的提问部分 mask 掉不算 loss |
| L132 | `lr=1e-6` | `lr=5e-4` | **学习率小了 500 倍**！防止把预训练学好的语言能力冲没 |

**L132 注意**：optimizer 仍然是 `AdamW(model.parameters()` —— **全部参数都在更新**，这就是叫"Full SFT（全参数微调）"的原因。后面会学到 LoRA，只更新一小部分参数。

---

### 步骤 6：从 ckp 恢复状态（L134-L141）

```python
L134  # ========== 6. 从ckp恢复状态 ==========
L135  start_epoch, start_step = 0, 0
L136  if ckp_data:
L137      model.load_state_dict(ckp_data['model'])
L138      optimizer.load_state_dict(ckp_data['optimizer'])
L139      scaler.load_state_dict(ckp_data['scaler'])
L140      start_epoch = ckp_data['epoch']
L141      start_step = ckp_data.get('step', 0)
```

✅ **这一步和 train_pretrain.py L133-L140 完全一样**，断点续训逻辑通用。

---

### 步骤 7：DDP 包模型（L143-L146）

```python
L143  # ========== 7. DDP包模型 ==========
L144  if dist.is_initialized():
L145      model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
L146      model = DistributedDataParallel(model, device_ids=[local_rank])
```

✅ **这一步和 train_pretrain.py L142-L145 完全一样**，RoPE 的 cos/sin 不用同步。

---

### 步骤 8：开始训练循环（L148-L159）

先看外层主循环：

```python
L148  # ========== 8. 开始训练 ==========
L149  for epoch in range(start_epoch, args.epochs):
L150      train_sampler and train_sampler.set_epoch(epoch)
L151      setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
L152      skip = start_step if (epoch == start_epoch and start_step > 0) else 0
L153      batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
L154      loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
L155      if skip > 0:
L156          Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step...')
L157          train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
L158      else:
L159          train_epoch(epoch, loader, len(loader), 0, wandb)
```

✅ **外层循环和 train_pretrain.py L147-L158 代码完全一样**。

再看 `train_epoch` 函数（L23-L71）和 pretrain 的对比：

| 位置 | train_epoch 对比 | SFT | Pretrain |
|------|-----------------|-----|----------|
| L23-L34 前向+loss | 完全一样 | `loss = res.loss + res.aux_loss` | 同左 |
| L35 除 accumulation_steps | 完全一样 | `/ 1`（不除） | `/ 8` |
| L37-L46 backward+更新 | 完全一样 | 逻辑代码相同 | 同左 |
| L48-L56 打印日志 | 几乎一样 | lr 打印出来是 `0.000001xx` | lr 是 `0.0005xx` |
| L58-L68 保存权重 | 几乎一样 | 文件名前缀 `full_sft_512.pth` | 文件名 `pretrain_512.pth` |

**核心差异结论**：`train_epoch` 函数 L23-L71 和 pretrain **代码 99.9% 相同**，只有保存文件名和 lr 数值不同，逻辑完全复用！

---

### 步骤 9：清理分布进程（L161-L162）

```python
L161  # ========== 9. 清理分布进程 ==========
L162  if dist.is_initialized(): dist.destroy_process_group()
```

✅ **这一步和 train_pretrain.py L160-L161 完全一样**。

---

### 🎉 步骤 5 有 3 处真变化，其它 8 步全复制！

```
9 步总览：
步骤 1 L100-L103 → init_distributed + setup_seed  ✅ 一样
步骤 2 L105-L108 → makedirs + MiniMindConfig + ckp ✅ 一样
步骤 3 L110-L113 → dtype/autocast                ✅ 一样
步骤 4 L115-L122 → wandb（名字不同但代码一样）     ✅ 一样
步骤 5 L124-L132 → ⭐ 3 处关键变化！              ❌ 不一样
步骤 6 L134-L141 → 断点续训                       ✅ 一样
步骤 7 L143-L146 → DDP 包模型                     ✅ 一样
步骤 8 L148-L159 → 训练循环（文件名/lr数值不同）   ✅ 逻辑一样
步骤 9 L161-L162 → destroy_process_group          ✅ 一样
```

**这就是为什么学懂了 pretrain 之后，SFT 半小时就能上手！** 8/9 的代码完全复用，只有步骤 5 的 3 个默认参数 + 1 个 Dataset 类名换了。

---

## 5. 🔧 动手实验（30 行以内，CPU 可跑）

### 实验 1：参数对比实验 —— 并排看 5 个关键默认值差异

```python
"""
参数对比实验：pretrain vs SFT 默认参数并排对比
CPU 可跑，不需要 GPU
运行：cd trainer && python compare_args.py
"""
import sys, os
sys.path.insert(0, os.path.abspath('..'))

# 构造两个 parser，和源码里一模一样
import argparse

# ---- Pretrain parser（对应 train_pretrain.py L74-L97）----
parser_pre = argparse.ArgumentParser()
parser_pre.add_argument("--epochs", type=int, default=1)
parser_pre.add_argument("--batch_size", type=int, default=32)
parser_pre.add_argument("--learning_rate", type=float, default=5e-4)
parser_pre.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl")
parser_pre.add_argument('--from_weight', default='none')
args_pre = parser_pre.parse_args([])

# ---- SFT parser（对应 train_full_sft.py L74-L97）----
parser_sft = argparse.ArgumentParser()
parser_sft.add_argument("--epochs", type=int, default=2)
parser_sft.add_argument("--batch_size", type=int, default=16)
parser_sft.add_argument("--learning_rate", type=float, default=1e-6)
parser_sft.add_argument("--data_path", type=str, default="../dataset/sft_mini_512.jsonl")
parser_sft.add_argument('--from_weight', default='pretrain')
args_sft = parser_sft.parse_args([])

# ---- 并排打印对比 ----
print(f"{'参数':<20} {'Pretrain':<30} {'Full SFT':<30} 差异")
print("-" * 90)
for k in ['epochs','batch_size','learning_rate','from_weight','data_path']:
    v1, v2 = getattr(args_pre,k), getattr(args_sft,k)
    diff = "🟥 不同" if v1 != v2 else "✅ 相同"
    print(f"{k:<20} {str(v1):<30} {str(v2):<30} {diff}")

# ---- 附加：验证 lr 500 倍差异 ----
pretrain_lr = 5e-4
sft_lr = 1e-6
print(f"\n📊 学习率比值：pretrain_lr / sft_lr = {pretrain_lr} / {sft_lr} = {pretrain_lr / sft_lr:.0f} 倍")
print("💡 为什么是 500 倍不是 100 倍？")
print("   → Pretrain 是从零学真的是'学新词/学语法'，是量级 1e-3~1e-4")
print("   → SFT 是'调语气/调格式/调回答策略'，是量级 1e-6~1e-5")
print("   → 两者差 2~3 个数量级，500 倍刚好在中间，经验值")
```

**运行后你会看到：**
```
参数                   Pretrain                       Full SFT                       差异
------------------------------------------------------------------------------------------
epochs               1                              2                              🟥 不同
batch_size           32                             16                             🟥 不同
learning_rate        0.0005                         1e-06                          🟥 不同
from_weight          none                           pretrain                       🟥 不同
data_path            ../dataset/pretrain_hq.jsonl   ../dataset/sft_mini_512.jsonl  🟥 不同

📊 学习率比值：pretrain_lr / sft_lr = 0.0005 / 1e-06 = 500 倍
```

---

## 6. ❓ 检查问题（4 道必答）

### Q1：SFT 我想让模型学更快，把 lr 改成 1e-4 行不行？

**答：绝对不行！❌**

这是典型的**灾难性遗忘（Catastrophic Forgetting）**：
- lr 从 1e-6 → 1e-4 大了 100 倍，步子太大
- 模型会把预训练阶段学到的通用语言能力（语法、常识、词汇量）全部冲掉
- 训完之后，模型只会说 SFT 数据里的句子，说"人话"的能力消失
- 比如问它"1+1=?"，它可能只会说"我是一个AI助手"而不会回答问题

**经验法则**：Full SFT 的 lr 一般在 pretrain lr 的 **1/100 ~ 1/1000** 之间，500 倍是黄金中间值。

---

### Q2：SFT 为什么 epochs=2 就行，pretrain 要几十个 epoch？

**答：数据量和数据质量天差地别。**

| 维度 | Pretrain | SFT |
|------|----------|-----|
| 数据量 | 几百万 ~ 几亿条 | 几千 ~ 几万条 |
| 数据质量 | 网页/书本混合，有噪音 | 人工标注的高质量"问题-答案"对 |
| 学习目标 | 学"整个语言是什么" | 学"特定问题怎么答" |

- Pretrain：数据几亿条，看一遍都要好几天，1 epoch 都看不完所有数据
- SFT：数据只有几千条，每一条都是精品问答，模型看 1~2 遍就记住格式和套路了
- epochs 太多反而会**过拟合**：把 SFT 数据背下来了，但换个问法就不会答

---

### Q3：from_weight='none' 做 SFT 会怎样？

**答：出来全是乱码，彻底失败。**

相当于**小学没读直接去高考**：
- SFT 数据只有几千条，远远不够让模型从零学会语言（语法、词汇、常识都需要海量数据）
- 模型根本学不懂"文字是什么"，输出全是随机 token 拼接的乱码
- loss 会非常高而且降不下去

**SFT 的正确姿势 = 先有 pretrain 好的底座 + 小 lr 微调对准下游任务**。

---

### Q4：accumulation_steps=1 → 为什么 SFT 不用梯度累积？

**答：SFT 小数据 + 小 batch 够用了。**

梯度累积的作用 = **模拟更大的 batch**：
- Pretrain：batch=32 × accumulation_steps=8 = 模拟 batch=256，保证梯度稳定不抖动
  - 为什么？因为 pretrain 数据量大、任务难（从零学语言），需要大 batch 稳住
- SFT：batch=16 × accumulation_steps=1 = batch=16 就够了
  - 为什么？因为 SFT 数据小、任务简单（学格式/学语气），batch=16 梯度已经够稳
  - 而且 SFT 每条数据长（问答对可能有几百字），batch 太大会 OOM

---

## 7. 📝 今日总结

### 9 步 ASCII 流程图

```
┌───────────────────────────────────────────────────────┐
│              train_full_sft.py 9 步主流程              │
│                                                       │
│  L100  ① init_distributed + setup_seed                │
│           ↓ (和 pretrain 完全一样)                     │
│  L105  ② makedirs + MiniMindConfig + lm_checkpoint    │
│           ↓ (和 pretrain 完全一样)                     │
│  L110  ③ dtype/autocast 混合精度                       │
│           ↓ (和 pretrain 完全一样)                     │
│  L115  ④ wandb 日志初始化                              │
│           ↓ (代码一样，名字不同)                        │
│  L124  ⑤ ⭐ 定义模型+数据+优化器 【3 处关键变化】      │
│        ├─ from_weight='pretrain' (不是 none)          │
│        ├─ SFTDataset (不是 PretrainDataset)           │
│        └─ lr=1e-6 (不是 5e-4，小 500 倍)              │
│           ↓                                           │
│  L134  ⑥ 断点续训 load_state_dict                     │
│           ↓ (和 pretrain 完全一样)                     │
│  L143  ⑦ DDP 包模型（忽略 freqs_cos/sin）              │
│           ↓ (和 pretrain 完全一样)                     │
│  L148  ⑧ for epoch: train_epoch 训练循环               │
│           ↓ (逻辑 100% 一样，文件名/lr 值不同)          │
│  L161  ⑨ destroy_process_group 清理                    │
└───────────────────────────────────────────────────────┘
```

### SFT vs Pretrain 6 项参数对比表

| # | 对比项 | Pretrain | Full SFT | 倍数/差异 |
|---|--------|----------|----------|-----------|
| 1 | Dataset 类 | `PretrainDataset` | `SFTDataset` | 只学 Assistant vs 全位置学 |
| 2 | 权重起点 | `from_weight='none'` | `from_weight='pretrain'` | 从零 vs 从预训练开始 |
| 3 | 学习率 | `5e-4` | `1e-6` | **小 500 倍** |
| 4 | epochs | `1` | `2` | ×2 |
| 5 | batch_size | `32` | `16` | ÷2 |
| 6 | accumulation_steps | `8` | `1` | ÷8 |

### 🌟 金句

> **SFT = 微调不重学，lr 要小 500 倍**
>
> Pretrain 是打地基建房子（从零学语言），SFT 是精装修（调语气/调格式）——
> 精装修你不能用推土机（大 lr），只能用螺丝刀（小 lr），不然房子就塌了（灾难性遗忘）。
