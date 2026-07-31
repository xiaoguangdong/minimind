# 第5阶段 第6课：train_epoch 训练循环核心 —— 前向后向+日志+保存的完美配合

> 📍 源码位置：[train_pretrain.py#L23-L70](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L23-L70)

---

## 1. 🎯 学习目标

1. 一个完整的"训练 step"包含哪 10 小步？每一步输入输出形状是什么？
2. 日志系统（Logger + wandb）记录了哪些指标？eta 时间怎么估算的？
3. 保存模型时为什么走 model.eval()？保存两个文件（普通 .pth + resume.pth）各自保存什么内容？
4. 训练循环末尾 `del ...` + 为啥最后不清零梯度？（GC 清理 + CUDA 缓存）

---

## 2. 🍎 生活比喻：每一天去上学 + 每周考试 + 每月测验

```
整个 train_epoch = 学生上一整个学期的课

每个 step = 一天的学习：
  7:30   到学校（input_ids/labels 搬到 GPU）
  8:00   老师布置作业（前向 model()），最后算一下今天学的咋样（算 loss）
  9:00   自己改错题（backward 梯度）
  15:00  每8天：整理错题本 + 问老师（unscale+clip+optimizer.step），然后擦掉本子（zero_grad）
  16:00  每 100 天：和爸妈汇报成绩（log_interval=100，打印 loss/lr）
  19:00  每 1000 天：考一次期末（save_interval=1000，保存模型权重）
  22:00  睡觉前把今天的课本收起来（del + 清垃圾）
```

### 主流程 10 小步

对照代码，一天的学习：

```
┌──────────────────────────────────────────────────────────────┐
│  Step 1: 取一批数据到 GPU （.to(device)）                       │
│  Step 2: 设学习率 lr（余弦调度 get_lr）                       │
│  Step 3: 前向传播 model() + loss = main + aux / accum_steps    │
│  Step 4: 反向 scaler.scale(loss).backward() → .grad 累加      │
│  Step 5: if accum 够了 ─→ unscale → clip → step → update → 0 │
│  Step 6: if log_interval ─→ 打印 & wandb 记日志              │
│  Step 7: if save_interval ─→ eval → 两套权重都存              │
│  Step 8: del input_ids/labels/res/loss 释放临时显存            │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. 📐 关键量的计算

### 日志里的 ETA 估算（L54）

```python
eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
```

拆解：

```
spend_time             = 从 epoch 开始到现在花了多少秒
(step + 1)             = 已经做了 step+1 步
spend_time/(step+1)    = 平均每步花几秒
                    × iters = 如果按这个速度，整个 epoch 总共要花几秒
                    // 60  = 转成分钟
spend_time // 60      = 已经花了多少分钟
两者相减 = 还剩多少分钟（ETA = Estimated Time of Arrival）
```

例如：1000 步要跑，跑了 100 步花 120 秒 → 每步 1.2s → 总共要 1200s = 20min → 还剩 20-2 = 18min。

### loss 项的三分法（L50-L52）

```python
current_loss = loss.item() * args.accumulation_steps   # 还原真实 loss
current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
current_logits_loss = current_loss - current_aux_loss
```

- `current_logits_loss`：纯交叉熵（模型预测准不准，越低越好）
- `current_aux_loss`：MoE 负载均衡损失（越低说明专家分配越平均）
- `current_loss` = 上面两个加起来 = 总损失

Dense 模型（use_moe=0）时 aux_loss=0，所以 current_loss 就是纯 logits_loss。

### 模型保存两套（L58-L67）

| 保存文件名 | 内容 | 用途 |
|-----------|------|------|
| `out/pretrain_512.pth` | 仅 `model.state_dict()`，fp16 | **推理用**：体积小，可直接给 `from_weight` 加载继续训练/SFT |
| `checkpoints/pretrain_512_resume.pth` | model + optimizer + scaler + epoch + step + world_size + wandb_id | **断点续训用**：从断电位置接着跑，需要 optimizer/scaler 状态 |

一个"轻"方便分享，一个"全"保证可续训。工程上一般都保存两套。

---

## 4. 💻 源码逐行精解

```python
# L23-L24: 训练 epoch 函数，参数：
#   epoch = 当前第几轮（从0开始）
#   loader = DataLoader
#   iters = len(loader) 总步数
#   start_step = 续训时从哪个 step 开始（第一次0）
#   wandb = wandb/swanlab logger 对象（没开就是None）
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()

    # L25: 对 loader 做枚举
    # enumerate(loader, start=start_step+1)
    #   注意 start 从 start_step+1 开始，是 1-based（方便取模运算对齐）
    #   每次 yield 出来的：step 当前步数；(input_ids, labels) 一批数据
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # ====== Step1：数据搬到 GPU ======
        # L26-L27: .to(device) 会把 CPU tensor 拷贝到 GPU
        #   如果 pin_memory=True（DataLoader 里配的）会更快
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)

        # ====== Step2：设置当前学习率 ======
        # L28: get_lr(progress, total_prog, base_lr)
        #      当前总进步 = epoch*iters + step（跨 epoch 算一个整体进度）
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        # L29-L30: 写到 optimizer 的每个 param_group 里
        #   （以后学 LoRA/分层学习率就知道，不同组参数可以 lr 不同）
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ====== Step3：前向传播 ======
        # L32: autocast 上下文（bf16/fp16 自动挑精度）
        with autocast_ctx:
            # L33: 前向 + 算 loss（MiniMindForCausalLM.forward 会返回 loss, logits, ..., aux_loss）
            res = model(input_ids, labels=labels)
            # L34: 总损失 = 主交叉熵 + MoE aux
            loss = res.loss + res.aux_loss
            # L35: ★ 梯度累积，每步 loss 先除 N（上一课学过，必须！）
            loss = loss / args.accumulation_steps

        # ====== Step4：反向传播 ======
        # L37: scaler.scale(loss).backward()
        scaler.scale(loss).backward()

        # ====== Step5：累积够了才更新参数（上一课完整讲过）======
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)                             # fp16 还原 grad
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 梯度裁剪
            scaler.step(optimizer)                                  # 检查溢出+optimizer.step()
            scaler.update()                                         # 更新 scale_factor
            optimizer.zero_grad(set_to_none=True)                   # 清零梯度

        # ====== Step6：打印 & 记录日志（log_interval 步一次） ======
        # L48: step % 100 == 0 或者是最后一步（it's - 1 = len(loader)-1），都打
        if step % args.log_interval == 0 or step == iters - 1:

            spend_time = time.time() - start_time
            # L50: 记得除了 accumulation_steps，打印要乘回来
            current_loss = loss.item() * args.accumulation_steps
            # L51-L52: 拆成 aux + 纯交叉熵
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            # L53: 当前 lr（取最后一个 param_group 的 lr 做代表）
            current_lr = optimizer.param_groups[-1]['lr']
            # L54: ETA 估算（分钟）
            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
            # L55: Logger = is_main_process() 才 print（DDP 时避免 4 卡都打）
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), '
                   f'loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, '
                   f'aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, '
                   f'epoch_time: {eta_min:.1f}min')
            # L56: wandb 记录（SwanLab 兼容 API）
            if wandb:
                wandb.log({"loss": current_loss,
                           "logits_loss": current_logits_loss,
                           "aux_loss": current_aux_loss,
                           "learning_rate": current_lr,
                           "epoch_time": eta_min})

        # ====== Step7：保存权重（主进程才存，不然4卡抢写一个文件） ======
        # L58: save_interval 步一次 or 最后一步才存
        if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():

            # L59: 切 eval()（避免 Dropout 影响，保存的是推理模式参数；
            #           也避免 BatchNorm 类东西（这里没有BN，但习惯上保持好）
            model.eval()

            # L60-L61: 生成保存文件名
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            # → e.g. "../out/pretrain_512.pth"

            # L62-L63: 取出"裸模型"
            #   DDP 包装 → 取 .module
            #   torch.compile 包装 → 取 ._orig_mod
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)

            # L64: 拿 state_dict（所有参数 name → tensor 的 dict）
            state_dict = raw_model.state_dict()
            # L65: 保存成 fp16（半精度，体积比 fp32 小一半）+ cpu（避免绑GPU）
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)

            # L66: 保存"完整续训 checkpoint"（包括 optimizer/scaler/epoch/step/wandb_id）
            lm_checkpoint(lm_config, weight=args.save_weight, model=model,
                          optimizer=optimizer, scaler=scaler,
                          epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')

            # L67: 回到 train 模式（Dropout 恢复生效，继续下一个 batch 训练）
            model.train()

            # L68: 手动删除 state_dict 释放临时 Python 内存
            del state_dict

        # ====== Step8：删除临时变量 + 触发 GC ======
        # L70: 每个 batch 结束，把这一批的临时大张量都 del 掉
        #      触发 Python 的引用计数 + 方便 CUDA 显存 allocator 回收重用
        del input_ids, labels, res, loss
```

### 💡 小细节：为什么 `lm_checkpoint()` 内部也会再保存一份权重？

看 trainer_utils 的 lm_checkpoint，它内部会：
1. 先按同样路径 `save_dir/pretrain_512.pth.tmp` → `os.replace()` 原子替换 → **防止保存中途断电导致老权重文件损坏**
2. 再把完整续训数据（包含 optimizer/scaler 等）写到 `..._resume.pth`

代码 L65 又存了一份，似乎重复？实际上：
- L65 保存的是"**当前这一步的 half precision 权重**" + 直接能被 `--from_weight` 加载的简单字典格式
- lm_checkpoint 保存的是"**tmp+原子替换安全版**" + resume 用的大字典

两者略有重叠，但冗余是好事，工程上就是要"宁可多存一份也别断电丢进度"。

---

## 5. 🔧 动手实验

```python
import sys, os, time, torch
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from torch.utils.data import DataLoader, TensorDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import get_lr, Logger, setup_seed

# 造一个超小模型 + 假数据跑一次"伪 train_epoch"
setup_seed(42)
cfg = MiniMindConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2,
                     max_position_embeddings=64, use_moe=False)
model = MiniMindForCausalLM(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
scaler = torch.cuda.amp.GradScaler(enabled=False)  # CPU/GPU都能跑，不开scaler
accumulation_steps = 4
N_BATCH = 12
BATCH = 8
SEQ = 16

# 造 12 批假数据
X = torch.randint(0, cfg.vocab_size, (N_BATCH * BATCH, SEQ))
Y = X.clone()  # 自回归标签（实际就是 X 自己，后面 shift）
loader = DataLoader(TensorDataset(X, Y), batch_size=BATCH, shuffle=False)
iters = len(loader)
print(f"🏁 假实验：总共 {iters} 个 batch，累积步数 {accumulation_steps}")
print(f"   等效 batch_size = {BATCH} × {accumulation_steps} = {BATCH*accumulation_steps}")

start_time = time.time()
for step, (input_ids, labels) in enumerate(loader, start=1):
    # Step1 搬设备（CPU）
    # Step2 设 lr
    lr = get_lr(step, iters, 5e-4)
    for g in opt.param_groups:
        g['lr'] = lr

    # Step3+4 前向+反向
    with torch.cuda.amp.autocast(enabled=False):
        res = model(input_ids, labels=labels)
        loss = res.loss / accumulation_steps
    loss.backward()

    # Step5 累积更新
    updated = False
    if step % accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        updated = True

    # Step6 每 3 步打日志（log_interval=3）
    if step % 3 == 0 or step == iters:
        spend = time.time() - start_time
        real_loss = loss.item() * accumulation_steps
        eta = spend / step * iters - spend
        Logger(f" step {step:>2}/{iters}: loss={real_loss:.4f} lr={lr:.6f} "
               f"已更新 {step//accumulation_steps} 次 ✅ 更新? {updated}  剩余{secs:=.0f}s"
               .format(secs=eta))

    # Step8 清理
    del input_ids, labels, res, loss

print("\n✅ 伪 train_epoch 完成！你已经跑完 12 步，更新了 3 次参数（每 4 步一次累积）✅")
```

---

## 6. ❓ 检查问题

**Q1**：为什么保存权重前要 `model.eval()`，保存完要 `model.train()`？

> 答：模型有两种模式：
> - `.train()` 模式：Dropout 会随机丢神经元，BatchNorm/RMSNorm 用 batch 统计量（这里只有 RMSNorm，但代码一致）
> - `.eval()` 模式：Dropout 不生效，RMSNorm 用训练好的统计量
>
> 保存权重时切到 `.eval()`，是因为虽然 `.state_dict()` 和模式无关，但是一些 `state_dict_hook` 或者保存前后有人可能跑 `model(input)` 做验证，`.eval()` 会让结果一致。保存完立刻 `.train()` 切回训练模式，不然下一批数据的 Dropout 不生效 → 训不动。

**Q2**：`Logger` 只允许主进程打印，但 `if ... and is_main_process()` 保存也判断了主进程。为什么？

> 答：4 张卡的模型参数因为 DDP 是完全同步的，保存出来的权重一模一样。如果 4 卡同时写同一份 `pretrain_512.pth` 文件：
> - Windows/Linux 下可能写入冲突（4个进程写同一块磁盘区域），文件损坏
> - 就算有 file lock，也纯浪费时间
>
> 主进程一份 + DDP 模型同步 = 最安全最省 IO。

**Q3**：`del input_ids, labels, res, loss` 有必要吗？Python 不是有引用计数自动 GC 吗？

> 答：不是绝对必要（下一轮循环重新赋值时旧对象引用计数就会归零），但有两个实际好处：
> 1. **语义清晰**：明确告诉读代码的人"这些变量生命周期结束了"
> 2. **极端情况下救显存**：如果循环后面还有一大段代码（比如这里的 log/save），会临时占很多内存/显存，提前 del 可以让 CUDA 内存分配器在 save 之前就回收重用那几块大显存，避免 OOM
>
> 大模型训练时，显存边缘线（差几 MB 就 OOM）很常见，这种小习惯有时能救命。

---

## 7. 📝 今日总结

```
一个 batch 的完整旅程（train_epoch 里的循环体）：

   ┌───────────────────────────────────────────────────────┐
   │ 1. .to(device)                  搬到 GPU               │
   │ 2. get_lr + param_group['lr']=x  更新学习率            │
   │ 3. autocast + model()            前向 → 算 loss+aux    │
   │    loss / accum_steps            梯度累积除法          │
   │ 4. scaler.scale(loss).backward() 反向（.grad 累加）    │
   │ 5. if 每 N 步：unscale→clip→step→update→zero_grad    │
   │                                                     │
   │ 6. if 每 log_interval 步：print Logger + wandb.log    │
   │      current_loss(还原) / logits_loss / aux / lr/ETA │
   │                                                     │
   │ 7. if 每 save_interval 步(主进程)：                   │
   │      eval() → half().cpu 存推理权重                  │
   │      lm_checkpoint() 存完整续训包                    │
   │      train() 切回训练模式                            │
   │                                                     │
   │ 8. del input_ids/labels/res/loss  → 释放临时显存     │
   └───────────────────────────────────────────────────────┘

          循环 N 次（len(loader) = iters）→ 一个 epoch 完成
```

**一句话**：`train_epoch` 就是把前面讲过的"数据→精度→scaler→梯度累积→日志→保存"全部塞进一个 for 循环里。代码读起来长但结构非常清晰：**数据到 GPU → 设 lr → 前向（+loss 除N）→ 反向（+grad累加）→ 够N步才更新 → 定期记日志 + 定期存权重 + 定期清显存**。每一步的顺序和判断条件都是大模型训练工程化的经验总结。
