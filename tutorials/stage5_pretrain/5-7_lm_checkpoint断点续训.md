# 第5阶段 第7课：lm_checkpoint 断点续训 —— 训练断电不怕，进度一键恢复

> 📍 源码位置：[trainer_utils.py#L63-L116](file:///Users/dongxg/SourceCode/minimind/trainer/trainer_utils.py#L63-L116)

---

## 1. 🎯 学习目标

1. 为什么需要"断点续训"？只存模型权重不够吗？
2. `lm_checkpoint()` 有**两种调用模式**（保存 / 加载），参数怎么传决定它做什么？
3. 保存时 `xxx.pth.tmp` → `os.replace()` 是什么"原子保存"黑科技？
4. GPU 数量变了（比如从 4 卡换成 8 卡），step 为什么要转换？公式是啥？

---

## 2. 🍎 生活比喻：玩游戏的"存档系统"

```
大模型训练 = 打一款 100 小时的 RPG 游戏

只存模型权重（state_dict）= 只存了"角色等级、装备"
  → 下次打开游戏：人物等级对的，但：
     × 背包里的血瓶蓝药没了（optimizer 的动量 m/v 丢了）
     × 游戏时间进度条重置了（epoch/step 丢了）
     × 自动寻路的路径缓存清了（scaler 的 scale_factor 丢了）
     × 游戏成就系统断了（wandb run_id 丢了）

完整 checkpoint = "游戏全存档"
  ✅ 人物+装备（model.state_dict）
  ✅ 背包里所有物品（optimizer.state_dict）
  ✅ 当前第几章第几节（epoch/step）
  ✅ 难度设置（world_size GPU 数量）
  ✅ 成就 ID（wandb_id，续训还能接着同一个 dashboard 看曲线）
```

### 两套存档，各有用途

| 存档文件名 | 类比 | 内容 | 大小 | 加载用啥参数 |
|-----------|------|------|------|------------|
| `pretrain_512.pth` | **快捷存档**（给别人分享你的人物存档） | 仅 model.state_dict | 小 | `--from_weight pretrain` |
| `pretrain_512_resume.pth` | **全存档**（你自己断电续玩用） | model + optimizer + scaler + epoch + step + wandb_id | 大（≈ 3× 推理权重） | `--from_resume 1` |

---

## 3. 📐 关键原理

### 原理一：原子保存 Atomic Save（防止文件损坏）

**问题场景**：写到 `pretrain_512.pth` 一半时断电了 → 文件写了一半，下次加载直接报错，上一次的完整存档也被覆盖了！

**解决方案：写临时文件 + 原子重命名**

```
第1步：写到 pretrain_512.pth.tmp （一个新的、不存在的文件）
        ↓ 就算这一步断电，老的 pretrain_512.pth 还在，没事
第2步：os.replace("xxx.tmp", "pretrain_512.pth")
        ↓ 这是 OS 级别的原子操作：要么完全成功，要么完全失败，不会出现"写了一半"的中间状态
```

### 原理二：GPU 数量变化时 step 的换算

**场景**：原来 4 卡训了 100 步，换 8 卡接着训。step 要怎么调整？

```
关键认知：一个"batch"在 DDP 里 = 每卡 batch_size × GPU 数量

假设 batch_size=32：
  4 卡时，一个 step 实际看过的句子数 = 32 × 4 = 128 句
  8 卡时，一个 step 实际看过的句子数 = 32 × 8 = 256 句

同样是"看了 12800 句数据"：
  4 卡需要 12800 / 128 = 100 step
  8 卡需要 12800 / 256 =  50 step

→ 换算公式：new_step = old_step × (old_world_size / new_world_size)
```

验证：100 × 4 / 8 = 50 ✓。8 卡速度翻倍，所以 step 数减半，数据进度完全对齐。

---

## 4. 💻 源码逐行精解

`lm_checkpoint()` 是一个"**一函数两用**"的函数：

- **传了 `model` 参数** → 执行 **保存模式**（写文件）
- **没传 `model`（model=None）** → 执行 **加载模式**（读文件，返回字典 or None）

---

### 🔵 模式 A：保存模式（model 不为 None 时）

```python
# L63-L67: 函数定义 + 准备路径
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None,
                  epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    os.makedirs(save_dir, exist_ok=True)            # 目录不存在就建
    moe_path = '_moe' if lm_config.use_moe else ''  # MoE 模型加后缀区分
    ckp_path    = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth'
    # → e.g. checkpoints/pretrain_512.pth     （推理权重）
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'
    # → e.g. checkpoints/pretrain_512_resume.pth （续训大包）

    # L69: 核心判断！传了 model → 走"保存模式"
    if model is not None:

        # L70-L71: 取"裸模型"
        #   DDP 外包装  → .module 解
        #   torch.compile 包装 → ._orig_mod 解
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)

        # L72-L73: 拿 state_dict + 转 fp16 + 搬到 CPU
        #   fp16：显存/省磁盘一半
        #   .cpu()：避免"GPU0 存的权重只能GPU0加载"这种绑定问题
        state_dict = raw_model.state_dict()
        state_dict = {k: v.half().cpu() for k, v in state_dict.items()}

        # L74-L76: ★ 原子保存推理权重 ★
        ckp_tmp = ckp_path + '.tmp'           # 先写 .tmp 临时文件
        torch.save(state_dict, ckp_tmp)       # 写临时文件（中途断电也不影响老文件）
        os.replace(ckp_tmp, ckp_path)         # OS 级原子重命名（瞬间完成）

        # L77-L83: 记录 wandb 的 run_id
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):          # SwanLab 兼容：有 get_run 就调
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)  # 原生 wandb：直接 .id

        # L85-L92: 组装"续训大包" resume_data 字典
        resume_data = {
            'model':      state_dict,                   # 模型权重（上面刚算的）
            'optimizer':  optimizer.state_dict(),       # AdamW 的 m/v 动量矩阵
            'epoch':      epoch,                        # 当前第几轮
            'step':       step,                         # 当前轮里第几步
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,  # 几卡训的
            'wandb_id':   wandb_id,                     # wandb 实验ID
        }

        # L93-L100: **kwargs 额外支持传 scaler / 其他对象
        #   有 state_dict() 的（比如 GradScaler）就调 .state_dict()
        #   没有的就直接存值
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        # L102-L106: 原子保存续训大包 + 清理显存
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)    # 写 .tmp
        os.replace(resume_tmp, resume_path)    # 原子替换
        del state_dict, resume_data            # 释放大字典的 CPU 内存
        torch.cuda.empty_cache()               # 触发 CUDA 显存回收

```

---

### 🟢 模式 B：加载模式（model=None 时）

```python
    # L107-L116: model 没传 → 走"加载模式"，返回 ckp_data 字典
    else:
        # L108: resume 文件存在就加载，不存在返回 None（告诉外面"没有可续的存档"）
        if os.path.exists(resume_path):
            # L109: map_location='cpu' 把所有张量先加载到 CPU
            #   （避免"4卡保存的 ckp 被 GPU2 尝试加载 GPU0 张量"报错）
            ckp_data = torch.load(resume_path, map_location='cpu')

            # L110-L114: ★ GPU 数量变化时自动转换 step ★
            saved_ws   = ckp_data.get('world_size', 1)   # 保存时是几卡
            current_ws = (dist.get_world_size()
                          if dist.is_initialized() else 1)  # 现在是几卡
            if saved_ws != current_ws:
                # 公式：new_step = old_step × saved_ws / current_ws
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')

            return ckp_data   # 返回完整续训字典

        return None   # 文件不存在：无存档可续
```

---

### 🔗 在 train_pretrain.py 中怎么调用的？

```python
# L107: 训练开始前，model=None → 走加载模式，看看有没有续训包
ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None

# L66: train_epoch 定期保存，传了 model/optimizer/scaler/epoch/step/wandb → 走保存模式
lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
              scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
```

妙！**一个函数两种用途**，靠 `model is None` 判断，代码复用率极高。

---

## 5. 🔧 动手实验

```python
import sys, os, torch
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import lm_checkpoint, setup_seed

setup_seed(42)
cfg = MiniMindConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2,
                     max_position_embeddings=64, use_moe=False)

# ============================================================
# 实验 1：走"保存模式"，存一个完整 checkpoint
# ============================================================
print("📝 实验 1：保存模式")
model = MiniMindForCausalLM(cfg)
opt   = torch.optim.AdamW(model.parameters(), lr=5e-4)
scaler = torch.cuda.amp.GradScaler(enabled=False)

# 故意训一步，让 optimizer 有点内部状态
dummy_x = torch.randint(0, 100, (2, 8))
loss = model(dummy_x, labels=dummy_x).loss
loss.backward()
opt.step()
opt.zero_grad()
print("  optimizer 第一步之后，Adam 的动量矩阵非零了：",
      opt.state_dict()['state'][0]['exp_avg'].abs().sum().item() > 0)

# 调 lm_checkpoint（传 model → 保存模式）
SAVE_DIR = '/Users/dongxg/SourceCode/minimind/_test_ckp'
os.makedirs(SAVE_DIR, exist_ok=True)
lm_checkpoint(cfg, weight='test', model=model, optimizer=opt, scaler=scaler,
              epoch=2, step=500, wandb=None, save_dir=SAVE_DIR)
print("  文件列表：", os.listdir(SAVE_DIR))
print(f"  推理权重大小: {os.path.getsize(f'{SAVE_DIR}/test_32.pth')/1024:.1f} KB")
print(f"  续训大包大小: {os.path.getsize(f'{SAVE_DIR}/test_32_resume.pth')/1024:.1f} KB")
print("  ✅ 续训大包应该是推理权重的 2~3 倍（因为多了 optimizer + scaler）")

# ============================================================
# 实验 2：走"加载模式"，看恢复的 step / epoch / optimizer
# ============================================================
print("\n📖 实验 2：加载模式（不传 model）")
ckp = lm_checkpoint(cfg, weight='test', save_dir=SAVE_DIR)
print(f"  恢复出的 epoch={ckp['epoch']}  step={ckp['step']}  world_size={ckp['world_size']}")
print(f"  model keys 数量: {len(ckp['model'])}")
print(f"  optimizer state 非零: {ckp['optimizer']['state'][0]['exp_avg'].abs().sum().item() > 0}")
print("  ✅ 完美恢复！optimizer 的动量矩阵也回来了（直接从头训的话这一步是0）")

# ============================================================
# 实验 3：模拟 GPU 数量变化，看 step 自动换算
# ============================================================
print("\n🔀 实验 3：模拟 world_size 变化 step 换算")
# 手动把 resume 文件里的 world_size 改成 4，step 改成 100
hack = torch.load(f'{SAVE_DIR}/test_32_resume.pth', map_location='cpu')
hack['world_size'] = 4
hack['step'] = 100
torch.save(hack, f'{SAVE_DIR}/test_32_resume.pth')

# 现在"当前 world_size = 1"（单卡），saved_ws = 4
# 预期 new_step = 100 * 4 / 1 = 400
ckp2 = lm_checkpoint(cfg, weight='test', save_dir=SAVE_DIR)
print(f"  saved_ws=4, current_ws=1, saved_step=100")
print(f"  换算后 step = {ckp2['step']}  （预期 400）")
assert ckp2['step'] == 400, "换算公式错了！"
print("  ✅ GPU 数从4→1，step×4，正确！数据进度保持一致")

# 清理
import shutil
shutil.rmtree(SAVE_DIR)
print("\n🧹 测试文件清理完毕")
```

运行这个脚本，你会亲眼看到：
1. 保存出两份文件，续训大包是推理权重的 2~3 倍
2. 加载后 optimizer 的动量矩阵正确恢复（这才是续训的意义！不然只存权重 optimizer 从零开始，前几百步会震荡）
3. world_size 变化时 step 自动换算公式正确 100×4/1 = 400

---

## 6. ❓ 检查问题

**Q1**：为什么不直接写目标文件，非要 `xxx.tmp` 再 `os.replace()`？直接写会有什么灾难场景？

> 答：写到一半断电/死机 = 文件损坏，而且**老文件已经被覆盖**了 → 上次的完整进度永久丢失。原子替换是"要么全成要么不碰老文件"，工程上保存文件一定要用这种模式（包括数据库、配置文件都是这个套路）。

**Q2**：只存推理权重（`pretrain_512.pth`），用 `--from_weight` 加载能不能当续训用？差什么？

> 答：可以加载权重、接着训，但**不叫续训，叫"基于预训练权重微调/SFT"**。差的东西：
> - optimizer 动量矩阵（Adam 的 m/v）丢了 → 前几百步训练不稳定，loss 会先升再降
> - epoch/step 丢了 → 学习率调度从 0 重新开始（本来该退火的阶段又回到高 lr 了，容易炸）
> - scaler 的 scale_factor 丢了 → 混合精度的溢出判断需要重新摸索
> - wandb_id 丢了 → 曲线断了
>
> 所以"继续同一个训练任务"一定要用 resume，而不是 from_weight。

**Q3**：换算公式是 `new_step = old_step × saved_ws / current_ws`，为什么是乘 saved_ws 而不是反过来？举个反例验证。

> 答：关键是"数据总量守恒"：
> - old_step × saved_ws × batch_size = 保存时看过的总句子数
> - new_step × current_ws × batch_size = 换卡后要达到同样数据进度需要的 step
> - 两者相等 → new_step = old_step × saved_ws / current_ws
>
> 反例验证：saved_ws=1 单卡跑了 800 step，换成 current_ws=8 八卡
> - new_step = 800 × 1 / 8 = 100 step → 合理！八卡并行一次顶八次，step 减到 1/8

---

## 7. 📝 今日总结

```
lm_checkpoint() 一函数两用：

   ┌──────────── 传 model 参数？ ────────────┐
   │                │                         │
  是（保存模式）     否（加载模式）
   │                │
   ↓                ↓
 1. 解包 DDP/.compile → 裸模型         1. resume 文件存在吗？
 2. state_dict → half().cpu()          2. map_location='cpu' 加载
 3. 原子写推理权重 *.pth               3. 比较 saved_ws vs current_ws
 4. 组装 resume_data 字典：             4. 不同 → step×saved_ws/current_ws
    {model, optimizer, scaler,         5. 返回 ckp_data dict
     epoch, step, world_size, wandb_id}    不存在 → 返回 None
 5. 原子写 *_resume.pth
 6. del + empty_cache 清显存
```

**一句话**：断点续训的核心不是"保存权重"，而是"保存训练状态"——权重 + 优化器动量 + epoch/step + scaler + wandb 实验 ID。用临时文件+原子重命名防止存档损坏，GPU 数量变更时自动按"数据总量守恒"换算 step。这样哪怕训练到一半被妈妈拔了电源，回来一键接着跑就行。
