# 第5阶段 第3课：混合精度训练 + GradScaler —— 显存减半+速度翻倍的魔法

> 📍 源码位置：
> - 精度+设备上下文：[train_pretrain.py#L110-L112](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L110-L112)
> - GradScaler 创建：[train_pretrain.py#L130](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L130)
> - Scaler 训练三步：scale → unscale+clip → step+update：[train_pretrain.py#L32-L44](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L32-L44)

---

## 1. 🎯 学习目标

1. 什么是"混合精度训练"？float32 / float16 / bfloat16 三种精度各有什么优缺点？
2. 为什么 float16 训练需要 `GradScaler`（梯度缩放）？不缩放会怎样？
3. autocast 上下文管理器是怎么自动挑精度的？为什么 CPU 上不用？
4. MiniMind 里 bfloat16/float16 两种模式分别走哪条路径？代码里怎么体现的？

---

## 2. 🍎 生活比喻：带零钱 vs 带整钱

### float32（全精度/单精度）

你去超市买东西，口袋里带了：

```
1 元硬币 × 100 个 + 0.1 元硬币 × 100 个 + 0.01 元硬币 × 100 个 ...
（能精确表示任意金额到 0.0001，但是口袋超级重）
```

- 每一个数占 32bit（4 字节）
- 表示范围大、精度高、完全没问题
- 缺点：显存占得多、计算慢

### float16（半精度）

```
只带了 1 元硬币 × 100 个 + 0.5 元硬币 × 100 个
（精度差了点，特别小的零钱比如 0.01 表示不出来）
```

- 每一个数占 16bit（2 字节）= **显存减半**
- 缺点 1：最小正数 ≈ 6e-8，太小的梯度会变成 0（**梯度下溢 underflow** = 梯度没了！）
- 缺点 2：最大正数 ≈ 65504，太大的激活会变成 inf（**上溢 overflow**，但现代网络加 Norm 一般不会）
- 优点：TensorCore 对 float16 有专门加速 → **快 1~2 倍**

### bfloat16（BF16，Ampere+ 显卡支持）⭐ MiniMind 默认

```
1 元硬币 × 100 个 + 0.01 元硬币 × 100 个（虽然小零钱数量少了点但面额还行）
```

- 指数位和 float32 一样多 → **动态范围和 fp32 一样大**（不会 underflow/overflow）
- 尾数位 7bit（比 fp16 的 10bit 少）→ 数值精度略差，但训练大模型完全够用
- 同样占 16bit（2 字节）= 显存半 + TensorCore 加速
- **不需要 GradScaler！**（因为不会下溢）

三种精度对比图：

```
         符号位  指数位  尾数位  总bit  最小正数   最大正数   GradScaler
fp32  :   s  [8bit] [23bit]   32   1.2e-38    3.4e38     不需要
fp16  :   s  [5bit] [10bit]   16   6.0e-8     6.5e4      必须要
bf16  :   s  [8bit]  [7bit]   16   1.2e-38    3.4e38     不需要
```

bf16 = fp32 的范围 + fp16 的宽度 → **完美折中**，所以 MiniMind 默认用它。

---

### GradScaler（梯度缩放）的直觉：fp16 下的"放大缩小"游戏

```
问题：梯度 0.00000003（3e-8）< fp16 最小正数（6e-8）→ 直接变成 0，学不到东西

Sol：训练时把 Loss "乘个大常数 scale_factor（比如 1024）"，
     所以梯度也自动变成 scale_factor × 原梯度 = 3.072e-5 → fp16 能表示了！

反向结束后，在更新参数之前：把梯度除以 scale_factor 还原，
     然后再 optimizer.step() → 更新的还是正常梯度，不影响数学正确性。
```

但注意：bf16 不会下溢 → 完全不需要这一步！MiniMind 里 `GradScaler(enabled=(dtype=='float16'))` 就是这个意思。

---

## 3. 📐 数学原理：Autocast + GradScaler 配合流程

一个标准的 fp16 混合精度训练 step：

```
┌──────── forward（autocast 上下文内）──────────────┐
│ 大部分算子：fp16 算（MatMul / Conv / Attention）     │  ← 快、省显存
│ 少数算子：保持 fp32 算（Softmax / LayerNorm / Exp） │  ← 容易溢出的保精度
└────────────────────────────────────────────────┘
           ↓
         loss（fp16，但内部累加是 fp32）
           ↓
   scaler.scale(loss) → loss × scale_factor
           ↓
   .backward() → 所有梯度都是"放大了 scale_factor 倍"的 fp16 梯度
           ↓
   scaler.unscale_(optimizer) → 每个 grad 除以 scale_factor 还原（转 fp32）
           ↓
   torch.nn.utils.clip_grad_norm_ → 梯度裁剪（用还原后的真梯度裁剪才准！）
           ↓
   scaler.step(optimizer)
     ├ 检查有没有 inf/nan 梯度（上溢了）
     │   ├ 没溢出 → 正常 optimizer.step() → 更新参数
     │   └ 有溢出 → 跳过这次 step，同时把 scale_factor ÷ 2（下次别放大太狠）
     └ 没溢出多了 → 每隔几百步把 scale_factor × 2（试试能不能放更大）
           ↓
   scaler.update() → 更新 scale_factor 内部状态
```

**关键点**：
- 还原梯度必须在 `clip_grad_norm_` 之前（不然裁剪的是放大的梯度，clip 阈值就不准了）
- bf16 模式下 scaler 是 disabled 状态，所有函数都是 pass-through，相当于没调用

---

## 4. 💻 源码逐行精解

### 4.1 精度上下文设置（train_pretrain.py#L110-L112）

```python
# ========== 3. 设置混合精度 ==========
# L110: device_type = "cuda" 或者 "cpu"
#       autocast 上下文需要知道是哪种设备挑 kernel
device_type = "cuda" if "cuda" in args.device else "cpu"

# L111: 选 dtype
dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

# L112: 构建 autocast 上下文管理器
#   - CPU：bfloat16/fp16 支持极差，一般全用 fp32，所以用 nullcontext（相当于啥都没加）
#   - CUDA：用 autocast(dtype=dtype) → 进入上下文后算子自动挑精度
autocast_ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.cuda.amp.autocast(dtype=dtype)
)
```

### 4.2 GradScaler 创建（train_pretrain.py#L130）

```python
# L130: 关键！只有 dtype='float16' 的时候才 enable GradScaler
#   bf16: enabled=False → scaler.scale(x) = x，scaler.step(opt) = opt.step()
#   fp16: enabled=True  → 真的做缩放/溢出检测/动态调整
scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
```

### 4.3 训练循环中的实际使用（train_epoch 里）

```python
# L32: 进入 autocast 上下文
#   里面的前向计算：自动精度选择
with autocast_ctx:
    # L33: 模型前向（大部分算在 fp16/bf16 上）
    res = model(input_ids, labels=labels)
    # L34: 主 Loss（交叉熵）+ MoE 辅助 Loss
    loss = res.loss + res.aux_loss
    # L35: Loss 除梯度累积步数（因为要8步才加起来更新一次）
    #   如果不除，等效学习率就相当于 ×8 倍了
    loss = loss / args.accumulation_steps

# L37: scaler.scale(loss).backward()
#   - enabled=False（bf16/cpu）: 等价于 loss.backward()
#   - enabled=True（fp16）: 先 ×scale_factor 再 backward，避免梯度下溢
scaler.scale(loss).backward()

# L39: 累积够 accumulation_steps 步才更新一次
if (step + 1) % args.accumulation_steps == 0:
    # L40: 先 unscale_（把梯度从 scale_factor×真梯度 变回 真梯度）
    #       并且从 fp16 转成 fp32（优化器状态是 fp32 的）
    scaler.unscale_(optimizer)

    # L41: 再梯度裁剪（必须用 unscale 后的真梯度来裁！）
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    # L43: scaler.step(optimizer)
    #       检查溢出 → 没问题就调用 optimizer.step() → 跳过就跳过
    scaler.step(optimizer)

    # L44: 更新 scale_factor（×2 或 ÷2）
    scaler.update()

    # L46: 清零梯度（下次累积新的），set_to_none=True 比 =0 更快
    optimizer.zero_grad(set_to_none=True)
```

---

## 5. 🔧 动手实验

```python
import torch

# 1. 三种精度的数值范围
print("="*60)
print("【1】fp32/fp16/bf16 数值范围对比：")
for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    info = torch.finfo(dtype)
    print(f"  {name:>4}: 最小正数={info.smallest_normal:.2e}, 最大正数={info.max:.2e}, bits={info.bits}")

# 2. fp16 梯度下溢的真实例子
print("\n【2】fp16 下溢演示（太小的梯度会变0！）：")
tiny = torch.tensor(3e-8, dtype=torch.float16)
print(f"   fp16 里 3e-8 = {tiny.item()}（变0了！下溢 → 梯度消失）")
tiny32 = torch.tensor(3e-8, dtype=torch.float32)
print(f"   fp32 里 3e-8 = {tiny32.item()}（正常）")
tiny_bf = torch.tensor(3e-8, dtype=torch.bfloat16)
print(f"   bf16 里 3e-8 = {tiny_bf.item()}（正常！bf16 范围大）")

# 3. GradScaled 缩放拯救法
print("\n【3】GradScaler 缩放：scale_factor=2^10=1024 后，同样的梯度变成多少？")
scale = 1024
after_scale = tiny32 * scale
print(f"   原梯度 {tiny32.item()} × {scale} = {after_scale.item()}")
print(f"   缩放后的数放进 fp16：{after_scale.to(torch.float16).item()} ≠ 0！成功了✅")

# 4. 验证 autocast 的自动选精度（需要 GPU 才能实际看到，但可以看代码结构）
print("\n【4】伪代码：autocast 上下文怎么挑精度？")
print("""
   with autocast(dtype=bf16):
       linear_out = nn.Linear()(x)     ← 矩阵乘法 → bf16（快！）
       x_norm = RMSNorm(linear_out)    ← 含除法+开方 → fp32（稳！）
       logits = lm_head(x_norm)        ← 矩阵乘法 → bf16
       loss = CE(logits, labels)       ← softmax + log → fp32 内部累加
""")

# 5. GradScaler(enabled=False) 真的啥都不做吗？
print("\n【5】验证：GradScaler(enabled=False) 是 passthrough：")
scaler_noop = torch.cuda.amp.GradScaler(enabled=False)
# CPU上也能测的简单属性：它的 scale 是 1.0，且不会变
print(f"   scaler.get_scale() = {scaler_noop.get_scale()}（应该=1.0）")
```

---

## 6. ❓ 检查问题

**Q1**：autocast 里 Softmax 为什么强制用 fp32？bf16 不是范围大了吗，为什么还不用 bf16？

> 答：Softmax 有一步 `exp(x - max)`，bf16 的尾数只有 7bit，`exp()` 在数值接近 0 时精度损失比较大（比如 logits 里差个 0.01 → 概率差很多）。Softmax 用 fp32 算只多一点点时间（它不怎么占算力），但交叉熵算得准很多，训练更稳。这是 PyTorch autocast 规则里定好的黑名单（自动上 fp32）。

**Q2**：`scaler.scale(loss)` 放在 `loss / args.accumulation_steps` 前还是后，有影响吗？为什么 MiniMind 先除再 scale？

> 答：顺序无所谓，数学一样：
>
> ```
> (loss / 8) * scale = loss * scale / 8
> ```
>
> 先除是更常见的写法，因为这样 `loss.item()` 打印的就是"单步等效 Loss"（× accumulation_steps 才是总），方便看日志。

**Q3**：如果一次 forward 中出现了 inf（上溢），GradScaler 会怎么做？scale_factor 怎么调整的？

> 答：流程：
> 1. `scaler.scale(loss).backward()` 后梯度里会有 inf/nan
> 2. `scaler.unscale_()` 正常执行（还原 + fp32 转换）
> 3. `scaler.step(opt)` 检查 grad 有没有 inf/nan：
>    - 发现 inf → **跳过 optimizer.step()**（这一步白算了，参数不更新）
>    - 同时把 scale_factor 除以 2，下次放大倍数减半
> 4. `scaler.update()` 保存新的 scale_factor
>
> 如果连续 N 步（默认 2000 步）都没溢出，GradScaler 会 ×2 慢慢把 scale_factor 调上去，尽量用满 fp16 的动态范围。所以叫"动态"缩放。

---

## 7. 📝 今日总结

```
混合精度训练 = 两大利器：
                             
  ┌───────── autocast（前向精度自动切换）─────────┐
  │  矩阵乘法类: fp16/bf16 ← 快+省显存 TensorCore   │
  │  Softmax/Norm类: fp32     ← 稳+高精度          │
  └─────────────────────────────────────────────┘

  ┌───────── GradScaler（反向梯度缩放，fp16才真启用）┐
  │  loss × scale_factor（比如1024）                │
  │    → backward 梯度不会 underflow                │
  │  unscale_ → 还原真梯度                          │
  │  clip_grad_norm_ → 按真梯度裁剪               │
  │  step + update → 调 optimizer + 动态调scale    │
  └─────────────────────────────────────────────┘

MiniMind 默认 bf16:  → GradScaler enabled=False（当普通算）
           只做 autocast → 省事、效果一样好
MiniMind 选 fp16:    → GradScaler enabled=True（全流程）
           autocast + 动态缩放 + 溢出跳步
```

**一句话**：混合精度 = 前向用 autocast 自动挑精度（大多数算子用 16bit 省显存加速，敏感算子退回 fp32 保稳），反向 fp16 时配合 GradScaler 的"放大+还原+动态调整"技术避免梯度下溢。bf16 是现在新显卡首选——范围够大不需要 GradScaler，fp16 省一半显存但需要配合 Scaler，MiniMind 一行 `GradScaler(enabled=fp16)` 自动兼容两种模式。
