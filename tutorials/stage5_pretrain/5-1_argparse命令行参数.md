# 第5阶段 第1课：argparse 命令行参数 —— 训练脚本的"设置面板"

> 📍 源码位置：[train_pretrain.py#L73-L97](file:///Users/dongxg/SourceCode/minimind/trainer/train_pretrain.py#L73-L97)

---

## 1. 🎯 学习目标

1. 为什么要用 `argparse`？为什么不直接把超参数写死在代码里？
2. 怎么读懂每个参数的 `type`、`default`、`help`、`choices`？
3. MiniMind 预训练的 24 个超参数分别控制什么？改大改小有什么效果？

---

## 2. 🍎 生活比喻：玩游戏前的「设置界面」

你点开一款新游戏，首先进入的是**设置面板**：

| 设置项 | 默认值 | 选项 | 作用 |
|--------|--------|------|------|
| 画面分辨率 | 1920×1080 | 1280/1920/3840… | 画质好坏/速度 |
| 难度 | 普通 | 简单/普通/困难 | AI强度 |
| 音量(音乐) | 80% | 0~100 | 背景音乐大小 |
| 全屏 | 开 | 开/关 | 显示模式 |
| 语言 | 简体中文 | 中/英/日… | 文字语言 |

如果你不调设置，就用默认值开始玩 → 可以玩，但可能不适合你的电脑。
如果你想调分辨率，不用改游戏源代码，只需要在设置界面改一下 → 这就是 argparse 的作用！

```
命令行启动脚本：
$ python train_pretrain.py --batch_size 16 --learning_rate 3e-4 --epochs 2

就相当于在设置界面改了3项：
  batch_size = 16
  learning_rate = 0.0003
  epochs = 2
其他全部用默认值。
```

为什么不写死在代码里？
- 每个人的显卡不一样！4090(24G) 能跑 batch_size=32，RTX3060(8G) 只能跑 8
- 每次实验要改参数，改代码容易漏改/改错/忘还原
- **代码不动，参数动** → 可复现性强，实验记录清楚

---

## 3. 📐 argparse 语法快速入门

```python
# 1. 创建"设置面板对象"
parser = argparse.ArgumentParser(description="描述这个脚本干啥的")

# 2. 给面板加"设置项"
parser.add_argument(
    "--参数名",               # 命令行里写 --xxx 的名字
    type=int/str/float,       # 解析成什么类型（默认str）
    default=512,              # 不传时的默认值
    help="解释这个参数干啥的" # --help 时显示的帮助文字
)
# 可选但很有用的 kwargs：
#   choices=[0,1]      → 只能从这几个里面选（否则报错）
#   action="store_true" → 布尔标志：--use_wandb 加了就=True，不加=False

# 3. 解析命令行
args = parser.parse_args()

# 4. 代码里用 args.参数名 取参数值
print(args.batch_size)  # → 32（默认）或你传进来的值
```

---

## 4. 💻 源码逐行精解

```python
# L73: 标准Python入口：只有直接运行脚本（不是被import）才执行
if __name__ == "__main__":

    # L74: 创建解析器，description是 --help 时的标题
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")

    # ============ 模型保存相关 ============
    # L75: 模型保存目录（训练好的权重放哪里）
    parser.add_argument("--save_dir", type=str, default="../out",
                        help="模型保存目录")
    # L76: 保存权重文件名前缀
    #   最终会拼成 f"{save_dir}/{save_weight}_{hidden_size}.pth"
    parser.add_argument('--save_weight', default='pretrain', type=str,
                        help="保存权重的前缀名")

    # ============ 训练轮数/批次 ============
    # L77: 训练几轮？每轮 = 把所有训练数据看一遍
    #   Zero 阶段（海量数据快速过一遍）：1轮
    #   充分训练（小数据集反复学）：2-6轮
    parser.add_argument("--epochs", type=int, default=1,
                        help="训练轮数（建议1轮zero或2-6轮充分训练）")
    # L78: 每步一次更新拿多少个样本
    #   越大→梯度越稳→显存占用越大
    parser.add_argument("--batch_size", type=int, default=32,
                        help="batch size")

    # ============ 优化器 ============
    # L79: 初始学习率（默认 5e-4，对小模型来说比较合适）
    parser.add_argument("--learning_rate", type=float, default=5e-4,
                        help="初始学习率")
    # L84: 梯度裁剪阈值（防止梯度爆炸：梯度长度超过1.0就截断到1.0）
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="梯度裁剪阈值")
    # L83: 梯度累积步数（显存不够 batch_size 想等效扩大时用）
    #   默认 8：每8步才更新一次 → 等效 batch_size = 32 × 8 = 256
    parser.add_argument("--accumulation_steps", type=int, default=8,
                        help="梯度累积步数")

    # ============ 硬件/精度 ============
    # L80: 训练设备（有cuda就用cuda:0，否则cpu）
    parser.add_argument("--device", type=str,
                        default="cuda:0" if torch.cuda.is_available() else "cpu",
                        help="训练设备")
    # L81: 混合精度类型（bfloat16 比 float16 稳，Ampere+显卡支持）
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        help="混合精度类型")
    # L82: DataLoader 读取数据的线程数
    #   CPU核多就调大，数据加载快；8比较保守
    parser.add_argument("--num_workers", type=int, default=8,
                        help="数据加载线程数")
    # L96: 是否启用 torch.compile（PyTorch 2.0+的JIT优化，快20%~50%）
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1],
                        help="是否使用torch.compile加速（0=否，1=是）")

    # ============ 日志/保存频率 ============
    # L85: 多少 step 打印一次loss、lr等日志
    parser.add_argument("--log_interval", type=int, default=100,
                        help="日志打印间隔")
    # L86: 多少 step 保存一次权重/checkpoint
    parser.add_argument("--save_interval", type=int, default=1000,
                        help="模型保存间隔")

    # ============ 模型架构参数 ============
    # L87: 隐藏层宽度（走廊宽度，第4阶段Config里讲过）
    parser.add_argument('--hidden_size', default=512, type=int,
                        help="隐藏层维度")
    # L88: 隐藏层深度（楼层数）
    parser.add_argument('--num_hidden_layers', default=8, type=int,
                        help="隐藏层数量")
    # L89: 训练时每个样本截断到多长（每步注意力最多算多少）
    #   中文 1token ≈ 1.5~1.7字，340token ≈ 500~600字
    parser.add_argument('--max_seq_len', default=340, type=int,
                        help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    # L90: 是否开MoE（0=普通FFN，1=MoE FFN），用 choices 限制只能是0或1
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1],
                        help="是否使用MoE架构（0=否，1=是）")

    # ============ 数据/权重来源 ============
    # L91: 预训练数据文件路径（jsonl格式，每行{"text": "..."}）
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl",
                        help="预训练数据路径")
    # L92: 基于哪个已有权重继续训练（='none'就是从头训）
    #   比如：'pretrain' = 接着之前的预训练权重训
    parser.add_argument('--from_weight', default='none', type=str,
                        help="基于哪个权重训练，为none则从头开始")
    # L93: 是否自动检测续训checkpoint并从上次断掉的epoch/step继续（0/1）
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1],
                        help="是否自动检测&续训（0=否，1=是）")

    # ============ 实验跟踪/可视化 ============
    # L94: 是否启用 WandB/SwanLab 实验跟踪（action='store_true' → 传--use_wandb就=True）
    parser.add_argument("--use_wandb", action="store_true",
                        help="是否使用wandb")
    # L95: WandB项目名
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain",
                        help="wandb项目名")

    # L97: 解析所有参数
    args = parser.parse_args()
```

### 💡 `action="store_true"` 和 `type=int, choices=[0,1]` 的区别

两种布尔写法：

| 写法 | 命令行怎么传 | 效果 |
|------|-------------|------|
| `action="store_true"` | `--use_wandb`（没有值！） | **加了就True，不加False** |
| `type=int, choices=[0,1]` | `--use_moe 1` 或 `--use_moe=1` | **必须传数字**，可选0/1 |

- `store_true` 适合"有没有这个功能"式开关
- `choices` 适合"0/1 两种模式"式参数，报错更清楚（传 2 直接报错）

---

## 5. 🔧 动手实验

```python
# 新建一个小脚本 test_args.py 复制下面内容
import sys
sys.path.insert(0, '/Users/dongxg/SourceCode/minimind')

from trainer.train_pretrain import parser  # 这里的parser实际上定义在 __main__ 里
# 所以直接 import argparse 自己测
import argparse

# 迷你版 parser 用来测
parser = argparse.ArgumentParser(description="Test")
parser.add_argument("--batch_size", type=int, default=32, help="batch")
parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
parser.add_argument("--use_wandb", action="store_true")
parser.add_argument("--learning_rate", type=float, default=5e-4)

# 1. 默认值测试
args = parser.parse_args([])  # 空命令行
print("【1】不传任何参数（默认）：")
print(f"    batch_size={args.batch_size}, use_moe={args.use_moe}, "
      f"use_wandb={args.use_wandb}, lr={args.learning_rate}")

# 2. 传几个参数（模拟命令行 --batch_size 16 --use_wandb --use_moe 1）
args2 = parser.parse_args(["--batch_size", "16", "--use_wandb", "--use_moe", "1",
                           "--learning_rate", "0.001"])
print("\n【2】传参数后：")
print(f"    batch_size={args2.batch_size}, use_moe={args2.use_moe}, "
      f"use_wandb={args2.use_wandb}, lr={args2.learning_rate}")

# 3. --help 看看
print("\n【3】--help 输出：")
parser.print_help()

# 4. 传非法值（choices 外的 use_moe=2）会怎样？
print("\n【4】传非法值 --use_moe 2 看报错：")
try:
    parser.parse_args(["--use_moe", "2"])
except SystemExit as e:
    print("   → 正确报错了（choices 限制生效）✅")
```

---

## 6. ❓ 检查问题

**Q1**：`default="cuda:0" if torch.cuda.is_available() else "cpu"` 这行的含义是什么？为什么不直接 `default="cuda:0"`？

> 答：自动检测用户电脑有没有 NVIDIA 显卡 + CUDA 环境：
> - 有 → 用 GPU 训练（快几十倍）
> - 没有（比如只有 Mac 核显 / 老机器）→ 退回 CPU（虽然慢但能跑起来看效果）
>
> 直接写 `cuda:0`，没显卡的同学一跑就报错，体验差。

**Q2**：`--from_weight` 和 `--from_resume=1` 有什么区别？

> 答：
> - `--from_weight pretrain`：只加载"模型权重"本身，优化器和 step/epoch 都是从头开始。相当于"拿别人训好的模型当我的初始化，再用我的数据继续训"（继续预训练 / SFT 都是这样）。
> - `--from_resume 1`：不仅加载模型权重，还加载**优化器状态、scaler状态、step、epoch、WandB id**，训练进度从上次断掉的地方继续。相当于"训练中途断电了，重新上电接着跑"。

**Q3**：为什么 `--accumulation_steps=8` 和 `--batch_size=32`，等效 batch_size 是 256？

> 答：梯度累积 = 先不算 `optimizer.step()`，把 8 步的梯度 `backward` 加起来攒着，第 8 步的时候一起更新。
>
> - 每步看到的样本数 = batch_size = 32
> - 8 步一共看到的样本数 = 32 × 8 = 256
> - optimizer.step() 只在第 8 步执行，基于这 256 个样本的累计梯度更新 → 等效 batch_size=256
> - 显存只占用 batch_size=32 的大小 → **显存不够大的时候的神器！**

---

## 7. 📝 今日总结

```
24 个预训练参数分 6 大类：

┌──────────────────────────────────────────────────┐
│ 1. 保存类： save_dir、save_weight                  │
│ 2. 训练类： epochs、batch_size、accumulation_steps │
│ 3. 优化类： learning_rate、grad_clip               │
│ 4. 硬件类： device、dtype、num_workers、use_compile │
│ 5. 日志类： log_interval、save_interval、wandb      │
│ 6. 模型/数据类： hidden_size、num_hidden_layers、   │
│                 max_seq_len、use_moe、data_path、   │
│                 from_weight、from_resume            │
└──────────────────────────────────────────────────┘

使用方式：
  直接默认值跑：  python train_pretrain.py
  调小模型+开MoE：python train_pretrain.py \
                    --hidden_size 256 \
                    --num_hidden_layers 4 \
                    --use_moe 1
  断点续训：      python train_pretrain.py --from_resume 1
```

**一句话**：argparse 把所有可调超参数收集到一个 `args` 命名空间里，命令行覆盖默认值，实验配置一目了然、容易记录复现。24 个参数覆盖了保存/训练/优化/硬件/日志/模型&数据 6 大方面，学会它们就等于能**灵活控制预训练的每个细节**。
