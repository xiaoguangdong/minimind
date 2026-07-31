# 第2阶段 第1课：RMSNorm 归一化 —— 给分数"标准化"的魔法

> 📍 源码位置：[model_minimind.py#L96-L106](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L96-L106)

---

## 1. 🎯 学习目标

学完这节课，你要能回答这三个问题：

1. 为什么需要归一化？不归一化会怎样？
2. RMSNorm 是怎么计算的？每一步代表什么意思？
3. 代码里的 `weight` 参数是干啥的？

---

## 2. 🍎 生活比喻

想象一下你们班有两次考试：

- **语文**：满分100，平均分80，小明考了90
- **数学**：满分150，平均分120，小明考了135

请问小明哪科考得更好？

直接看分数：数学135 > 语文90，数学好。
但看排名（相对位置）：语文超平均分10分，数学也超平均分15分……好像差不多？

这时候如果我们把每科分数**换成标准分（Z-score）**：

```
标准分 = (个人分 - 平均分) / 标准差
```

假设语文标准差是10，数学标准差是15：

- 语文标准分 = (90 - 80) / 10 = 1.0
- 数学标准分 = (135 - 120) / 15 = 1.0

哦！两科考得一样好！都是超平均分1个标准差。

**RMSNorm 做的事情就很像：把向量的数值拉到差不多的尺度上，让每一层的输入都"差不多大"，模型才学得稳。**

---

## 3. 📐 数学原理

RMSNorm（Root Mean Square Layer Normalization）的公式非常简单：

### 第一步：计算向量的"平均大小"（均方根 RMS）

给定一个向量 `x = [x₁, x₂, ..., x_d]`（d是 hidden_size，比如512）：

```
RMS(x) = √( (x₁² + x₂² + ... + x_d²) / d + ε )
```

- `x²`：每个元素平方（不管正负，都变成正的大小）
- `/ d`：求平均值
- `√`：开平方（回到原来的单位）
- `+ ε`（epsilon）：防止除以0，一般取 1e-5 这种很小的数

### 第二步：用 RMS 去除以每个元素，相当于"缩放到单位长度"

```
x_normalized = x / RMS(x)
```

### 第三步：乘以可学习的权重 γ（代码里叫 weight）

```
output = γ ⊙ x_normalized    （⊙是逐个元素相乘）
```

为什么要这一步？因为有些维度**本来就应该大一点**，模型自己学会去调节。

---

## 4. 💻 源码逐行精解

```python
# L96: 定义 RMSNorm 类，继承 torch.nn.Module，所有神经网络组件都要继承它
class RMSNorm(torch.nn.Module):

    # L97-L100: 初始化函数，dim 是向量维度（比如512），eps 是防止除以0的小数
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()                   # 必须先调用父类初始化，PyTorch的规矩
        self.eps = eps                        # 保存 epsilon，后面计算要用
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习权重 γ，初始全1
                                              # nn.Parameter 包一下，告诉PyTorch："这个要训练哦！"

    # L102-L103: 核心归一化函数（下划线开头表示"内部函数"，外面别乱用）
    def _norm(self, x):
        # 拆开看看每一步：
        # x.pow(2)          → 每个元素平方   [2, -3] → [4, 9]
        # .mean(-1, keepdim=True) → 最后一维求平均，保留维度  [4,9]→[(4+9)/2]=[6.5]
        # + self.eps        → 加个小正数防止根号里是0
        # torch.rsqrt(...)  → 1/√(...)  （r=reciprocal倒数）   [6.5+eps] → 1/√6.5
        # x * ...           → 每个元素除以 RMS，完成归一化
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    # L105-L106: forward 是 Module 的必需函数，定义"数据进来怎么出去"
    def forward(self, x):
        # self._norm(x.float()).type_as(x) 是个重要小技巧：
        #   1. x.float() 先转成 float32 计算（防止半精度精度不够）
        #   2. .type_as(x) 计算完再转回 x 原来的类型（比如bfloat16）
        # 最后乘以 weight（也就是 γ），得到输出
        return self.weight * self._norm(x.float()).type_as(x)
```

### 💡 关键小细节：为什么用 `rsqrt` 而不是 `sqrt` 再除？

因为：

```python
x / sqrt(y)   等于   x * rsqrt(y)
```

乘法比除法在 GPU 上更快一点点，大模型的代码就是要抠这种细节！

---

## 5. 🔧 动手实验

打开一个 Python 终端（或者新建一个 test.py 文件），运行：

```python
import torch

# 手动实现一个简化版 RMSNorm
def my_rms_norm(x, eps=1e-5):
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms

# 造一个"尺度不一"的向量
x = torch.tensor([[1.0, 2.0, 100.0, 200.0],   # 这组数字差距很大
                  [0.1, 0.2, 0.5, 0.8]])      # 这组数字都很小

print("原始输入：")
print(x)
print("每行的大小（平方平均开根号）：")
print(torch.sqrt(x.pow(2).mean(-1, keepdim=True)))

output = my_rms_norm(x)
print("\nRMSNorm 之后：")
print(output)
print("每行的大小（应该接近1了）：")
print(torch.sqrt(output.pow(2).mean(-1, keepdim=True)))

# 再和官方实现对比
from model.model_minimind import RMSNorm
norm_layer = RMSNorm(dim=4)
official_out = norm_layer(x)
print("\n官方实现输出（weight初始为1，应该和我们的一样）：")
print(official_out)
```

运行后观察：
- 归一化前行向量的"大小"差距很大（100多 vs 0.5左右）
- 归一化后，每行的大小都变成了约 1.0！

---

## 6. ❓ 检查问题

（先盖住答案自己想，想完再看）

**Q1**：如果不加 `eps=1e-5`，当输入全是 0 时会发生什么？

> 答：RMS = √(0 + 0) = 0，除以 0 会报错（nan = not a number）。

**Q2**：代码里的 `weight` 如果不训练（固定为1），可以吗？为什么还要设成 `nn.Parameter`？

> 答：技术上可以，但效果会差。有些维度模型希望"放大一点"或者"缩小一点"，让模型自己学出来更好。

**Q3**：`x.float()` 然后又 `.type_as(x)`，为什么不直接用 x 计算？

> 答：因为大模型经常用半精度（bfloat16/float16）算，平方和加起来可能精度不够，先转成 float32 算更准。

---

## 7. 📝 今日总结

```
RMSNorm 三步曲：

输入向量 x ──→ 算 RMS(x) = √(mean(x²)+ε) ──→ x/RMS ──→ 乘weight γ ──→ 输出
                 ↓                           ↓              ↓
            算向量"多大"                 缩放到大小≈1    让模型调大小
```

**一句话**：RMSNorm = 把每个向量拉到差不多大小，再让模型自己微调。保持数值稳定，模型训练更快更好。
