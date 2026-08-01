# 第6阶段第2课：get_lr 余弦退火 & SkipBatchSampler 断点跳过

---

## 1. 🎯 学习目标

学完这节课，你将能够：

1. **看懂 get_lr 的公式**：理解 `lr * (0.1 + 0.45 * (1 + cos(π·x/T)))` 每一部分在算什么
2. **画出余弦退火曲线**：知道 lr 从起点→中点→终点分别是多少，能徒手画出平滑下降的形状
3. **理解 SkipBatchSampler 的"真跳过"**：断点续训时，不是从第1个 batch 重新遍历，而是真的把前 N 个 batch"丢掉"，直接从第 N+1 个 batch 开始 yield

---

## 2. 🍎 生活比喻

### 📶 比喻一：余弦退火 lr = 跑步训练的配速策略

假设你要跑 10 圈操场（总训练步数）：

| 阶段 | 跑步策略 | 对应 lr |
|------|---------|---------|
| 第1圈（起点） | 大步快跑热身，把身体拉开 | 最高 lr = 1.0×lr，大步子找方向 |
| 第5圈（中点） | 中等速度平稳跑，既不太累也不太松 | 中等 lr = 0.55×lr，稳步下降 |
| 第10圈（终点） | 慢走做整理活动，让身体放松 | 最低 lr = 0.1×lr，小步子微调 |

**关键点**：不是"突然从快跑变走路"（那叫阶梯式下降），而是**平滑过渡**——每一步速度都和上一步差不多，就像 cos 曲线那样圆润地降下来。

### 📺 比喻二：SkipBatchSampler = 看连续剧的断点续播

你在追一部 30 集的连续剧（对应 30 条数据），每 3 集凑成一个 batch 一起看：

- Batch 0：第1、2、3集
- Batch 1：第4、5、6集
- Batch 2：第7、8、9集
- ...以此类推

**场景**：你看到第 15 集（也就是刚看完 Batch 4），突然断电了！

| 方案 | 会发生什么 | 心情 |
|------|-----------|------|
| ❌ 普通 DataLoader | 从第1集重新看一遍！前15集白看了 | 😡 崩溃 |
| ✅ SkipBatchSampler | 打开播放器直接从第16集（Batch 5）开始！前5个 batch 直接跳过不看 | 🥳 开心 |

**SkipBatchSampler 的核心智慧**：**索引列表照样从头到尾给，但前 N 个 batch 到了手里直接丢垃圾桶，不 yield 出去！** 就像你快进电视剧时，视频其实都经过了播放器，但你眼睛"跳过"不看。

---

## 3. 📐 数学原理

### 🔢 原理一：get_lr 余弦退火公式推导

我们把公式写清楚：

```
f(x) = lr × (0.1 + 0.45 × (1 + cos(π × x / T)))
```

其中：
- `x` = 当前步数 `current_step`（你现在跑到第几圈了）
- `T` = 总步数 `total_steps`（总共要跑几圈）
- `lr` = 初始最高学习率（起跑速度）

让我们代入 **3 个关键位置** 算一算（假设 lr = 1.0，方便看比例）：

#### ① 起点 x = 0（刚开始训练）

```
cos(π × 0 / T) = cos(0) = 1

f(0) = 1.0 × (0.1 + 0.45 × (1 + 1))
     = 1.0 × (0.1 + 0.45 × 2)
     = 1.0 × (0.1 + 0.9)
     = 1.0 × 1.0
     = 1.0  ← 最高 lr！
```

#### ② 中点 x = T/2（训练一半）

```
cos(π × (T/2) / T) = cos(π/2) = 0

f(T/2) = 1.0 × (0.1 + 0.45 × (1 + 0))
       = 1.0 × (0.1 + 0.45 × 1)
       = 1.0 × 0.55
       = 0.55  ← 正好是中间值！
```

#### ③ 终点 x = T（训练结束）

```
cos(π × T / T) = cos(π) = -1

f(T) = 1.0 × (0.1 + 0.45 × (1 + (-1)))
     = 1.0 × (0.1 + 0.45 × 0)
     = 1.0 × 0.1
     = 0.1  ← 最低 lr，不是 0！
```

**结论画成表格**：

| 位置 | x 的值 | cos 的值 | 最终 lr 比例 |
|------|--------|----------|-------------|
| 起点 | 0 | 1 | 1.0×lr |
| 中点 | T/2 | 0 | 0.55×lr |
| 终点 | T | -1 | 0.1×lr |

这就是**从 1.0 平滑降到 0.1** 的余弦退火！

---

### 📏 原理二：SkipBatchSampler 长度公式

`__len__` 里的公式是：

```
total_batches = (len(sampler) + batch_size - 1) // batch_size
return max(0, total_batches - skip_batches)
```

这是经典的**"上取整"公式**。让我们用具体数字算一遍证明它对。

**题目**：有 11 条数据，batch_size = 3，skip_batches = 2。

#### 第一步：算总共有多少个 batch

| 方法 | 计算过程 | 结果 |
|------|---------|------|
| 笨办法数：11条每3条一批 | [0,1,2] [3,4,5] [6,7,8] [9,10] | 4 个 batch |
| 公式算：(11 + 3 - 1) // 3 | = 13 // 3 = 4 | ✅ 也是 4 |

如果用 `11 // 3 = 3` 就错了！因为最后 2 条数据也要凑成一个 batch。所以 `(N + bs - 1) // bs` 就是**"不管剩不剩都算一批"的上取整**。

#### 第二步：减去跳过的 batch 数

```
返回长度 = max(0, 4 - 2) = 2
```

意思是：跳过前 2 个 batch 后，只剩 **2 个 batch** 会真正 yield 出来（Batch 2 和 Batch 3）。

---

## 4. 💻 源码逐行精解

### 🧮 源码一：get_lr 函数（trainer_utils.py L40-L42）

```python
def get_lr(current_step, total_steps, lr):          # L40
    return lr*(0.1 + 0.45*(1 + math.cos(math.pi * current_step / total_steps)))  # L41
                                                          # L42（空行）
```

**逐行拆解**：

| 代码部分 | 对应公式的角色 | 人话解释 |
|---------|--------------|---------|
| `current_step` | 公式里的 x | 现在训练到第几步了 |
| `total_steps` | 公式里的 T | 总共要训练多少步 |
| `lr` | 公式前面乘的 lr | 初始最高学习率 |
| `math.pi * current_step / total_steps` | π·x/T | 把步数"压缩"到 0 到 π 的范围里喂给 cos |
| `math.cos(...)` | cos(π·x/T) | 余弦函数，从 1 平滑降到 -1 |
| `1 + math.cos(...)` | 1 + cos(...) | 把 [-1, 1] 平移到 [0, 2] 的范围 |
| `0.45 * (...)` | 0.45 × (...) | 把 [0, 2] 缩放到 [0, 0.9] 的范围 |
| `0.1 + 0.45*(...)` | 0.1 + ... | 加上保底 0.1，最终范围变成 [0.1, 1.0] |
| `lr * (...)` | 最前面乘 lr | 按比例放大到你设置的真实 lr 值 |

**关键问题**：为什么 0.1 + 0.45 = 0.55，加起来不是 1？

答案藏在 `0.45 * (1 + cos(...))` 里：当 cos=1 时，括号里是 **2**，所以 0.45×2 = 0.9！再加上 0.1 正好是 **1.0**。

也就是说：`0.1（保底） + 0.9（cos带来的动态部分） = 1.0（最高）`。最低时 cos=-1，动态部分=0，只剩保底的 0.1，所以 **永远不会降到 0**。

---

### 🏗️ 源码二：SkipBatchSampler 类（trainer_utils.py L146-L169）

```python
class SkipBatchSampler(Sampler):                        # L146
    def __init__(self, sampler, batch_size, skip_batches=0):  # L147
        self.sampler = sampler                          # L148
        self.batch_size = batch_size                    # L149
        self.skip_batches = skip_batches                # L150
                                                        # L151
    def __iter__(self):                                 # L152
        batch = []                                      # L153
        skipped = 0                                     # L154
        for idx in self.sampler:                        # L155
            batch.append(idx)                           # L156
            if len(batch) == self.batch_size:           # L157
                if skipped < self.skip_batches:         # L158
                    skipped += 1                        # L159
                    batch = []                          # L160
                    continue                            # L161
                yield batch                             # L162
                batch = []                              # L163
        if len(batch) > 0 and skipped >= self.skip_batches:  # L164
            yield batch                                 # L165
                                                        # L166
    def __len__(self):                                  # L167
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size  # L168
        return max(0, total_batches - self.skip_batches)      # L169
```

---

#### 📦 `__init__` 初始化（L147-L150）

| 行号 | 代码 | 作用 |
|------|------|------|
| L148 | `self.sampler = sampler` | 保存原始的索引生成器（比如 `range(11)` 就是 0~10 的索引） |
| L149 | `self.batch_size = batch_size` | 保存每个 batch 多大（比如 3 条一批） |
| L150 | `self.skip_batches = skip_batches` | 保存要跳过几个 batch（比如 2，就是前两批丢掉） |

**人话**：就像拿到了"全集播放列表 + 每几集一批 + 要快进到第几批"。

---

#### 🔄 `__iter__` 迭代核心（L152-L165）—— 最关键的部分！

让我们用 **sampler=range(11), batch_size=3, skip_batches=2** 的例子，一步一步模拟：

| 行号 | 代码 | 此时发生了什么（跟着例子走） |
|------|------|---------------------------|
| L153 | `batch = []` | 准备一个空篮子装 batch |
| L154 | `skipped = 0` | 跳过计数器，记已经丢了几个 batch |
| L155 | `for idx in self.sampler` | 开始逐个拿索引：0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| L156 | `batch.append(idx)` | 把索引丢进篮子。idx=0→batch=[0], idx=1→[0,1], idx=2→[0,1,2] |
| L157 | `if len(batch) == 3` | 篮子满了！[0,1,2] 正好 3 个 |
| L158 | `if skipped(0) < skip_batches(2)` | 还没跳过够！0 < 2 → True |
| L159 | `skipped += 1` | skipped 变成 1，记下来丢了1批 |
| L160 | `batch = []` | 篮子直接倒空！[0,1,2] 丢垃圾桶了 |
| L161 | `continue` | 不 yield，直接去下一轮循环 |
| ... 继续 ... | idx=3,4,5 进来 | batch 又满成 [3,4,5] |
| L158 判断 | skipped=1 < 2 | 还是不够！继续丢 |
| L159 | skipped=2 | 第2批也丢了 |
| L160 | batch 清空 | [3,4,5] 也丢了 |
| ... 继续 ... | idx=6,7,8 进来 | batch=[6,7,8] 满了 |
| L158 判断 | skipped=2 < 2？NO！ | 跳过够了！终于不用丢了 |
| L162 | `yield batch` | ✅ 把 [6,7,8] 交出去！这是第1个真正输出的 batch |
| L163 | `batch = []` | 清空篮子继续 |
| ... 继续 ... | idx=9,10 进来 | batch=[9,10]，只有2个不满3 |
| L155循环结束 | for 循环走完了 | |
| L164 | `if len(batch)>0 and skipped>=2` | batch 里还有 [9,10]，而且跳过够了 → True |
| L165 | `yield batch` | ✅ 把最后不满一批的 [9,10] 也交出去！ |

**最终 yield 出来的就是**：`[6,7,8]` 和 `[9,10]`，正好少了前 2 个 batch！

---

#### 📏 `__len__` 长度计算（L167-L169）

| 行号 | 代码 | 解释 |
|------|------|------|
| L168 | `(len(sampler) + bs - 1) // bs` | 上取整算总 batch 数。11条bs=3 → (11+3-1)//3 = 4批 |
| L169 | `max(0, total - skip_batches)` | 减去要跳过的。4-2=2，用 max 防止负数（如果跳过比总数还多就返回0） |

---

## 5. 🔧 动手实验

### 🔬 实验A：手写 get_lr 并画余弦退火曲线

```python
import math
import matplotlib.pyplot as plt

def get_lr(current_step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))

# 设置参数：总步数1000，初始lr=0.001
total_steps = 1000
base_lr = 0.001

# 算出每一步的 lr
steps = list(range(total_steps + 1))
lrs = [get_lr(s, total_steps, base_lr) for s in steps]

# 画曲线
plt.figure(figsize=(10, 6))
plt.plot(steps, lrs, 'b-', linewidth=2, label='Cosine Annealing LR')

# 标注3个关键点
key_points = [
    (0, '起点'),
    (total_steps // 2, '中点'),
    (total_steps, '终点')
]
for s, label in key_points:
    val = get_lr(s, total_steps, base_lr)
    plt.scatter([s], [val], color='red', s=100, zorder=5)
    plt.annotate(f'{label}: {val:.6f}', xy=(s, val),
                 xytext=(s + 50, val + 0.00005), fontsize=12, color='red')

plt.xlabel('Step（训练步数）', fontsize=14)
plt.ylabel('Learning Rate（学习率）', fontsize=14)
plt.title('余弦退火学习率曲线 Cosine Annealing', fontsize=16)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()
```

**运行后你会看到**：一条从 0.001 平滑下降到 0.0001 的蓝色曲线，3 个红点分别标注了起点、中点、终点的值，和我们数学原理里算的完全一致！

---

### 🔬 实验B：验证 SkipBatchSampler 真的跳过了前 N 个 batch

```python
from torch.utils.data import Sampler

class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)

# ========== 测试 ==========
sampler = list(range(11))   # 11条数据索引：0~10
bs = 3
skip_batches = 2

# --- 普通分 batch（不跳过）---
normal_batches = []
tmp = []
for i in sampler:
    tmp.append(i)
    if len(tmp) == bs:
        normal_batches.append(tmp.copy())
        tmp = []
if tmp:
    normal_batches.append(tmp)
print("普通分batch（不跳过）：", normal_batches)
# 输出：[[0,1,2], [3,4,5], [6,7,8], [9,10]]  共4个batch

# --- 用 SkipBatchSampler，跳过前2个 ---
skip_sampler = SkipBatchSampler(sampler, bs, skip_batches)
skip_batches_result = list(skip_sampler)
print("SkipBatchSampler（跳过前2）：", skip_batches_result)
# 输出：[[6,7,8], [9,10]]  只剩后2个batch！

# --- 断言验证 ---
assert len(normal_batches) == 4, f"普通应该是4批，实际是{len(normal_batches)}"
assert len(skip_batches_result) == 2, f"跳过2后应该剩2批，实际是{len(skip_batches_result)}"
assert len(skip_sampler) == 2, f"__len__应该返回2，实际返回{len(skip_sampler)}"
# 前2个 batch（[0,1,2]和[3,4,5]）必须不在结果里
assert [0,1,2] not in skip_batches_result, "Batch0应该被跳过！"
assert [3,4,5] not in skip_batches_result, "Batch1应该被跳过！"
# 后2个 batch 必须在
assert [6,7,8] in skip_batches_result, "Batch2应该在结果里！"
assert [9,10] in skip_batches_result, "Batch3应该在结果里！"
print("✅ 所有断言通过！SkipBatchSampler 真的跳过了前 2 个 batch！")
```

**运行结果**：所有断言全部通过 ✅，证明前 2 个 batch（索引 0-2 和 3-5）确实被"丢掉"了，没有 yield 出来。

---

## 6. ❓ 检查问题（附答案）

### Q1：为什么 cos(π·x/T) 不用 sin？改成 sin 曲线长什么样？训练会有问题吗？

**答案**：

我们画一下对比就明白了：
- `cos(0) = 1`，`cos(π) = -1` → cos 从 **1 平滑降到 -1**（正是我们想要的：高→低）
- `sin(0) = 0`，`sin(π) = 0` → sin 从 **0 升到 1 又降回 0**（形状像小山）

如果把公式改成用 sin：

```
起点 x=0：  sin(0)=0   → lr = lr*(0.1 + 0.45*(1+0)) = 0.55×lr  ← 从中间开始！
中点 x=T/2：sin(π/2)=1 → lr = lr*(0.1 + 0.45*(1+1)) = 1.0×lr   ← 中间才最高！
终点 x=T：  sin(π)=0   → lr = lr*(0.1 + 0.45*(1+0)) = 0.55×lr  ← 又回到中间！
```

**问题大了**：训练初期 lr 不够高（只有 0.55 倍），模型"热身不充分"；训练末期 lr 又升上去了（又变成 0.55 倍），参数会被"抖乱"，模型收敛效果会很差！

所以 cos 才是退火的正确选择——**单调下降**（高→低）。

---

### Q2：get_lr 最低降到 0.1×lr，为什么不直接降到 0？

**答案**：

想象你在走下坡路找最低点（loss 最低的地方）：

| 情况 | 会发生什么 |
|------|-----------|
| lr 降到 0 | 你完全停下脚步，站在原地不动。如果刚好站在一个小土坡（local minimum 局部极小值）上，就再也走不出来了，永远到不了真正的山谷（global minimum 全局最小值） |
| lr 保留 0.1 的最小值 | 你还在以很小的步幅慢慢挪动，即使站在小土坡上，也有机会慢慢"蹭"出去，继续找到更好的位置 |

这个 0.1 的保底也叫 **"地板学习率"（floor lr）**，防止模型进入完全不动的 **flat 区域**（平坦区）卡住。

**类比**：就像你整理活动也不能完全站着不动，要慢慢走两步让血液循环一样。

---

### Q3：断点续训时 skip=50，普通 DataLoader 为什么不能直接跳过？要配合 SkipBatchSampler 才能跳过？

**答案**：

因为 **DataLoader 只认 batch，不知道你训练到哪了**！

普通 DataLoader 的工作流程是这样的：
1. 拿到 sampler（索引列表）
2. 每次从 sampler 里拿 batch_size 个索引组成一个 batch
3. 一个接一个 yield 出去
4. **完全没有"跳过前 N 个"的能力**

断点续训的场景是：你已经训练了 50 个 batch，模型参数、优化器状态都保存了。下次打开继续训练时：
- ❌ **如果直接用普通 DataLoader**：它会从 Batch 0 开始，把你已经训过的前 50 个 batch **再喂一遍**。这会导致：相同的数据重复训练、step 计数对不上、浪费时间！
- ✅ **用 SkipBatchSampler 包一层**：它在 DataLoader 和 sampler 之间当"过滤器"——索引还是照常给，但前 50 个 batch 刚组装好就被它丢进垃圾桶，DataLoader 拿到的第一个 batch 就是第 51 个！

**一句话**：DataLoader 只会"从头开始发牌"，SkipBatchSampler 是"发牌员旁边的监工，前50张牌发到手里直接扔了，从第51张才开始给你。"

---

### Q4：__len__ 为什么用 `(len + bs - 1) // bs` 不是 `len // bs`？

**答案**：

因为最后**不满一批的尾巴也要算一个 batch**！

我们再用 11 条数据、bs=3 的例子：

| 公式 | 计算 | 结果 | 尾巴 [9,10] 算进去了吗？ |
|------|------|------|----------------------|
| `11 // 3` | = 3 | ❌ 3 | 没算！最后2条被丢了 |
| `(11 + 3 - 1) // 3 = 13 // 3` | = 4 | ✅ 4 | 算进去了！ |

再试一个刚好整除的：9 条数据、bs=3：
- `9 // 3 = 3`
- `(9 + 3 - 1) // 3 = 11 // 3 = 3`
→ **结果一样**！

**结论**：`(N + bs - 1) // bs` 是**万能的上取整公式**，不管能不能整除都对：
- 整除时：和 `N // bs` 一样
- 有余数时：比 `N // bs` 多 1（把尾巴也算上）

这就是 Python 里不用 `math.ceil` 也能实现向上取整的小技巧！

---

## 7. 📝 今日总结

### 📐 公式速记（get_lr 余弦退火）

```
lr(x) = lr × (0.1 + 0.45 × (1 + cos(πx/T)))
```

| 位置 | x | 结果 |
|------|---|------|
| 起点 | 0 | **1.0×lr**（最高，大步找方向） |
| 中点 | T/2 | **0.55×lr**（中间，稳步下降） |
| 终点 | T | **0.1×lr**（最低，小步微调，保底不降0） |

### 🗑️ SkipBatchSampler 核心逻辑一句话

> **Sampler 照常从头到尾遍历，前 N 个 batch 组装好就丢（清空不 yield），从第 N+1 个 batch 才真正交出去。**

就像看连续剧从第 16 集开始：**播放器还是经过了前 15 集的播放流程，但你直接快进跳过，眼睛只看第 16 集以后的内容！**
