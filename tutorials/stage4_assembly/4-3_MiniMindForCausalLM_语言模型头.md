# 第4阶段 第3课：MiniMindForCausalLM —— 套上 LM Head + Cross Entropy，变成真正的语言模型

> 📍 源码位置：[model_minimind.py#L427-L463](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L427-L463)

---

## 1. 🎯 学习目标

1. 从隐藏状态 `[B,T,H]` 怎么变成"每个位置下一词的概率分布 `[B,T,V]`"？LM Head 是什么？
2. **权重共享（Tied Weights）**：为什么 `embed_tokens.weight = lm_head.weight`？有什么好处？
3. `CausalLMOutputWithPast` 是什么？为什么要把 `aux_loss` 手动挂到 output 上？
4. `logits_to_keep` 参数是干什么的？推理时为什么不输出整段 logits？

---

## 2. 🍎 生活比喻：LM Head = 毕业去向预测器

前面 MiniMindModel 把学生（token）送到毕业，每个学生手上一份**512 维的档案袋**（hidden_states）。

现在要做的是：**根据档案袋，预测这个学生"下一个同桌"应该是谁？**（下一个 token 是什么？）

学校有 **6400 名候选毕业生**（vocab_size=6400）。我们要给每个候选打一个分（"这个学生当下一个同桌的合适度"）：

```
学生档案 [512维]  →  【线性层 LM Head】 →  6400 个得分
                              │
                              ▼
                    得分高 → 这个词概率大
                    得分低 → 这个词概率小
```

**权重共享 = 同一个老师既当"入学档案分配员"又当"毕业去向预测员"**

- **Embedding**：分配时，"编号 56（你好）" 的档案袋 = embedding.weight[56]
- **LM Head**：打分时，"这个学生和编号56的匹配度" = hidden · lm_head.weight[56]^T

如果这两个矩阵是**同一个矩阵**（tie weights），那就有"反义"关系：
- 被 Embedding 赋予了某向量的词，在 LM Head 里会和那个向量最匹配
- 直觉：如果"你好"的档案袋向量是 A，那么**档案袋和 A 相近的学生，大概率下一个词和"你好"的语义/上下文匹配**

这种约束极大减少了参数量（从 `2×V×H` 变成 `1×V×H`），而且几乎不损失效果，是 GPT2/LLaMA/MiniMind 都用的标准技巧。

---

## 3. 📐 数学+形状

MiniMind 默认配置：B=1, T=5, H=512, V=6400

```
Step1: 裸模型
  input_ids [1, 5]
    → MiniMindModel → hidden_states [1, 5, 512]

Step2: LM Head（线性层，H→V，bias=False）
  logits = hidden_states @ lm_head.weight.T    [1,5,512] @ [512,6400] → [1, 5, 6400]
  logits[b, t, v] = "第b条的第t个位置，预测下一个词是v的分数"

Step3（有label时）：交叉熵
  shift_logits = logits[:, :-1, :]   [1, 4, 6400]  ← 最后1位的预测没label
  shift_labels = labels[:, 1:]       [1, 4]        ← 第0位label没前置信息
  Loss = CE(shift_logits.reshape(-1, V), shift_labels.reshape(-1), ignore_index=-100)
        = 每个位置 -log(p_correct) 的平均

Step4: 返回包装好的结果（CausalLMOutputWithPast）+ aux_loss
```

### 权重共享的数学含义

如果 `Embedding.weight = LMHead.weight = W ∈ R^{V×H}`：

```
前向 Embedding：第 i 个 token 的向量 = W[i, :]      (形状 H)
后向 LM Head：对 hidden h ∈ R^H，词 v 的得分 = h · W[v, :]^T   (标量)
```

梯度也是统一的，从两边一起更新 W，约束更强。

---

## 4. 💻 源码逐行精解

```python
# L427: MiniMindForCausalLM —— 最终可训练的"Causal 语言模型"
# 继承 PreTrainedModel（HuggingFace 基类：自动有 from_pretrained/save_pretrained 等）
# 和 GenerationMixin（自动有 generate() 函数，不用自己写beam search等）
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig   # HuggingFace 自动加载 config 用的

    # L430-L435: __init__
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()  # 没传就用默认配置
        super().__init__(self.config)             # 调 HF 父类初始化

        # L433: 裸模型 MiniMindModel（上一课学的，纯 hidden states）
        self.model = MiniMindModel(self.config)

        # L434: 【LM Head】语言模型头：把最后一维 H 映射到 V（每个词一个得分）
        # bias=False：标准操作，不加分度偏移
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

        # L435: 【权重共享 Tie Weights！】核心一行！
        # Embedding.weight 的形状 [V, H]
        # LMHead.weight    的形状 [V, H]（Linear的weight是 out×in，所以恰好一样！）
        # 直接让它们指向同一个 Parameter 对象，内存和参数数量都减半！
        self.model.embed_tokens.weight = self.lm_head.weight

    # L437-L463: forward 主逻辑
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,        # 训练时才传
                past_key_values: Optional[List[Tuple]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,  # 推理优化
                **args):

        # L445-L451: 先跑裸模型，拿到 隐藏状态 / presents / aux_loss
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            past_key_values=past_key_values, use_cache=use_cache,
            **args
        )

        # L452-L453: 【推理优化】logits_to_keep
        #   生成时，我们只关心"最后一个位置的下一个词是什么"
        #   前面 T-1 个位置的 logits 完全不需要！
        #   传入 logits_to_keep = 1 → 只取最后 1 个位置算 lm_head
        #   省：V 很大（6400）时，(T-1)*H*V 的矩阵乘法直接跳过！
        slice_indices = (
            slice(-logits_to_keep, None)          # int → 取后N个
            if isinstance(logits_to_keep, int)
            else logits_to_keep                   # Tensor → 自定义索引
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        # logits 形状：
        #   训练（logits_to_keep=0 → slice(0,None) → 全部取）
        #     → [B, T, V]
        #   推理（logits_to_keep=1 → slice(-1,None) → 只最后一个）
        #     → [B, 1, V]   省显存！

        # L455: Loss 先为 None（推理模式时）
        loss = None

        # L456-L459: 有 labels 就计算交叉熵 Loss
        if labels is not None:
            # 对齐"当前位置的预测 ↔ 下一个位置的label"
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )

        # L461: 用 HuggingFace 的标准输出对象包装，方便和 HF 生态兼容
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states  # 这个字段也带上，debug用
        )

        # L462: 【重要补丁】HF 的标准 CausalLMOutput 没有 aux_loss 字段！
        #        但是我们 MoE 要 aux_loss 加进总 loss，所以手动塞进去
        #        外面取的时候直接 res.aux_loss 就能拿到
        output.aux_loss = aux_loss

        # L463: 返回包装好的 output 对象（可以 .loss / .logits / .past_key_values / .aux_loss）
        return output
```

### 💡 `CausalLMOutputWithPast` 是什么？

就是一个**命名元组/数据类**，把常用返回值打包成对象：

```python
# 相当于这样一个类（简化版）
@dataclass
class CausalLMOutputWithPast:
    loss: Optional[torch.Tensor]        # 训练时有
    logits: torch.Tensor                # 每个位置对V个词的分数
    past_key_values: Optional[list]     # KV Cache
    hidden_states: Optional             # 可选：隐藏状态
```

用 HF 统一对象的好处：`.from_pretrained()`、`.generate()`、Trainer 等工具**自动知道各字段含义**。

### 💡 为什么要手动 `output.aux_loss = aux_loss`？

因为 CausalLMOutputWithPast **官方定义里没有 aux_loss 字段**。

但 MoE 训练时我们确实需要 `total_loss = loss + aux_loss`，所以在对象上**挂一个额外属性**让外层方便拿。Python 的对象可以动态加属性，这个是合法且常用的"补丁手法"。

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(42)
config = MiniMindConfig(
    vocab_size=500, hidden_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    use_moe=False,
)
model = MiniMindForCausalLM(config)
print("🏗️  MiniMindForCausalLM 参数量：")
total = sum(p.numel() for p in model.parameters())
print(f"  总参数：{total/1e3:.1f}K")
print(f"  其中 LM Head + Embedding 实际共享：")
print(f"    lm_head.weight        形状={list(model.lm_head.weight.shape)}，参数量={model.lm_head.weight.numel()}")
print(f"    embed_tokens.weight  形状={list(model.model.embed_tokens.weight.shape)}，参数量={model.model.embed_tokens.weight.numel()}")
print(f"    两个weight是同一个对象？ {model.lm_head.weight is model.model.embed_tokens.weight}")
print(f"    → 实际只占用一份内存/参数，共享权重生效✅！")

# 1. 训练模式：有 labels，算 Loss
B, T = 2, 6
input_ids = torch.randint(10, config.vocab_size, (B, T))  # 故意不用小id防特殊token
labels = input_ids.clone()
labels[:, 0] = -100   # 模拟第0位没label（其实CE时本来就shift掉了）
labels[:, -1] = -100  # 最后一位pad（假装）
out = model(input_ids, labels=labels)
print(f"\n✅ 训练模式输出：")
print(f"    loss = {out.loss.item():.4f}")
print(f"    logits 形状 = {list(out.logits.shape)}（全部位置的V维分数）")
print(f"    aux_loss = {out.aux_loss.item()}（MoE关，0）")
print(f"    past_key_values 是 None 吗？ {out.past_key_values is None}（use_cache默认False）")

# 2. 验证 Loss 手动计算：自己算一遍
with torch.no_grad():
    logits = out.logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    manual_loss = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1), ignore_index=-100
    )
    print(f"\n🧮 手动算的Loss vs 官方Loss: 手动{manual_loss.item():.5f}，官方{out.loss.item():.5f}，"
          f"差={(manual_loss-out.loss).abs().item():.8f}（≈0✅）")

# 3. 推理模式：use_cache=True + logits_to_keep=1 优化
next_tok = torch.randint(0, config.vocab_size, (B, 1))
out_fast = model(next_tok, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
out_full = model(next_tok, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=0)  # 全取
# 两者的最后一个 logits 应该完全一致
logits_diff = (out_fast.logits[:, -1, :] - out_full.logits[:, -1, :]).abs().max().item()
print(f"\n⚡ logits_to_keep=1 优化 vs 全取：最后一位logits最大差 {logits_diff:.8f}（≈0✅，结果一样但更快！）")
print(f"    fast版logits形状：{list(out_fast.logits.shape)}，full版：{list(out_full.logits.shape)}")

# 4. 用 HF 的 .generate()！（继承 GenerationMixin，自动获得这个能力）
print("\n🤖 调用 .generate() 直接生成 10 个字：")
gen_ids = model.generate(torch.randint(0, config.vocab_size, (1, 3)),
                         max_new_tokens=10, do_sample=False)
print(f"    生成结果 IDs：{gen_ids.tolist()}")
```

---

## 6. ❓ 检查问题

**Q1**：权重共享怎么省了一半参数？如果不共享会坏吗？

> 答：
> - Embedding 权重 [V, H] = V*H 个参数（6400×512≈328万）
> - LMHead 权重 [V, H] = V*H 个参数（同样≈328万）
> - 共享后只存一份 → 省 328 万参数！
>
> 不共享也能训，就是费点参数，效果通常略好一点点但远不值得浪费一倍。GPT-2 论文结论：共享不损失效果、省大量参数，所以后来所有 Causal LM 都默认共享。

**Q2**：`ignore_index=-100` 是 PyTorch CrossEntropy 的默认值吗？代码里为什么显式写？

> 答：确实是默认值。显式写出来让读代码的人一眼明白"这里在忽略某些位置"，属于"可读性优于隐式默认"的好习惯。MiniMind 里 labels 的 padding 故意设成 -100，就是配合这个参数。

**Q3**：为什么推理时通常搭配 `use_cache=True + logits_to_keep=1`？

> 答：它们是黄金搭档：
> - `use_cache=True` → 省 Attention 里 KV 的重计算（第3-4课学的 KV Cache）
> - `logits_to_keep=1` → 省 LM Head 的计算：本来要算 [B,T,V]，现在只算 [B,1,V]，少 T-1 倍 FLOPs！
>
> 两者同时开：生成一个新 token 的计算量 = 常量，不随已生成长度线性增长（实际略有增长是KV矩阵乘法）。

---

## 7. 📝 今日总结

```
                    MiniMindForCausalLM 完整结构
                    ───────────────────────────────

input_ids [B, T]            labels [B, T]（训练时给）
      │                           │
      ▼                           │
【MiniMindModel】                 │
  → embedding → L layers → final norm  → hidden_states [B, T, H]
      │                                              │
      ▼                                              │
【权重共享：embed.weight = lm_head.weight】 ← ───────┘
      │
      ▼ 【lm_head 线性层 (H → V)】
    logits [B, T, V]   （每个位置对V个词打分）
      │
      ├──→ 训练模式：shift → CrossEntropy(labels) → loss ← 加 aux_loss → 反向训练！
      │
      └──→ 推理模式：
           · logits_to_keep=1：只最后一个位置 [B, 1, V]
           · use_cache=True：presents 保存 KV，下次直接用
           · .generate()：自动跑多步解码，输出句子 IDs
```

**一句话**：MiniMindForCausalLM = 在 MiniMindModel 外面套一个 LM Head（H 维 → V 维打分），共享 Embedding/LM Head 权重省一半参数。训练时算 CrossEntropy Loss（shift对齐 + ignore_index）配合 MoE aux_loss 加起来回传；推理时用 logits_to_keep + KV Cache 加速生成；还自带 HF 的 `.generate()` 直接解码出句子。到这里，一个**完整可训练可推理的大语言模型**就彻底组装好了！
