# 第4阶段 第2课：MiniMindModel —— 叠 8 层 Block + Embedding + 最后的 Norm

> 📍 源码位置：[model_minimind.py#L376-L424](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L376-L424)

---

## 1. 🎯 学习目标

1. 从"数字 token IDs → 最终隐藏状态"的完整数据流有几步？每步形状怎么变？
2. `nn.Embedding` 是做什么的？为什么它和最后的 `lm_head` 要**权重共享（tie weights）**？
3. 为什么 8 层 Block 之后还要来一个 `final RMSNorm`？它归一化的是什么？
4. 所有 MoE 层的 `aux_loss` 怎么汇总成一个标量返回给外层？

---

## 2. 🍎 生活比喻：MiniMindModel = 一座 8 层的学校

```
学生入学（输入 input_ids = [1, 56, 892, ...] 数字编号）
    ↓
【1】 门口登记处（Embedding 层）
     每个学生（token ID）拿出学生证 → 领到一份"初始知识档案袋"（hidden vector of size H=512）
     编号1（<|im_start|>）的档案袋 ≠ 编号56（你好）的档案袋，内容不一样
    ↓ 形状变化：[B, T] → [B, T, H=512]

【2】 走廊排队登记（Dropout）
     随机让几个学生今天不来（防止死记硬背某个特定学生）
    ↓ 形状不变：[B, T, 512]

【3~10】 1楼~8楼，每层都是一个 MiniMindBlock（上一课学的）
     学生带着档案袋，一层层上课、写作业、知识越来越丰富
     每一层都：RMSNorm→上课→加回忆 → RMSNorm→写作业→加回忆
    ↓ 形状 8 层都不变：[B, T, 512]

【11】 毕业前的统一体检（Final RMSNorm）
     所有学生毕业前统一"体检一遍"，让各项指标回到"稳定范围"
     （最后一层的残差加完后数值可能飘，再拉回来一次）
    ↓ 形状不变：[B, T, 512]

【最终】毕业，拿着完善后的档案袋离开（hidden_states 输出）
     同时顺手把每层楼的"今天的学生卡"（present KV）交给门口保安
     如果明天有新学生来（生成下一个token），不用重查老档案
    ↓
输出 (hidden_states, presents, aux_loss)
```

### 补充：RoPE 位置编码的预计算

在学校"开学建楼"时（初始化），就把**每个位置的旋转因子（cos/sin）**提前算好贴在每层楼门口：

- 第 1 号位的旋转角度（θ₁, θ₂, ...）
- 第 2 号位的旋转角度（2θ₁, 2θ₂, ...）
- ...
- 第 32768 号位（MiniMind 的 max_position_embeddings）

这样上课（forward）时，每层直接拿这层的位置贴过去就行，不用每次重算三角函数。

这些 cos/sin 用 `register_buffer` 存起来：它们是"常量"，不是要训练的参数，但要跟着模型走（加载权重、移动GPU、保存时都要带上），而且 `persistent=False` 表示保存权重时**不写入 state_dict**——因为推理时能重新算，省文件体积。

---

## 3. 📐 形状追踪（完整的一条龙）

默认配置：B=2, T=5, vocab_size=6400, H=512, L=8 layers

```
步骤                        输出形状                     备注
─────────────────────────────────────────────────────────────────────
0. input_ids            → [B, T] = [2, 5]               纯数字的token编号
1. embed_tokens         → [B, T, H] = [2, 5, 512]       查 Embedding 表
2. dropout              → [2, 5, 512]                   随机丢一点（训练时）
3. layers[0]            → [2, 5, 512], KV[0]            Block0
4. layers[1]            → [2, 5, 512], KV[1]            Block1
5. ...共8层...          → 形状不变                       每层输入输出都 [2,5,512]
6. layers[7]            → [2, 5, 512], KV[7]            Block8
7. 收集所有 presents    → List[8 × (K,V)]               推理Cache
8. final norm           → [2, 5, 512]                   最后拉回稳定尺度
9. 汇总 aux_loss        → 标量(0 or Σ各MoE层)            MoE时才>0
─────────────────────────────────────────────────────────────────────
返回 (hidden_states: [B,T,H], presents: List[8×(K,V)], aux_loss: scalar)
```

接下来 `MiniMindForCausalLM`（下一课学）会把 `[B,T,H]` 的 hidden_states 通过一个线性层（LM Head）映射到 `[B, T, vocab_size]` 的"每个词的得分"。

---

## 4. 💻 源码逐行精解

```python
# L376: MiniMindModel —— 裸模型（没有 LM Head，没有 Loss，纯隐藏状态）
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config

        # L380: 保存常用的超参，forward里用
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers

        # L381: 【核心】Embedding 层：vocab_size 个可学习向量，每个 H 维
        #         每个 token ID 对应一个向量；相似的词应该学到相近的向量
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # L382: Embedding 后 dropout
        self.dropout = nn.Dropout(config.dropout)

        # L383: 【核心】堆叠 L 层 Transformer Block！这里是 MiniMind 的"深度"
        self.layers = nn.ModuleList([
            MiniMindBlock(l, config) for l in range(self.num_hidden_layers)  # 0..L-1
        ])

        # L384: 【核心】Final RMSNorm：8层跑完再做一次归一化！
        # 为什么要这层？因为最后一个 Block 末尾是 "残差加法"，
        # 数值可能飘得有点大，最后再拉回稳定范围再给 LM Head 用
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # L386-L390: 预计算 RoPE 的 cos/sin（开学就把各位置旋转因子算好）
        # dim 是 per-head 的维度！不是 hidden_size，因为 RoPE 是按头做的
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.hidden_size // config.num_attention_heads,  # 每个头的维度
            end=config.max_position_embeddings,     # 最多支持多长（默认32768）
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling        # YaRN 外推配置
        )
        # register_buffer: 不是 Parameter（不用训练），但属于模型的一部分
        # persistent=False: 保存state_dict时不写进去，节省权重文件体积
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    # L392-L424: forward 主逻辑
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,   # [B, T] 数字
                attention_mask: Optional[torch.Tensor] = None,  # [B, T] padding mask
                past_key_values: Optional[List[Tuple]] = None,  # 8层的旧KV
                use_cache: bool = False,                        # 要不要返回新KV
                **kwargs):

        # L398: 形状拆解
        batch_size, seq_length = input_ids.shape

        # L399: 兼容性处理：如果传的是 HuggingFace DynamicCache 类对象，置空
        if hasattr(past_key_values, 'layers'): past_key_values = None

        # L400: 如果没传 past_key_values，就造 L 个 None 占位
        past_key_values = past_key_values or [None] * len(self.layers)

        # L401: 【KV Cache 关键】算 start_pos！
        #   没有cache → start_pos=0，RoPE从位置0开始取
        #   有cache → 第0层的 K shape=[B, old_len, kv_heads, d]，取 shape[1]=old_len
        #             → start_pos=old_len，RoPE从old_len开始取（上一课学过！）
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        # L403: Embedding + Dropout
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        # L405-L408: 根据 start_pos + 当前seq_length 切片取 RoPE cos/sin
        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_length],
            self.freqs_sin[start_pos : start_pos + seq_length]
        )

        # L410-L419: 【核心循环】遍历每一层 Block
        presents = []  # 收集每层的新 KV（如果 use_cache=True）
        for layer_idx, (layer, past_key_value) in enumerate(
            zip(self.layers, past_key_values)
        ):
            hidden_states, present = layer(
                hidden_states, position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)   # 每层 present = None 或 (K, V)

        # L421: Final Norm！8层跑完再归一化一次
        hidden_states = self.norm(hidden_states)

        # L423: 汇总所有 MoE 层的 aux_loss
        # 遍历每层，如果 mlp 是 MOEFeedForward 类型，就把它的 aux_loss 加起来
        aux_loss = sum(
            [l.mlp.aux_loss for l in self.layers
             if isinstance(l.mlp, MOEFeedForward)],
            hidden_states.new_zeros(1).squeeze()  # 如果没MoE，兜底是0
        )

        # L424: 返回三样东西
        #   hidden_states: [B, T, H] 最终的每个 token 的深度表示
        #   presents:      List[L × Tuple(K, V)] 每层的缓存
        #   aux_loss:      scalar  MoE 的总辅助损失
        return hidden_states, presents, aux_loss
```

### 💡 小细节：为什么 `embed_tokens` 不做 RMSNorm？

因为 Embedding 的权重本身就是**可训练的**，模型会自己把初始化的向量学到"合适的尺度"。Norm 的目的是防止**深度网络的数值在堆叠中越飘越大**，第一个子层之前还没堆叠，不需要 Norm。

---

## 5. 🔧 动手实验

```python
import torch
from model.model_minimind import MiniMindConfig, MiniMindModel

torch.manual_seed(42)
config = MiniMindConfig(
    vocab_size=500, hidden_size=64, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    use_moe=False,
)
model = MiniMindModel(config)
print("🏗️  MiniMindModel 包含的顶层模块：")
total = 0
for name, mod in model.named_children():
    n_params = sum(p.numel() for p in mod.parameters())
    total += n_params
    if name == "layers":
        print(f"  layers (共{len(mod)}个Block): 每个≈{sum(p.numel() for p in mod[0].parameters())} params")
    else:
        print(f"  {name:>15}: {n_params:>6} params, type={type(mod).__name__}")
print(f"  总参数量 ≈ {total/1e3:.1f}K")

# 1. 完整 forward 一次
B, T = 2, 5
input_ids = torch.randint(0, config.vocab_size, (B, T))
hidden_states, presents, aux_loss = model(input_ids, use_cache=True)
print(f"\n✅ 输出：hidden_states {list(hidden_states.shape)}")
print(f"        presents 长度 = {len(presents)}（等于层数）")
print(f"        presents[0] 是 (K,V)，K形状 = {list(presents[0][0].shape)}")
print(f"        aux_loss = {aux_loss.item()}（没开MoE，应为0）")

# 2. KV Cache 的使用：生成下一个字只输入1个新token
next_input = torch.randint(0, config.vocab_size, (B, 1))  # 新token: [B, 1]
hidden2, presents2, _ = model(
    next_input,
    past_key_values=presents,  # ← 传入之前的缓存！
    use_cache=True
)
print(f"\n🔍 使用Cache后，新输入只有 [B,1]：")
print(f"    新 hidden 形状：{list(hidden2.shape)}（正确，只有1个位置！）")
print(f"    presents2[0] K形状：{list(presents2[0][0].shape)}（KV长度：旧{5}+新{1}=6！）")

# 3. 验证 Embedding 和 每层 输出形状确实一致
print("\n📊 逐层形状追踪：")
with torch.no_grad():
    inp = model.dropout(model.embed_tokens(input_ids))
    cos = model.freqs_cos[:T]; sin = model.freqs_sin[:T]
    print(f"  Embedding 后：{list(inp.shape)}")
    for li, layer in enumerate(model.layers):
        inp, _ = layer(inp, (cos, sin))
        print(f"  Layer {li} 后 ：{list(inp.shape)}（形状没变！）")
    inp = model.norm(inp)
    print(f"  Final Norm 后：{list(inp.shape)}")
    assert list(inp.shape) == list(hidden_states.shape), "哦？哪里不对？"
    print("  → 和完整forward的 hidden_states 形状一致 ✅")
```

---

## 6. ❓ 检查问题

**Q1**：`register_buffer("freqs_cos", ..., persistent=False)` 里的 `persistent=False` 是什么意思？为什么 cos/sin 不存进权重文件？

> 答：`persistent=False` 表示 `model.state_dict()` 里**不包含这个 buffer**，所以保存权重文件时不会写进去。
>
> 原因：cos/sin 是确定性计算出来的，只要 config 里的 dim、max_position_embeddings、rope_theta 没变，随时能重新算出完全一样的结果。存进文件纯浪费磁盘空间。加载时初始化 __init__ 会再算一遍，和原来一致。

**Q2**：如果去掉 Final `self.norm(hidden_states)` 会怎样？

> 答：8层残差加法叠加后，数值可能会越来越大（类似方差累计）。直接送给 LM Head 的话，logits 可能非常大/非常小，softmax 后要么过尖要么过平，训练不稳。Final Norm 把数值再拉回均值0附近、方差1附近，给 LM Head 一个稳定输入。

**Q3**：`past_key_values` 是一个长度 L 的列表，每层对应一个 (K, V)。为什么不直接做成一个大 tensor？

> 答：每层的 K/V 是**各自层的 Attention 模块内部产生的**（各自有 k_proj/v_proj 权重），结构上是独立的。做成 list 方便逐层传：第 i 层 Block 的输入就是 past[i]，输出就 append 到 presents[i]。代码清晰。

---

## 7. 📝 今日总结

```
MiniMindModel 完整数据流（8层、H=512、vocab=6400）：

input_ids [B, T]
      │
      ▼ 【embed_tokens】 Embedding 查字典：每个ID→512维向量
hidden_states [B, T, 512]
      │
      ▼ 【dropout】
      │
      │  ┌────────────────────────────────────────────────────────┐
      │  │ 预计算 RoPE：freqs_cos / freqs_sin [max_positions, 64] │
      │  │ 保存在 register_buffer，不训练，不存权重文件            │
      │  └─────────────────────┬──────────────────────────────────┘
      │                        │ 切片 cos/sin[start_pos : start+T]
      ├────────────────────────┘
      ▼ 【layers[0]】 Block0: Norm→Attn→Res → Norm→FFN→Res
      ▼ 【layers[1]】 Block1: 同上
      ▼  ... (共8层，形状一直 [B,T,512]！)
      ▼ 【layers[7]】 Block8: 同上
      │
      ▼ 【norm】 Final RMSNorm 最后拉回稳定尺度
hidden_states [B, T, 512]
      │
      ├──→ presents: List[8 × Tuple(K, V)]  ← 推理KV Cache用
      └──→ aux_loss: MoE 各层辅助损失总和    ← 训练时加进总 loss
```

**一句话**：MiniMindModel = Embedding + Dropout + 8层 MiniMindBlock + Final RMSNorm。把数字 token IDs 变成"深度加工过的每个词向量"，同时管好了 RoPE 位置编码的切片、每层 KV Cache 的流转、MoE aux_loss 的汇总。形状从头到尾稳定在 `[B, T, H]`，完美接上下一课的 LM Head！
