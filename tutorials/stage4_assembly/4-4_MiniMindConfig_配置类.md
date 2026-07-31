# 第4阶段 第4课：MiniMindConfig —— 所有超参数都在这里

> 📍 源码位置：[model_minimind.py#L8-L78](file:///Users/dongxg/SourceCode/minimind/model/model_minimind.py#L8-L78)

---

## 1. 🎯 学习目标

1. `PretrainedConfig` 是什么？为什么不直接用一个 `dict` 传参数？
2. MiniMindConfig 里的每个参数什么意思？调大/调小分别有什么影响？
3. 如何根据"显存大小"倒推出能跑多大的模型？给你一张 24G/4090 显卡该怎么配置？
4. MoE 相关的 8 个参数（use_moe、n_routed_experts、...）分别控制什么？

---

## 2. 🍎 生活比喻：Config = 建筑设计图

```
┌─────────────────────────────────────────────┐
│  建筑设计图 (PretrainedConfig)                │
│  🏢 楼总高: num_hidden_layers=8 层           │
│  🚪 楼宽: hidden_size=512（走廊宽度）        │
│  🧑‍💼 每层办公室数: num_attention_heads=8 个   │
│  🧑 每个办公室人数: head_dim=512/8=64        │
│  👥 总登记人数: vocab_size=6400 人           │
│  🏗️ 电梯最大停靠层数: max_position_embeddings=32768 │
│  🔬 特殊楼层配置(实验性): use_moe=False      │
│    └ 如果开MoE: 每层专家数、每个token去几个专家 … │
└─────────────────────────────────────────────┘
```

盖楼（初始化模型）前一定要先把设计图画好：
- 走廊太窄（hidden_size 小）→ 人挤人，信息装不下，模型不够聪明
- 楼层太高（layers 太多）→ 工期长（训练慢），钢筋水泥贵（显存大）
- 办公室数和每层人数要配合：8 办公室 × 64 人 = 512，正好是走廊宽度

`PretrainedConfig` 是 HuggingFace 提供的"标准化设计图底座"，自带：
- `save_pretrained('path')` → 存成 json
- `from_pretrained('path')` → 读 json 生成配置
- 和 `AutoConfig.from_pretrained('MiniMind2-Small')` 自动识别模型类型
- 所有大模型（BERT/GPT/LLaMA/Qwen...）都用同一套 Config 规范，社区生态互通

---

## 3. 📐 参数全景图 + 影响速查

| 参数 | 默认值 | 含义 | 增大的后果 | 减小的后果 |
|------|--------|------|----------|----------|
| **通用类** | | | | |
| `hidden_size` | 512 | 隐藏层宽度/走廊宽度 H | ✅ 更强更聪明；❌ 参数×4、显存×4 | 小模型，跑得动 |
| `num_hidden_layers` | 8 | 堆叠层数 L | ✅ 更深推理更强；❌ 训练时间×L、梯度传播难 | 更快更浅 |
| `num_attention_heads` | 8 | Q 头数 | ✅ 多角度看信息；❌ 注意力计算略增 | 头少但每头大 |
| `num_key_value_heads` | 2 | KV 头数（GQA） | 接近 MHA，KV 显存涨；默认2 = 4:1 GQA | 1=MQA更省但略掉效果 |
| `vocab_size` | 6400 | 词表大小 V | ✅ 一句话更少tokens；❌ Embedding/LMHead参数涨 | 词表小 → 一句话token更多 |
| `max_position_embeddings` | 32768 | 最大上下文长度（T_max） | ✅ 能读长文；❌ KV Cache显存线性涨 | 短上下文省显存 |
| `intermediate_size` | None | FFN中间宽度（None则=8/3H对齐64） | FFN装知识更多；参数涨 | 省参数 |
| **归一化/激活** | | | | |
| `rms_norm_eps` | 1e-5 | RMSNorm防止÷0的小数 | —— | ——（一般不改） |
| `hidden_act` | 'silu' | FFN激活函数（silu=SwiGLU） | —— | 改成relu会掉点 |
| `dropout` | 0.0 | dropout比例 | 防过拟合（一般数据≥10M才用） | 默认0适合小模型大数据 |
| **RoPE 位置编码** | | | | |
| `rope_theta` | 1e6 | RoPE基础频率θ | 越大→长外推稍好（Llama3改到50万） | 越小→衰减快 |
| `inference_rope_scaling` | False | 开不开 YaRN 外推 | 开了T从2048推到32768 | 默认不用 |
| **Flash Attn** | | | | |
| `flash_attn` | True | 开不开Flash Attention | 2-4倍速、省显存；需PyTorch≥2+CUDA | 关了慢但能跑 |
| **MoE 专家类（use_moe=False时全部无效）** | | | | |
| `use_moe` | False | 开不开MoE | 总参数量×N_experts | Dense FFN |
| `num_experts_per_tok` | 2 | 每个token激活的专家数（topK） | 激活更多专家≈更准；FLOPs涨 | 1更省 |
| `n_routed_experts` | 4 | 路由专家总个数 | 总参数量大；知识分仓更细 | 4默认 |
| `n_shared_experts` | 1 | 共享专家数（永远激活） | 兜底更稳；FLOPs略涨 | 0纯路由 |
| `scoring_func` | 'softmax' | 专家打分函数 | —— | —— |
| `aux_loss_alpha` | 0.01 | 负载均衡损失系数 | 更均衡；主loss权重相对降 | 太小编排不均 |
| `seq_aux` | True | 序列级还是token级aux | 序列级更稳 | token级略粗糙 |
| `norm_topk_prob` | True | topK权重再归一化 | 权重和=1更稳 | 否则是softmax原值 |

---

## 4. 💻 源码逐行精解

```python
# L5: 引入 HuggingFace 的 PretrainedConfig 基类
from transformers import PretrainedConfig

# L8-L78: MiniMindConfig 类（模型设计图）
class MiniMindConfig(PretrainedConfig):
    # L9: model_type = 模型名。HF 的 AutoConfig 靠这个来识别模型类型
    # 保存到 config.json 里是 "model_type": "minimind"，下次加载时自动找这个类
    model_type = "minimind"

    # L11-L40: __init__，所有超参数在这里定义并赋默认值
    def __init__(
            self,
            dropout: float = 0.0,
            bos_token_id: int = 1,     # Beginning of Sequence = <|im_start|>
            eos_token_id: int = 2,     # End of Sequence = <|im_end|>
            hidden_act: str = 'silu',  # FFN激活
            hidden_size: int = 512,    # 走廊宽度
            intermediate_size: int = None,  # FFN中间宽（None→自动算）
            max_position_embeddings: int = 32768,  # 最大32K上下文
            num_attention_heads: int = 8,          # 8个Q头
            num_hidden_layers: int = 8,            # 8层楼
            num_key_value_heads: int = 2,          # 2个KV头 → GQA 4:1
            vocab_size: int = 6400,                # 词表6400
            rms_norm_eps: float = 1e-05,           # Norm的ε
            rope_theta: int = 1000000.0,           # RoPE θ=1e6
            inference_rope_scaling: bool = False,  # 推理外推开关
            flash_attn: bool = True,               # FlashAttention开
            # L28-L39: MoE 专属参数（注释写了"use_moe=False时这些无效"）
            use_moe: bool = False,                 # 默认不开MoE
            num_experts_per_tok: int = 2,          # 每token激活2专家
            n_routed_experts: int = 4,             # 4个路由专家
            n_shared_experts: int = 1,             # 1个共享专家
            scoring_func: str = 'softmax',         # 专家打分用softmax
            aux_loss_alpha: float = 0.01,          # aux损失系数
            seq_aux: bool = True,                  # 序列级aux
            norm_topk_prob: bool = True,           # top-k归一化权重
            **kwargs,                              # 父类可能的额外参数（trust_remote_code等）
    ):
        # L42: 先调父类 PretrainedConfig.__init__，把 **kwargs 传进去
        super().__init__(**kwargs)

        # L43-L66: 把参数存到 self 上，forward 里用 self.config.xxx 访问
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling

        # L58-L65: 如果开了推理外推（YaRN），就生成一个 roe_scaling 字典
        # 传给 precompute_freqs_cis 用的（YaRN 公式的超参）
        #   factor=16 → 上下文放大 16 倍（2048 × 16 = 32768）
        #   beta_fast/slow = 频率调整的快慢边界
        #   attention_factor = 注意力分数整体再缩放（YaRN 论文发现需要）
        self.rope_scaling = {
            "beta_fast": 32, "beta_slow": 1, "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0, "type": "yarn"
        } if self.inference_rope_scaling else None

        self.flash_attn = flash_attn

        # L71-L78: MoE 专属参数保存
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
```

### 💡 为什么 intermediate_size 要对齐到 64？

```python
intermediate_size = int(config.hidden_size * 8 / 3)  # 比如 512*8/3 ≈ 1365.33
config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)
# ceil(1365/64) = ceil(21.3) = 22 → 22*64 = 1408
```

因为 NVIDIA GPU 的 **Tensor Core**（矩阵乘法加速器）对矩阵的**最后一维是 8/16/64/128 的倍数**特别友好，对齐后能自动调用 Tensor Core 做 fp16/bf16 矩阵乘，速度比不对齐快 2-3 倍甚至更多。这是 CUDA 编程的"工程魔法"。

### 💡 根据显存倒推配置

**经验公式（训练）**：参数 × 每个参数占用字节数 ≈ 可训练参数显存 + 优化器状态显存

AdamW 训练时每个参数要存：权重(fp16=2B) + 梯度(fp16=2B) + 一阶动量(fp32=4B) + 二阶动量(fp32=4B) = 12 B/param

```
MiniMind 默认配置参数量：
  Embedding+LMHead(共享一份): V×H = 6400×512 ≈ 3.3M
  每层Attention: q_proj(H×H)+k_proj(H×2/8H)+v_proj(H×2/8H)+o_proj(H×H) ≈ 0.65M
  每层FFN: 3×H×(8/3H) ≈ 3×512×1365 ≈ 2.1M
  每层2个RMSNorm: 2×H ≈ 1K
  Final Norm: H ≈ 512
  总计 ≈ 3.3M + 8×(0.65M+2.1M) ≈ 25M 参数

AdamW训练: 25M × 12B ≈ 300MB 参数/优化器显存
+ Activations + batch_size=32×seq_len=340 → ≈ 4~6GB 就够训练
+ KV cache、临时buffer
→ 8GB 显卡就能跑默认配置（batch_size小一点）
```

4090（24G）能怎么加？可以试 `hidden_size=768, layers=10, kv_heads=4` 或开 MoE。

---

## 5. 🔧 动手实验

```python
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 1. 默认配置
default_cfg = MiniMindConfig()
print("🏗️  默认配置：")
for k in ["hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads",
          "vocab_size","max_position_embeddings","intermediate_size","use_moe"]:
    print(f"  {k:>30} = {getattr(default_cfg, k)}")

# 2. 算两种配置的参数量，比较
def calc_params(cfg):
    return sum(p.numel() for p in MiniMindForCausalLM(cfg).parameters())

configs = [
    ("512-8-Dense",  MiniMindConfig(hidden_size=512, num_hidden_layers=8, use_moe=False)),
    ("768-10-Dense", MiniMindConfig(hidden_size=768, num_hidden_layers=10, use_moe=False)),
    ("512-8-MoE",   MiniMindConfig(hidden_size=512, num_hidden_layers=8, use_moe=True,
                                   n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2)),
]
print(f"\n📊 不同配置参数量对比：")
for name, cfg in configs:
    params = calc_params(cfg)
    print(f"  {name:>15}: {params/1e6:>6.1f} M params   "
          f"(intermediate={cfg.intermediate_size}, MoE={cfg.use_moe})")

# 3. 验证 intermediate_size 自动对齐到 64
for H in [128, 256, 512, 768, 1024]:
    c = MiniMindConfig(hidden_size=H)  # 会在 FeedForward.__init__ 里算
    from model.model_minimind import FeedForward
    _ = FeedForward(c)  # 触发自动计算和对齐
    expected = int(H * 8 / 3)
    aligned = c.intermediate_size
    print(f"\n🧮 H={H}: 理论 8/3H = {expected}, 对齐到64后 = {aligned}")
    assert aligned % 64 == 0, "不对齐！"
print("  所有 intermediate_size 都能被 64 整除 ✅（TensorCore友好！）")

# 4. 保存/加载 Config（PretrainedConfig 的能力）
import tempfile, os, json
with tempfile.TemporaryDirectory() as td:
    cfg = MiniMindConfig(hidden_size=256, num_hidden_layers=4, use_moe=True)
    cfg.save_pretrained(td)  # 存成 config.json
    print(f"\n💾 保存的 config.json 内容（部分）：")
    with open(os.path.join(td, "config.json")) as f:
        d = json.load(f)
    for k in ["model_type", "hidden_size", "num_hidden_layers", "vocab_size", "use_moe", "n_routed_experts"]:
        print(f"  {k} = {d.get(k)}")
    # 加载回去
    cfg2 = MiniMindConfig.from_pretrained(td)
    assert cfg2.hidden_size == 256 and cfg2.use_moe == True
    print("  加载成功！Round-trip 一致✅")
```

---

## 6. ❓ 检查问题

**Q1**：`model_type = "minimind"` 这行不写会怎样？config.json 里 model_type 有什么用？

> 答：`AutoConfig.from_pretrained('./some_dir')` 时，先读 config.json 里的 `"model_type"` 字段，然后在注册表（AutoConfig 的 mapping）里找对应类：
> ```
> model_type = minimind → MiniMindConfig
> model_type = llama   → LlamaConfig
> model_type = bert    → BertConfig
> ```
> 不写 model_type / 写错，AutoConfig 就找不到对应类，只能手动指定了。

**Q2**：为什么 MiniMind 的默认 `max_position_embeddings=32768` 这么长？训练时 `--max_seq_len=340` 远远小于这个，不会浪费吗？

> 答：不浪费！RoPE 的 cos/sin 是 `register_buffer(persistent=False)`，保存权重时不写入磁盘。forward 时切片取前 T 个（T=340就取340个），注意力也是只对当前 T 算。唯一开销是初始化时多算点三角函数 + 保存 buffer 多占点显存（32768 × 64 × 2 × 4B ≈ 16MB，可以忽略）。**设置得长一点，留足推理时长上下文空间，没坏处。**

**Q3**：`num_attention_heads` 和 `head_dim` 是什么关系？我能把 hidden_size 设成 500，头数 8 吗？

> 答：关系是 `hidden_size = num_attention_heads × head_dim`，每个头的维度必须是整数！
>
> 500 / 8 = 62.5 不是整数，Attention.__init__ 里 `head_dim = H // heads = 62`，然后 `8 × 62 = 496 ≠ 500`，q_proj/k_proj 的输出维度就对不上，最后 reshape 和 o_proj 都会出错。所以 hidden_size 一般要能被 `num_attention_heads` 整除（128, 256, 512, 768, 1024, 2048, 4096…都是这个原因选的）。

---

## 7. 📝 今日总结

```
MiniMindConfig = 所有超参数的集合
  继承 PretrainedConfig → 自带 save/load_pretrained，和 HF 生态互通
  用 model_type="minimind" → AutoConfig 自动找到它

┌──────────────────────────────────────────────┐
│ 核心参数口诀：                                 │
│ 宽度 H 深度 L 头数 N                          │
│   → 决定模型大小和能力                         │
│ 词表 V 长度 Tmax 中间层 I                     │
│   → 决定一句话需要多少token、装多少知识          │
│ FlashRoPENorm                                │
│   → 工程优化开关，越开越快越稳                  │
│ 还有MoE八大件（use_moe为True时生效）            │
│   → 专家数/激活数/共享/打分/aux...           │
└──────────────────────────────────────────────┘

用法：
  1. cfg = MiniMindConfig(你想改的参数)          → 画设计图
  2. model = MiniMindForCausalLM(cfg)          → 按图盖楼
  3. model.config.hidden_size                  → 随时拿到设计图参数
  4. cfg.save_pretrained + from_pretrained     → 存/取 json 格式设计图
```

**一句话**：MiniMindConfig 是整个模型的"总开关+参数总表"，所有其他组件（Attention、FFN、MiniMindBlock、MiniMindModel、MiniMindForCausalLM）的行为都由它控制。改一行配置就能切换模型大小/深度/宽度/MoE/上下文长度。看懂了 Config，你就能根据自己的显卡显存和目标任务，设计出"最合适"的 MiniMind 变体模型。

---

## 🎉 第四阶段完成！

恭喜你已经把**整座大模型大厦的组装过程**全部掌握：

- ✅ 4-1 MiniMindBlock：一层 Transformer（Pre-Norm + 双残差）
- ✅ 4-2 MiniMindModel：Embedding + 8层Block + Final Norm + RoPE/KV Cache管理
- ✅ 4-3 MiniMindForCausalLM：套 LM Head，权重共享，Loss计算，生成加速
- ✅ 4-4 MiniMindConfig：所有超参数总表，设计图

现在所有模型组件都学完了！进入最后冲刺——**第5阶段：预训练全流程实战**，我们把模型放到数据上真刀真枪地训起来，看懂 `train_pretrain.py` 每一行，最后你就能在自己电脑上训一个小模型了！💪
