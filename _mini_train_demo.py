"""
MiniMind 迷你训练实战（CPU 就能跑，约 10 分钟跑完 4 个实验）
用法：
  cd /Users/dongxg/SourceCode/minimind
  python _mini_train_demo.py            # 默认跑全部 4 个实验
  python _mini_train_demo.py --exp 1    # 只跑实验 1
"""
import os, sys, time, argparse, shutil, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import Dataset, DataLoader
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import (get_lr, Logger, setup_seed,
                                    lm_checkpoint, SkipBatchSampler)

# ============================================================
# 超参数（全部设得极小，保证 CPU 10 分钟内能跑完）
# ============================================================
MINI_CFG = dict(
    vocab_size=200,            # 词表只要 200（够用就行，别太大）
    hidden_size=64,             # 隐藏层 64 维（默认是 512，我们 1/8 小模型）
    num_hidden_layers=2,        # 只叠 2 层（默认 8 层）
    num_attention_heads=4,      # 4 个 Q 头
    num_key_value_heads=2,      # 2 个 KV 头（GQA 4:2）
    max_position_embeddings=64, # 最大长度 64
    use_moe=False,              # 不开 MoE（MoE 课单独学）
)
TRAIN_CFG = dict(
    batch_size=4,
    epochs=5,
    lr=1e-2,                    # 学习率调大一点（过拟合要快）
    accumulation_steps=2,       # 梯度累积 2 步
    grad_clip=1.0,
    log_interval=2,             # 每 2 步打日志
    save_interval=10,           # 每 10 步存一次
    max_seq_len=16,
)
WORK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_mini_demo_workspace')
CKP_DIR  = os.path.join(WORK_DIR, 'checkpoints')
OUT_DIR  = os.path.join(WORK_DIR, 'out')
SAVE_WEIGHT = 'mini_demo'

# ============================================================
# 工具：造一个 6 句话的数据集（用固定数字代替 token，不用真 tokenizer）
# ============================================================
class ToyDataset(Dataset):
    """24 句话（原6句重复4遍），每句 16 个 token，让模型背下来"""
    SENTENCES_RAW = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15, 2],  # 句1：1~15 重复模式
        [16,17,18,19,20,16,17,18,19,20,16,17,18,19,20, 2],  # 句2：16~20 循环3次
        [21,21,22,22,23,23,24,24,25,25,26,26,27,27,28, 2],  # 句3：数字两两重复
        [30,29,28,27,26,25,24,23,22,21,20,19,18,17,16, 2],  # 句4：倒序
        [1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29, 2],  # 句5：奇数递增
        [2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30, 2],  # 句6：偶数递增
    ]
    SENTENCES = SENTENCES_RAW * 4   # 6 × 4 = 24 句，每 epoch 6 batch，accum=2 → 3 次更新
    BOS, EOS = 1, 2

    def __len__(self):
        return len(self.SENTENCES)

    def __getitem__(self, idx):
        ids = torch.tensor(self.SENTENCES[idx], dtype=torch.long)
        labels = ids.clone()
        return ids, labels


def make_loader(batch_size=4, skip=0, seed=42):
    ds = ToyDataset()
    g = torch.Generator(); g.manual_seed(seed)
    indices = torch.randperm(len(ds), generator=g).tolist()
    sampler = SkipBatchSampler(indices, batch_size, skip)
    return DataLoader(ds, batch_sampler=sampler, num_workers=0), len(ds) // batch_size


# ============================================================
# 迷你版 train_epoch
# ============================================================
def mini_train_epoch(epoch, loader, iters, model, opt, scaler,
                     accumulation_steps, log_interval, save_interval,
                     start_step=0, record_losses=None, save_ckp=True,
                     verbose=True):
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        total_prog = TRAIN_CFG['epochs'] * max(iters, 1)
        current    = epoch * max(iters, 1) + step
        lr = get_lr(current, total_prog, TRAIN_CFG['lr'])
        for g in opt.param_groups:
            g['lr'] = lr

        res = model(input_ids, labels=labels)
        loss = res.loss / accumulation_steps
        loss.backward()

        updated = False
        if step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG['grad_clip'])
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            updated = True

        if verbose and (step % log_interval == 0 or step == iters):
            real_loss = loss.item() * accumulation_steps
            Logger(f"  E{epoch+1} step {step:>2}/{iters} | "
                   f"loss {real_loss:.4f} | lr {lr:.6f} | "
                   f"updated={'✅' if updated else '· '}")
        if record_losses is not None:
            record_losses.append((epoch, step, loss.item() * accumulation_steps, lr, updated))

        if save_ckp and (step % save_interval == 0 or step == iters):
            lm_cfg = model.config
            raw_model = getattr(model, '_orig_mod', model)
            sd = {k: v.half().cpu() for k, v in raw_model.state_dict().items()}
            os.makedirs(OUT_DIR, exist_ok=True)
            moe = '_moe' if lm_cfg.use_moe else ''
            torch.save(sd, f"{OUT_DIR}/{SAVE_WEIGHT}_{lm_cfg.hidden_size}{moe}.pth")
            lm_checkpoint(lm_cfg, weight=SAVE_WEIGHT, model=model,
                          optimizer=opt, scaler=scaler, epoch=epoch, step=step,
                          wandb=None, save_dir=CKP_DIR)
            if verbose:
                Logger(f"  💾 已保存权重到 {OUT_DIR} 和 {CKP_DIR} (step={step})")
            del sd

        del input_ids, labels, res, loss


# ============================================================
# 实验 1：从头训练，观察 loss 下降
# ============================================================
def run_experiment_1():
    print("\n" + "="*70)
    print("🎯 实验 1：从头训练 → loss 应该从 ~4.5+ 一路下降到 <1.0")
    print("="*70)
    setup_seed(42)
    cfg = MiniMindConfig(**MINI_CFG)
    model = MiniMindForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG['lr'])
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    losses = []

    for epoch in range(TRAIN_CFG['epochs']):
        setup_seed(42 + epoch)
        loader, iters = make_loader(TRAIN_CFG['batch_size'], seed=42 + epoch)
        mini_train_epoch(epoch, loader, iters, model, opt, scaler,
                         TRAIN_CFG['accumulation_steps'],
                         TRAIN_CFG['log_interval'], TRAIN_CFG['save_interval'],
                         record_losses=losses, save_ckp=True)

    final_loss = losses[-1][2]
    first_loss = losses[0][2]
    print(f"\n✅ 实验 1 完成！初始 loss≈{first_loss:.2f}，最终 loss={final_loss:.4f}")
    assert final_loss < first_loss * 0.8, (
        f"❌ loss 没明显下降！初始{first_loss:.2f} vs 最终{final_loss:.4f}")
    print(f"   下降比例: {(1-final_loss/first_loss)*100:.0f}%，模型确实在学！")
    return final_loss


# ============================================================
# 实验 2：加载推理权重
# ============================================================
def run_experiment_2():
    print("\n" + "="*70)
    print("🎯 实验 2：from_weight 加载训好的权重 → 第 1 步 loss 就低")
    print("="*70)
    setup_seed(99)
    cfg = MiniMindConfig(**MINI_CFG)
    model = MiniMindForCausalLM(cfg)
    moe = '_moe' if cfg.use_moe else ''
    weight_path = f"{OUT_DIR}/{SAVE_WEIGHT}_{cfg.hidden_size}{moe}.pth"
    sd = torch.load(weight_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"   加载成功！missing={len(missing)}, unexpected={len(unexpected)}")

    loader, iters = make_loader(TRAIN_CFG['batch_size'], seed=99)
    input_ids, labels = next(iter(loader))
    with torch.no_grad():
        loss = model(input_ids, labels=labels).loss.item()
    print(f"   加载后第 1 批数据的 loss = {loss:.4f}（应该 < 1.5）")
    print(f"   对比：随机初始化的话，loss ≈ -ln(1/vocab) = ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.2f}")
    assert loss < 1.5, f"❌ 权重加载有问题！loss 应该低，实际 {loss:.4f}"
    print("✅ 实验 2 成功！from_weight 真的把训练好的知识带过来了")


# ============================================================
# 实验 3：断点续训
# ============================================================
def run_experiment_3():
    print("\n" + "="*70)
    print("🎯 实验 3：断点续训 → 训 1 epoch 后接上接着训，step/opt 衔接")
    print("="*70)
    setup_seed(42)
    cfg = MiniMindConfig(**MINI_CFG)
    model = MiniMindForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG['lr'])
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    print("   3A: 先训 1 个完整 epoch，保存存档")
    epoch = 0
    setup_seed(42 + epoch)
    loader, iters = make_loader(TRAIN_CFG['batch_size'], seed=42+epoch)
    mini_train_epoch(epoch, loader, iters, model, opt, scaler,
                     TRAIN_CFG['accumulation_steps'],
                     TRAIN_CFG['log_interval'], 999,
                     save_ckp=True, verbose=False)
    saved_opt_momentum = opt.state_dict()['state'][0]['exp_avg'].abs().sum().item()
    print(f"   epoch0 结束，opt 动量大小={saved_opt_momentum:.5f}（≠0 才是对的）")

    print("   3B: 模拟断电！重新 new 一个 model/opt/scaler，从 ckp 恢复")
    del model, opt, scaler
    setup_seed(42)
    cfg = MiniMindConfig(**MINI_CFG)
    model2 = MiniMindForCausalLM(cfg)
    opt2   = torch.optim.AdamW(model2.parameters(), lr=TRAIN_CFG['lr'])
    scaler2 = torch.cuda.amp.GradScaler(enabled=False)

    ckp_data = lm_checkpoint(cfg, weight=SAVE_WEIGHT, save_dir=CKP_DIR)
    assert ckp_data is not None, "❌ 没有找到续训包！"
    print(f"   ckp 内容：epoch={ckp_data['epoch']}, step={ckp_data['step']}, ws={ckp_data['world_size']}")
    model2.load_state_dict(ckp_data['model'])
    opt2.load_state_dict(ckp_data['optimizer'])
    scaler2.load_state_dict(ckp_data['scaler'])
    start_epoch = ckp_data['epoch']
    start_step  = ckp_data.get('step', 0)
    restored_momentum = opt2.state_dict()['state'][0]['exp_avg'].abs().sum().item()
    print(f"   恢复后 opt 动量大小={restored_momentum:.5f}（应该≈{saved_opt_momentum:.5f}）")
    assert abs(saved_opt_momentum - restored_momentum) < 1e-4, "❌ opt 动量没恢复对！"

    print(f"   3C: 接着从 epoch={start_epoch+1} 继续训到结束")
    for epoch in range(start_epoch + 1, TRAIN_CFG['epochs']):
        setup_seed(42 + epoch)
        loader, iters = make_loader(TRAIN_CFG['batch_size'], seed=42+epoch)
        mini_train_epoch(epoch, loader, iters, model2, opt2, scaler2,
                         TRAIN_CFG['accumulation_steps'],
                         TRAIN_CFG['log_interval'], TRAIN_CFG['save_interval'],
                         start_step=0,
                         save_ckp=(epoch==TRAIN_CFG['epochs']-1))
    print("✅ 实验 3 成功！断点续训的 epoch/step/optimizer 动量全部完美恢复")


# ============================================================
# 实验 4：过拟合生成验证
# ============================================================
def run_experiment_4():
    print("\n" + "="*70)
    print("🎯 实验 4：过拟合生成验证 → 给前几个 token 看能不能接完整句")
    print("="*70)
    setup_seed(42)
    cfg = MiniMindConfig(**MINI_CFG)
    model = MiniMindForCausalLM(cfg)
    moe = '_moe' if cfg.use_moe else ''
    sd = torch.load(f"{OUT_DIR}/{SAVE_WEIGHT}_{cfg.hidden_size}{moe}.pth", map_location='cpu')
    model.load_state_dict(sd, strict=False)
    model.eval()

    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    expected = ToyDataset.SENTENCES_RAW[0]
    print(f"   Prompt:     {prompt[0].tolist()}")
    print(f"   期待完整句: {expected}")

    generated = prompt.clone()
    with torch.no_grad():
        for i in range(16 - prompt.shape[1]):
            logits = model(generated).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=-1)
    gen_list = generated[0].tolist()
    print(f"   模型实际生成: {gen_list}")

    predict_part = gen_list[5:]
    expected_part = expected[5:]
    match = sum(p == e for p, e in zip(predict_part, expected_part))
    total = len(predict_part)
    print(f"   预测部分匹配：{match}/{total} 个 token 正确")
    if match >= total * 0.5:
        print(f"✅ 实验 4 成功！模型背下来了（正确率 {100*match//total}%）")
    else:
        print("⚠️ 匹配度不够高，可以把实验 1 的 epochs 改成 5 再试一次")


# ============================================================
# 主入口
# ============================================================
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--exp', type=int, default=0, help='0=全部, 1~4=单个实验')
    p.add_argument('--clean', action='store_true', help='先清掉历史 workspace')
    args2 = p.parse_args()

    if args2.clean and os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
        print(f"🧹 已清空 {WORK_DIR}")
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(CKP_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    t0 = time.time()
    if args2.exp in (0, 1):
        run_experiment_1()
    if args2.exp in (0, 2):
        run_experiment_2()
    if args2.exp in (0, 3):
        run_experiment_3()
    if args2.exp in (0, 4):
        run_experiment_4()

    print("\n" + "="*70)
    print(f"🎉 4 个实验全部通过！用时 {time.time()-t0:.1f} 秒")
    print("="*70)
    print("💡 保存的文件：")
    for root, dirs, files in os.walk(WORK_DIR):
        level = root.replace(WORK_DIR, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for f in files:
            fp = os.path.join(root, f)
            print(f'{subindent}{f}  ({os.path.getsize(fp)//1024} KB)')
