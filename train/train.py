"""LoRA fine-tune of a causal LM as a one-token routing classifier. The loss marginalizes over every acceptable option.

usage: python train/train.py BASE_MODEL TRAIN.jsonl DEV.jsonl OUT_DIR
Defaults reproduce the released adapter: LoRA rank 32 on all linear layers, lr 1.5e-4, 2 epochs, 16 examples per step,
40k padded tokens per micro-batch, examples up to 16k tokens, seed 146, base Qwen/Qwen3-8B.
The best dev checkpoint is saved to OUT_DIR. The released adapter trained in about 33 minutes on one 96 GB RTX PRO 6000;
on smaller GPUs lower TOK_BUDGET / EX_PER_STEP."""
import json, math, os, random, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from totem_router.encoding import Encoder, forward, decide
base, train_p, dev_p, out_dir = sys.argv[1:5]
EPOCHS = float(os.environ.get("EPOCHS", "2")); LR = float(os.environ.get("LR", "1.5e-4")); R = int(os.environ.get("RANK", "32"))
TOK_BUDGET = int(os.environ.get("TOK_BUDGET", "40000")); EX_PER_STEP = int(os.environ.get("EX_PER_STEP", "16")); MAXLEN = int(os.environ.get("MAXLEN", "16000"))
torch.manual_seed(146); random.seed(146)
tok = AutoTokenizer.from_pretrained(base); enc = Encoder(tok)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
if os.environ.get("INIT_ADAPTER"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.environ["INIT_ADAPTER"], is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
load = lambda p: [json.loads(l) for l in open(p)]
train = [enc.encode(ex) for ex in load(train_p)]; dev_raw = load(dev_p); dev = [enc.encode(ex) for ex in dev_raw]
train = [t for t in train if len(t[0]) <= MAXLEN and t[2]]
print("train", len(train), "dev", len(dev), "mean tokens", sum(len(t[0]) for t in train) // len(train), flush=True)
def batches(items, shuffle):
    idx = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    groups, cur, curmax = [], [], 0
    for i in idx:
        L = len(items[i][0])
        if cur and (max(curmax, L) * (len(cur) + 1) > TOK_BUDGET or len(cur) >= EX_PER_STEP): groups.append(cur); cur, curmax = [], 0
        cur.append(i); curmax = max(curmax, L)
    if cur: groups.append(cur)
    if shuffle: random.shuffle(groups)
    return groups
@torch.no_grad()
def evaluate(items, raw):
    model.eval(); res = []
    for g in batches(items, False):
        sc = forward(model, [(items[i][0], items[i][1]) for i in g])
        for i, s in zip(g, sc): res.append((i, s.tolist()))
    model.train(); res.sort()
    correct = sum(1 for i, s in res if decide(s) in items[i][2]); wrong = sum(1 for i, s in res if decide(s) != 0 and decide(s) not in items[i][2])
    return correct / len(items), wrong, [s for _, s in res]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train) / EX_PER_STEP); total = int(steps_per_epoch * EPOCHS); warm = max(10, total // 30)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
step, seen, best, t0, log = 0, 0, -1, time.time(), []
model.train(); done = False; epoch = 0
while not done:
    epoch += 1
    for g in batches(train, True):
        sc = forward(model, [(train[i][0], train[i][1]) for i in g])
        loss = sum(torch.logsumexp(s, 0) - torch.logsumexp(s[torch.tensor(train[i][2], device=s.device)], 0) for i, s in zip(g, sc)) / EX_PER_STEP
        loss.backward(); seen += len(g)
        if seen >= EX_PER_STEP:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); seen = 0; step += 1
            if step % 20 == 0: print(f"step {step}/{total} loss {loss.item() * EX_PER_STEP / len(g):.4f} {time.time() - t0:.0f}s", flush=True)
            if step % max(1, steps_per_epoch // 2) == 0 or step >= total:
                acc, wrong, scores = evaluate(dev, dev_raw)
                log.append({"step": step, "dev_acc": acc, "dev_wrong": wrong, "t": time.time() - t0}); print("EVAL", log[-1], flush=True)
                if acc > best:
                    best = acc; model.save_pretrained(out_dir); json.dump(scores, open(os.path.join(out_dir, "dev_scores.json"), "w"))
            if step >= total: done = True; break
json.dump({"log": log, "best_dev_acc": best, "epochs": EPOCHS, "lr": LR, "rank": R, "train": len(train), "base": base}, open(os.path.join(out_dir, "train_log.json"), "w"), indent=1)
print("DONE best", best, flush=True)
