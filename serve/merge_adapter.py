"""Merge a PEFT LoRA adapter into its base model and save the merged weights (Totem Router).

Uses the same code path as serve_router.py's boot-time merge (bf16 base on GPU, PeftModel.merge_and_unload),
then checks that every saved tensor is bit-identical to the in-memory merged model, so serving the merged
directory gives exactly the model serve_router.py would build at boot. Tokenizer files are copied verbatim from
the base, and routing.json (abstain margin) from the adapter. Output is written to OUT.partial and renamed.

usage: python merge_adapter.py --base BASE_DIR --adapter ADAPTER_DIR --out OUT_DIR [--dtype bfloat16]
Needs a free GPU with room for one copy of the model (about 16.5 GB for Qwen3-8B in bf16).
"""
import argparse, hashlib, json, os, shutil, sys, time
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from peft import PeftModel
import importlib.metadata as md

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--shard", default="2GB")
ap.add_argument("--base-label", default=""); ap.add_argument("--adapter-label", default="")
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "totem-merge.json")): sys.exit(f"{a.out} already holds merged weights")
tmp = a.out.rstrip("/") + ".partial"
shutil.rmtree(tmp, ignore_errors=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=getattr(torch, a.dtype), device_map={"": 0}, attn_implementation="sdpa")
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
t_merge = time.time() - t0
model.save_pretrained(tmp, max_shard_size=a.shard)
t_save = time.time() - t0 - t_merge

# Verify: every saved tensor equals the merged model's tensor bit for bit, and nothing is missing.
sd = model.state_dict()
seen, checked = set(), 0
for f in sorted(os.listdir(tmp)):
    if not f.endswith(".safetensors"): continue
    with safe_open(os.path.join(tmp, f), framework="pt", device="cuda:0") as st:
        for k in st.keys():
            if k not in sd: sys.exit(f"saved tensor {k} is not in the merged model")
            if not torch.equal(st.get_tensor(k), sd[k]): sys.exit(f"saved tensor {k} differs from the merged model")
            seen.add(k); checked += 1
seen_ptrs = {sd[k].data_ptr() for k in seen}  # tied weights are saved once
missing = [k for k in sd if k not in seen and sd[k].data_ptr() not in seen_ptrs]
if missing: sys.exit(f"merged tensors missing from the saved files: {missing[:5]}")

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "chat_template.json")
for f in TOKENIZER_FILES:
    if os.path.exists(os.path.join(a.base, f)): shutil.copy2(os.path.join(a.base, f), os.path.join(tmp, f))
if os.path.exists(os.path.join(a.adapter, "routing.json")): shutil.copy2(os.path.join(a.adapter, "routing.json"), tmp)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


manifest = {
    "base": a.base_label or a.base, "adapter": a.adapter_label or a.adapter, "dtype": a.dtype,
    "adapterFiles": {f: sha256(os.path.join(a.adapter, f)) for f in ("adapter_config.json", "adapter_model.safetensors", "routing.json") if os.path.exists(os.path.join(a.adapter, f))},
    "abstainMargin": json.load(open(os.path.join(a.adapter, "routing.json"))).get("abstain_margin", 0.0) if os.path.exists(os.path.join(a.adapter, "routing.json")) else 0.0,
    "tensorsVerified": checked, "versions": {p: md.version(p) for p in ("torch", "transformers", "peft", "accelerate", "safetensors")},
    "gpu": torch.cuda.get_device_name(0), "mergeSeconds": round(t_merge, 1), "saveSeconds": round(t_save, 1),
    "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
json.dump(manifest, open(os.path.join(tmp, "totem-merge.json"), "w"), indent=1)
shutil.rmtree(a.out, ignore_errors=True)
os.replace(tmp, a.out)
print(json.dumps({"out": a.out, **manifest}))
