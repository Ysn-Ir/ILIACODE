#!/usr/bin/env python
"""
affiner.py (v3) - controlled LoRA fine-tuning for ILIACODE.

    python affiner.py MODEL_DIR OUT_DIR [--preset baseline|opt|attn16|full16] [overrides]
    python affiner.py MODEL_DIR OUT_DIR --dry-run     # CPU only: tokenisation, split, stats
    python affiner.py MODEL_DIR OUT_DIR --limit 8     # GPU smoke test (8 train examples)

Run from the folder holding paires.json, client.py and lexique.txt.

What changed relative to the v1 script, and why
-----------------------------------------------
Correctness
  * Prompt and response are tokenised separately and concatenated:
        ids = tokenize(chat-template prompt incl. "<|im_start|>assistant\n")
              + tokenize(response + "<|im_end|>")
    At inference the model continues from exactly those prompt ids, so this is the
    distribution it must learn; no prompt/full prefix assumption, no boundary merge.
    The trailing "\n" that the template appends after <|im_end|> is NOT supervised.
  * Never relies on apply_chat_template(tokenize=True) (its return type differs
    between transformers versions): templates are rendered as text, then tokenised
    with add_special_tokens=False.
  * Same system prompts as client.py (imported, not copied).
  * Hard error instead of silent truncation (truncation would cut <|im_end|>).
Optimisation
  * Gradient accumulation with TOKEN-weighted loss: every supervised token counts
    equally inside an optimiser step (v1 weighted every example equally).
  * Warmup + cosine decay, gradient clipping, explicit AdamW settings.
  * Adapter is saved as fp16 from a COPY: live fp32 training weights are untouched.
Measurement
  * Group-level train/validation split (identical 5-record groups, verified).
  * Per-type, token-weighted validation loss; adapter saved for EVERY epoch
    (OUT_DIR/epochs/epoch_N) and the best one copied to OUT_DIR.
  * run_config.json: full config, package versions, dataset hash, split, metrics.
Validation loss only ranks runs on the same split. Capability is measured by
mesurer.py (pass@1 etc.), not by this script.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

IM_END = "<|im_end|>"
ATTN = "q_proj,k_proj,v_proj,o_proj"
ALL = ATTN + ",gate_proj,up_proj,down_proj"

# Ladder: change ONE idea per step. All presets share split, system prompts, masking.
# v1 left lora_alpha at PEFT's default (8 -> scale 1); confirm in the old adapter_config.json.
PRESETS = {
    "baseline": dict(r=8, alpha=8, dropout=0.0, targets="q_proj,v_proj", lr=2e-4, epochs=2,
                     accum=1, warmup=0.0, schedule="constant", clip=0.0),
    "opt":      dict(r=8, alpha=8, dropout=0.0, targets="q_proj,v_proj", lr=2e-4, epochs=3,
                     accum=4, warmup=0.05, schedule="cosine", clip=1.0),
    "attn16":   dict(r=16, alpha=32, dropout=0.05, targets=ATTN, lr=1e-4, epochs=3,
                     accum=4, warmup=0.05, schedule="cosine", clip=1.0),
    "full16":   dict(r=16, alpha=32, dropout=0.05, targets=ALL, lr=1e-4, epochs=3,
                     accum=4, warmup=0.05, schedule="cosine", clip=1.0),
}
OVERRIDES = ("r", "alpha", "dropout", "targets", "lr", "epochs", "accum", "warmup",
             "schedule", "clip")


# ----------------------------------------------------------------------------- data
def load_pairs(path, valid_types):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    bad = [i for i, p in enumerate(data)
           if not isinstance(p, dict)
           or not all(isinstance(p.get(k), str) and p[k].strip()
                      for k in ("type", "demande", "reponse"))
           or p["type"] not in valid_types]
    if bad:
        sys.exit(f"invalid records in {path}: {bad[:20]}")
    return data, hashlib.sha256(raw).hexdigest()


def split_groups(data, val_frac, seed, allow_record_split=False):
    """Split so that records about the same function never straddle train/val."""
    n = len(data)
    shapes = {tuple(p["type"] for p in data[i:i + 5]) for i in range(0, n, 5)}
    if n % 5 == 0 and len(shapes) == 1:
        groups, kind = [data[i:i + 5] for i in range(0, n, 5)], "group5"
    elif allow_record_split:
        groups, kind = [[p] for p in data], "record (LEAKS related records)"
    else:
        sys.exit(f"the dataset is not made of identical 5-record groups "
                 f"({len(shapes)} different shapes). Fix the file or pass --allow-record-split.")
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    n_val = 0 if val_frac <= 0 else max(1, round(len(groups) * val_frac))
    val_ids, train_ids = sorted(order[:n_val]), sorted(order[n_val:])
    flat = lambda ids: [p for i in ids for p in groups[i]]
    return flat(train_ids), flat(val_ids), dict(kind=kind, n_groups=len(groups), val_groups=val_ids)


def encode(tok, pair, systemes, max_seq, allow_truncate=False):
    msgs = []
    if systemes is not None:
        msgs.append({"role": "system", "content": systemes[pair["type"]]})
    msgs.append({"role": "user", "content": pair["demande"]})
    prompt_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
    resp_ids = tok(pair["reponse"] + IM_END, add_special_tokens=False)["input_ids"]
    if resp_ids[-1] != tok.convert_tokens_to_ids(IM_END):
        raise ValueError(f"{IM_END} was not tokenised as one special token: {pair['demande'][:60]!r}")
    ids = prompt_ids + resp_ids
    # Informational: does the template's own tokenisation of the whole chat agree?
    full_txt = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": pair["reponse"]}], tokenize=False)
    canon = tok(full_txt.rstrip("\n"), add_special_tokens=False)["input_ids"]
    if len(ids) > max_seq:
        if not allow_truncate:
            raise ValueError(f"{len(ids)} tokens > --max-seq {max_seq} (would cut {IM_END}): "
                             f"{pair['demande'][:60]!r}")
        ids = ids[:max_seq]
        if len(ids) <= len(prompt_ids):
            raise ValueError("prompt alone exceeds --max-seq")
    return dict(ids=ids, n_prompt=len(prompt_ids), n_sup=len(ids) - len(prompt_ids),
                type=pair["type"], boundary_diff=(canon != ids))


def pctl(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def length_stats(examples, label):
    out = {}
    for name, sel in [("all", examples)] + [
            (t, [e for e in examples if e["type"] == t]) for t in sorted({e["type"] for e in examples})]:
        if not sel:
            continue
        L = [len(e["ids"]) for e in sel]
        out[name] = dict(n=len(L), min=min(L), p50=pctl(L, .5), p95=pctl(L, .95), max=max(L),
                         sup_tokens=sum(e["n_sup"] for e in sel))
        print(f"  {label:5} {name:12} n={len(L):3} len min/p50/p95/max = "
              f"{min(L)}/{pctl(L, .5)}/{pctl(L, .95)}/{max(L)}  supervised tokens={out[name]['sup_tokens']}")
    return out


def make_lr_factor(cfg, total_steps, min_ratio):
    warm = int(total_steps * cfg["warmup"])

    def factor(step):
        if step < warm:
            return (step + 1) / warm            # first step is not at lr = 0
        if cfg["schedule"] == "constant":
            return 1.0
        t = (step - warm) / max(1, total_steps - warm)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return factor


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--preset", default="attn16", choices=sorted(PRESETS))
    ap.add_argument("--data", default="paires.json")
    ap.add_argument("--system", choices=["client", "default"], default="client",
                    help="client: system prompts from client.py; default: Qwen's built-in (v1 behaviour)")
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--allow-truncate", action="store_true")
    ap.add_argument("--allow-record-split", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="fraction of GROUPS held out; 0 = train on everything (final run)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep only N train examples")
    ap.add_argument("--dry-run", action="store_true")
    for k, t in (("r", int), ("alpha", int), ("dropout", float), ("targets", str), ("lr", float),
                 ("epochs", int), ("accum", int), ("warmup", float), ("schedule", str), ("clip", float)):
        ap.add_argument("--" + k, type=t, default=None)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    cfg.update({k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None})
    cfg["targets"] = {"attn": ATTN, "all": ALL}.get(cfg["targets"], cfg["targets"])
    targets = [t.strip() for t in cfg["targets"].split(",") if t.strip()]
    assert cfg["schedule"] in ("constant", "cosine")
    print("config:", json.dumps({**cfg, "targets": targets}))

    # ---- tokenizer, system prompts, data (no GPU / torch needed up to --dry-run)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    systemes = None
    if args.system == "client":
        from client import SYSTEMES
        systemes = SYSTEMES
    data, sha = load_pairs(args.data, systemes.keys() if systemes else {"fonction", "tests", "explication"})
    train_p, val_p, split = split_groups(data, args.val_frac, args.seed, args.allow_record_split)
    print(f"data sha256[:12]={sha[:12]} | split={split['kind']} | train={len(train_p)} val={len(val_p)}")

    train = [encode(tok, p, systemes, args.max_seq, args.allow_truncate) for p in train_p]
    val = [encode(tok, p, systemes, args.max_seq, args.allow_truncate) for p in val_p]
    print("token statistics:")
    stats = {"train": length_stats(train, "train"), "val": length_stats(val, "val")}
    n_diff = sum(e["boundary_diff"] for e in train + val)
    print(f"  examples whose prompt+response tokenisation differs from the template's own: {n_diff}")
    ex = train[0]
    print("  first example, end of prompt | first supervised | last supervised:\n   ",
          repr(tok.decode(ex["ids"][max(0, ex["n_prompt"] - 5):ex["n_prompt"]])), "|",
          repr(tok.decode(ex["ids"][ex["n_prompt"]:ex["n_prompt"] + 4])), "|",
          repr(tok.decode(ex["ids"][-4:])))
    if args.limit:
        train = train[:args.limit]
        val = val[:max(1, args.limit // 2)]
    if args.dry_run:
        print("dry run finished: nothing trained.")
        return

    # ---- model
    import torch
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    kw = dict(device_map=device) if device == "cuda" else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, **kw)
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, **kw)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
        target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()                      # adapter weights + Adam state in fp32
    n_params = sum(p.numel() for p in params)
    print(f"trainable parameters: {n_params:,} | dtypes: {sorted({str(p.dtype) for p in params})}"
          f" | scale alpha/r = {cfg['alpha'] / cfg['r']}")

    out = Path(args.out)
    (out / "epochs").mkdir(parents=True, exist_ok=True)

    def loss_of(ex):
        ids = torch.tensor([ex["ids"]], device=device)
        labels = ids.clone()
        labels[0, :ex["n_prompt"]] = -100            # only response + <|im_end|> are supervised
        return model(input_ids=ids, labels=labels).loss   # mean over the n_sup targets

    @torch.no_grad()
    def evaluate(examples):
        model.eval()
        acc = collections.defaultdict(lambda: [0.0, 0])
        for e in examples:
            l = loss_of(e).item()
            for key in ("all", e["type"]):
                acc[key][0] += l * e["n_sup"]
                acc[key][1] += e["n_sup"]
        return {k: round(s / n, 4) for k, (s, n) in acc.items()}

    def save_adapter(path):
        """fp16 copy on disk; the live fp32 training weights are restored untouched."""
        keep = [p.data for p in params]
        try:
            with torch.no_grad():
                for p in params:
                    p.data = p.data.to(torch.float16)
                model.save_pretrained(path)
        finally:
            for p, k in zip(params, keep):
                p.data = k

    # ---- optimiser
    steps_per_epoch = math.ceil(len(train) / cfg["accum"])
    total = steps_per_epoch * cfg["epochs"]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_factor(cfg, total, args.min_lr_ratio))
    print(f"{len(train)} train examples | accum {cfg['accum']} | {steps_per_epoch} steps/epoch | "
          f"{total} optimiser steps (v1: 400)")

    rec = dict(args=vars(args), cfg=cfg, targets=targets, data_sha256=sha, split=split,
               token_stats=stats, trainable_params=n_params, epochs=[],
               versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                             peft=peft.__version__),
               device=device, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    t0, step, best, best_epoch = time.time(), 0, float("inf"), None
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        order = list(range(len(train)))
        random.Random(args.seed * 1000 + ep).shuffle(order)
        s_loss, s_tok, gnorms = 0.0, 0, []
        for s in range(0, len(order), cfg["accum"]):
            micro = [train[i] for i in order[s:s + cfg["accum"]]]
            n_tok = sum(e["n_sup"] for e in micro)       # last group may be smaller: handled here
            for e in micro:
                loss = loss_of(e)
                (loss * (e["n_sup"] / n_tok)).backward()  # token-weighted mean over the step
                s_loss += loss.item() * e["n_sup"]
                s_tok += e["n_sup"]
            gn = torch.nn.utils.clip_grad_norm_(params, cfg["clip"] if cfg["clip"] > 0 else float("inf"))
            gnorms.append(float(gn))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % max(1, steps_per_epoch // 3) == 0:
                print(f"  step {step}/{total} lr {sched.get_last_lr()[0]:.2e} grad_norm {gnorms[-1]:.3f}")
        val_m = evaluate(val) if val else None
        row = dict(epoch=ep, train_loss=round(s_loss / s_tok, 4), val=val_m,
                   mean_grad_norm=round(sum(gnorms) / len(gnorms), 3),
                   lr_end=sched.get_last_lr()[0], seconds=round(time.time() - t0))
        rec["epochs"].append(row)
        print(f"epoch {ep}/{cfg['epochs']}: {json.dumps(row)}")
        snap = out / "epochs" / f"epoch_{ep}"
        save_adapter(snap)
        score = val_m["all"] if val_m else -ep           # no validation: the last epoch wins
        if score < best:
            best, best_epoch = score, ep
            for f in snap.iterdir():
                if f.is_file():
                    shutil.copy2(f, out / f.name)
            print(f"  -> best so far (epoch {ep}); copied to {out}")
        write_json(out / "run_config.json", rec)

    rec.update(best_epoch=best_epoch, best_val_loss=None if args.val_frac <= 0 else best,
               seconds=round(time.time() - t0),
               peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None)
    write_json(out / "run_config.json", rec)
    print(f"done. best epoch {best_epoch} | adapter in {out} | peak GPU {rec['peak_gpu_gib']} GiB")
    print("next: serve with  --enable-lora --lora-modules iliacode=" + str(out) + "  and run  python mesurer.py iliacode")


if __name__ == "__main__":
    main()
