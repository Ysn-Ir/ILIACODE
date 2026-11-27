#!/usr/bin/env python
"""Read-only audit of ILIACODE inputs (no GPU, no training, no writes).

Run from iliacode/seance8_9/ :
    python audit_iliacode.py /modeles/Qwen2.5-Coder-7B-Instruct > audit.txt
Then paste audit.txt back into the conversation.
"""
import ast
import collections
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/modeles/Qwen2.5-Coder-7B-Instruct"
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(name, xs):
    if not xs:
        print(f"  {name}: (empty)")
        return
    print(f"  {name}: n={len(xs)} min={min(xs)} mean={statistics.mean(xs):.0f} "
          f"median={statistics.median(xs):.0f} p95={pct(xs, .95)} "
          f"p99={pct(xs, .99)} max={max(xs)}")


def audit_pairs(tok):
    print("\n== paires.json ==")
    path = Path("paires.json")
    if not path.exists():
        print("  MISSING (run from seance8_9/)")
        return
    raw = path.read_bytes()
    print("  sha256[:16]:", hashlib.sha256(raw).hexdigest()[:16])
    data = json.loads(raw.decode("utf-8"))
    print("  records:", len(data), collections.Counter(p.get("type") for p in data))

    bad = [i for i, p in enumerate(data)
           if not isinstance(p, dict)
           or not all(isinstance(p.get(k), str) and p[k].strip()
                      for k in ("type", "demande", "reponse"))]
    print("  schema-invalid indices:", bad)

    for champ in ("demande", "reponse"):
        c = collections.Counter(p[champ] for p in data if champ in p)
        print(f"  duplicate {champ}:", sum(v - 1 for v in c.values() if v > 1))

    syntax_err, impl_in_tests, n_blocks = [], [], collections.Counter()
    for i, p in enumerate(data):
        blocks = CODE_RE.findall(p["reponse"])
        n_blocks[(p["type"], len(blocks))] += 1
        for b in blocks:
            try:
                tree = ast.parse(b)
            except SyntaxError as e:
                syntax_err.append((i, p["type"], str(e)))
                continue
            if p["type"] == "tests":
                names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
                if any(not n.startswith("test") for n in names):
                    impl_in_tests.append(i)
    print("  code blocks per (type, count):", dict(n_blocks))
    print("  python syntax errors:", syntax_err[:10], f"(total {len(syntax_err)})")
    print("  'tests' records that also define non-test functions:",
          len(set(impl_in_tests)), sorted(set(impl_in_tests))[:15])

    # Tokenization: current method (string concat) vs template method.
    mismatch, specials, full_len, prompt_len, tail = [], 0, [], [], collections.Counter()
    for i, p in enumerate(data):
        msgs = [{"role": "user", "content": p["demande"]}]
        prompt_s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        old_prompt = tok(prompt_s)["input_ids"]
        old_full = tok(prompt_s + p["reponse"] + "<|im_end|>")["input_ids"]
        if tok(prompt_s, add_special_tokens=False)["input_ids"] != old_prompt:
            specials += 1
        if old_full[:len(old_prompt)] != old_prompt:
            mismatch.append(i)
        full_len.append(len(old_full))
        prompt_len.append(len(old_prompt))
        full_s = tok.apply_chat_template(
            msgs + [{"role": "assistant", "content": p["reponse"]}], tokenize=False)
        tail[repr(full_s[len(prompt_s) + len(p["reponse"]):])] += 1
    print("  prompt NOT a token-prefix of full sequence:", len(mismatch), mismatch[:10])
    print("  add_special_tokens changes the encoding for:", specials, "records")
    print("  template text after the response (vs script's '<|im_end|>' only):", dict(tail))
    print("  default system prompt present:", "system" in
          tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False))
    summary("prompt tokens", prompt_len)
    summary("completion tokens", [f - p for f, p in zip(full_len, prompt_len)])
    summary("full sequence tokens", full_len)
    by_type = collections.defaultdict(list)
    for p, f in zip(data, full_len):
        by_type[p["type"]].append(f)
    for t, xs in by_type.items():
        summary(f"full tokens [{t}]", xs)


def audit_tokenizer(base):
    print("\n== tokeniseur/ (Darija) ==")
    d = Path("tokeniseur")
    if not d.exists():
        print("  MISSING")
        return None
    new = AutoTokenizer.from_pretrained(str(d))
    bv, nv = base.get_vocab(), new.get_vocab()
    moved = [t for t, i in bv.items() if nv.get(t) != i]
    added = {t: i for t, i in nv.items() if t not in bv}
    ids = sorted(added.values())
    print("  len(base), len(new):", len(base), len(new))
    print("  base tokens missing or re-numbered in new tokenizer:", len(moved), moved[:5])
    print("  added tokens:", len(added),
          "| id range:", (ids[0], ids[-1]) if ids else None,
          "| contiguous after len(base):", ids == list(range(len(base), len(new))))
    cfg = AutoConfig.from_pretrained(MODEL)
    print("  model config vocab_size:", cfg.vocab_size,
          "| tie_word_embeddings:", cfg.tie_word_embeddings,
          "| new ids fit without resize:", bool(ids) and ids[-1] < cfg.vocab_size)
    empty = 0
    for t, i in list(added.items())[:2000]:
        try:
            if not base.backend_tokenizer.model.tokenize(t):
                empty += 1
        except Exception:
            empty += 1
    print("  added tokens (first 2000) with empty/failed base decomposition:", empty)
    for t, i in list(added.items())[:8]:
        sub = base.backend_tokenizer.model.tokenize(t)
        print(f"   {i} {t!r} -> {[s.token for s in sub]}")
    return new


def audit_darija(base, new):
    print("\n== doda_entrainement.json ==")
    path = Path("doda_entrainement.json")
    if not path.exists():
        print("  MISSING")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    print("  records:", len(data), "| keys:", collections.Counter(tuple(sorted(p)) for p in data))
    print("  empty latin/arabe:", sum(not p.get("latin", "").strip() for p in data),
          sum(not p.get("arabe", "").strip() for p in data))
    print("  duplicate latin:", len(data) - len({p.get("latin") for p in data}))
    for label, subset in (("first 10000", data[:10000]), ("all", data)):
        for champ in ("latin", "arabe"):
            txt = "\n".join(p[champ] for p in subset)
            words = max(1, len(txt.split()))
            line = f"  [{label}] {champ}: {words} words | base tok/word {len(base(txt)['input_ids']) / words:.2f}"
            if new is not None:
                line += f" | new tok/word {len(new(txt)['input_ids']) / words:.2f}"
            print(line)
    for champ in ("latin", "arabe"):
        summary(f"chars per record [{champ}, first 10000]", [len(p[champ]) for p in data[:10000]])


def audit_adapters():
    print("\n== adapter_config.json files ==")
    for f in sorted(Path(".").glob("*/adapter_config.json")):
        c = json.loads(f.read_text())
        keep = ("base_model_name_or_path", "r", "lora_alpha", "lora_dropout", "bias",
                "target_modules", "trainable_token_indices", "peft_type", "task_type")
        print(" ", f, {k: c.get(k) for k in keep})


def audit_consistency():
    print("\n== training targets vs. evaluation conventions (mesurer.py / client.py) ==")
    data = json.loads(Path("paires.json").read_text(encoding="utf-8"))
    shapes = collections.Counter(
        tuple(p["type"] for p in data[i:i + 5]) for i in range(0, len(data), 5))
    print("  5-record group shapes (new affiner.py assumes ONE fixed shape):", dict(shapes))
    try:
        from mesurer import code_de, maison
    except Exception as e:
        print("  cannot import mesurer:", e)
        return
    fails = collections.defaultdict(list)
    for i, p in enumerate(data):
        if not maison({"type": p["type"]}, p["reponse"]):
            fails[p["type"]].append(i)
    print("  training responses failing mesurer.maison():",
          {k: (len(v), v[:10]) for k, v in fails.items()})
    no_test = [i for i, p in enumerate(data)
               if p["type"] == "tests" and "def test_" not in code_de(p["reponse"])]
    print("  'tests' responses whose FIRST code block has no 'def test_':",
          len(no_test), no_test[:10])
    summary("explication chars (limit 300)",
            [len(p["reponse"]) for p in data if p["type"] == "explication"])
    jp = Path("jeu_test.json")
    if jp.exists():
        jeu = json.loads(jp.read_text(encoding="utf-8"))
        print("  jeu_test:", len(jeu), dict(collections.Counter(d["type"] for d in jeu)),
              "| keys:", sorted(jeu[0]))
        ident = lambda s: set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", s))
        train_ids = set().union(*(ident(p["demande"] + " " + p["reponse"]) for p in data))
        for d in jeu:
            shared = ident(d["demande"]) & train_ids
            if shared:
                print("   possible train/test overlap:", d["type"], sorted(shared)[:5])


if __name__ == "__main__":
    import transformers
    base = AutoTokenizer.from_pretrained(MODEL)
    r = base.apply_chat_template([{"role": "user", "content": "x"}], tokenize=True)
    print("transformers", transformers.__version__,
          "| apply_chat_template(tokenize=True) returns:", type(r).__name__)
    print("model:", MODEL, "| bos_token:", base.bos_token, "| eos_token:", base.eos_token,
          "| pad_token:", base.pad_token)
    audit_pairs(base)
    audit_consistency()
    new = audit_tokenizer(base)
    audit_darija(base, new)
    audit_adapters()
