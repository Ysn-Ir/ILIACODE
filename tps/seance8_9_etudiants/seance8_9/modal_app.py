"""
ILIACODE on Modal - complete cloud execution pipeline.

Put this file in iliacode/seance8_9/ (next to affiner.py, client.py, mesurer.py,
audit_iliacode.py, paires.json, jeu_test.json, lexique.txt, mis_de_cote/ ...) and run
from that folder.

Commands:
    modal run modal_app.py::fetch                       # download the model once to volume (CPU)
    modal run modal_app.py::check                       # audit + tokenisation dry-run (CPU) -> audit.txt
    modal run modal_app.py::train --preset attn16       # single training run (L4 GPU)
    modal run modal_app.py::train --preset attn16 --run smoke --extra="--limit 8"
    modal run modal_app.py::ladder                      # baseline, opt, attn16, full16 in parallel (L4)
    modal run modal_app.py::evaluate --adapters "baseline,opt,attn16,full16"
    modal run modal_app.py::evaluate --adapters "attn16:epochs"
    modal run modal_app.py::script --name fertilite.py --args "tokeniseur"

Persistent Volume "iliacode":
    /vol/models/<model>            weights (downloaded once)
    /vol/adapters/<run>/           best adapter, epochs/, run_config.json
    /vol/evals/<tag>/              full mesurer output per model + summary.json
    /vol/evals/results.jsonl       one line per evaluated model
"""
import hashlib
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_NAME = MODEL_ID.split("/")[1]
VLLM_VERSION = "0.34.0"
PEFT_VERSION = "0.21.2"
GPU = "L4"

volume = modal.Volume.from_name("iliacode", create_if_missing=True)
VOL = {"/vol": volume}
IGNORE = ["__pycache__", "*.pyc", "adaptateur*", "*.log", "prompt.py"]


def with_code(image):
    return image.run_commands("ln -sfn /vol/models /modeles").add_local_dir(
        HERE, remote_path="/app", ignore=IGNORE)


base = modal.Image.debian_slim(python_version="3.12")
cpu_image = with_code(base.pip_install("transformers", "huggingface_hub", "tokenizers", "jinja2"))
train_image = with_code(base.pip_install(
    "torch", "transformers", "accelerate", f"peft=={PEFT_VERSION}", "huggingface_hub", "jinja2"))
vllm_image = with_code(base.pip_install(f"vllm=={VLLM_VERSION}"))

app = modal.App("iliacode")


def model_dir():
    d = Path("/vol/models") / MODEL_NAME
    if not (d / "config.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, local_dir=str(d))
        volume.commit()
    return str(d)


def stream(cmd, **kw):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, cwd=kw.pop("cwd", "/app"), **kw)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return p.wait(), "".join(lines)


def sha(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else None


PATTERNS = {
    "reponses": r"taux de réponses\s+(\d+/\d+)",
    "pass1": r"pass@1\s+(\d+/\d+)",
    "maison": r"manière maison\s+(\d+/\d+)",
    "ppl": r"perplexité\s+2\^[\d.]+ = ([\d.]+), sur (\d+) tokens",
}


def parse_summary(out):
    res = {}
    for key, pat in PATTERNS.items():
        m = re.search(pat, out)
        res[key] = None if not m else (m.group(1) if key != "ppl" else float(m.group(1)))
    m = re.search(PATTERNS["ppl"], out)
    res["ppl_tokens"] = int(m.group(2)) if m else None
    return res


def expand_adapters(specs):
    out = []
    for s in specs:
        if s.endswith(":epochs"):
            root = Path("/vol/adapters") / s[:-len(":epochs")] / "epochs"
            out += [f"{s[:-len(':epochs')]}/epochs/{d.name}" for d in sorted(root.glob("epoch_*"))]
        else:
            out.append(s)
    return out


def wait_ready(proc, log_path, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited early:\n" + Path(log_path).read_text()[-3000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3)
            return round(time.time() - t0)
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM not ready after %ds:\n%s" % (timeout, Path(log_path).read_text()[-3000:]))


@app.function(image=cpu_image, volumes=VOL, timeout=3600)
def fetch_model() -> str:
    volume.reload()
    return model_dir()


@app.function(image=cpu_image, volumes=VOL, timeout=1800)
def check_remote() -> str:
    volume.reload()
    m = model_dir()
    _, a = stream([sys.executable, "audit_iliacode.py", m])
    _, d = stream([sys.executable, "affiner.py", m, "/tmp/dry", "--dry-run"])
    text = f"##### audit_iliacode.py\n{a}\n##### affiner.py --dry-run\n{d}"
    Path("/vol/evals").mkdir(parents=True, exist_ok=True)
    Path("/vol/evals/audit.txt").write_text(text, encoding="utf-8")
    volume.commit()
    return text


@app.function(image=train_image, gpu=GPU, volumes=VOL, timeout=3 * 3600)
def train_remote(preset: str = "attn16", run: str = "", extra: str = "") -> str:
    volume.reload()
    out = f"/vol/adapters/{run or preset}"
    code, _ = stream([sys.executable, "affiner.py", model_dir(), out, "--preset", preset,
                      *shlex.split(extra)])
    volume.commit()
    if code:
        raise RuntimeError(f"affiner.py exited with {code}")
    return out


@app.function(image=vllm_image, gpu=GPU, volumes=VOL, timeout=3 * 3600)
def eval_remote(adapters: list, tag: str = "", max_model_len: int = 4096) -> dict:
    volume.reload()
    m = model_dir()
    adapters = expand_adapters(adapters)
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    outdir = Path("/vol/evals") / tag
    outdir.mkdir(parents=True, exist_ok=True)

    specs, ranks = [], []
    for a in adapters:
        cfg = json.loads((Path("/vol/adapters") / a / "adapter_config.json").read_text())
        ranks.append(cfg["r"])
        specs.append(("a_" + re.sub(r"[^A-Za-z0-9]+", "_", a).strip("_"), f"/vol/adapters/{a}"))
    key = secrets.token_hex(16)
    cmd = ["vllm", "serve", m, "--served-model-name", "moteur", "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", "0.9", "--max-num-seqs", "32", "--host", "127.0.0.1",
           "--api-key", key]
    if specs:
        rank = next(v for v in (16, 32, 64, 128, 256) if v >= max(ranks))
        cmd += ["--enable-lora", "--max-lora-rank", str(rank), "--max-cpu-loras", str(len(specs)),
                "--lora-modules", *[f"{n}={p}" for n, p in specs]]
    log = "/tmp/vllm.log"
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            env={**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
    results = {}
    try:
        print("vLLM ready after", wait_ready(proc, log), "s; models:", ["moteur"] + [n for n, _ in specs])
        env = {**os.environ, "CLE_ILIACODE": key}
        for label, name in [("base", "moteur")] + [(a, n) for a, (n, _) in zip(adapters, specs)]:
            print(f"--- mesurer.py {name}  ({label})", flush=True)
            r = subprocess.run([sys.executable, "mesurer.py", name], cwd="/app", env=env,
                               capture_output=True, text=True, timeout=3600)
            (outdir / f"{re.sub(r'[^A-Za-z0-9]+', '_', label)}.txt").write_text(
                r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
            res = parse_summary(r.stdout) if r.returncode == 0 else {"error": r.stderr[-500:]}
            results[label] = res
            print(json.dumps(res, ensure_ascii=False), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()

    meta = dict(tag=tag, model=MODEL_ID, vllm=VLLM_VERSION, max_model_len=max_model_len,
                client_sha=sha("/app/client.py"), mesurer_sha=sha("/app/mesurer.py"),
                jeu_test_sha=sha("/app/jeu_test.json"), results=results)
    (outdir / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    with open("/vol/evals/results.jsonl", "a", encoding="utf-8") as f:
        for label, res in results.items():
            f.write(json.dumps({"tag": tag, "label": label, **res,
                                "client_sha": meta["client_sha"], "jeu_test_sha": meta["jeu_test_sha"]},
                               ensure_ascii=False) + "\n")
    volume.commit()
    return meta


def _run_script(name, args):
    volume.reload()
    model_dir()
    code, out = stream([sys.executable, name, *shlex.split(args)])
    volume.commit()
    return code, out


@app.function(image=train_image, volumes=VOL, timeout=3600)
def script_cpu(name: str, args: str = ""):
    return _run_script(name, args)


@app.function(image=train_image, gpu=GPU, volumes=VOL, timeout=3 * 3600)
def script_gpu(name: str, args: str = ""):
    return _run_script(name, args)


@app.local_entrypoint()
def fetch():
    print("model at", fetch_model.remote())


@app.local_entrypoint()
def check():
    text = check_remote.remote()
    Path("audit.txt").write_text(text, encoding="utf-8")
    print("\nsaved audit.txt locally (and in the Volume at evals/audit.txt)")


@app.local_entrypoint()
def train(preset: str = "attn16", run: str = "", extra: str = ""):
    print("adapter in Volume:", train_remote.remote(preset, run, extra))


@app.local_entrypoint()
def ladder(presets: str = "baseline,opt,attn16,full16", extra: str = ""):
    names = [p.strip() for p in presets.split(",") if p.strip()]
    for out in train_remote.starmap([(p, p, extra) for p in names]):
        print("done:", out)


@app.local_entrypoint()
def evaluate(adapters: str = "", tag: str = "", max_model_len: int = 4096):
    meta = eval_remote.remote([a.strip() for a in adapters.split(",") if a.strip()], tag, max_model_len)
    print(f"\n{'model':38} {'réponses':>9} {'pass@1':>7} {'maison':>7} {'ppl':>6}")
    for label, r in meta["results"].items():
        if "error" in r:
            print(f"{label:38} ERROR {r['error'][:80]}")
        else:
            print(f"{label:38} {r['reponses']:>9} {r['pass1']:>7} {r['maison']:>7} {r['ppl']:>6}")
    print(f"\nclient {meta['client_sha']} | mesurer {meta['mesurer_sha']} | jeu_test {meta['jeu_test_sha']}"
          f" | saved: evals/{meta['tag']}/")


@app.local_entrypoint()
def script(name: str, args: str = "", gpu: bool = False):
    code, out = (script_gpu if gpu else script_cpu).remote(name, args)
    print("exit code:", code)
