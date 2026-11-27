"""
Modal launcher for affiner.py.  Put this file next to affiner.py, client.py,
lexique.txt and paires.json (iliacode/seance8_9/) and run from that folder:

    modal run modal_train.py --preset baseline
    modal run modal_train.py --preset opt
    modal run modal_train.py --preset attn16
    modal run modal_train.py --preset full16
    modal run modal_train.py --preset attn16 --run smoke --extra="--limit 8"
    modal run modal_train.py --preset attn16 --run final --extra="--val-frac 0 --epochs 3"

Artifacts live on the persistent Volume "iliacode":
    /vol/models/Qwen2.5-Coder-7B-Instruct   (downloaded once)
    /vol/adapters/<run>/                    (best adapter + epochs/ + run_config.json)

Fetch an adapter locally:
    modal volume get iliacode adapters/attn16 ./adapters/attn16
"""
import shlex
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

volume = modal.Volume.from_name("iliacode", create_if_missing=True)

# peft is pinned to the version recorded in the notebook. torch/transformers are NOT
# pinned yet: run_config.json records the versions actually used; freeze them here
# after the first successful run.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "accelerate", "peft==0.21.2", "huggingface_hub")
    .add_local_file(HERE / "affiner.py", "/app/affiner.py")
    .add_local_file(HERE / "client.py", "/app/client.py")
    .add_local_file(HERE / "lexique.txt", "/app/lexique.txt")
    .add_local_file(HERE / "paires.json", "/app/paires.json")
)
app = modal.App("iliacode-train", image=image)


@app.function(gpu="L4", timeout=3 * 60 * 60, volumes={"/vol": volume})
def train(preset: str = "attn16", run: str = "", extra: str = "") -> str:
    from huggingface_hub import snapshot_download

    model_dir = "/vol/models/" + MODEL_ID.split("/")[1]
    if not Path(model_dir, "config.json").exists():
        snapshot_download(MODEL_ID, local_dir=model_dir)   # public model; add a Secret if needed
        volume.commit()

    out = f"/vol/adapters/{run or preset}"
    cmd = ["python", "/app/affiner.py", model_dir, out, "--preset", preset, *shlex.split(extra)]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd="/app")
    volume.commit()
    return out


@app.local_entrypoint()
def main(preset: str = "attn16", run: str = "", extra: str = ""):
    print("adapter saved in Volume path:", train.remote(preset, run, extra))
