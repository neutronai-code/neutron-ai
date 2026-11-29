import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # Hadron GRPO on molab's free GPU: start from the SFT2 merged model and train on the 612 tasks Mellum
    # sometimes solves. This is separate from molab_hadron_train.py (SFT) and molab_train.py (Quark FIM).
    # Upload rl_tasks_Mellum2.1-12B-A2.5B-Thinking-32k.jsonl; it stays in this session and is not published.
    # SMOKE = True uses only the first 50 tasks for a quick generation/reward/checkpoint/resume test.
    import marimo as mo

    token = mo.ui.text(kind="password", label="Hugging Face token (hf_...)", full_width=True)
    data_file = mo.ui.file(label="RL tasks: rl_tasks_Mellum2.1-12B-A2.5B-Thinking-32k.jsonl",
                           filetypes=[".jsonl"], kind="button")
    code_file = mo.ui.file(label="Updated train.py (optional once GRPO support is on GitHub main)",
                           filetypes=[".py"], kind="button")
    start = mo.ui.run_button(label="Start GRPO")
    mo.vstack([token, data_file, code_file, start])
    return mo, start, token, data_file, code_file


@app.cell
def _(mo, start, token, data_file, code_file):
    import json
    import os
    import re
    import shutil
    import subprocess
    import sys
    import time
    import urllib.request
    import zipfile

    import torch

    mo.stop(not start.value, mo.md("Paste your HF token and upload the 612-task RL JSONL, then click Start GRPO."))
    assert token.value.strip().startswith("hf_"), "Paste your Hugging Face token first"
    assert torch.cuda.is_available(), "No GPU: turn it on with the notebook specs button at the top, then rerun"
    assert data_file.value, "Upload rl_tasks_Mellum2.1-12B-A2.5B-Thinking-32k.jsonl first"

    MODEL = "neutronai-code/Hadron-Mellum2.1-12B-A2.5B-sft2"  # start from the good native-mix checkpoint
    REPO = "neutronai-code/Hadron-Mellum2.1-12B-A2.5B-rl1"   # merged model + checkpoints; smoke uploads nothing
    MAX_SEQ_LEN = 32768  # match the benchmark's 32K context: long reasoning must not be cut off
    NUM_GENERATIONS = 4
    LR = "5e-6"
    EPOCHS = 1
    SMOKE = True  # run this first; after it passes, set False and rerun for the full curriculum
    SMOKE_TASKS = 50
    MAX_MIN = 360
    work = os.path.abspath("hadron_rl_work")
    os.makedirs(work, exist_ok=True)

    raw = data_file.contents()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    assert rows and all("prompt" in r and "test" in r for r in rows), "This is not the RL task JSONL"
    if SMOKE:
        rows = rows[:SMOKE_TASKS]
    # GRPO: one optimizer step consumes ONE task with NUM_GENERATIONS rollouts (batch 1 x accumulation G).
    steps = len(rows) * EPOCHS
    data = os.path.join(work, "rl_tasks.jsonl")
    with open(data, "wb") as f:
        f.write(raw if not SMOKE else "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))
    print(f"{len(rows)} RL tasks | {NUM_GENERATIONS} generations | {steps} optimizer steps "
          f"({steps * NUM_GENERATIONS} rollouts) | lr={LR}", flush=True)
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)

    # 1. Dependencies: the versions pinned by uv.lock. GRPO uses TRL's Transformers generation (no vLLM required).
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.17.0", "peft==0.21.3",
                    "trl==1.15.0", "datasets", "accelerate"], check=True)

    # 2. NeutronAI's public code. Uploading train.py above overlays the local version if needed.
    code = os.path.join(work, "neutron-ai-main")
    shutil.rmtree(code, ignore_errors=True)
    zpath = os.path.join(work, "code.zip")
    urllib.request.urlretrieve("https://github.com/neutronai-code/neutron-ai/archive/refs/heads/main.zip", zpath)
    zipfile.ZipFile(zpath).extractall(work)
    if code_file.value:
        source = code_file.contents().decode("utf-8")
        assert "def load_plain_lora" in source and '"fim-sft", "sft", "grpo"' in source, "That file is not this repo's train.py"
        with open(os.path.join(code, "train.py"), "w", encoding="utf-8") as f:
            f.write(source)
        print("Using the uploaded train.py", flush=True)
    else:
        print("Using train.py from GitHub main", flush=True)

    # 3. Train. Checkpoints go to REPO during the real run, and train.py uploads the merged model at the end.
    env = dict(os.environ, HF_TOKEN=token.value.strip(), PYTHONUNBUFFERED="1")
    keep = re.compile(r"NeutronAI|BudgetGuard|'loss'|train_runtime|Finished|Traceback|Error\b|Exception|"
                      r"Killed|out of memory|OutOfMemory")
    log_path = os.path.join(work, "train.log")

    def train(n_steps, out, push, save_steps, max_min):
        args = [sys.executable, "-u", "train.py", "--mode", "grpo", "--model", MODEL,
                "--data", data, "--steps", str(n_steps), "--max-minutes", str(max_min),
                "--max-seq-len", str(MAX_SEQ_LEN), "--num-generations", str(NUM_GENERATIONS),
                "--thinking", "on", "--load-in-4bit", "no", "--out", out, "--resume",
                "--save-steps", str(save_steps), "--lr", LR, *(["--push-hf", push] if push else [])]
        bar = re.compile(rf"\d+/{n_steps} \[")
        proc = subprocess.Popen(args, cwd=code, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        last_bar, buf = 0.0, b""
        try:
            with open(log_path, "ab") as log:
                for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                    log.write(chunk)
                    log.flush()
                    *lines, buf = re.split(rb"[\r\n]", buf + chunk)
                    for raw_line in lines:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if bar.search(line):
                            if time.time() - last_bar > 120:
                                print(line, flush=True)
                                last_bar = time.time()
                        elif line and keep.search(line):
                            print(line, flush=True)
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
        print(f"train.py exited with code {proc.returncode} (full log: {log_path})", flush=True)
        if proc.returncode:
            with open(log_path, "rb") as f:
                print(b"\n".join(re.split(rb"[\r\n]+", f.read())[-40:]).decode("utf-8", "replace"))
        return proc.returncode

    if SMOKE:
        smoke = os.path.join(work, "smoke")
        shutil.rmtree(smoke, ignore_errors=True)
        print("== GRPO smoke, part 1: 2 steps, then a checkpoint", flush=True)
        ok = train(2, smoke, "", 2, 0) == 0
        print("== GRPO smoke, part 2: resume that checkpoint, 2 more steps", flush=True)
        ok = ok and train(4, smoke, "", 2, 0) == 0
        print("\nGRPO smoke passed: set SMOKE = False for the full curriculum." if ok else
              "\nGRPO smoke FAILED: see the error above.", flush=True)
    else:
        train(steps, os.path.join(work, "run"), REPO, max(1, steps // 4), MAX_MIN)


if __name__ == "__main__":
    app.run()
