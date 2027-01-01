"""Train the speaker encoder on Modal within a fixed budget.

    uvx --python 3.12 --from modal==1.6.4 modal run cloud.py --action upload
    uvx --python 3.12 --from modal==1.6.4 modal run --detach cloud.py --action train --hours 1.5 --args "--contrast 0.2 ..."

Tests: clone on the C++ server of ZONOS3-Mini, score, and bring the scores back to evalset/<set>/scores-cloud/.

    modal run cloud.py --action upload-tests
    modal run cloud.py --action score --args "gate-other:half-clean,old-clean"
    modal run cloud.py --action embed --args "dev-room,libritts-other"
    modal run cloud.py --action clone --args "dev-room,libritts-other:old-noisy,fuse-old@4a"
"""
import json
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "data/modal-ledger.json"
BUDGET = 20.0                         # dollars for this project, every run is counted at its maximum
GPU, RATE = "A100-40GB", 2.19 + 8 * .0473 + 32 * .008
R = "/root/lvw-clone"
app = modal.App("lvw-clone-encoder")
ours = modal.Volume.from_name("lvw-clone", create_if_missing=True)
speech = modal.Volume.from_name("lvw-v2")  # VoiceBank-DEMAND and rooms, only read here
image = (modal.Image.debian_slim("3.12").apt_install("libsndfile1")
         .pip_install("torch==2.10.0", "torchaudio==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("numpy", "scipy", "soundfile", "safetensors", "einops"))
if modal.is_local():
    skip = ["**/._*", "**/__pycache__"]
    image = (image.add_local_dir(HERE / "lvw_clone", f"{R}/lvw_clone", ignore=skip)
             .add_local_dir(HERE / "upstream/ZONOS3-Mini/model/src", f"{R}/upstream/ZONOS3-Mini/model/src", ignore=skip)
             .add_local_dir(HERE / "models/zonos3-mini/speaker_encoders", f"{R}/models/zonos3-mini/speaker_encoders", ignore=skip))


@app.function(image=image, gpu=GPU, cpu=(8, 8), memory=(32768, 32768), volumes={"/ours": ours, "/shared": speech.read_only()}, timeout=3 * 3600, retries=0)
def train(hours: float, args: str):
    subprocess.run(f"mkdir -p {R}/data /tmp/reuse/upload && cp -r /ours/encoder {R}/data/ && cp /shared/speech/*.i16 /shared/speech/rooms.* /shared/speech/speech.json /tmp/reuse/upload/",
                   shell=True, check=True)
    import os
    subprocess.run(["python", "-u", "-m", "lvw_clone.train_encoder", "--hours", str(hours), "--workers", "15", *args.split()],
                   cwd=R, check=True, timeout=(hours + .3) * 3600, env={**os.environ, "LVW_REUSE_DATA": "/tmp/reuse"})


ZONOS = "/opt/zonos"
TEST_RATE = .80 + 4 * .0473 + 16 * .008
GGUF_SHA = {"backbone-ptq": "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
            "zac-keep2": "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd"}
scorer = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
          .apt_install("git", "curl", "ffmpeg", "libsndfile1", "build-essential")
          .pip_install("torch==2.10.0", "torchaudio==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
          .pip_install("transformers==5.27.1", "speechmos==0.0.1.1", "librosa==1.0.1", "onnxruntime==1.32.0", "openai-whisper==20250625",
                       "soundfile==0.14.0", "safetensors", "einops", "cmake", "huggingface_hub")
          .run_commands("python -c \"import whisper; whisper._download(whisper._MODELS['turbo'], '/root/.cache/whisper', False)\"",
                        "python -c \"from transformers import WavLMForXVector, AutoFeatureExtractor as F; n='microsoft/wavlm-base-plus-sv'; "
                        "WavLMForXVector.from_pretrained(n); F.from_pretrained(n)\""))
cloner = (scorer
          .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
                        f"git clone -q https://github.com/Zyphra/ZONOS3-Mini {ZONOS} && cd {ZONOS} && git checkout -q 77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74"
                        " && git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm")
          .run_commands(f"cd {ZONOS}/servers/ggml && . /root/.cargo/env && cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=89"
                        " -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 8 --target zonos3-server",
                        "hf download Zyphra/ZONOS3-Mini gguf/backbone-ptq.gguf gguf/zac-keep2.gguf --local-dir /opt/models",
                        *(f"echo '{h}  /opt/models/gguf/{n}.gguf' | sha256sum -c" for n, h in GGUF_SHA.items())))
if modal.is_local():
    def code(im):
        return (im.add_local_dir(HERE / "lvw_clone", f"{R}/lvw_clone", ignore=skip)
                .add_local_dir(HERE / "upstream/ZONOS3-Mini/model/src", f"{R}/upstream/ZONOS3-Mini/model/src", ignore=skip)
                .add_local_dir(HERE / "models/zonos3-mini/speaker_encoders", f"{R}/models/zonos3-mini/speaker_encoders", ignore=skip))
    scorer, cloner = code(scorer), code(cloner)
TEST = dict(gpu="L4", cpu=(4, 4), memory=(16384, 16384), volumes={"/ours": ours}, retries=0, max_containers=8)


def voices(*args):
    Path(f"{R}/evalset").exists() or Path(f"{R}/evalset").symlink_to("/ours/evalset")
    subprocess.run(["python", "-u", "-m", "lvw_clone.eval_voices", *args], cwd=R, check=True)


def scores(sets, cond):
    for s in sets:
        voices("score", s, "--wer", "--conds", cond)
    return {s: Path(f"{R}/evalset/{s}/scores/{cond}.json").read_text() for s in sets}


@app.function(image=scorer, timeout=18 * 60, **TEST)
def score(sets, cond):
    return scores(sets, cond)


@app.function(image=scorer, timeout=10 * 60, **TEST)
def embed(sets):
    for s in sets:
        voices("embed", s, "--model", "/ours/encoder-v2.safetensors")
        for tag in ("4a", "4b"):
            voices("embed", s, "--model", f"/ours/runs/enc{tag}/resume.pt", "--tag", tag)


@app.function(image=cloner, timeout=30 * 60, **TEST)
def clone(sets, cond):
    import urllib.request
    server = subprocess.Popen([f"{ZONOS}/servers/ggml/build/zonos3-server", "/opt/models/gguf/backbone-ptq.gguf", "--gpu", "--batch", "4"])
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen("http://127.0.0.1:1919/v2/capabilities", timeout=5).read()
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit("the voice server stopped")
                time.sleep(1)
        for s in sets:
            t = time.time()
            voices("tts", s, "--conds", cond)
            print(s, cond, "cloned in", round(time.time() - t), "s", flush=True)
    finally:
        server.terminate()
        server.wait()
    return scores(sets, cond)


def book(hours, rate, args):
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    cost = rate * hours
    used = sum(r["max"] for r in ledger)
    if used + cost > BUDGET:
        raise SystemExit(f"not started: ${used:.2f} booked plus ${cost:.2f} is over ${BUDGET:.2f}")
    ledger.append(dict(at=time.strftime("%d-%m %H:%M"), hours=round(hours, 2), args=args, max=round(cost, 2)))
    LEDGER.write_text(json.dumps(ledger, indent=1))
    print(f"at most ${cost:.2f}, ${used:.2f} booked before")


def tests(action, args):
    sets, _, conds = args.partition(":")
    sets, conds = sets.split(","), conds.split(",")
    if action == "embed":
        book(1 / 6, TEST_RATE, f"embed {args}")
        return embed.remote(sets)
    fn, hours = (score, .3) if action == "score" else (clone, .5)
    book(hours * len(conds), TEST_RATE, f"{action} {args}")
    failed = []
    for cond, r in zip(conds, fn.starmap([(sets, c) for c in conds], return_exceptions=True)):
        if isinstance(r, BaseException):
            failed.append(cond)
            print("FAILED", cond, repr(r)[:300])
            continue
        for s, text in r.items():
            out = HERE / "evalset" / s / "scores-cloud"
            out.mkdir(exist_ok=True)
            (out / f"{cond}.json").write_text(text)
    if failed:
        raise SystemExit(f"failed: {failed}")


@app.local_entrypoint()
def main(action: str, hours: float = .1, args: str = ""):
    if action == "upload-tests":
        with ours.batch_upload(force=True) as up:
            up.put_file(HERE / "out/encoder/model.safetensors", "/encoder-v2.safetensors")
            for s, dirs in (("gate-other", ("ref_clean", "voices")), ("dev-room", ("ref_clean", "ref_noisy", "ref_reuse")),
                            ("libritts-other", ("ref_clean", "ref_noisy", "ref_reuse"))):
                es = HERE / "evalset" / s
                for f in [es / "items.jsonl", *(f for d in dirs for f in sorted((es / d).rglob("*.wav")) if not f.name.startswith("._"))]:
                    up.put_file(f, f"/evalset/{s}/{f.relative_to(es)}")
        return print("uploaded")
    if action in ("score", "embed", "clone"):
        return tests(action, args)
    if action == "upload":
        with ours.batch_upload(force=True) as up:
            for f in sorted((HERE / "data/encoder").rglob("*")):
                if f.suffix in (".i16", ".json") and not f.name.startswith("._"):
                    up.put_file(f, f"/encoder/{f.relative_to(HERE / 'data/encoder')}")
            up.put_file(HERE / "runs/enc3/start.pt", "/start.pt")
        return print("uploaded")
    book(hours + .3, RATE, args)
    train.remote(hours, args)
