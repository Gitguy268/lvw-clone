"""KL divergence of a quantized LM against its BF16 model, the way llama-perplexity --kl-divergence measures it.

  lm_kld.py ref BASE_REPO WORK            reference log-probs from the BF16 model (PyTorch, MPS) -> WORK/
  lm_kld.py mlx VARIANT_REPO WORK         an MLX variant against WORK/ -> JSON line
  lm_kld.py ov  VARIANT_REPO WORK [SUB]   an OpenVINO variant (optimum-intel, CPU), SUB = folder in the repo

Text: the base repo's calibration/heldout.txt, tokenized once with the base tokenizer (special tokens added as the
tokenizer does by default). Chunks of 512 tokens, at most 32; when the tokenizer adds a BOS, the first token of every
chunk is replaced by BOS (llama.cpp does the same). Only the second half is scored: the logits at positions 256..510,
255 per chunk, as llama.cpp's `first = n_ctx/2`. Reported: mean KLD(BF16 || variant), 99th percentile, same top-1
token %, and generation speed (tok/s, 128 new tokens, greedy).
"""
import json, os, sys, time
import numpy as np

N_CTX, MAX_CHUNKS = 512, 32
FIRST = N_CTX // 2
mode, repo, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)


def chunks_from(base):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    text = open(hf_hub_download(base, "calibration/heldout.txt")).read()
    ids = tok(text).input_ids
    bos = tok.bos_token_id if (tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id) else None
    n = min(MAX_CHUNKS, len(ids) // N_CTX)
    ch = np.array(ids[: n * N_CTX], dtype=np.int64).reshape(n, N_CTX)
    if bos is not None:
        ch[:, 0] = bos
    return ch, bos


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return (x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))).astype(np.float32)


def compare(logits_fn, info):
    meta = json.load(open(f"{work}/meta.json"))
    ch = np.load(f"{work}/chunks.npy")
    kl_all, same = [], 0
    t0 = time.time()
    for i, c in enumerate(ch):
        ref = np.load(f"{work}/ref-{i:02d}.npy")
        q = logsoftmax(logits_fn(c)[FIRST:N_CTX - 1])
        v = min(ref.shape[-1], q.shape[-1])  # padded vocabularies: compare the shared part
        p = np.exp(ref[:, :v].astype(np.float64))
        kl_all.append((p * (ref[:, :v] - q[:, :v])).sum(-1))
        same += int((ref[:, :v].argmax(-1) == q[:, :v].argmax(-1)).sum())
    kl = np.concatenate(kl_all)
    info.update(base=meta["base"], chunks=len(ch), scored_tokens=int(kl.size), kld_mean=float(kl.mean()),
                kld_p99=float(np.percentile(kl, 99)), same_top1=float(same / kl.size), eval_s=round(time.time() - t0, 1))
    return info


if mode == "ref":
    import torch
    from transformers import AutoModelForCausalLM
    ch, bos = chunks_from(repo)
    np.save(f"{work}/chunks.npy", ch)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
    except (ValueError, KeyError):  # vision-language models: text-only through the full model
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
    for i, c in enumerate(ch):
        with torch.no_grad():
            lg = m(torch.from_numpy(c)[None].to(dev)).logits[0].float().cpu().numpy()
        np.save(f"{work}/ref-{i:02d}.npy", logsoftmax(lg[FIRST:N_CTX - 1]))
        if dev == "mps":
            torch.mps.empty_cache()
    from huggingface_hub import HfApi
    json.dump({"base": repo, "commit": HfApi().model_info(repo).sha, "bos": bos, "chunks": len(ch), "dtype": "bfloat16", "device": dev},
              open(f"{work}/meta.json", "w"))
    print("ref done", repo, len(ch), "chunks")

elif mode == "mlx":
    import mlx.core as mx
    from mlx_lm import load, generate
    from huggingface_hub import HfApi
    try:
        m, tk = load(repo, tokenizer_config={"trust_remote_code": True}, trust_remote_code=True)
        fn = lambda c: np.array(m(mx.array(c[None]))[0].astype(mx.float32))
    except Exception as e:  # vision-language models: mlx-vlm, text only through the language model
        print("mlx-lm could not load it, using mlx-vlm:", repr(e)[:200], file=sys.stderr)
        from mlx_vlm import load as vload, generate as vgen
        vm, proc = vload(repo, trust_remote_code=True)
        def fn(c):
            out = vm.language_model(mx.array(c[None]))
            lg = out.logits if hasattr(out, "logits") else out
            return np.array(lg[0].astype(mx.float32))
        info = compare(fn, {"variant": repo, "commit": HfApi().model_info(repo).sha, "runtime": "mlx-vlm (text only)"})
        tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        prompt = "The sky is blue because"
        vgen(vm, proc, prompt, max_tokens=8, verbose=False)
        t0 = time.time(); r = vgen(vm, proc, prompt, max_tokens=128, verbose=False); dt = time.time() - t0
        info["tok_s"] = round(getattr(r, "generation_tps", None) or len(tok.encode(r.text if hasattr(r, "text") else r)) / dt, 1)
        print(json.dumps(info)); sys.exit()
    info = compare(fn, {"variant": repo, "commit": None if os.path.isdir(repo) else HfApi().model_info(repo).sha, "runtime": "mlx-lm"})
    prompt = tk.apply_chat_template([{"role": "user", "content": "Explain in a few sentences why the sky is blue."}], add_generation_prompt=True, tokenize=False) if tk.chat_template else "The sky is blue because"
    generate(m, tk, prompt=prompt, max_tokens=8)
    t0 = time.time(); out = generate(m, tk, prompt=prompt, max_tokens=128); dt = time.time() - t0
    info["tok_s"] = round(len(tk.encode(out)) / dt, 1)
    print(json.dumps(info))

elif mode == "ov":
    from optimum.intel import OVModelForCausalLM
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer
    sub = sys.argv[4] if len(sys.argv) > 4 else ""
    d = snapshot_download(repo, allow_patterns=[f"{sub}/*" if sub else "*"])
    d = os.path.join(d, sub) if sub else d
    m = OVModelForCausalLM.from_pretrained(d, device="CPU", trust_remote_code=True, ov_config={"CACHE_DIR": ""})
    import torch
    def fn(c):
        with torch.no_grad():
            return m(input_ids=torch.from_numpy(c)[None], attention_mask=torch.ones(1, len(c), dtype=torch.long)).logits[0].float().numpy()
    info = compare(fn, {"variant": repo + (f"/{sub}" if sub else ""), "commit": HfApi().model_info(repo).sha, "runtime": "openvino CPU"})
    tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
    ids = tok("The sky is blue because", return_tensors="pt")
    m.generate(**ids, max_new_tokens=8, do_sample=False)
    t0 = time.time(); g = m.generate(**ids, max_new_tokens=128, min_new_tokens=128, do_sample=False); dt = time.time() - t0
    info["tok_s"] = round((g.shape[1] - ids.input_ids.shape[1]) / dt, 1)
    print(json.dumps(info))
