## Benchmark

Measured on 2026-12-08 against the PyTorch model in [RE-USE-Lite-Inworld](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) (commit `cf82b44`) on CPU: eight noisy speech clips (LibriTTS-R test-clean speakers mixed with MUSAN noise at 0 to 10 dB, 3 to 11 s), whole clips, signal-to-difference ratio of the enhanced output (higher means closer; at 40 dB the difference is 1% of the signal's amplitude).

| Format | Minimum | Mean |
|---|---:|---:|
| MLX (`model.safetensors`, mlx-audio) | 65.8 dB | 72.3 dB |

The output matches PyTorch closely, so the quality results on the [RE-USE-Lite-Inworld card](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) apply to this copy. Script: `scripts/check_formats.py` in [lvw-clone](https://github.com/Gitguy268/lvw-clone); raw numbers in `bench-sweep/results/reuse-inworld-formats.json` there.
