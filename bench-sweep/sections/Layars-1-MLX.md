## Benchmark

Checked on 2026-12-08: all 2 tensors in this repo (1 file) are identical, value for value, to the original checkpoint in [Layars-1](https://huggingface.co/Lucasgitguy-co/Layars-1) at commit `fafaeb8`. 1 of them are stored in a different axis order for MLX (channels-last convolutions); the values are the same. Because the weights are the same, the results on the [Layars-1 card](https://huggingface.co/Lucasgitguy-co/Layars-1) apply to this MLX copy unchanged. Script: [verify_container.py / verify_pair.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
