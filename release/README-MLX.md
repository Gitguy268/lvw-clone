---
license: apache-2.0
base_model: Lucasgitguy-co/LvW-Clone
pipeline_tag: audio-to-audio
library_name: mlx-audio
tags:
- mlx
- speech-enhancement
- voice-cloning
---

# LvW-Clone cleaner MLX

An MLX copy (fp32) of the [LvW-Clone](https://huggingface.co/Lucasgitguy-co/LvW-Clone) cleaner for [mlx-audio](https://github.com/Blaizzy/mlx-audio) on Apple silicon. It cleans a voice sample before ZONOS3-Mini clones it.

Release gate: FAILED. Cloning from the cleaned sample did not beat cloning from the noisy sample on speaker similarity. The main card has every score and what they mean.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

```python
import numpy as np, soundfile as sf
from mlx_audio.sts import load

model = load("Lucasgitguy-co/LvW-Clone-MLX")
x, sr = sf.read("noisy-sample.wav", dtype="float32")
y = model.generate(x, sample_rate=sr, chunk_seconds=None)
sf.write("cleaned.wav", np.array(y.audio, dtype=np.float32), y.sample_rate)
```

Against PyTorch on CPU over eight test clips: 66.4 dB minimum, 72.1 dB mean.

Apache-2.0. The weights derive from NVIDIA's RE-USE (OpenMDW-1.1, copy in `LICENSE-OpenMDW`); see `NOTICE`. Copyright 2026 Lucas Van De Weerd.
