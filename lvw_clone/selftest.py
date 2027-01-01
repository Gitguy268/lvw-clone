"""Checks that need no model files (CI): WER, the bootstraps, the fused voice and the training distance."""
import numpy as np
import torch

from lvw_clone.eval_clone import bootstrap, wer
from lvw_clone.eval_voices import fuse, interval
from lvw_clone.train import distance

assert wer("the cat sat", "The cat sat.") == 0
assert abs(wer("the cat sat", "the bat sat down") - 2 / 3) < 1e-9
assert wer("a b", "") == 1
lo, hi = bootstrap([1.0, 1.2, 0.9, 1.1], [0.5, 0.6, 0.4, 0.5])
assert 0.4 < lo <= hi < 0.7, (lo, hi)
m, lo, hi = interval([[.5, .6, .4, .5]] * 3, [[.1, .2, .1, .1]] * 3, ["a", "a", "b", "b"])
assert lo <= m <= hi and abs(m - .375) < 1e-6 and lo > 0, (m, lo, hi)
a, b = torch.tensor([[3., 0.]]), torch.tensor([[0., 1.]])
assert torch.allclose(fuse(a, b), torch.full((1, 2), 2 ** .5)) and torch.allclose(fuse(a, a), a)  # mean direction, mean length
x = torch.randn(2, 16000) * 0.1
assert float(distance(x, x)) < 1e-4 < float(distance(x * 0.5, x))
assert np.isfinite(float(distance(torch.zeros(1, 16000), x[:1])))
print("selftest ok")
