"""phlatent: Persistent Homology for LLM latent spaces & alignment training dynamics.

The package is split into a *heavy* half and a *light* half:

- ``phlatent.extract`` and ``phlatent.train`` are the ONLY modules that import
  torch / transformers. They run model forward passes and fine-tuning (GPU/MPS).
- ``phlatent.topology`` and ``phlatent.analysis`` are pure (numpy/scipy/sklearn).
  They read saved activations from disk, so the science iterates fast on any laptop.

Keep that boundary: nothing under ``topology`` or ``analysis`` may import torch.
"""

__version__ = "0.1.0"
