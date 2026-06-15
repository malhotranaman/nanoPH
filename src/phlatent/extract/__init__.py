"""Heavy half: model loading + activation extraction (these import torch/transformers).

Submodules ``layers`` and ``io`` are intentionally pure (no torch) and safe to import on any
machine. This ``__init__`` deliberately imports nothing heavy, so ``from phlatent.extract.io
import ...`` does not pull in torch.
"""
