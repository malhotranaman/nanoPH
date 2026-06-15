"""Final-token (decision-token) output distributions + matched hidden clouds. Imports torch (HEAVY).

One forward pass per batch yields BOTH (i) the next-token probability distribution at the decision
token -- the last real position, since the loaders left-pad -- giving ``P_t(.|x)`` over the vocabulary,
and (ii) the last-token hidden-state cloud at chosen layers (identical construction to Exp 2's
topological cloud, so the geometric baselines are head-to-head comparable). Used by the
function-distance pass to turn each checkpoint into a behavioural distribution commensurable with the
topological trajectory.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm


@torch.inference_mode()
def final_token_distributions_and_clouds(
    model,
    tokenizer,
    prompts: list[str],
    layers,
    *,
    device: torch.device | None = None,
    batch_size: int = 16,
    max_length: int = 128,
    show_progress: bool = False,
):
    """Return ``(probs, clouds)``: ``probs`` is ``(n_prompts, vocab)`` float32 next-token distributions
    at the decision token; ``clouds`` is ``{layer: (n_prompts, dim) float32}`` last-token hidden states.
    """
    device = device or next(model.parameters()).device
    layers = [int(l) for l in layers]
    prob_buf: list[np.ndarray] = []
    cloud_buf: dict[int, list[np.ndarray]] = {l: [] for l in layers}

    for start in tqdm(range(0, len(prompts), batch_size), desc="logits", disable=not show_progress):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        # left padding => the decision token is the last position for every row
        probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
        prob_buf.append(probs.cpu().numpy())
        for l in layers:
            cloud_buf[l].append(out.hidden_states[l][:, -1, :].float().cpu().numpy())
        if device.type == "mps":
            torch.mps.empty_cache()

    probs_arr = np.concatenate(prob_buf, axis=0)
    clouds = {l: np.concatenate(v, axis=0) for l, v in cloud_buf.items()}
    return probs_arr, clouds
