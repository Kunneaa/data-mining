"""Package V2: thiết bị, seed, hàm mất mát và đầu ra chung của MLP và encoder fine-tune."""

import numpy as np
import torch
from papers import expected_gain, ordinal_gain
from torch import nn

Heads = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # logit 5 lớp, logit P(y >= 2..5), gain


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def multitask_loss(heads: Heads, label: torch.Tensor) -> torch.Tensor:
    """0.35 · cross-entropy + 0.45 · BCE thứ bậc (y >= 2 nặng 1.6) + 0.20 · smooth L1 trên gain."""
    classes, ordinal, gain = heads
    above = torch.stack([(label >= k).float() for k in (2, 3, 4, 5)], dim=1)
    weight = torch.tensor([1.6, 1.0, 1.0, 1.0], device=label.device)
    bce = nn.functional.binary_cross_entropy_with_logits(ordinal, above, reduction="none")
    ce = nn.functional.cross_entropy(classes, label - 1, label_smoothing=0.05)
    l1 = nn.functional.smooth_l1_loss(gain, (label - 1.0) / 4.0, beta=0.1)
    return 0.35 * ce + 0.45 * (bce * weight).mean() + 0.20 * l1


def combine_heads(heads: Heads) -> tuple[np.ndarray, np.ndarray]:
    """(gain, worthwhile) gộp từ ba đầu ra."""
    classes, ordinal, gain = heads
    class_g, class_w = expected_gain(torch.softmax(classes.float(), dim=-1).cpu().numpy())
    ordinal_g, ordinal_w = ordinal_gain(torch.sigmoid(ordinal.float()).cpu().numpy())
    direct = gain.float().cpu().numpy()
    return 0.40 * ordinal_g + 0.35 * class_g + 0.25 * direct, 0.55 * ordinal_w + 0.45 * class_w
