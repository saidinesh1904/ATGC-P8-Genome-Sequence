"""Classification objective used by the notebook (gamma=2 for focal)."""
import torch
from torch import nn

def classification_loss(logits, targets, class_weights, objective='weighted', gamma=2):
    """Per-example CE weighted by class and optionally focal modulation.
    The caller supplies unit weights for the plain objective.
    """
    ce = nn.functional.cross_entropy(logits, targets, reduction='none')
    focal = (1-torch.exp(-ce))**gamma if objective=='focal' else 1
    return (ce*class_weights[targets]*focal).mean()
