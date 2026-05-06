"""
MLP-A head: Parameter-matched shallow MLP.

Designed to match the variational parameter count of the VQC head used in this
framework (StronglyEntanglingLayers, depth=3, n_qubits=4, 3 rotations/qubit/layer
= 36 parameters). Default ``hidden_dim=18`` keeps the classifier (hidden -> 2 classes)
at exactly 18 * 2 = 36 trainable parameters, matching the VQC variational count
without counting the shared classical projection.
"""

from typing import Union

import torch
import torch.nn as nn


_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "hardtanh": nn.Hardtanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


class MLPAHead(nn.Module):
    """
    Parameter-matched shallow MLP for classical baseline comparison.

    Architecture:
    - Linear projection: feature_dim -> hidden_dim (bias=False, shared component)
    - Activation: configurable smooth nonlinearity (default: tanh, bounded in (-1, 1)
      to mirror the bounded output of quantum measurement expectation values)
    - Classifier: hidden_dim -> num_classes (bias=False)

    Parameter count for the default config (hidden_dim=18, num_classes=2):
        - proj: feature_dim * 18  (shared, NOT counted as variational)
        - fc:   18 * 2 = 36       (variational head — matches VQC's 36)

    Args:
        feature_dim: Input feature dimension.
        num_classes: Number of output classes.
        hidden_dim:  Latent dimension (default: 18, parameter-matched to VQC).
        activation:  Activation name. Accepts a string ('tanh', 'hardtanh',
            'relu', 'gelu', 'sigmoid') or an ``nn.Module`` instance directly.
            Default: 'tanh' (smooth, bounded — closest analogue to the quantum
            measurement output range, unlike hardtanh which is piecewise-linear).
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        hidden_dim: int = 18,
        activation: Union[str, nn.Module] = "tanh",
    ):
        super().__init__()
        self.proj = nn.Linear(feature_dim, hidden_dim, bias=False)

        if isinstance(activation, nn.Module):
            self.act = activation
        else:
            key = activation.lower()
            if key not in _ACTIVATIONS:
                raise ValueError(
                    f"Unknown activation '{activation}'. "
                    f"Supported: {list(_ACTIVATIONS)}"
                )
            self.act = _ACTIVATIONS[key]()

        self.fc = nn.Linear(hidden_dim, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Vectorised forward — no per-sample Python loop.

        Args:
            x: Input tensor of shape (batch_size, feature_dim).

        Returns:
            Logits tensor of shape (batch_size, num_classes).
        """
        return self.fc(self.act(self.proj(x)))
