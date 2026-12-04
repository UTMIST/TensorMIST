"""
A fully connected layer.
"""

from __future__ import annotations

import math
import random

from tensormist.nn.module import Module
from tensormist.nn.parameter import Parameter
from tensormist.tensor import Tensor


class Linear(Module):
    """
    Applies x @ weight + bias to a batch of input rows.

    Attributes:
        in_features: Size of each input row.
        out_features: Size of each output row.
        weight: Parameter of shape (in_features, out_features).
        bias: Parameter of shape (out_features,), or None if the layer was
            created with bias=False.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        """
        Creates the layer and initialises its parameters.

        Inputs:
            in_features: Size of each input row, a non-negative int.
            out_features: Size of each output row, a non-negative int.
            bias: Whether the layer adds a bias.

        Outputs:
            None. Initializes this Linear instance in place.

        Raises:
            TypeError: If <in_features> or <out_features> is not an int, or
                <bias> is not a bool.
            ValueError: If <in_features> or <out_features> is negative.

        Notes:
            As in PyTorch, every weight and bias value is drawn uniformly from
            [-k, k] with k = 1 / sqrt(in_features), and k = 0 when
            <in_features> is 0. The values come from Python's random module,
            so calling random.seed() first makes the initialisation
            reproducible.
        """
        super().__init__()

        for name, size in (
            ("in_features", in_features),
            ("out_features", out_features),
        ):
            # bool is a subclass of int, so it must be rejected explicitly.
            if isinstance(size, bool) or not isinstance(size, int):
                raise TypeError(f"{name} must be an int.")
            if size < 0:
                raise ValueError(f"{name} must be non-negative, but received {size}.")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a bool.")

        self.in_features = in_features
        self.out_features = out_features

        bound = 1.0 / math.sqrt(in_features) if in_features > 0 else 0.0
        self.weight = Parameter(
            [random.uniform(-bound, bound) for _ in range(in_features * out_features)],
            (in_features, out_features),
        )
        if bias:
            self.bias = Parameter(
                [random.uniform(-bound, bound) for _ in range(out_features)],
                (out_features,),
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Applies the layer to <x>.

        Inputs:
            x: A Tensor of shape (N, in_features), one input row per sample.

        Outputs:
            A new Tensor of shape (N, out_features) holding x @ weight + bias.

        Raises:
            TypeError: If <x> is not a Tensor.
            ValueError: If <x> does not have shape (N, in_features).
        """
        if not isinstance(x, Tensor):
            raise TypeError("Argument is not a Tensor.")
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected input of shape (N, {self.in_features}), "
                f"but received {x.shape}."
            )

        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out
