"""
The ReLU activation as a module.
"""

from __future__ import annotations

from tensormist import functional as F
from tensormist.nn.module import Module
from tensormist.tensor import Tensor


class ReLU(Module):
    """
    Applies max(0, x) to each element. It has no parameters.
    """

    def forward(self, x: Tensor) -> Tensor:
        """
        Applies ReLU to <x>.

        Inputs:
            x: The input Tensor.

        Outputs:
            A new Tensor with the same shape as <x>, with each negative
            element replaced by 0.

        Raises:
            TypeError: If <x> is not a Tensor.
        """
        return F.relu(x)
