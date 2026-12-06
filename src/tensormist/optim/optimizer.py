"""Base class for TensorMIST optimizers."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

from tensormist import Tensor


class Optimizer(ABC):
    """Base class for optimizers that update model parameters."""

    def __init__(self, params: Iterable[Tensor]) -> None:
        """Initialize the optimizer with an iterable of parameters."""
        self.params = list(params)

        if not all(isinstance(param, Tensor) for param in self.params):
            raise TypeError("Optimizer parameters must be Tensors.")

        if len({id(param) for param in self.params}) != len(self.params):
            raise ValueError("Optimizer parameters must not contain duplicates.")

        self.state: dict[Tensor, dict[str, object]] = {
            param: {} for param in self.params
        }

    @abstractmethod
    def step(self) -> None:
        """Update parameters according to the optimizer's update rule."""
        raise NotImplementedError()

    def zero_grad(self) -> None:
        """Clear the gradients of all managed parameters."""
        for param in self.params:
            param.grad = None
