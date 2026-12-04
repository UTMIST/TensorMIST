"""
A container that runs modules one after another.
"""

from __future__ import annotations

from collections.abc import Iterator

from tensormist.nn.module import Module


class Sequential(Module):
    """
    Runs its modules in order, feeding each one's output to the next.

    The modules are registered as children under the names "0", "1", ...,
    so parameters() also yields the parameters of every module it holds.
    """

    def __init__(self, *modules: Module) -> None:
        """
        Creates the container.

        Inputs:
            modules: Module instances, in the order they run.

        Outputs:
            None. Initializes this Sequential instance in place.

        Raises:
            TypeError: If an argument is not a Module instance, for example
                a Module class such as ReLU instead of ReLU().
        """
        super().__init__()

        for index, module in enumerate(modules):
            if isinstance(module, type) and issubclass(module, Module):
                raise TypeError(
                    f"Sequential takes module instances: use {module.__name__}() "
                    f"instead of {module.__name__}."
                )
            if not isinstance(module, Module):
                raise TypeError(
                    f"Sequential takes Module instances, but argument {index} "
                    f"is {type(module).__name__}."
                )

        for index, module in enumerate(modules):
            setattr(self, str(index), module)
        self._num_modules = len(modules)

    def forward(self, x: object) -> object:
        """
        Runs <x> through every module in order.

        Inputs:
            x: The input of the first module, usually a Tensor.

        Outputs:
            The output of the last module, or <x> itself if the container is
            empty.
        """
        for module in self:
            x = module(x)
        return x

    def __len__(self) -> int:
        """Return the number of modules in the container."""
        return self._num_modules

    def __getitem__(self, index: int) -> Module:
        """
        Returns the module at position <index>.

        Inputs:
            index: An int position; negative values count from the end.

        Outputs:
            The module at that position.

        Raises:
            TypeError: If <index> is not an int.
            IndexError: If <index> is out of range.
        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Sequential indices must be integers.")
        if not -len(self) <= index < len(self):
            raise IndexError(
                f"Index {index} is out of range for Sequential of length {len(self)}."
            )
        return getattr(self, str(index % len(self)))

    def __iter__(self) -> Iterator[Module]:
        """Yield the modules in the order they run."""
        for index in range(len(self)):
            yield getattr(self, str(index))
