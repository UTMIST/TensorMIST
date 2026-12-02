from __future__ import annotations

import array
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from tensormist import Tensor


_grad_enabled: ContextVar[bool] = ContextVar("tensormist_grad_enabled", default=True)


def is_grad_enabled() -> bool:
    """Return whether the current execution context records graph links."""
    return _grad_enabled.get()


@contextmanager
def no_grad() -> Iterator[None]:
    """Temporarily disable recording operations for automatic differentiation.

    ``_grad_enabled`` holds the recording flag for the current execution
    context. Operations should check ``is_grad_enabled()`` before attaching graph
    links. Existing Tensors keep their own ``requires_grad`` setting; this
    only controls recording for new operations, including optimizer updates.
    """
    token = _grad_enabled.set(False)
    try:
        yield
    finally:
        _grad_enabled.reset(token)


class Context:
    """Values retained by one operation for its local backward rule."""

    def __init__(self) -> None:
        self.saved: tuple[object, ...] = ()

    def save(self, *values: object) -> None:
        self.saved = values


class Function:
    """Base class for an operation's forward and local backward rules."""

    @classmethod
    def apply(cls, *inputs: Tensor, **kwargs: object) -> Tensor:
        """Run an operation and save its context"""
        ctx = Context()
        needs_grad = is_grad_enabled() and any(t.requires_grad for t in inputs)
        buf, shape = cls.forward(ctx, *inputs, **kwargs)
        out = Tensor._from_array(buf, shape, requires_grad=needs_grad)
        if needs_grad:
            out._parents = inputs 
            out._grad_fn = (cls, ctx)
        return out

        
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        """Return an owned contiguous float32 output buffer and its shape."""
        raise NotImplementedError()

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        """Return local gradient contributions in input order."""
        raise NotImplementedError()
