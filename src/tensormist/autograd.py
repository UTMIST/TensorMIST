from __future__ import annotations

import array
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from tensormist import _C
from tensormist.functional import (
    binary_cross_entropy,
    cross_entropy,
    mse_loss,
    relu,
    sigmoid,
    softmax,
    tanh,
)
from tensormist.functional import sum as tensor_sum
from tensormist.tensor import Tensor
from tensormist.validation import (
    _check_add_shapes,
    _check_equal_shapes,
    _check_matmul_shapes,
)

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


def _copy(t: Tensor) -> Tensor:
    """Copies the tensor to avoid in-place writing"""
    return Tensor._from_array(array.array("f", t._data), t.shape)


class Function:
    """Base class for an operation's forward and local backward rules."""

    @classmethod
    def apply(cls, *inputs: Tensor, **kwargs: object) -> Tensor:
        """Run an operation and save its context."""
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


class Relu(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        ctx.save(x)
        out = relu(x)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (x,) = ctx.saved
        grad_in = Tensor.zeros(x.shape)
        _C.relu_backward(x._data, grad_out._data, grad_in._data, 1, x.numel)
        return (grad_in,)


class Softmax(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        out = softmax(x)
        ctx.save(_copy(out))
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (y,) = ctx.saved
        rows, cols = (1, y.shape[0]) if y.ndim == 1 else y.shape
        grad_in = Tensor.zeros(y.shape)
        _C.softmax_backward(y._data, grad_out._data, grad_in._data, rows, cols)
        return (grad_in,)


class Sigmoid(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        out = sigmoid(x)
        ctx.save(_copy(out))
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (y,) = ctx.saved
        grad_in = Tensor.zeros(y.shape)
        _C.sigmoid_backward(y._data, grad_out._data, grad_in._data, 1, y.numel)
        return (grad_in,)


class Tanh(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        out = tanh(x)
        ctx.save(_copy(out))
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (y,) = ctx.saved
        grad_in = Tensor.zeros(y.shape)
        _C.tanh_backward(y._data, grad_out._data, grad_in._data, 1, y.numel)
        return (grad_in,)


class Add(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        a, b = inputs
        _check_add_shapes(a, b)
        out = Tensor.zeros(a.shape)
        if a.shape == b.shape:
            _C.add(a._data, b._data, out._data, 1, a.numel)
        else:
            _C.bias_add(a._data, b._data, out._data, *a.shape)
        ctx.save(a.shape, b.shape)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        a_shape, b_shape = ctx.saved
        grad_a = Tensor.zeros(a_shape)
        grad_b = Tensor.zeros(b_shape)
        if a_shape == b_shape:
            _C.add_backward(grad_out._data, grad_a._data, grad_b._data, 1, grad_a.numel)
        else:
            _C.bias_add_backward(grad_out._data, grad_a._data, grad_b._data, *a_shape)
        return (grad_a, grad_b)


class Sub(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        a, b = inputs
        _check_equal_shapes(a, b)
        out = Tensor.zeros(a.shape)
        _C.subtract(a._data, b._data, out._data, 1, a.numel)
        ctx.save(
            a.shape
        )  # since they have the same shape, saving a and b's shape would be redundant
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (shape,) = ctx.saved
        grad_a = Tensor.zeros(shape)
        grad_b = Tensor.zeros(shape)
        _C.subtract_backward(
            grad_out._data, grad_a._data, grad_b._data, 1, grad_a.numel
        )
        return (grad_a, grad_b)


class Mul(Function):
    """Element-wise product: ``Mul.apply(a, b)`` or ``Mul.apply(a, scalar=c)``."""

    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        a = inputs[0]
        out = Tensor.zeros(a.shape)
        if len(inputs) == 2:
            b = inputs[1]
            _check_equal_shapes(a, b)
            _C.multiply(a._data, b._data, out._data, 1, a.numel)
            ctx.save(a, b, None)
        else:
            scalar = kwargs["scalar"]
            if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
                raise TypeError("Scalar must be a real number.")
            _C.scalar_multiply(a._data, scalar, out._data, 1, a.numel)
            ctx.save(a, None, scalar)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        a, b, scalar = ctx.saved
        grad_a = Tensor.zeros(a.shape)
        if b is None:
            _C.scalar_multiply_backward(
                grad_out._data, scalar, grad_a._data, 1, a.numel
            )
            return (grad_a,)
        grad_b = Tensor.zeros(b.shape)
        _C.multiply_backward(
            a._data, b._data, grad_out._data, grad_a._data, grad_b._data, 1, a.numel
        )
        return (grad_a, grad_b)


class Div(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        a, b = inputs
        _check_equal_shapes(a, b)
        out = Tensor.zeros(a.shape)
        _C.divide(a._data, b._data, out._data, 1, a.numel)
        ctx.save(a, b)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        a, b = ctx.saved
        grad_a = Tensor.zeros(a.shape)
        grad_b = Tensor.zeros(b.shape)
        _C.divide_backward(
            a._data, b._data, grad_out._data, grad_a._data, grad_b._data, 1, a.numel
        )
        return (grad_a, grad_b)


class Sqrt(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        out = Tensor.zeros(x.shape)
        _C.sqrt(x._data, out._data, 1, x.numel)
        ctx.save(_copy(out))
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (y,) = ctx.saved
        grad_a = Tensor.zeros(y.shape)
        _C.sqrt_backward(y._data, grad_out._data, grad_a._data, 1, y.numel)
        return (grad_a,)


class Transpose(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (a,) = inputs
        if a.ndim != 2:
            raise ValueError("Transpose requires a 2D Tensor.")
        rows, cols = a.shape
        out = Tensor.zeros((cols, rows))
        _C.transpose(a._data, out._data, rows, cols)
        ctx.save(a.shape)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        (shape,) = ctx.saved
        grad_a = Tensor.zeros(shape)
        _C.transpose_backward(grad_out._data, grad_a._data, *shape)
        return (grad_a,)


class Matmul(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        a, b = inputs
        _check_matmul_shapes(a, b)
        out = Tensor.zeros((a.shape[0], b.shape[1]))
        _C.matmul(a._data, b._data, out._data, a.shape[0], a.shape[1], b.shape[1])
        ctx.save(a, b)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        a, b = ctx.saved
        grad_a = Tensor.zeros(a.shape)
        grad_b = Tensor.zeros(b.shape)
        _C.matmul_backward(
            a._data,
            b._data,
            grad_out._data,
            grad_a._data,
            grad_b._data,
            a.shape[0],
            a.shape[1],
            b.shape[1],
        )
        return (grad_a, grad_b)


class Sum(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (x,) = inputs
        dim = kwargs.get("dim")
        out = tensor_sum(x, dim)
        ctx.save(x.shape, dim)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        shape, dim = ctx.saved
        grad_a = Tensor.zeros(shape)
        if dim is None:
            _C.sum_backward(grad_out._data, grad_a._data, grad_a.numel)
        elif dim == 0:
            _C.sum_cols_backward(grad_out._data, grad_a._data, *shape)
        else:
            _C.sum_rows_backward(grad_out._data, grad_a._data, *shape)
        return (grad_a,)


class CrossEntropy(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        (logits,) = inputs
        target = kwargs["target"]
        out = cross_entropy(logits, target)
        ctx.save(logits, target)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        logits, target = ctx.saved
        grad_logits = Tensor.zeros(logits.shape)
        _C.cross_entropy_backward(
            logits._data,
            target,
            grad_out._data,
            grad_logits._data,
            *logits.shape,
        )
        return (grad_logits,)


class BinaryCrossEntropy(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        pred, target = inputs
        out = binary_cross_entropy(pred, target)
        ctx.save(pred, target)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        pred, target = ctx.saved
        grad_pred = Tensor.zeros(pred.shape)
        _C.binary_cross_entropy_backward(
            pred._data,
            target._data,
            grad_out._data,
            grad_pred._data,
            1,
            pred.numel,
        )
        return (grad_pred, None)


class MSELoss(Function):
    @staticmethod
    def forward(
        ctx: Context, *inputs: Tensor, **kwargs: object
    ) -> tuple[array.array, tuple[int, ...]]:
        pred, target = inputs
        out = mse_loss(pred, target)
        ctx.save(pred, target)
        return out._data, out.shape

    @staticmethod
    def backward(ctx: Context, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        pred, target = ctx.saved
        grad_pred = Tensor.zeros(pred.shape)
        _C.mse_loss_backward(
            pred._data,
            target._data,
            grad_out._data,
            grad_pred._data,
            1,
            pred.numel,
        )
        return (grad_pred, None)
