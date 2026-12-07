import numpy as np
import pytest
import torch

from tensormist import _C, Tensor
from tensormist import functional as F

SHAPES = [(1, 1), (2, 3), (8, 17)]
EPS = 1e-2


# Tensor values as a numpy array with the Tensor's shape.
def arr(t: Tensor) -> np.ndarray:
    return np.array(t._data, dtype=np.float32).reshape(t.shape)


# Trainable Tensor built from a numpy array.
def leaf(x: np.ndarray) -> Tensor:
    return Tensor(x.ravel().tolist(), x.shape, requires_grad=True)


# Random float32 values in [low, high), seeded for reproducibility.
def rand(shape, low, high, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, size=shape).astype(np.float32)


# Central finite-difference gradient of a scalar numpy function.
def numeric_grad(f, x: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    for i in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus.flat[i] += EPS
        minus.flat[i] -= EPS
        grad.flat[i] = (f(plus) - f(minus)) / (2 * EPS)
    return grad


# Scalar sum(sqrt(x)) computed through TensorMIST's forward pass.
def tm_sum_sqrt(x: np.ndarray) -> float:
    return arr(F.sum(F.sqrt(leaf(x))))[()]


# Scalar sum(a / b) computed through TensorMIST's forward pass.
def tm_sum_div(a: np.ndarray, b: np.ndarray) -> float:
    return arr(F.sum(F.div(leaf(a), leaf(b))))[()]


class TestKernels:
    # sqrt kernel matches torch.sqrt on positive inputs.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_sqrt_forward(self, shape):
        a = rand(shape, 0.1, 4.0)
        out = np.full(shape, np.nan, dtype=np.float32)
        _C.sqrt(a, out, *shape)
        np.testing.assert_allclose(
            out, torch.sqrt(torch.from_numpy(a)).numpy(), rtol=1e-6
        )

    # divide kernel matches torch division with denominators away from zero.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_divide_forward(self, shape):
        a, b = rand(shape, -2.0, 2.0, seed=1), rand(shape, 0.5, 3.0, seed=2)
        out = np.full(shape, np.nan, dtype=np.float32)
        _C.divide(a, b, out, *shape)
        expected = (torch.from_numpy(a) / torch.from_numpy(b)).numpy()
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    # sqrt_backward matches torch autograd for an arbitrary upstream gradient.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_sqrt_backward(self, shape):
        a, g = rand(shape, 0.1, 4.0), rand(shape, -1.0, 1.0, seed=3)
        out, grad = np.sqrt(a), np.full(shape, np.nan, dtype=np.float32)
        _C.sqrt_backward(out, g, grad, *shape)
        at = torch.from_numpy(a).requires_grad_()
        torch.sqrt(at).backward(torch.from_numpy(g))
        np.testing.assert_allclose(grad, at.grad.numpy(), rtol=1e-5)

    # divide_backward matches torch autograd for both operands.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_divide_backward(self, shape):
        a, b = rand(shape, -2.0, 2.0, seed=1), rand(shape, 0.5, 3.0, seed=2)
        g = rand(shape, -1.0, 1.0, seed=3)
        ga = np.full(shape, np.nan, dtype=np.float32)
        gb = np.full(shape, np.nan, dtype=np.float32)
        _C.divide_backward(a, b, g, ga, gb, *shape)
        at, bt = (
            torch.from_numpy(a).requires_grad_(),
            torch.from_numpy(b).requires_grad_(),
        )
        (at / bt).backward(torch.from_numpy(g))
        np.testing.assert_allclose(ga, at.grad.numpy(), rtol=1e-5)
        np.testing.assert_allclose(gb, bt.grad.numpy(), rtol=1e-5)


class TestAutograd:
    # loss.backward() through sqrt gives torch's gradient.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_sqrt_backward(self, shape):
        a = rand(shape, 0.1, 4.0)
        x = leaf(a)
        F.sum(F.sqrt(x)).backward()
        at = torch.from_numpy(a).requires_grad_()
        torch.sqrt(at).sum().backward()
        np.testing.assert_allclose(arr(x.grad), at.grad.numpy(), rtol=1e-5)

    # loss.backward() through div gives torch's gradients for both operands.
    @pytest.mark.parametrize("shape", SHAPES)
    def test_div_backward(self, shape):
        a, b = rand(shape, -2.0, 2.0, seed=1), rand(shape, 0.5, 3.0, seed=2)
        x, y = leaf(a), leaf(b)
        F.sum(F.div(x, y)).backward()
        at, bt = (
            torch.from_numpy(a).requires_grad_(),
            torch.from_numpy(b).requires_grad_(),
        )
        (at / bt).sum().backward()
        np.testing.assert_allclose(arr(x.grad), at.grad.numpy(), rtol=1e-5)
        np.testing.assert_allclose(arr(y.grad), bt.grad.numpy(), rtol=1e-5)

    # Chained sqrt(a / b) * a matches torch, with a reused in two branches.
    def test_chain_with_shared_input(self):
        a, b = rand((3, 4), 0.5, 2.0, seed=4), rand((3, 4), 0.5, 2.0, seed=5)
        x, y = leaf(a), leaf(b)
        F.sum(F.sqrt(F.div(x, y)) * x).backward()
        at, bt = (
            torch.from_numpy(a).requires_grad_(),
            torch.from_numpy(b).requires_grad_(),
        )
        (torch.sqrt(at / bt) * at).sum().backward()
        np.testing.assert_allclose(arr(x.grad), at.grad.numpy(), rtol=1e-5)
        np.testing.assert_allclose(arr(y.grad), bt.grad.numpy(), rtol=1e-5)

    # x / x is constant, so both gradient contributions cancel to zero.
    def test_div_by_itself(self):
        x = leaf(rand((2, 3), 0.5, 2.0))
        F.sum(F.div(x, x)).backward()
        np.testing.assert_allclose(arr(x.grad), np.zeros((2, 3)), atol=1e-6)

    # sqrt gradient from autograd agrees with finite differences.
    def test_sqrt_finite_difference(self):
        a = rand((2, 3), 0.5, 4.0, seed=6)
        x = leaf(a)
        F.sum(F.sqrt(x)).backward()
        np.testing.assert_allclose(
            arr(x.grad), numeric_grad(tm_sum_sqrt, a), rtol=1e-2, atol=1e-3
        )

    # div gradients from autograd agree with finite differences for both operands.
    def test_div_finite_difference(self):
        a, b = rand((2, 3), -2.0, 2.0, seed=7), rand((2, 3), 0.5, 3.0, seed=8)
        x, y = leaf(a), leaf(b)
        F.sum(F.div(x, y)).backward()
        num_a = numeric_grad(lambda v: tm_sum_div(v, b), a)
        num_b = numeric_grad(lambda v: tm_sum_div(a, v), b)
        np.testing.assert_allclose(arr(x.grad), num_a, rtol=1e-2, atol=1e-3)
        np.testing.assert_allclose(arr(y.grad), num_b, rtol=1e-2, atol=1e-3)


class TestEdgeCases:
    # Dividing by zero gives +inf, -inf, and nan for 0 / 0, like torch.
    def test_divide_by_zero_forward(self):
        out = F.div(Tensor([1.0, -1.0, 0.0], (3,)), Tensor([0.0, 0.0, 0.0], (3,)))
        values = arr(out)
        assert values[0] == np.inf and values[1] == -np.inf and np.isnan(values[2])

    # Gradients at a zero denominator are inf for a, and -inf or nan for b, like torch.
    def test_divide_by_zero_backward(self):
        x, y = (
            leaf(np.array([1.0, 0.0], np.float32)),
            leaf(np.array([0.0, 0.0], np.float32)),
        )
        F.sum(F.div(x, y)).backward()
        at = torch.tensor([1.0, 0.0], requires_grad=True)
        bt = torch.tensor([0.0, 0.0], requires_grad=True)
        (at / bt).sum().backward()
        np.testing.assert_array_equal(arr(x.grad), at.grad.numpy())
        np.testing.assert_array_equal(arr(y.grad), bt.grad.numpy())

    # sqrt(0) is 0, and its gradient is +inf, like torch.
    def test_sqrt_of_zero(self):
        x = leaf(np.array([0.0], np.float32))
        out = F.sqrt(x)
        F.sum(out).backward()
        assert arr(out)[0] == 0.0 and arr(x.grad)[0] == np.inf

    # sqrt of a negative number is nan, and so is its gradient, like torch.
    def test_sqrt_of_negative(self):
        x = leaf(np.array([-1.0], np.float32))
        out = F.sqrt(x)
        F.sum(out).backward()
        assert np.isnan(arr(out)[0]) and np.isnan(arr(x.grad)[0])

    # div rejects operands with different shapes.
    def test_div_shape_mismatch(self):
        with pytest.raises(ValueError):
            F.div(Tensor.ones((2, 3)), Tensor.ones((3, 2)))

    # sqrt and div reject non-Tensor inputs.
    @pytest.mark.parametrize(
        "fn", [lambda: F.sqrt([4.0]), lambda: F.div(Tensor.ones((2,)), 2.0)]
    )
    def test_non_tensor_input(self, fn):
        with pytest.raises(TypeError):
            fn()
