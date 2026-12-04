import itertools
import math
import random

import pytest

from tensormist import Tensor
from tensormist.functional import relu
from tensormist.nn import Linear, ReLU
from tensormist.nn.parameter import Parameter

# These tests cover the nn modules built on top of Module and Parameter.
# Linear's output is checked against plain Python arithmetic in double precision,
# with the float32 tolerance test_forward.py uses for kernel output.

X_VALUES = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -2.0, 1.0]


def batch() -> Tensor:
    return Tensor(X_VALUES, (2, 4))


def values(t: Tensor) -> list[float]:
    return [t[i] for i in itertools.product(*(range(d) for d in t.shape))]


def rows(t: Tensor) -> list[list[float]]:
    flat = values(t)
    return [flat[r * t.shape[1] : (r + 1) * t.shape[1]] for r in range(t.shape[0])]


def affine(x: Tensor, w: Tensor, b: Tensor | None) -> list[float]:
    # x @ w + b, one output row per input row
    out = []
    for x_row in rows(x):
        for o in range(w.shape[1]):
            total = sum(x_row[i] * w[(i, o)] for i in range(w.shape[0]))
            out.append(total + (b[(o,)] if b is not None else 0.0))
    return out


def param_ids(module) -> list[int]:
    return [id(p) for p in module.parameters()]


class TestLinear:
    def test_parameter_shapes(self):
        layer = Linear(4, 3)
        assert layer.in_features == 4
        assert layer.out_features == 3
        assert isinstance(layer.weight, Parameter)
        assert isinstance(layer.bias, Parameter)
        assert layer.weight.shape == (4, 3)
        assert layer.bias.shape == (3,)
        assert layer.weight.requires_grad and layer.bias.requires_grad

    def test_forward(self):
        layer = Linear(4, 3)
        x = batch()
        out = layer(x)
        assert out.shape == (2, 3)
        expected = affine(x, layer.weight, layer.bias)
        assert values(out) == pytest.approx(expected, rel=1e-5, abs=1e-6)
        assert values(x) == X_VALUES

    def test_no_bias(self):
        layer = Linear(4, 3, bias=False)
        assert layer.bias is None
        x = batch()
        expected = affine(x, layer.weight, None)
        assert values(layer(x)) == pytest.approx(expected, rel=1e-5, abs=1e-6)

    def test_init_range(self):
        # weight and bias each come from [-1/sqrt(in_features), 1/sqrt(in_features)]
        layer = Linear(16, 64)
        bound = 1 / math.sqrt(16)
        for drawn in (values(layer.weight), values(layer.bias)):
            assert all(-bound <= v <= bound for v in drawn)
            # both halves of the range get used, so a narrower or one-sided init fails
            assert min(drawn) < -bound / 2 and max(drawn) > bound / 2

    def test_init_reproducible(self):
        random.seed(123)
        a = Linear(5, 4)
        random.seed(123)
        b = Linear(5, 4)
        random.seed(124)
        c = Linear(5, 4)
        assert values(a.weight) == values(b.weight)
        assert values(a.bias) == values(b.bias)
        assert values(a.weight) != values(c.weight)

    def test_parameters(self):
        layer = Linear(4, 3)
        assert sorted(param_ids(layer)) == sorted([id(layer.weight), id(layer.bias)])
        no_bias = Linear(4, 3, bias=False)
        assert param_ids(no_bias) == [id(no_bias.weight)]

    def test_zero_in_features(self):
        # with no inputs the bound is 0, so the bias starts at zero, as in PyTorch
        layer = Linear(0, 2)
        assert values(layer.bias) == [0.0, 0.0]
        x = Tensor([], (3, 0))
        assert layer(x).shape == (3, 2)
        assert values(layer(x)) == [0.0] * 6
        layer.bias = Parameter([1.5, -2.0], (2,))
        assert values(layer(x)) == [1.5, -2.0] * 3

    @pytest.mark.parametrize("x", [[1.0, 2.0, 3.0, 4.0], None])
    def test_forward_rejects_non_tensor(self, x):
        with pytest.raises(TypeError, match="not a Tensor"):
            Linear(4, 3)(x)

    @pytest.mark.parametrize("shape", [(2, 5), (4,), (1, 2, 4)])
    def test_forward_rejects_bad_shape(self, shape):
        x = Tensor([0.0] * math.prod(shape), shape)
        with pytest.raises(ValueError, match=r"\(N, 4\)"):
            Linear(4, 3)(x)

    @pytest.mark.parametrize("sizes", [(-1, 3), (3, -1)])
    def test_negative_features(self, sizes):
        with pytest.raises(ValueError, match="features must be non-negative"):
            Linear(*sizes)

    @pytest.mark.parametrize("sizes", [(4.0, 3), (4, True), ("4", 3), (None, 3)])
    def test_bad_feature_types(self, sizes):
        with pytest.raises(TypeError, match="features must be an int"):
            Linear(*sizes)

    def test_bad_bias_type(self):
        with pytest.raises(TypeError, match="bias must be a bool"):
            Linear(4, 3, bias=1)


class TestReLU:
    def test_forward(self):
        x = batch()
        out = ReLU()(x)
        assert out.shape == x.shape
        assert values(out) == [max(v, 0.0) for v in X_VALUES]
        assert values(out) == values(relu(x))
        assert values(x) == X_VALUES

    def test_no_parameters(self):
        assert list(ReLU().parameters()) == []

    def test_rejects_non_tensor(self):
        with pytest.raises(TypeError):
            ReLU()([1.0, -1.0])
