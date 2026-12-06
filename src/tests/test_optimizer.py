import pytest

from tensormist import Tensor
from tensormist.optim import Optimizer


class DummyOptimizer(Optimizer):
    """Minimal concrete optimizer for testing the base class."""

    def step(self) -> None:
        pass


class TestOptimizer:
    def test_init(self):
        p1 = Tensor.ones((2,), requires_grad=True)
        p2 = Tensor.zeros((3,), requires_grad=True)

        optimizer = DummyOptimizer([p1, p2])

        assert len(optimizer.params) == 2
        assert optimizer.params[0] is p1
        assert optimizer.params[1] is p2

    def test_generator_parameters(self):
        params = [
            Tensor.ones((2,), requires_grad=True),
            Tensor.zeros((2,), requires_grad=True),
        ]

        optimizer = DummyOptimizer(p for p in params)

        assert len(optimizer.params) == 2
        assert optimizer.params[0] is params[0]
        assert optimizer.params[1] is params[1]

    def test_invalid_parameters(self):
        with pytest.raises(TypeError):
            DummyOptimizer([1, 2, 3])

    def test_zero_grad(self):
        p1 = Tensor.ones((2,), requires_grad=True)
        p2 = Tensor.ones((2,), requires_grad=True)

        p1.grad = Tensor.ones((2,))
        p2.grad = Tensor.ones((2,))

        optimizer = DummyOptimizer([p1, p2])
        optimizer.zero_grad()

        assert p1.grad is None
        assert p2.grad is None

    def test_zero_grad_already_none(self):
        param = Tensor.ones((2,), requires_grad=True)
        optimizer = DummyOptimizer([param])

        optimizer.zero_grad()
        optimizer.zero_grad()

        assert param.grad is None

    def test_parameter_state(self):
        p1 = Tensor.ones((2,), requires_grad=True)
        p2 = Tensor.ones((2,), requires_grad=True)

        optimizer = DummyOptimizer([p1, p2])

        optimizer.state[p1]["step"] = 1

        assert optimizer.state[p1]["step"] == 1
        assert optimizer.state[p2] == {}

    def test_independent_optimizer_state(self):
        param = Tensor.ones((2,), requires_grad=True)

        opt1 = DummyOptimizer([param])
        opt2 = DummyOptimizer([param])

        opt1.state[param]["step"] = 1

        assert opt2.state[param] == {}

    def test_zero_grad_preserves_state(self):
        param = Tensor.ones((2,), requires_grad=True)
        param.grad = Tensor.ones((2,))

        optimizer = DummyOptimizer([param])
        optimizer.state[param]["step"] = 1

        optimizer.zero_grad()

        assert param.grad is None
        assert optimizer.state[param]["step"] == 1

    def test_abstract_base_class(self):
        with pytest.raises(TypeError):
            Optimizer([])

    def test_duplicate_parameters(self):
        param = Tensor.ones((2,), requires_grad=True)

        with pytest.raises(ValueError, match="duplicates"):
            DummyOptimizer([param, param])
