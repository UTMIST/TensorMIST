from collections.abc import Iterable
from optimizer import Optimizer
from tensormist import Tensor, _C, autograd

class Adam(Optimizer):
    def __init__(self, params: Iterable[Tensor], lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params)
        self.lr = lr
        self.betas = betas 
        self.eps = eps    

    def step(self):
        # Perform updates for all passed params 
        with autograd.no_grad:
            for param in reversed(self.params):
                # Find Gradient
                grad = param.grad

                # Determine whether optmizer needs to update weights 
                if grad is None:
                    continue

                # Initialize state if it doesn't exist
                if len(self.state[param]) == 0:
                    self.state[param]["step"] = 0
                    self.state[param]["m"] = Tensor.zeros(param.shape)
                    self.state[param]["v"] = Tensor.zeros(param.shape)

                grad_squared = grad.__mul__(grad)

                # Find first moment
                m = Tensor.zeros(grad.shape)
                prev_m = self.state[param]["m"]

                m.add_(prev_m._data, self.betas[0])
                m.add_(grad._data, 1 - self.betas[0])

                # Find second moment
                v = Tensor.zeros(grad.shape)
                prev_v = self.state[param]["v"]

                v.add_(prev_v._data, self.betas[1])
                v.add_(grad_squared._data, 1 - self.betas[1])

                # Bias Correction
                time_step = self.state[param]["step"] + 1
                m_corrected = m.__mul__(1 / (1 - (self.betas[0]**time_step)))
                v_corrected = v.__mul__(1 / (1 - (self.betas[1]**time_step)))

                # Preform Update
                epsilon = Tensor.ones(v_corrected.shape).__mul__(self.eps)
                denom = epsilon.__add__(v_corrected.sqrt())
                a_grad = m_corrected.__truediv__(denom)

                param.add_(a_grad, -self.lr)

                # Store new states for the parameter
                self.state[param]["step"] = time_step
                self.state[param]["m"] = m
                self.state[param]["v"] = v