"""
An implementation of functional operators that support tensors.
"""

import array

from tensormist.autograd import (
    Add,
    BinaryCrossEntropy,
    CrossEntropy,
    Div,
    Matmul,
    MSELoss,
    Mul,
    Relu,
    Sigmoid,
    Softmax,
    Sqrt,
    Sub,
    Sum,
    Tanh,
    Transpose,
)
from tensormist.tensor import Tensor


def add(a: Tensor, b: Tensor) -> Tensor:
    """
    Performs element-wise addition of <a> and <b>.

    Inputs:
        a: The first Tensor operand.
        b: The second Tensor operand. It must have the same shape as <a>, or
            <a> must have shape (N, D) and <b> must have shape (D,).

    Outputs:
        A new Tensor with the shape of <a> containing the sums.

    Raises:
        TypeError: If <a> or <b> is not a Tensor.
        ValueError: If <a> and <b> do not have compatible shapes.
    """
    return Add.apply(a, b)


def sub(a: Tensor, b: Tensor) -> Tensor:
    """
    Subtracts <b> from <a> element-wise.

    Inputs:
        a: The Tensor to subtract from.
        b: The Tensor to subtract. It must have the same shape as <a>.

    Outputs:
        A new Tensor with the shape of <a> containing the differences.

    Raises:
        TypeError: If <a> or <b> is not a Tensor.
        ValueError: If <a> and <b> have different shapes.
    """
    return Sub.apply(a, b)


def mul(a: Tensor, b: float | Tensor) -> Tensor:
    """
    Multiplies <a> by a scalar or by an equal-shape Tensor element-wise.

    Inputs:
        a: The Tensor to multiply.
        b: A real number, or a Tensor with the same shape as <a>.

    Outputs:
        A new Tensor with the shape of <a> containing the products.

    Raises:
        TypeError: If <a> is not a Tensor, or <b> is neither a real number
            nor a Tensor.
        ValueError: If <b> is a Tensor with a different shape than <a>.
    """
    if isinstance(b, Tensor):
        return Mul.apply(a, b)
    return Mul.apply(a, scalar=b)


def div(a: Tensor, b: Tensor) -> Tensor:
    """
    Divides <a> by <b> element-wise.

    Inputs:
        a: The numerator Tensor.
        b: The denominator Tensor. It must have the same shape as <a>.

    Outputs:
        A new Tensor with the shape of <a> containing the quotients.

    Raises:
        TypeError: If <a> or <b> is not a Tensor.
        ValueError: If <a> and <b> have different shapes.
    """
    return Div.apply(a, b)


def sqrt(x: Tensor) -> Tensor:
    """
    Applies the square root to each element of <x>.

    Inputs:
        x: The input Tensor.

    Outputs:
        A new Tensor with the shape of <x> containing the square roots.

    Raises:
        TypeError: If <x> is not a Tensor.
    """
    return Sqrt.apply(x)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    Performs matrix multiplication of <a> and <b>.

    Inputs:
        a: A 2D Tensor with shape (M, K).
        b: A 2D Tensor with shape (K, N).

    Outputs:
        A new Tensor with shape (M, N) containing the matrix product.

    Raises:
        TypeError: If <a> or <b> is not a Tensor.
        ValueError: If either Tensor is not 2D or the inner dimensions differ.
    """
    return Matmul.apply(a, b)


def transpose(x: Tensor) -> Tensor:
    """
    Exchanges the rows and columns of a 2D Tensor.

    Inputs:
        x: A 2D Tensor with shape (R, C).

    Outputs:
        A new Tensor with shape (C, R).

    Raises:
        TypeError: If <x> is not a Tensor.
        ValueError: If <x> is not 2D.
    """
    return Transpose.apply(x)


def relu(x: Tensor) -> Tensor:
    """
    Applies the rectified linear unit (ReLU) function to <x>.

    Each negative element is replaced with zero, while non-negative elements
    are unchanged.

    Inputs:
        x: The input Tensor to which ReLU is applied.

    Outputs:
        A Tensor with the same shape as <x>, containing the element-wise
        ReLU results.

     Raises:
        TypeError: If <x> is not a Tensor.    
    """
    return Relu.apply(x)


def sum(x: Tensor, dim: int = None) -> Tensor:
    """
    Applies sum reduction to <x> or, if <x> is 2D, applies sum reduction to rows or columns of <x> depending on <dim>
    
    Inputs:
        x: The input Tensor whose elements will be summed.
        dim: Optional argument to specify which axis to sum along only if <x> is 2D.

    Outputs:
        If <dim> is None, returns a Tensor with shape (), containing the sum of elements of <x>.
        If <dim> is 0 and <x> has shape (R, C), returns a Tensor with shape (C,), containing the sum of the rows of <x>.
        If <dim> is 1 and <x> has shape (R, C), returns a Tensor with shape (R,), containing the sum of the columns of <x>.

    Raises:
        TypeError: If <x> is not a Tensor or if <dim> is not an int.
        ValueError: If <dim>'s value is incorrect based on the shape of <x>.
    """
    return Sum.apply(x, dim=dim)


def softmax(x: Tensor) -> Tensor:
    """
    Applies softmax function to <x>

    Inputs:
        x: The input Tensor to which softmax is applied.

    Outputs:
        A Tensor with same shape <x> containing the components of the softmax of <x>.

    Raises:
        TypeError: If <x> is not a Tensor.    
    """
    return Softmax.apply(x)


def sigmoid(x: Tensor) -> Tensor:
    """
    Applies sigmoid function to elements of <x>.

    Inputs:
        x: The input Tensor to whose elements sigmoid is applied to.

    Outputs:
        A Tensor with same shape <x>, containing element-wise sigmoid results.

    Raises:
        TypeError: If <x> is not a Tensor.    
    """
    return Sigmoid.apply(x)


def binary_cross_entropy(pred: Tensor, target: Tensor) -> Tensor:
    """
    Calculates binary cross-entropy loss of the <pred> distribution based on the <target> distribution
    
    Inputs:
        pred: The input Tensor that corresponds to the predicted probabilities
        target: The input Tensor that corresponds to the true, smooth labels

    Outputs:
        A Tensor with shape (), containing the binary cross-entropy loss of <pred> based on <target>

    Raises:
        TypeError: If <pred> or <target> is not a Tensor.
        ValueError: If <pred> and <target> do not have the same shape.
    """
    return BinaryCrossEntropy.apply(pred, target)


def cross_entropy(logits: Tensor, target: array.array) -> Tensor:
    """
    Calculates cross-entropy loss of the unnormalized <logits> based on the <target> distribution
    
    Inputs:
        logits: The input Tensor that corresponds to the unnormalized logits
        target: The input integer array that corresponds to the true, smooth labels
        As different datatypes are supported by Tensor this can be either

    Outputs:
        A Tensor with shape (), containing the cross-entropy loss of <logits> based on <target>

    Raises:
        TypeError: If <logits> or <target> is not a Tensor.
        ValueError: If <logits and <target> do not have the same shape.
    """
    return CrossEntropy.apply(logits, target=target)


def tanh(x: Tensor) -> Tensor:
    """
    Applies element-wise the hyperbolic tangent function (tanh) to <x>

    Inputs:
        x: The input Tensor to which tanh is applied

    Outputs:
        A Tensor with the same shape as <x>, containing the outputs of tanh

    Raises:
        TypeError: If <x> is not a Tensor.
    """
    return Tanh.apply(x)


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """
    Calculates mean squared error of the predictions in <pred> from the ground truth values of <target>

    Inputs:
        pred: The input Tensor containing the predicted values
        target: The input Tensor containing the ground truth values

    Outputs:
        A Tensor with shape () that containing the mean squared error over all the elements of <pred> based on true values in <target>

    Raises:
       TypeError: If <pred> or <target> is not a Tensor.
       ValueError: If <pred> and <target> have different shapes.
    """
    return MSELoss.apply(pred, target)
