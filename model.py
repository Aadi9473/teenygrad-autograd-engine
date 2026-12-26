"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    total=1
    for dim in shape:
        total*=dim
    return total
    pass

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    n =  len(values)
    indices = [i for i in range(n)]
    for i in range(n-1):
        swapped = False
        for j in range(n-i-1):
            if values[indices[j]] > values[indices[j+1]]:
                temp = indices[j]
                indices[j] = indices[j+1]
                indices[j+1] = temp
                swapped = True
        if not swapped:
            break
    return indices
    pass

# Step 3 - make_op_enums
from enum import Enum
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    class UnaryOps(Enum):
        NEG=1
        RELU=2
        LOG=3
        EXP=4
        SQRT=5
        SIGMOID=6
    class BinaryOps(Enum):
        ADD=1
        SUB=2
        MUL=3
        DIV=4
        CMPLT=5
        MAX=6
    class ReduceOps(Enum):
        SUM=1
        MAX=2
    class MovementOps(Enum):
        RESHAPE=1
        EXPAND=2
        PERMUTE=3
    return(UnaryOps, BinaryOps, ReduceOps, MovementOps)
    pass

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.array(np_array)
        self.shape = self._np.shape
        self.dtype = self._np.dtype
        pass

# Step 5 - lazybuffer_const
def const(value, shape):
    return LazyBuffer(np.full(shape, value, dtype = np.float32))
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    rng = np.random.default_rng(seed)
    return LazyBuffer(rng.uniform(low=0.0, high=1.0, size=shape).astype(np.float32))
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    pass

# Step 7 - lazybuffer_unary_e
def e(self, op):
    relu = lambda x: np.maximum(0, x)
    log = lambda x: np.log(x)
    exp = lambda x: np.exp(x)
    srt = lambda x: np.sqrt(x)
    sig = lambda x: 1/(1+np.exp(-x))
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    num = op.value
    match num:
        case 1:
            return LazyBuffer(self._np*(-1))
        case 2:
            return LazyBuffer(relu(self._np))
        case 3:
            return LazyBuffer(log(self._np))
        case 4:
            return LazyBuffer(exp(self._np))
        case 5:
            return LazyBuffer(srt(self._np))
        case 6:
            return LazyBuffer(sig(self._np))
        case _:
            return None
    pass

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    val = op.value
    match val:
        case 1:
            return LazyBuffer(self._np + other._np)
        case 2:
            return LazyBuffer(self._np - other._np)
        case 3:
            return LazyBuffer(self._np * other._np)
        case 4:
            return LazyBuffer(self._np / other._np)
        case 5:
            return LazyBuffer((self._np < other._np).astype(self._np.dtype))
        case 6:
            return LazyBuffer(np.maximum(self._np, other._np))
        case _:
            raise ValueError()
    pass

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    name = getattr(op, 'name', None)
    if name == 'SUM': out = self._np.sum(axis=axis, keepdims=True)
    elif name == 'MAX': out = self._np.max(axis=axis, keepdims=True)
    return LazyBuffer(out)    
    pass

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    out = np.reshape(self._np, shape=new_shape)
    return LazyBuffer(out)
    pass

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    shape = tuple(int(dim) for dim in new_shape)
    out = np.array(np.broadcast_to(self._np, shape))
    return LazyBuffer(out)

    # TODO: broadcast this buffer's size-1 dims out to new_shape
    pass

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    out = self._np.transpose(order)
    return LazyBuffer(out)
    pass

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        self.needs_input_grad = [f.requires_grad for f in tensors]
        if any(f is True for f in self.needs_input_grad):
            self.requires_grad = True
        elif None in self.needs_input_grad:
            self.requires_grad = None
        else:
            self.requires_grad = False
        if self.requires_grad is True:
            self.parents = [f for f in tensors if f.requires_grad is True]
        pass

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"backward not implemented for {type(self).__name__}")
    Function.backward = backward
    Function.forward = forward
    pass

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    out = Tensor(ctx.forward(*[t.lazydata for t in tensors], **kwargs), requires_grad = ctx.requires_grad)
    if ctx.requires_grad is True:
        out._ctx = ctx
    return out
    pass


# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
import numpy as np
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)
        pass

    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(-grad_output._np)
        pass

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        UnaryOps, _, _, _ = make_op_enums()
        self.ret = x.e(UnaryOps.RELU)
        return self.ret

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        _, BinaryOps, _, _ = make_op_enums()
        zero = LazyBuffer.const(0, self.ret._np.shape)
        mask = lazybuffer_binary_e(zero, BinaryOps.CMPLT, self.ret)
        return lazybuffer_binary_e(mask, BinaryOps.MUL, grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        UnaryOps, _, _, _ = make_op_enums()
        self.x = x
        return x.e(UnaryOps.LOG)
        pass

    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        _, BinaryOps, _, _ = make_op_enums()
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.x)
        pass

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        UnaryOps, _, _, _ = make_op_enums()
        self.ret = x.e(UnaryOps.EXP)
        return self.ret
        pass

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        _, BinaryOps, _, _ = make_op_enums()
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.ret)
        pass

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        UnaryOps, _, _, _ = make_op_enums()
        self.ret = x.e(UnaryOps.SQRT)
        return self.ret
        pass

    def backward(self, grad_output):
        _, BinaryOps, _, _ = make_op_enums()
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, LazyBuffer(self.ret._np * 2))
        pass

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        UnaryOps, _, _, _ = make_op_enums()
        self.ret = x.e(UnaryOps.SIGMOID)
        return self.ret
        pass

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        ones = LazyBuffer.const(1, self.ret.shape)
        _, BinaryOps, _, _ = make_op_enums()
        sig_m1 = lazybuffer_binary_e(ones, BinaryOps.SUB, self.ret)
        deriv = lazybuffer_binary_e(self.ret, BinaryOps.MUL, sig_m1)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, deriv)
        pass

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        _, BinaryOps, _, _ = make_op_enums()
        return lazybuffer_binary_e(y, BinaryOps.ADD, x)
        pass

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        out = (grad_output if self.needs_input_grad[i] is True else None for i in range(len(self.needs_input_grad)))
        return out
        pass

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        _, BinaryOps, _, _ = make_op_enums()
        return lazybuffer_binary_e(x, BinaryOps.SUB, y)
        pass

    def backward(self, grad_output):
        UnaryOps, _, _, _ = make_op_enums()
        # TODO: route grad_output to each input that requires a gradient
        if self.needs_input_grad[0]:
            out = grad_output
        else:
            out = None
        if self.needs_input_grad[1]:
            out = (out, grad_output.e(UnaryOps.NEG))
        else:
            out = (out, None)
        return out
        pass

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        _, BinaryOps, _, _ = make_op_enums()
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, BinaryOps.MUL, y)
        pass

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        _, BinaryOps, _, _ = make_op_enums()
        if self.needs_input_grad[0]:
            out = lazybuffer_binary_e(self.y, BinaryOps.MUL, grad_output)
        else:
            out = None
        if self.needs_input_grad[1]:
            out = (out, lazybuffer_binary_e(self.x, BinaryOps.MUL, grad_output))
        else:
            out = (out, None)
        return out
        pass

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        _, BinaryOps, _, _ = make_op_enums()
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, BinaryOps.DIV, y)
        pass

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        if self.needs_input_grad[0]:
            out = (LazyBuffer(grad_output._np / self.y._np))
        else:
            out = None
        if self.needs_input_grad[1]:
            out = (out, LazyBuffer(-grad_output._np * self.x._np / (self.y._np ** 2)))
        else:
            out = (out, None)
        return out
        pass

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.input_cache = x.shape
        self.axis = axis
        return LazyBuffer(x._np.sum(axis=axis, keepdims=True))

        pass

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    g = grad_output._np
    g = np.broadcast_to(g, self.input_shape)
    g = np.ascontiguousarray(g)
    return LazyBuffer(g)
    pass

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.cache_input = x
        self.axis = axis
        self.result = LazyBuffer(x._np.max(axis=axis, keepdims=True))
        return self.result
        pass

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    unaryOps, binaryOps,reduceOps, movementOps = make_op_enums()
    g = expand(self.result, self.cache_input.shape)
    mask = lazybuffer_binary_e(self.cache_input, binaryOps.CMPLT, g)
    ones = LazyBuffer(np.ones(self.cache_input.shape))
    is_max = lazybuffer_binary_e(ones, binaryOps.SUB, mask)
    cnt = r(is_max, reduceOps.SUM, self.axis)
    mask = lazybuffer_binary_e(is_max, binaryOps.DIV, cnt)
    return lazybuffer_binary_e(grad_output, binaryOps.MUL, mask)
    pass


Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return reshape(x, shape)
        pass

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        return reshape(grad_output, self.input_shape)
        pass

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    return expand(x, shape)
    pass

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    _, _, reduceOps, _ = make_op_enums()
    axes = tuple(i for i in range(len(ctx.input_shape)) if ctx.input_shape[i] == 1 and grad_output.shape[i] != 1)
    return r(grad_output, reduceOps.SUM, axes)
    pass

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x, order)
    
    def backward(ctx, grad_output):
        inv = argsort(ctx.order)
        return permute(grad_output, inv)
    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(np.asarray(data, dtype = np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx
        pass

    @property
    def data(self):
        # TODO: return the underlying LazyBuffer
        return self.lazydata
        pass

    @data.setter
    def data(self, value):
        if isinstance(value, LazyBuffer):
            self.lazydata = value
        else:
            self.lazydata._np = value
        # TODO: replace the underlying LazyBuffer
        pass

    @property
    def shape(self):
        return self.lazydata.shape
        pass

    @property
    def dtype(self):
        return self.lazydata.dtype
        pass

    def numpy(self):
        return self.lazydata._np
        pass

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    if isinstance(data, LazyBuffer):
        buf = data
    else:
        buf = LazyBuffer(np.asarray(data, dtype=np.float32))
    return Tensor(buf, requires_grad=requires_grad)
    pass

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def zeros_fn(shape):
        return Tensor(LazyBuffer.const(0, shape))
    def ones_fn(shape):
        return Tensor(LazyBuffer.const(1, shape))
    def full_fn(shape, value):
        return Tensor(LazyBuffer.const(value, shape))
    return (zeros_fn, ones_fn, full_fn)    
    pass

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    rng = np.random.RandomState(seed)
    shape = tuple([2]+list(shape))
    u = rng.rand(*shape)
    u1 = np.clip(u[0], 1e-12, 1.0)
    u2 = u[1]
    z = np.sqrt(-2*np.log(u1)) * np.cos(2*np.pi*u2)
    return Tensor(LazyBuffer(z.astype(np.float32)), requires_grad)

    pass

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    order = []
    visited = set()
    def dfs(node):
        visited.add(id(node))
        if node._ctx is not None:
            for p in node._ctx.parents:
                if id(p) not in visited:
                    dfs(p)
        order.append(node)
        return order
    return dfs(tensor)
    pass

# Step 39 - tensor_backward
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    tensor.grad  = Tensor(LazyBuffer(np.ones(tensor.shape, dtype=np.float32)))
    order = build_topological_order(tensor)
    for node in reversed(order):
        if node._ctx is None or node.grad is None:
            continue
        grads = node._ctx.backward(node.grad.data)
        grads = node._ctx.backward(node.grad.data)

        if isinstance(grads, LazyBuffer):
            grads = (grads,)

        for parent, g in zip(node._ctx.parents, grads):
            if g is None or not parent.requires_grad:
                continue

            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                parent.grad = Tensor(
                    LazyBuffer(parent.grad.data._np + g._np)
                )
    return None
    pass

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply
    def _make(F):
        def function_apply(function_cls, *tensors):
            ctx = function_cls()
            ctx.parents = tensors

            inputs = [t.data for t in tensors]
            result = ctx.forward(*inputs)

            requires_grad = any(t.requires_grad for t in tensors)
            output = Tensor(result, requires_grad=requires_grad)
            output._ctx = ctx if requires_grad else None   

            return output
        def method(t):
            return function_apply(F, t)
        return method
    methods = {
        'neg': _make(Neg),
        'relu': _make(Relu),
        'log': _make(Log),
        'exp': _make(Exp),
        'sqrt': _make(Sqrt),
        'sigmoid': _make(Sigmoid)
    }
    return methods
    pass

# Step 41 - broadcasted
def broadcasted(x, y):
    # TODO: align two tensors to one common shape so an elementwise op can run
    x_data = x.data._np
    y_data = y.data._np
    tup = np.broadcast_arrays(x_data, y_data)
    bx = np.array(tup[0], dtype = np.float32)
    by = np.array(tup[1], dtype = np.float32)
    return tensor_from_data(bx, x.requires_grad),tensor_from_data(by, y.requires_grad)
    pass

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def apply(fun, x, y):
        op = fun(_stub(True), _stub(True))
        x_data = x.data._np
        y_data = y.data._np
        res = op.forward(x_data, y_data)
        return tensor_from_data(res)
    def add(self, other):
        x, y = broadcasted(self, other)
        return Add.apply(x,y)
    Tensor.add = add
    Tensor.__add__ = add
    def sub(self, other):
        x, y = broadcasted(self, other)
        return Sub.apply(x,y)
    Tensor.sub = sub
    Tensor.__sub__ = sub
    def mul(self, other):
        x, y = broadcasted(self, other)
        return Mul.apply(x,y)
    Tensor.mul = mul
    Tensor.__mul__ = mul
    def div(self, other):
        x, y = broadcasted(self, other)
        return Div.apply(x,y)
    Tensor.div = div
    Tensor.__truediv__ = div
    pass

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    Expand = type(
        "Expand",
        (Function,),
        {
            "forward": expand_function_forward,
            "backward": expand_function_backward
        }
    )
    permute_forward, permute_backward = permute_function_forward_backward()

    Permute = type(
        "Permute",
        (Function,),
        {
            "forward": permute_forward,
            "backward": permute_backward
        }
    )

    def _get_buf(t):
        for attr in ("lazydata", "data", "_lazydata"):
            if hasattr(t, attr):
                buf = getattr(t, attr)

                if isinstance(buf, LazyBuffer):
                    return buf

                return LazyBuffer(buf)

    def _wrap(out):
        t = Tensor.__new__(Tensor)
        t.lazydata = out
        return t

    def reshape(t, shape):
        ctx = object.__new__(Reshape)
        out = ctx.forward(_get_buf(t), shape=tuple(shape))
        return _wrap(out)

    def expand(t, shape):
        ctx = object.__new__(Expand)
        out = ctx.forward(_get_buf(t), shape=tuple(shape))
        return _wrap(out)

    def permute(t, order):
        ctx = object.__new__(Permute)
        out = ctx.forward(_get_buf(t), order=tuple(order))
        return _wrap(out)

    return {
        "reshape": reshape,
        "expand": expand,
        "permute": permute
    }

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    def _axes(ndim, axis):
        if axis is None:
            return tuple(range(ndim))

        if isinstance(axis, int):
            return (axis % ndim,)

        return tuple(a % ndim for a in axis)


    def _np(self):
        for attr in ("_np", "lazydata", "data", "buffer"):
            if hasattr(self, attr):
                buf = getattr(self, attr)

                if isinstance(buf, np.ndarray):
                    return buf

                if hasattr(buf, "_np"):
                    return buf._np

        return np.array(self)


    def sum(self, axis=None, keepdim=False):
        arr = _np(self)
        axes = _axes(arr.ndim, axis)

        result = arr.sum(axis=axes, keepdims=keepdim)

        return tensor_from_data(result.tolist())


    def max(self, axis=None, keepdim=False):
        arr = _np(self)
        axes = _axes(arr.ndim, axis)

        result = arr.max(axis=axes, keepdims=keepdim)

        return tensor_from_data(result.tolist())


    Tensor.sum = sum
    Tensor.max = max
    pass

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    arr = _np(x)
    out = arr.mean(axis=axis, keepdims=keepdim)
    return tensor_from_data(out)
    pass

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    def _to_np(a):
        for attr in ("lazydata", "data", "_lazydata", "buffer", "data"):
            if hasattr(a, attr):
                buf = getattr(a, attr)
                if hasattr(buf, "_np"):
                    return buf._np
                if isinstance(buf, np.ndarray):
                    return buf
    arr = _to_np(x)
    n = len(arr.shape)
    a1 = ax1 % n
    a2 = ax2 % n
    order = list(range(n))
    order[a2], order[a1] = order[a1], order[a2]
    return x.permute(order)
    pass

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    def _to_np(x):
        for attr in ("lazydata", "data", "_lazydata", "buffer", "data"):
            if hasattr(x, attr):
                buf = getattr(x, attr)
                if hasattr(buf, "_np"):
                    return buf._np
                if isinstance(buf, np.ndarray):
                    return buf
    m, k = a.shape
    _, n = b.shape
    a3 = _to_np(a).reshape((m, k, 1))
    b3 = _to_np(b).reshape((1, k, n))
    prod = a3 * b3
    result = prod.sum(axis=1)
    return tensor_from_data(result)
    pass

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    bind_reduce_tensor_methods()
    bind_binary_tensor_methods()
    methods = bind_unary_tensor_methods()
    m = x.max(axis=axis, keepdim=True)
    e = methods['exp'](x - m)
    return e / e.sum(axis=axis, keepdim=True)
    pass

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
    # TODO: compute the log of the softmax of x along axis, numerically stable
    bind_reduce_tensor_methods()
    bind_binary_tensor_methods()
    methods = bind_unary_tensor_methods()
    m = x.max(axis=axis, keepdim=True)
    shift = x-m
    lse = methods['log'](methods['exp'](shift).sum(axis=axis, keepdim=True))
    result = shift - lse
    result.data = result.data._np.astype(np.float64)
    return result   
    pass

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    if not isinstance(logits, Tensor):
        logits = tensor_from_data(logits)
    lp = tensor_log_softmax(logits, axis=-1).numpy().astype(np.float64)
    labels = np.array(labels).flatten()
    n = labels.shape[0]
    result = lp[np.arange(n), labels]
    result = result.mean()
    return tensor_from_data(-result)
    pass

# Step 51 - Linear
class Linear:
    # TODO: build randn weight [in,out] and bias [out], call computes x @ W + b
    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.RandomState(seed)
        self.weight = tensor_from_data(rng.randn(in_features, out_features), requires_grad = True)
        self.bias = tensor_from_data(rng.randn(out_features), requires_grad = True)
        pass

    def __call__(self, x):
        bind_binary_tensor_methods()
        return tensor_matmul_2d(x, self.weight) + self.bias 
        pass

    def parameters(self):
        return [self.weight, self.bias]
        pass

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.l1 = Linear(in_features, hidden, seed)
        self.l2 = Linear(hidden, out_features, seed)
        self.relu = bind_unary_tensor_methods()['relu']
        pass

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        if not isinstance(x, Tensor):
            x = tensor_from_data(x)
        x = self.l1(x)
        self.z1 = x
        x = self.relu(x)
        self.h = x
        x = self.l2(x)
        return x

    def parameters(self):
        # TODO: return combined parameter list of both layers
        return self.l1.parameters() + self.l2.parameters()
        pass

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    # TODO: Update each parameter in place by subtracting lr times its gradient.
    
    for tensor in parameters:
        tensor.data = tensor.data._np - tensor.grad.data._np*learning_rate
    pass

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for tensor in parameters:
        tensor.grad = None
    pass

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    rng = np.random.RandomState(seed)
    labels = (rng.randint(0,3,num_samples)).astype(np.int64)
    classes = np.array([[0,1,0,1,0,1,0,1,0], [1,1,1,0,1,0,1,1,1], [1,0,1,1,1,1,1,0,1]], dtype = np.float32)
    noise = (rng.randn(num_samples, 9)).astype(np.float32) * 0.1
    x = classes[labels] + noise
    return x, labels
    pass

# Step 56 - accuracy
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    if isinstance(logits, Tensor):
        logits = logits.numpy()
    pred_labels = logits.argmax(axis=-1)
    return np.mean(pred_labels == labels)
    pass

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    # TODO: build an MLP for X, y and run gradient descent, returning (model, loss_history)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)

    N, n_features = X.shape
    n_classes = int(y.max()) + 1

    model = MLP(n_features, hidden, n_classes, seed=seed)
    params = model.parameters()
    losses = []

    for epoch in range(epochs):
        zero_grad(params)

        W1, b1, W2, b2 = [p.numpy() for p in params]

        logits = model(X).numpy()
        z1 = model.z1.numpy()
        h = model.h.numpy()

        loss = sparse_categorical_cross_entropy(
            tensor_from_data(logits), y
        )
        losses.append(float(loss.numpy()))

        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)

        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)

        dh = dlogits @ W2.T
        dz1 = dh * (z1 > 0)

        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        for p, g in zip(params, (dW1, db1, dW2, db2)):
            p.grad = tensor_from_data(g)

        sgd_step(params, learning_rate)

        for p in params:
            p.data = p.numpy().astype(np.float32)

    return model, losses
    pass

# Step 58 - evaluate_mlp
def evaluate_mlp(model, X_test, y_test):
    # TODO: Run the model on X_test and return its classification accuracy
    x_tensor = tensor_from_data(X_test)
    out = model(x_tensor)
    logits = out.numpy()
    return accuracy(logits, y_test)
    pass

