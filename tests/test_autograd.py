import operator
import weakref
from itertools import product

import numpy as np
import pandas as pd
import pytest

from nupyml.autograd import Tensor, no_grad, gradcheck
from nupyml.autograd import functional as F
from nupyml.autograd.tensor import full_tape

rng = np.random.RandomState(42)


def t(*shape):
    return Tensor(rng.normal(size=shape), requires_grad=True)


# ---------------------------------------------------------------------------
# elementwise + broadcasting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    lambda a, b: a + b,
    lambda a, b: a - b,
    lambda a, b: a * b,
    lambda a, b: a / (b + 3.0),
])
def test_binary_ops(fn):
    assert gradcheck(fn, [t(3, 4), t(3, 4)])


def test_broadcasting_grads():
    assert gradcheck(lambda a, b: a * b, [t(3, 4), t(4)])
    assert gradcheck(lambda a, b: a + b, [t(2, 1, 4), t(3, 1)])
    assert gradcheck(lambda a, b: a / (b.abs() + 1.0), [t(5, 1), t(1, 5)])


@pytest.mark.parametrize("fn", [
    lambda a: a.exp(),
    lambda a: (a.abs() + 1.0).log(),
    lambda a: a.tanh(),
    lambda a: a.sigmoid(),
    lambda a: a ** 3,
    lambda a: (a.abs() + 0.5).sqrt(),
    lambda a: -a,
])
def test_unary_ops(fn):
    assert gradcheck(fn, [t(4, 3)])


def test_relu_and_leaky():
    x = Tensor(np.array([[-2.0, -0.5, 0.5, 2.0]]), requires_grad=True)
    assert gradcheck(lambda a: a.relu(), [x])
    assert gradcheck(lambda a: F.leaky_relu(a, 0.1), [x])
    assert gradcheck(lambda a: F.gelu(a), [t(3, 3)])


def test_relu_of_values_that_are_not_finite():
    out = Tensor(np.array([-np.inf, np.inf, np.nan])).relu().data
    np.testing.assert_array_equal(out, [0, np.inf, np.nan])


# ---------------------------------------------------------------------------
# matmul
# ---------------------------------------------------------------------------

def test_matmul_2d():
    assert gradcheck(lambda a, b: a @ b, [t(3, 4), t(4, 5)])


def test_matmul_vec():
    assert gradcheck(lambda a, b: a @ b, [t(3, 4), t(4)])
    assert gradcheck(lambda a, b: a @ b, [t(4), t(4, 3)])


def test_matmul_batched():
    assert gradcheck(lambda a, b: a @ b, [t(2, 3, 4), t(2, 4, 5)])
    assert gradcheck(lambda a, b: a @ b, [t(2, 3, 4), t(4, 5)])
    assert gradcheck(lambda a, b: a @ b, [t(2, 1, 3, 4), t(4, 5)])


def _matmul_shapes(rank_a, rank_b):
    """Operand shapes of one pair of ranks: batch axes that broadcast, sizes 1 and 0."""
    def batches(rank):
        return product(*[(size, 1, 0) for size in (2, 3)[4 - rank:]]) if rank > 2 else [()]

    def shapes(batch_a, batch_b, n, k, m):
        a = (k,) if rank_a == 1 else (*batch_a, n, k)
        b = (k,) if rank_b == 1 else (*batch_b, k, m)
        return a, b

    cases = {shapes(a, b, 2, 3, 2) for a, b in product(batches(rank_a), batches(rank_b))}
    full_a, full_b = (2, 3)[4 - rank_a:] if rank_a > 2 else (), (2, 3)[4 - rank_b:] if rank_b > 2 else ()
    cases |= {shapes(full_a, full_b, n, k, m) for n, k, m in product((2, 1, 0), (3, 1, 0), (2, 1, 0))}
    valid = []
    for a, b in sorted(cases):
        try:
            np.matmul(np.zeros(a), np.zeros(b))
        except ValueError:
            continue  # batch axes that do not broadcast
        valid.append((a, b))
    return valid


def _unit_differences(f, x):
    """Central differences with step 1: exact for a function that is linear in ``x``."""
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = 1.0
        grad[index] = (f(x + step) - f(x - step)) / 2
    return grad


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rank_b", [1, 2, 3, 4])
@pytest.mark.parametrize("rank_a", [1, 2, 3, 4])
def test_matmul_gradients_of_every_shape(rank_a, rank_b, dtype):
    draw = np.random.RandomState(0)
    wrong = []
    for shape_a, shape_b in _matmul_shapes(rank_a, rank_b):
        a, b = (draw.randint(-3, 4, size=shape).astype(np.float64) for shape in (shape_a, shape_b))
        weight = np.asarray(draw.randint(-3, 4, size=np.matmul(a, b).shape), dtype=np.float64)
        x, y = (Tensor(v.astype(dtype), requires_grad=True) for v in (a, b))
        try:
            ((x @ y) * weight.astype(dtype)).sum().backward()
        except (ValueError, IndexError) as error:
            wrong.append((shape_a, shape_b, str(error)))
            continue
        want_a = _unit_differences(lambda v: (np.matmul(v, b) * weight).sum(), a)
        want_b = _unit_differences(lambda v: (np.matmul(a, v) * weight).sum(), b)
        for tensor, want in ((x, want_a), (y, want_b)):
            if (tensor.grad.shape != want.shape or tensor.grad.dtype != dtype
                    or not np.array_equal(tensor.grad, want)):
                wrong.append((shape_a, shape_b, "value"))
    assert not wrong, f"{len(wrong)} wrong: {wrong[:5]}"


@pytest.mark.parametrize("idx", [
    1, -1, slice(1, 3), (slice(None), 2), (slice(None, None, 2), slice(1, None)),
    [0, 0, 2], (slice(None), [1, 1]), np.arange(4) % 2 == 0,
], ids=str)
def test_getitem(idx):
    weight = rng.normal(size=np.zeros((4, 5))[idx].shape)
    assert gradcheck(lambda a: a[idx] * weight, [t(4, 5)])


# ---------------------------------------------------------------------------
# reductions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    lambda a: a.sum(),
    lambda a: a.sum(axis=0),
    lambda a: a.sum(axis=1, keepdims=True),
    lambda a: a.mean(),
    lambda a: a.mean(axis=1),
    lambda a: a.var(axis=0),
])
def test_reductions(fn):
    assert gradcheck(fn, [t(3, 5)])


def test_max_reduction():
    x = Tensor(np.array([[1.0, 5.0, 3.0], [7.0, 2.0, 4.0]]), requires_grad=True)
    assert gradcheck(lambda a: a.max(), [x])
    assert gradcheck(lambda a: a.max(axis=1), [x])
    assert gradcheck(lambda a: a.min(axis=0), [x])


# ---------------------------------------------------------------------------
# shape ops
# ---------------------------------------------------------------------------

def test_shape_ops():
    assert gradcheck(lambda a: a.reshape(6, 2), [t(3, 4)])
    assert gradcheck(lambda a: a.transpose(), [t(3, 4)])
    assert gradcheck(lambda a: a.transpose(1, 0, 2), [t(2, 3, 4)])
    assert gradcheck(lambda a: a[1:, ::2], [t(4, 6)])
    assert gradcheck(lambda a: a.pad(((1, 1), (2, 0))), [t(3, 3)])


def test_concat_stack_where():
    assert gradcheck(lambda a, b: Tensor.concatenate([a, b], axis=1), [t(2, 3), t(2, 4)])
    assert gradcheck(lambda a, b: Tensor.stack([a, b], axis=0), [t(3, 3), t(3, 3)])
    cond = rng.uniform(size=(3, 3)) > 0.5
    assert gradcheck(lambda a, b: Tensor.where(cond, a, b), [t(3, 3), t(3, 3)])


# ---------------------------------------------------------------------------
# softmax / log_softmax
# ---------------------------------------------------------------------------

def test_softmax():
    assert gradcheck(lambda a: F.softmax(a, axis=-1), [t(4, 5)])
    assert gradcheck(lambda a: F.log_softmax(a, axis=-1), [t(4, 5)])
    s = F.softmax(t(3, 7)).data
    assert np.allclose(s.sum(axis=-1), 1)


# ---------------------------------------------------------------------------
# conv / pool / embedding
# ---------------------------------------------------------------------------

def test_conv2d():
    x = t(2, 3, 6, 6)
    w = t(4, 3, 3, 3)
    b = t(4)
    assert gradcheck(lambda a, ww, bb: F.conv2d(a, ww, bb, stride=1, padding=1),
                     [x, w, b], eps=1e-5, rtol=1e-3, atol=1e-5)
    out = F.conv2d(x, w, b, stride=2, padding=0)
    assert out.shape == (2, 4, 2, 2)


def test_conv2d_matches_scipy():
    from scipy.signal import correlate2d
    x = rng.normal(size=(1, 1, 8, 8))
    w = rng.normal(size=(1, 1, 3, 3))
    out = F.conv2d(Tensor(x), Tensor(w)).data[0, 0]
    ref = correlate2d(x[0, 0], w[0, 0], mode="valid")
    assert np.allclose(out, ref)


def test_pooling():
    x = t(2, 3, 6, 6)
    assert gradcheck(lambda a: F.max_pool2d(a, 2), [x], eps=1e-5, rtol=1e-3)
    assert gradcheck(lambda a: F.avg_pool2d(a, 2), [x])
    assert F.max_pool2d(x, 2).shape == (2, 3, 3, 3)


def test_embedding():
    w = t(10, 4)
    idx = np.array([[1, 2], [2, 7]])
    assert gradcheck(lambda ww: F.embedding(idx, ww), [w])
    assert F.embedding(idx, w).shape == (2, 2, 4)


def test_dropout():
    x = t(100, 100)
    rng2 = np.random.RandomState(0)
    out = F.dropout(x, p=0.5, training=True, rng=rng2)
    assert abs((out.data == 0).mean() - 0.5) < 0.05
    out_eval = F.dropout(x, p=0.5, training=False)
    assert out_eval is x


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------

_A = np.array([[-1.0, 0.5, np.nan], [2.0, 0.0, -3.0]])
_B = np.array([[-1.0, 0.0, 1.0], [3.0, 0.0, -4.0]])
COMPARISONS = [
    (lambda a, b: a > b, np.greater), (lambda a, b: a >= b, np.greater_equal),
    (lambda a, b: a < b, np.less), (lambda a, b: a <= b, np.less_equal),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("compare, numpy_compare", COMPARISONS, ids=["gt", "ge", "lt", "le"])
def test_comparison_is_a_tensor_of_zeros_and_ones(compare, numpy_compare, dtype):
    a = Tensor(_A.astype(dtype), requires_grad=True)
    for other, plain in ((Tensor(_B), _B), (_B, _B), (0.5, 0.5)):
        mask = compare(a, other)
        assert isinstance(mask, Tensor) and mask.dtype == dtype
        np.testing.assert_array_equal(mask.data, numpy_compare(_A, plain))
    np.testing.assert_array_equal(compare(_B, a).data, numpy_compare(_B, _A))
    np.testing.assert_array_equal(compare(0.5, a).data, numpy_compare(0.5, _A))


def test_comparison_records_its_inputs_only_on_a_full_tape():
    a = t(3)
    mask = a > 0
    assert mask._prev == () and not mask.requires_grad
    assert not Tensor.where(mask, 1.0, -1.0).requires_grad
    with full_tape():
        assert (a > 0)._prev[0] is a
        with no_grad():
            assert (a > 0)._prev == ()
        assert (a.detach() > 0)._prev == ()


def test_gradient_flows_through_the_masked_values_and_not_the_mask():
    x = np.array([[-2.0, -0.5, 0.3, 1.7], [0.9, -1.1, 2.5, -0.2]])
    a = Tensor(x, requires_grad=True)
    (a * a * (a > 0) + Tensor.where(a <= 0, 3.0 * a, 0.0)).sum().backward()
    np.testing.assert_allclose(a.grad, np.where(x > 0, 2 * x, 3.0), atol=1e-15)
    a.zero_grad()
    Tensor.where((a > -1.0) & (a < 1.0), a * a, a).sum().backward()
    np.testing.assert_allclose(a.grad, np.where(np.abs(x) < 1.0, 2 * x, 1.0), atol=1e-15)


def test_masks_combine_like_numpy_booleans():
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    a = Tensor(x, requires_grad=True)
    np.testing.assert_array_equal(((a > -1) & (a < 1)).data, (x > -1) & (x < 1))
    np.testing.assert_array_equal(((a < -1) | (a > -3)).data, (x < -1) | (x > -3))
    np.testing.assert_array_equal((~(a > 0)).data, ~(x > 0))
    np.testing.assert_array_equal(((x > -1) & (a < 1)).data, (x > -1) & (x < 1))
    np.testing.assert_array_equal(((x < -1) | (a > 1)).data, (x < -1) | (x > 1))
    for combine in (lambda: a & (a > 0), lambda: (a > 0) | a, lambda: ~a):
        with pytest.raises(TypeError, match="mask"):
            combine()


def test_mask_selects_elements():
    x = np.array([[-2.0, 0.5], [3.0, -1.0], [4.0, 5.0]])
    a = Tensor(x, requires_grad=True)
    np.testing.assert_array_equal(a[a > 0].data, x[x > 0])
    np.testing.assert_array_equal(a[a[:, 0] > 0, 1].data, x[x[:, 0] > 0, 1])
    a[a > 0].sum().backward()
    np.testing.assert_array_equal(a.grad, x > 0)
    with pytest.raises(TypeError, match="mask"):
        a[Tensor([0.0, 2.0, 1.0])]


def test_truth_of_a_comparison_is_its_value():
    a = Tensor(np.array([2.0]), requires_grad=True)
    assert a > 1 and not a < 1
    assert a.sum() > 1 and not a.sum() < 1
    assert max(Tensor(1.0), Tensor(3.0), Tensor(2.0)).item() == 3.0
    with pytest.raises(ValueError, match="ambiguous"):
        bool(t(3) > 0)
    with pytest.raises(TypeError, match="NoneType"):
        a < None


@pytest.mark.parametrize("compare, numpy_compare", [
    (lambda x, y: x == y, np.equal), (lambda x, y: x != y, np.not_equal),
], ids=["eq", "ne"])
def test_equality_compares_elements(compare, numpy_compare):
    x = np.array([-1.0, 0.0, 2.0, np.nan], dtype=np.float32)
    y = np.array([-1.0, 1.0, 2.0, np.nan], dtype=np.float32)
    a = Tensor(x, requires_grad=True)
    for left, right, expected in (
            (a, Tensor(y), numpy_compare(x, y)), (a, y, numpy_compare(x, y)),
            (y, a, numpy_compare(y, x)), (a, 2.0, numpy_compare(x, 2.0)),
            (np.float32(2.0), a, numpy_compare(2.0, x)), (a, list(y), numpy_compare(x, y))):
        mask = compare(left, right)
        assert isinstance(mask, Tensor) and mask.dtype == np.float32 and not mask.requires_grad
        np.testing.assert_array_equal(mask.data, expected)


_WORDS = ["0", "1", "0", "0"]
_NOT_NUMBERS = {
    "object": np.array([0, 1, 0, None], dtype=object),
    "str": np.array(_WORDS),
    "bytes": np.array(_WORDS, dtype="S1"),
    "datetime": np.array(["2020-01-01"] * 4, dtype="datetime64[D]"),
    "complex": np.array([0, 1j, 0, 0]),
    "object scalar": np.array(1, dtype=object),
    "datetime scalar": np.datetime64("2020-01-01"),
    "complex scalar": np.complex128(1),
    "list with None": [0, 1, 0, None],
    "list of words": _WORDS,
    "object column": pd.Series([0, 1, 0, 0], dtype=object),
    "string column": pd.Series(_WORDS),
    "categorical column": pd.Series(_WORDS, dtype="category"),
    "boolean column with NA": pd.Series([False, True, False, None], dtype="boolean"),
}


@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt, operator.le,
                                operator.gt, operator.ge])
@pytest.mark.parametrize("values", _NOT_NUMBERS.values(), ids=_NOT_NUMBERS)
def test_comparison_with_an_array_that_is_not_numeric_names_its_dtype(values, op):
    mask = Tensor([-1.0, 2.0, 3.0, -4.0]) > 0
    for left, right in ((mask, values), (values, mask)):
        with pytest.raises(TypeError, match="array of dtype"):
            op(left, right)


@pytest.mark.parametrize("make", [
    lambda v: pd.Series(v, dtype="Int64"),
    lambda v: pd.Series(v, dtype=float),
    lambda v: pd.array(v, dtype="Int64"),
    pd.Index,
], ids=["Int64 column", "float column", "Int64 array", "index"])
def test_comparison_with_numeric_pandas_values_is_a_mask_on_both_sides(make):
    mask = Tensor([-1.0, 2.0, 3.0, -4.0]) > 0
    values = make([0, 1, 0, 0])
    for out, expected in (
            (mask == values, [1, 1, 0, 1]), (values == mask, [1, 1, 0, 1]),
            (values != mask, [0, 0, 1, 0]), (values < mask, [0, 0, 1, 0])):
        assert isinstance(out, Tensor)
        np.testing.assert_array_equal(out.data, expected)


def test_a_missing_value_of_a_numeric_column_is_equal_to_nothing():
    mask = Tensor([-1.0, 2.0, 3.0, -4.0]) > 0
    labels = pd.Series([0, 1, 0, None], dtype="Int64")     # numpy reads it as float with NaN
    np.testing.assert_array_equal((mask == labels).data, [1, 1, 0, 0])
    np.testing.assert_array_equal((labels != mask).data, [0, 0, 1, 1])


def test_equality_with_a_value_that_is_not_numeric_is_the_python_answer():
    a = Tensor([1.0, 2.0])
    for other in (None, "a", np.str_("a"), b"a", object(), {}):
        assert (a == other) is False and (a != other) is True
        assert (other == a) is False and (other != a) is True
    assert hash(a) == object.__hash__(a) and a in {a}


def test_numpy_reduction_of_a_mask_equality_names_data():
    z = Tensor([-1.0, 2.0, 3.0, -4.0], requires_grad=True)
    y = np.array([0.0, 1.0, 0.0, 0.0])
    for reduce in (np.mean, np.sum):
        for mask in ((z > 0) == y, (z > 0) != y, y == (z > 0)):
            with pytest.raises(TypeError, match=r"\.data"):
                reduce(mask)
    assert ((z > 0) == y).data.mean() == 0.75
    assert np.count_nonzero((z > 0) == y) == 3
    assert not np.array_equal(z > 0, y) and np.array_equal(z > 0, [0, 1, 1, 0])


def test_a_count_of_a_mask_keeps_no_graph():
    w = Tensor(np.ones((3, 3)), requires_grad=True)
    pos, activations = 0, []
    for _ in range(3):
        out = w * 2.0
        activations.append(weakref.ref(out.data))
        pos = pos + (out > 0).sum()
        del out
    assert pos.data == 27 and pos._prev == ()
    assert [ref() for ref in activations] == [None, None, None]


@pytest.mark.parametrize("scalar_first", [False, True])
@pytest.mark.parametrize("operand", [np.asarray, Tensor], ids=["array", "tensor"])
def test_where_with_a_scalar_takes_the_dtype_of_the_other_operand(operand, scalar_first):
    x = operand(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    cond = np.array([True, False, True])
    out = Tensor.where(cond, 0.5, x) if scalar_first else Tensor.where(cond, x, 0.5)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out.data, [0.5, 2, 0.5] if scalar_first else [1, 0.5, 3])


def test_where_with_two_scalars_is_float64():
    out = Tensor.where(np.array([True, False]), 1, 0.1)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out.data, [1.0, 0.1])


def test_gradcheck_restores_every_input_when_a_gradient_overflows_float32():
    a = Tensor(np.array([1.0], dtype=np.float32), requires_grad=True)
    b = Tensor(np.array([1.0], dtype=np.float32), requires_grad=True)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        gradcheck(lambda x, y: (x * 1e39).sum() + y.sum(), [a, b], raise_on_fail=False)
    assert a.data.dtype == np.float32 and b.data.dtype == np.float32


# ---------------------------------------------------------------------------
# machinery
# ---------------------------------------------------------------------------

def test_no_grad():
    x = t(3, 3)
    with no_grad():
        y = x * 2
    assert not y.requires_grad


def test_grad_accumulation_diamond():
    # y = x*x + x*x -> dy/dx = 4x
    x = Tensor(np.array([2.0, 3.0]), requires_grad=True)
    a = x * x
    b = x * x
    (a + b).sum().backward()
    assert np.allclose(x.grad, 4 * x.data)


def test_reused_node():
    x = Tensor(np.array([3.0]), requires_grad=True)
    y = x * 2
    z = y * y + y  # dz/dy = 2y+1 = 13; dz/dx = 26
    z.backward()
    assert np.allclose(x.grad, [26.0])


def test_detach_stops_grad():
    x = t(3)
    y = x.detach() * 2
    assert not y.requires_grad
