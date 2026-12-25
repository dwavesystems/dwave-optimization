# Copyright 2024 D-Wave
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import collections.abc
import dataclasses
import itertools
import math
import operator
import os.path
import sys
import typing
import unittest
import unittest.mock

import numpy as np
import numpy.typing

import dwave.optimization
import dwave.optimization._mixins
import dwave.optimization.symbols
from dwave.optimization import (
    Model,
    arange,
    broadcast_to,
    bspline,
    exp,
    expit,
    is_disjoint_cover,
    log,
    logical,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    matmul,
    mod,
    put,
    rint,
    roll,
    safe_divide,
    sqrt,
)

# Try to import utils normally. If it fails, assume that we are running the
# tests from the inside the `tests/` directory to avoid importing
# dwave.optimization locally.
try:
    from tests import utils
except ImportError:
    import utils  # type: ignore


class TestAbsolute(utils.UnaryOpTests):
    def op(self, x):
        return abs(x)

    def test_abs(self):
        from dwave.optimization.symbols import Absolute

        model = Model()
        x = model.integer(5, lower_bound=-5, upper_bound=5)
        a = abs(x)
        self.assertIsInstance(a, Absolute)
        self.assertEqual(model.num_symbols(), 2)

    def test_absolute(self):
        from dwave.optimization.symbols import Absolute

        model = Model()
        x = model.integer(5, lower_bound=-5, upper_bound=5)
        a = dwave.optimization.absolute(x)
        self.assertIsInstance(a, Absolute)
        self.assertEqual(model.num_symbols(), 2)

        model.states.resize(1)
        with model.lock():
            x.set_state(0, [-2, -1, 0, 1, 5])
            np.testing.assert_array_equal(a.state(), [2, 1, 0, 1, 5])


class TestAccumulateZip(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c0 = model.constant([0, 0])
        c1 = model.constant([0, 1])

        @dwave.optimization.expression
        def expr(a, b, c):
            return a + b + c

        acc = dwave.optimization.symbols.AccumulateZip(expr, (c0, c1), initial=7)
        acc_with_initial_node = dwave.optimization.symbols.AccumulateZip(
            expr, (c0, c1), initial=model.constant(7)
        )

        with model.lock():
            yield acc
            yield acc_with_initial_node

    def test_mismatched_inputs(self):
        model = Model()
        c0 = model.constant([0, 0])

        @dwave.optimization.expression
        def expr(a, b, c):
            return a + b + c

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.AccumulateZip(expr, (c0,))

    def test_invalid_expression_non_scalar(self):
        model = Model()
        c0 = model.constant([0, 0])

        # Can't use an Expression that uses a non-scalar input
        # In the future we may prevent this when forming the expression
        expr = dwave.optimization.expression(
            lambda a, b: a + b,
            a=dict(lower_bound=-10, upper_bound=10, integral=False, shape=(1,)),
        )

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.AccumulateZip(expr, (c0,))

    def test_invalid_expression_input_range(self):
        model = Model()
        c0 = model.constant([0, 0])

        @dwave.optimization.expression(
            inp0=dict(lower_bound=0, upper_bound=100), inp2=dict(lower_bound=0, upper_bound=10)
        )
        def expr(inp0, inp1):
            return inp0 + inp1

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.AccumulateZip(expr, (c0,))


class TestAdd(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        ab = a + b
        ba = b + a
        model.lock()
        yield ab
        yield ba

    def op(self, lhs, rhs):
        return lhs + rhs

    def test_broadcasting(self):
        model = Model()
        a = model.integer(5)
        b = model.integer((4, 5))
        c = a + b
        self.assertEqual(c.shape(), (4, 5))

        # We don't yet support broadcasting with dynamic arrays
        d = model.constant([[[1]]])
        e = model.set(5)
        with self.assertRaises(ValueError):
            d + e

        f = a + d
        self.assertEqual(f.shape(), (1, 1, 5))

    def test_promotion(self):
        model = Model()
        model.states.resize(1)

        a = model.integer(3)  # fixed shape
        a.set_state(0, [0, 2, 1])

        with self.subTest("model.integer(3) + 5"):
            x = a + 5
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + 5)

        with self.subTest("5 + model.integer(3)"):
            x = 5 + a
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + 5)

        with self.subTest("model.integer(3) + np.float64(3.2)"):
            x = a + np.float64(3.2)
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + 3.2)

        with self.subTest("model.integer(3) + np.float64(3.2)"):
            x = np.float64(3.2) + a
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + 3.2)

        with self.subTest("model.integer(3) + [5, 1.2, -1]"):
            x = a + [5, 1.2, -1]
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + [5, 1.2, -1])

        with self.subTest("[5, 1.2, -1] + model.integer(3)"):
            x = [5, 1.2, -1] + a
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + [5, 1.2, -1])

        with self.subTest("model.integer(3) + np.asarray([5, 1.2, -1])"):
            x = a + np.asarray([5, 1.2, -1])
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + [5, 1.2, -1])

        with self.subTest("np.asarray([5, 1.2, -1]) + model.integer(3)"):
            x = np.asarray([5, 1.2, -1]) + a
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), a.state() + [5, 1.2, -1])

        s = model.set(3)
        s.set_state(0, [0, 2, 1])

        with self.subTest("model.set(3) + 5"):
            x = s + 5
            self.assertIsInstance(x, dwave.optimization.symbols.Add)
            with model.lock():
                np.testing.assert_array_equal(x.state(), s.state() + 5)

    def test_scalar_addition(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a + b
        self.assertEqual(model.num_symbols(), 3)

        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        self.assertEqual(x.state(0), 12)

    def test_scalar_broadcasting(self):
        model = Model()
        a = model.integer(1)
        b = model.integer(5)
        x = a + b

        model.lock()
        model.states.resize(1)

        a.set_state(0, 3)
        b.set_state(0, [4, 0, 3, 100, 17])
        np.testing.assert_array_equal(x.state(), [7, 3, 6, 103, 20])

    def test_unlike_shapes(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(ValueError):
            a + b


class TestAdvancedIndexing(unittest.TestCase):
    def test_out_of_bounds(self):
        model = Model()

        a = model.constant([0, 1, 2, 3])
        b = model.constant(1.5)
        x = model.integer(lower_bound=1, upper_bound=100)

        # Error messages are chosen to be similar to NumPy's
        with self.assertRaisesRegex(
            IndexError,
            "index's smallest possible value -100 is out of bounds for axis 0 with size 4",
        ):
            a[-x]
        with self.assertRaisesRegex(
            IndexError, "index's largest possible value 100 is out of bounds for axis 0 with size 4"
        ):
            a[x]

        with self.assertRaisesRegex(
            IndexError, "index may not contain non-integer values for axis 0"
        ):
            a[b]

        a = model.constant(np.arange(12).reshape(3, 4))

        with self.assertRaisesRegex(
            IndexError, "index may not contain non-integer values for axis 1"
        ):
            a[:, b]

        s = model.set(5, min_size=3)

        with self.assertRaisesRegex(
            IndexError,
            "index's largest possible value 100 is out of bounds for axis 0 with minimum size 3",
        ):
            s[x]

    def test_higher_dimenional_indexers_not_allowed(self):
        model = Model()
        constant = model.constant(np.arange(10))

        i0 = model.integer(lower_bound=0, upper_bound=9)
        self.assertTrue(constant[i0].shape() == tuple())

        i1 = model.integer(3, lower_bound=0, upper_bound=9)
        self.assertTrue(constant[i1].shape() == (3,))

        i2 = model.integer((2, 3), lower_bound=0, upper_bound=9)
        with self.assertRaises(ValueError):
            constant[i2]

    @typing.no_type_check
    def test_constant_promotion(self):
        model = Model()
        x = model.integer((2, 3, 5))
        x[1, [0, 2], model.constant([0, 3])]

        with self.assertRaisesRegex(
            IndexError, "index's largest possible value 3 is out of bounds for axis 0 with size 3"
        ):
            x[1, [0, 3], model.constant([0, 3])]

        with self.assertRaisesRegex(
            IndexError, "index may not contain non-integer values for axis 0"
        ):
            x[1, [0, 1.1], model.constant([0, 3])]

        with self.assertRaisesRegex(IndexError, "array must not contain infs or NaNs"):
            x[1, [0, float("inf")], model.constant([0, 3])]


class TestAll(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        nodes = [
            model.constant(0).all(),
            model.constant(1).all(),
            model.constant([]).all(),
            model.constant([0, 0]).all(),
            model.constant([0, 1]).all(),
            model.constant([1, 1]).all(),
        ]

        model.lock()
        yield from nodes

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.all(axis=1)
        y = r.all(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_empty(self):
        model = Model()
        empty = model.constant([]).all()
        model.lock()
        model.states.resize(1)

        self.assertTrue(empty.state())
        self.assertEqual(empty.state(), np.asarray([]).all())  # confirm consistency with NumPy

    def test_scalar(self):
        model = Model()
        model.states.resize(1)

        for val in [0, 0.0001, 1, 7]:
            with self.subTest(f"[{val}].all()"):
                symbol = model.constant([val]).all()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), bool(val))
                model.unlock()

            with self.subTest(f"({val}).all()"):
                symbol = model.constant(val).all()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), bool(val))
                model.unlock()

        for arr in [np.zeros(5), np.ones(5), np.asarray([0, 1])]:
            with self.subTest(f"[{arr}].all()"):
                symbol = model.constant([arr]).all()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), arr.all())
                model.unlock()

            with self.subTest(f"{val}.all()"):
                symbol = model.constant(arr).all()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), arr.all())
                model.unlock()


class TestAnd(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(2)
        c = model.constant(0)
        ab = logical_and(a, b)
        ac = logical_and(a, c)
        cc = logical_and(c, c)
        cb = logical_and(c, b)
        self.assertEqual(model.num_symbols(), 7)

        model.lock()

        yield from (ab, ac, cc, cb)

    def op(self, lhs, rhs):
        return np.logical_and(lhs, rhs)

    def symbol_op(self, lhs, rhs):
        return logical_and(lhs, rhs)

    def test_scalar_and(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(2)
        c = model.constant(0)
        ab = logical_and(a, b)
        ac = logical_and(a, c)
        cc = logical_and(c, c)
        cb = logical_and(c, b)
        self.assertEqual(model.num_symbols(), 7)

        model.lock()
        model.states.resize(1)
        self.assertEqual(ab.state(0), 1)
        self.assertEqual(ac.state(0), 0)
        self.assertEqual(cc.state(0), 0)
        self.assertEqual(cb.state(0), 0)

        with self.assertRaises(TypeError):
            a & b  # ty: ignore[unsupported-operator]
        with self.assertRaises(AttributeError):
            a.logical_and(b)  # ty: ignore[missing-attribute]


class TestAny(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        nodes = [
            model.constant(0).any(),
            model.constant(1).any(),
            model.constant([]).any(),
            model.constant([0, 0]).any(),
            model.constant([0, 1]).any(),
            model.constant([1, 1]).any(),
        ]

        model.lock()
        yield from nodes

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.any(axis=1)
        y = r.any(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_empty(self):
        model = Model()
        empty = model.constant([]).any()
        model.lock()
        model.states.resize(1)

        self.assertFalse(empty.state())
        self.assertEqual(empty.state(), np.asarray([]).any())  # confirm consistency with NumPy

    def test_scalar(self):
        model = Model()
        model.states.resize(1)

        for val in [0, 0.0001, 1, 7]:
            with self.subTest(f"[{val}].all()"):
                symbol = model.constant([val]).any()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), bool(val))
                model.unlock()

            with self.subTest(f"({val}).all()"):
                symbol = model.constant(val).any()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), bool(val))
                model.unlock()

        for arr in [np.zeros(5), np.ones(5), np.asarray([0, 1])]:
            with self.subTest(f"[{arr}].all()"):
                symbol = model.constant([arr]).any()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), arr.any())
                model.unlock()

            with self.subTest(f"{val}.all()"):
                symbol = model.constant(arr).any()
                model.lock()
                np.testing.assert_array_equal(symbol.state(0), arr.any())
                model.unlock()


class TestArrayValidation(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.binary(10)
        a = dwave.optimization.symbols._ArrayValidation(x)
        model.lock()
        yield a

    def test_namespace(self):
        pass


class TestARange(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        nodes = [
            arange(0, model.integer(lower_bound=0, upper_bound=5)),
            # arange(model.integer())
        ]

        with model.lock():
            yield from nodes

    def test_construction_three_arg(self):
        model = Model()
        model.states.resize(1)

        # there are lots of combos for construction to test
        for start in [1, model.constant(1)]:
            for stop in [5, model.constant(5)]:
                for step in [2, model.constant(2)]:
                    if all(isinstance(v, int) for v in (start, stop, step)):
                        with self.assertRaises(ValueError):
                            arange(start, stop, step)
                        continue
                    ar = arange(start, stop, step)
                    with model.lock():
                        np.testing.assert_array_equal(ar.state(), np.arange(1, 5, 2))

                    ar = arange(start, step=step, stop=stop)
                    with model.lock():
                        np.testing.assert_array_equal(ar.state(), np.arange(1, 5, 2))

    def test_construction_two_arg(self):
        model = Model()
        model.states.resize(1)

        # there are lots of combos for construction to test
        for start in [1, model.constant(1)]:
            for stop in [5, model.constant(5)]:
                if all(isinstance(v, int) for v in (start, stop)):
                    with self.assertRaises(ValueError):
                        arange(start, stop)
                    continue
                ar = arange(start, stop)
                with model.lock():
                    np.testing.assert_array_equal(ar.state(), np.arange(1, 5, 1))

                ar = arange(stop=stop, start=start)
                with model.lock():
                    np.testing.assert_array_equal(ar.state(), np.arange(1, 5, 1))

    def test_sizenode_awareness(self):
        model = Model()
        set = model.set(3)
        indices = arange(set.size())
        array = model.constant([-1] * 3)
        # requires that `indices` knows that it gets it's size from `set`
        array = put(array, indices, set)

        # not necessary for this test but helpful for clarity
        with model.lock():
            model.states.resize(1)
            set.set_state(0, [2])
            np.testing.assert_array_equal(array.state(0), [2, -1, -1])


class TestArgMax(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant(np.arange(24).reshape(2, 3, 4))
        flat = dwave.optimization.symbols.ArgMax(c)
        ax = dwave.optimization.symbols.ArgMax(c, axis=1)

        with model.lock():
            yield flat
            yield ax

    def test_info(self):
        model = Model()
        c = model.constant([1.1, 2.2, 3.3])
        a = dwave.optimization.mathematical.argmax(c)
        info = a.info()
        self.assertTrue(info.integral)
        self.assertEqual(info.min, 0)
        self.assertEqual(info.max, 2)

    def test_shape(self):
        model = Model()
        c = model.constant([[1, 2, 3], [4, 5, 6]])
        a_1 = dwave.optimization.mathematical.argmax(c)
        a_2 = dwave.optimization.mathematical.argmax(c, axis=0)
        a_3 = dwave.optimization.mathematical.argmax(c, axis=1)

        self.assertEqual(a_1.shape(), tuple())
        self.assertEqual(a_2.shape(), (3,))
        self.assertEqual(a_3.shape(), (2,))

    def test_flat(self):
        """Validate that passing no value for the axis parameter matches
        expected NumPy behavior.
        """

        model = Model()
        c_arr = np.arange(6).reshape(2, 3)
        x = model.integer((2, 3))
        c = model.constant(c_arr)
        s = x + c
        a = dwave.optimization.mathematical.argmax(s)

        with model.lock():
            model.states.resize(1)
            x_arr_1 = np.zeros((2, 3))
            x.set_state(0, x_arr_1)
            np.testing.assert_array_equal(a.state(0), np.argmax(c_arr + x_arr_1))

            x_arr_2 = np.array([[0, 6, 0], [9, 0, 0]])
            x.set_state(0, x_arr_2)
            np.testing.assert_array_equal(a.state(0), np.argmax(c_arr + x_arr_2))

    def test_axis(self):
        """Validate that passing a valid value for the axis parameter results
        in an array output and matches Numpy behavior.
        """

        model = Model()
        c_arr = np.arange(6).reshape(2, 3)
        x = model.integer((2, 3))
        c = model.constant(c_arr)
        s = x + c
        a_1 = dwave.optimization.mathematical.argmax(s, axis=0)
        a_2 = dwave.optimization.mathematical.argmax(s, axis=1)

        with model.lock():
            model.states.resize(1)
            x_arr_1 = np.zeros((2, 3))
            x.set_state(0, x_arr_1)
            np.testing.assert_array_equal(a_1.state(0), np.argmax(c_arr + x_arr_1, axis=0))
            np.testing.assert_array_equal(a_2.state(0), np.argmax(c_arr + x_arr_1, axis=1))

            x_arr_2 = np.array([[0, 6, 0], [9, 0, 0]])
            x.set_state(0, x_arr_2)
            np.testing.assert_array_equal(a_1.state(0), np.argmax(c_arr + x_arr_2, axis=0))
            np.testing.assert_array_equal(a_2.state(0), np.argmax(c_arr + x_arr_2, axis=1))

    def test_high_dim(self):
        """Validate NumPy equivalence for 3D and 4D inputs, for axis=None and
        for every valid axis (positive and negative).
        """
        rng = np.random.default_rng(123)

        for shape in [(2, 3, 4), (2, 3, 2, 3)]:
            with self.subTest(shape=shape):
                model = Model()
                x = model.integer(shape)
                # a permutation guarantees distinct values, so there are no ties
                arr = rng.permutation(math.prod(shape)).reshape(shape)

                nodes = {None: dwave.optimization.mathematical.argmax(x)}
                for axis in range(-len(shape), len(shape)):
                    nodes[axis] = dwave.optimization.mathematical.argmax(x, axis=axis)

                with model.lock():
                    model.states.resize(1)
                    x.set_state(0, arr)
                    for axis, node in nodes.items():
                        with self.subTest(axis=axis):
                            np.testing.assert_array_equal(node.state(0), np.argmax(arr, axis=axis))

    def test_tie_flat(self):
        """Validate that, with axis=None, ties resolve to the first occurrence
        in the flattened (C-order) array, matching NumPy.
        """
        model = Model()
        x = model.integer((2, 3))
        a = dwave.optimization.mathematical.argmax(x)

        cases = [
            # (state, expected flat index)
            ([[1, 5, 2], [5, 0, 5]], 1),  # tie across rows: first occurrence wins
            ([[0, 0, 0], [0, 0, 0]], 0),  # everything tied
            ([[0, 3, 3], [3, 0, 0]], 1),  # tie within a row and across rows
        ]

        with model.lock():
            model.states.resize(1)
            for arr, expected in cases:
                with self.subTest(arr=arr):
                    x.set_state(0, arr)
                    np.testing.assert_array_equal(a.state(0), expected)

    def test_tie_axis(self):
        """Validate that, with an axis, ties resolve to the first occurrence
        along that axis, matching NumPy.
        """
        model = Model()
        x = model.integer((2, 3))
        a_0 = dwave.optimization.mathematical.argmax(x, axis=0)
        a_1 = dwave.optimization.mathematical.argmax(x, axis=1)

        cases = [
            # (state, expected for axis=0, expected for axis=1)
            ([[1, 5, 2], [5, 0, 5]], [1, 0, 1], [1, 0]),
            ([[1, 5, 5], [5, 0, 5]], [1, 0, 0], [1, 0]),  # tie along axis 0 (column 2)
            ([[4, 4, 4], [4, 4, 4]], [0, 0, 0], [0, 0]),  # everything tied
        ]

        with model.lock():
            model.states.resize(1)
            for arr, expected_0, expected_1 in cases:
                with self.subTest(arr=arr):
                    x.set_state(0, arr)
                    np.testing.assert_array_equal(expected_0, np.argmax(arr, axis=0))
                    np.testing.assert_array_equal(expected_1, np.argmax(arr, axis=1))
                    np.testing.assert_array_equal(a_0.state(0), expected_0)
                    np.testing.assert_array_equal(a_1.state(0), expected_1)

    def test_none_predecessor(self):
        with self.assertRaises(TypeError):
            dwave.optimization.mathematical.argmax(None)

    def test_invalid_axis_type(self):
        """Validate that anything other than None or an integer raises a
        TypeError (NumPy's argmax does not accept a tuple of axes) and does
        not add a symbol to the model.
        """
        model = Model()
        c = model.constant(np.arange(6).reshape(2, 3))
        num_symbols = model.num_symbols()

        for axis in [(0, 1), [0], np.array([0]), 1.5, "0", True]:
            with self.subTest(axis=axis):
                with self.assertRaises(TypeError):
                    dwave.optimization.mathematical.argmax(c, axis=axis)

        self.assertEqual(model.num_symbols(), num_symbols)  # no side-effects

    def test_axis_out_of_range(self):
        """Validate that an axis outside [-ndim, ndim) raises a ValueError and
        does not add a symbol to the model.
        """
        model = Model()
        c = model.constant(np.arange(6).reshape(2, 3))
        num_symbols = model.num_symbols()

        for axis in [2, -3, 100, -100]:
            with self.subTest(axis=axis):
                with self.assertRaises(ValueError):
                    dwave.optimization.mathematical.argmax(c, axis=axis)

        self.assertEqual(model.num_symbols(), num_symbols)  # no side-effects

        # the boundary values on either side are valid
        for axis in [-2, 1]:
            with self.subTest(axis=axis):
                dwave.optimization.mathematical.argmax(c, axis=axis)

    def test_zero_dimension_input(self):
        """Validate that a 0-d (scalar) predecessor works with axis=None and
        produces a scalar 0, matching NumPy.
        """
        model = Model()
        const = model.constant(7)
        x = model.integer()
        a_const = dwave.optimization.mathematical.argmax(const)
        a_x = dwave.optimization.mathematical.argmax(x)

        self.assertEqual(a_const.shape(), tuple())
        self.assertEqual(a_x.shape(), tuple())

        with model.lock():
            model.states.resize(1)
            x.set_state(0, 5)
            np.testing.assert_array_equal(a_const.state(0), 0)
            np.testing.assert_array_equal(a_x.state(0), 0)

    def test_empty_predecessors(self):
        """Validate that predecessors with no elements to search raise a
        ValueError, including dynamic arrays that may be empty,
        and that no symbol is added to the model.
        """
        model = Model()
        empty = model.constant([])
        empty_2d = model.constant(np.zeros((0, 3)))
        dynamic = model.set(5)  # may have size 0
        num_symbols = model.num_symbols()

        with self.subTest("empty, axis=None"):
            with self.assertRaises(ValueError):
                dwave.optimization.mathematical.argmax(empty)

        with self.subTest("empty, axis=0"):
            with self.assertRaises(ValueError):
                dwave.optimization.mathematical.argmax(empty, axis=0)

        with self.subTest("empty along the searched axis"):
            with self.assertRaises(ValueError):
                dwave.optimization.mathematical.argmax(empty_2d, axis=0)

        with self.subTest("empty along a non-searched axis"):
            with self.assertRaises(ValueError):
                dwave.optimization.mathematical.argmax(empty_2d, axis=1)

        with self.subTest("dynamic"):
            with self.assertRaises(ValueError):
                dwave.optimization.mathematical.argmax(dynamic)

        self.assertEqual(model.num_symbols(), num_symbols)  # no side-effects

    def test_zero_dimension_explicit_axis(self):
        """Explicit axes on scalar inputs raise ValueError without mutating the model."""
        model = Model()
        scalar = model.constant(7)
        num_symbols = model.num_symbols()

        for axis in [0, -1]:
            with self.subTest(axis=axis):
                with self.assertRaises(ValueError):
                    dwave.optimization.mathematical.argmax(scalar, axis=axis)

        self.assertEqual(model.num_symbols(), num_symbols)

    def test_non_contiguous(self):
        """Validate non-contiguous predecessors (transpose and strided slice)."""
        model = Model()
        arr = np.array([[1, 9, 3], [4, 2, 8]])
        c = model.constant(arr)
        t = dwave.optimization.mathematical.transpose(c)
        strided = c[:, ::2]

        t_flat = dwave.optimization.mathematical.argmax(t)
        t_ax0 = dwave.optimization.mathematical.argmax(t, axis=0)
        t_ax1 = dwave.optimization.mathematical.argmax(t, axis=1)
        strided_flat = dwave.optimization.mathematical.argmax(strided)
        strided_ax1 = dwave.optimization.mathematical.argmax(strided, axis=1)

        with model.lock():
            model.states.resize(1)
            np.testing.assert_array_equal(t_flat.state(0), np.argmax(arr.T))
            np.testing.assert_array_equal(t_ax0.state(0), np.argmax(arr.T, axis=0))
            np.testing.assert_array_equal(t_ax1.state(0), np.argmax(arr.T, axis=1))
            np.testing.assert_array_equal(strided_flat.state(0), np.argmax(arr[:, ::2]))
            np.testing.assert_array_equal(strided_ax1.state(0), np.argmax(arr[:, ::2], axis=1))

    def test_dynamic_non_empty(self):
        """Guaranteed non-empty dynamic inputs support axis=None and axis=0/-ndim,
        and reject other explicit axes.
        """
        model = Model()
        arr = np.array([[1, 5, 2], [4, 3, 6], [9, 1, 0], [2, 8, 7]])
        c = model.constant(arr)
        s = model.set(4, min_size=1)
        d = c[s]  # shape (-1, 3), guaranteed non-empty

        flat = dwave.optimization.mathematical.argmax(d)
        ax0 = dwave.optimization.mathematical.argmax(d, axis=0)
        ax_neg = dwave.optimization.mathematical.argmax(d, axis=-2)

        num_symbols = model.num_symbols()
        for bad_axis in [1, -1]:
            with self.subTest(bad_axis=bad_axis):
                with self.assertRaises(ValueError):
                    dwave.optimization.mathematical.argmax(d, axis=bad_axis)
        self.assertEqual(model.num_symbols(), num_symbols)

        with model.lock():
            model.states.resize(1)
            for subset in [[0, 1], [1, 2, 3], [2]]:
                s.set_state(0, subset)
                sub = arr[subset]
                np.testing.assert_array_equal(flat.state(0), np.argmax(sub))
                np.testing.assert_array_equal(ax0.state(0), np.argmax(sub, axis=0))
                np.testing.assert_array_equal(ax_neg.state(0), np.argmax(sub, axis=-2))

    def test_serialization_roundtrip_semantics(self):
        """Round-tripping a model preserves axis semantics, output shapes, and values."""
        arr = np.array([[5, 2, 7], [4, 9, 1]])
        model = Model()
        c = model.constant(arr)
        flat = dwave.optimization.mathematical.argmax(c)
        ax0 = dwave.optimization.mathematical.argmax(c, axis=0)
        ax1 = dwave.optimization.mathematical.argmax(c, axis=-1)

        with model.to_file() as f:
            loaded = Model.from_file(f)

        loaded_argmax = [
            sym
            for sym in loaded.iter_symbols()
            if isinstance(sym, dwave.optimization.symbols.ArgMax)
        ]
        self.assertEqual(len(loaded_argmax), 3)

        with loaded.lock():
            loaded.states.resize(1)
            expected = [
                (flat.shape(), np.argmax(arr)),
                (ax0.shape(), np.argmax(arr, axis=0)),
                (ax1.shape(), np.argmax(arr, axis=-1)),
            ]
            for sym, (exp_shape, exp_val) in zip(loaded_argmax, expected):
                self.assertEqual(sym.shape(), exp_shape)
                np.testing.assert_array_equal(sym.state(0), exp_val)


class TestArgSort(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant([1, 5, 2, 3])
        argsort = dwave.optimization.symbols.ArgSort(c)

        with model.lock():
            yield argsort

    def test_indexing(self):
        model = Model()
        s = model.set(5)
        c = model.constant(range(5))
        a = dwave.optimization.mathematical.argsort(s)
        b = c[a]

        with model.lock():
            model.states.resize(1)
            s.set_state(0, [1, 4, 2])
            np.testing.assert_array_equal(b.state(), [0, 2, 1])


class TestBasicIndexing(utils.SymbolTests):
    def generate_symbols(self):
        symbols = []

        model = Model()
        x = model.binary(10)
        y = model.set(10)
        z = model.binary((5, 5))

        symbols.append(x[::2])
        symbols.append(x[0])
        symbols.append(y[:4])
        symbols.append(z[0, 3])
        symbols.append(z[::2, 4])

        model.lock()

        yield from symbols

    @typing.no_type_check
    def test_infer_indices_1d(self):
        model = Model()
        x = model.binary(10)

        self.assertEqual(
            dwave.optimization.symbols.BasicIndexing(x)._infer_indices(),
            (slice(0, 10, 1),),
        )
        self.assertEqual(x[1::]._infer_indices(), (slice(1, 10, 1),))
        self.assertEqual(x[:3:]._infer_indices(), (slice(0, 3, 1),))
        self.assertEqual(x[::2]._infer_indices(), (slice(0, 10, 2),))
        self.assertEqual(x[1::2]._infer_indices(), (slice(1, 10, 2),))
        self.assertEqual(x[2::2]._infer_indices(), (slice(2, 10, 2),))
        self.assertEqual(x[::100]._infer_indices(), (slice(0, 10, 100),))
        self.assertEqual(x[100::100]._infer_indices(), (slice(10, 10, 100),))
        self.assertEqual(x[:3:100]._infer_indices(), (slice(0, 10, 100),))  # harmless

        self.assertEqual(x[0]._infer_indices(), (0,))
        self.assertEqual(x[5]._infer_indices(), (5,))

    @typing.no_type_check
    def test_infer_indices_2d(self):
        model = Model()
        x = model.binary(shape=(5, 6))

        self.assertEqual(x[3, 4]._infer_indices(), (3, 4))
        self.assertEqual(x[0, 4]._infer_indices(), (0, 4))
        self.assertEqual(x[0, 0]._infer_indices(), (0, 0))

        self.assertEqual(x[3, 4::2]._infer_indices(), (3, slice(4, 6, 2)))
        self.assertEqual(x[3, 4:4:2]._infer_indices(), (3, slice(4, 4, 2)))

        self.assertEqual(
            dwave.optimization.symbols.BasicIndexing(x)._infer_indices(),
            (slice(0, 5, 1), slice(0, 6, 1)),
        )
        self.assertEqual(x[::2, :]._infer_indices(), (slice(0, 5, 2), slice(0, 6, 1)))
        self.assertEqual(x[:, ::2]._infer_indices(), (slice(0, 5, 1), slice(0, 6, 2)))
        self.assertEqual(x[2:, ::2]._infer_indices(), (slice(2, 5, 1), slice(0, 6, 2)))

    @typing.no_type_check
    def test_infer_indices_3d(self):
        model = Model()
        x = model.binary(shape=(5, 6, 7))

        self.assertEqual(x[3, 4, 0]._infer_indices(), (3, 4, 0))
        self.assertEqual(x[0, 4, 0]._infer_indices(), (0, 4, 0))
        self.assertEqual(x[0, 0, 0]._infer_indices(), (0, 0, 0))

        self.assertEqual(
            dwave.optimization.symbols.BasicIndexing(x)._infer_indices(),
            (slice(0, 5, 1), slice(0, 6, 1), slice(0, 7, 1)),
        )
        self.assertEqual(x[:, 3, :]._infer_indices(), (slice(0, 5, 1), 3, slice(0, 7, 1)))
        self.assertEqual(x[:, :, 3]._infer_indices(), (slice(0, 5, 1), slice(0, 6, 1), 3))

    @typing.no_type_check
    def test_infer_indices_1d_dynamic(self):
        MAX = np.iinfo(np.intp).max  # constant for unbounded slices

        model = Model()
        x = model.set(10)

        self.assertEqual(
            dwave.optimization.symbols.BasicIndexing(x)._infer_indices(),
            (slice(0, MAX, 1),),
        )
        self.assertEqual(x[::2]._infer_indices(), (slice(0, MAX, 2),))
        self.assertEqual(x[5:2:2]._infer_indices(), (slice(5, 2, 2),))
        self.assertEqual(x[:2:]._infer_indices(), (slice(0, 2, 1),))

    def test_state_size(self):
        model = Model()
        self.assertEqual(model.set(10)[::2].state_size(), 5 * 8)


class TestBinaryExpressionOp(utils.SymbolTests):
    rng = np.random.default_rng(1)

    def generate_symbols(self):
        model = Model()

        @dwave.optimization.expression
        def expr(x, y):
            return x + y

        a = model.constant(1.3)
        b = model.constant(1.4)

        bin_op = dwave.optimization.symbols.BinaryExpressionOp(expr, a, b)

        model.lock()

        yield bin_op

    def test_malformed_expression(self):
        model = Model()

        a = model.constant(1.3)
        b = model.constant(1.4)

        # Too many inputs
        @dwave.optimization.expression
        def expr(x, y, z):
            return x + y + z

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.BinaryExpressionOp(expr, a, b)

    def test_mismatched_expression(self):
        model = Model()

        a = model.constant(1.3)
        b = model.constant(1.4)

        # Disjoint domain
        @dwave.optimization.expression(x=dict(lower_bound=-2, upper_bound=-1))
        def expr1(x, y):
            return x + y

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.BinaryExpressionOp(expr1, a, b)

        # Integral domain
        @dwave.optimization.expression(x=dict(integral=True))
        def expr2(x, y):
            return x + y

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.BinaryExpressionOp(expr2, a, b)

    def test_shaped(self):
        model = Model()

        a_data = np.array([[1, 2, 3], [4, 5, 6]])
        a = model.constant(a_data)
        b = model.constant(a_data + 1)

        @dwave.optimization.expression
        def expr(x, y):
            return x + y - 1

        op_a = dwave.optimization.symbols.BinaryExpressionOp(expr, a, b)

        model.lock()

        model.states.resize(1)

        np.testing.assert_array_equal(2 * a_data, op_a.state())


class TestBinaryVariable(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.binary(10)
        y = model.binary((3, 3))
        model.lock()
        yield x
        yield y

        model = Model()
        z = model.binary([5])
        model.lock()
        yield z

    def test(self):
        model = Model()

        model.binary([10])

    def test_empty_with_axis_bounds(self):
        # https://github.com/dwavesystems/dwave-optimization/issues/635
        model = Model()
        model.states.resize(1)

        with self.assertRaises(ValueError):
            model.binary(shape=0, axes_sums_subject_to=[(0, ">=", 1)])

        b = model.binary(shape=0, axes_sums_subject_to=[(0, "<=", 1)])
        with model.lock():
            np.testing.assert_array_equal(b.state(0), [])

    @typing.no_type_check
    def test_exceptions(self):
        model = Model()

        class Scalar:
            def __float__(self):
                return 1.0

        x = model.binary((2, 3), sum_subject_to=[("==", Scalar())])
        self.assertEqual(x.sum_constraints(), [(["=="], [1])])

        # infeasible sum constraint
        with self.assertRaises(ValueError):
            model.binary((2, 3), upper_bound=[0, 1, 0, 0, 1, 0], sum_subject_to=[(">=", 3)])
        with self.assertRaises(ValueError):
            model.binary(
                (2, 3), lower_bound=[0, 1, 0, 0, 1, 0], axes_sums_subject_to=[(0, "==", 0)]
            )
        with self.assertRaises(ValueError):
            model.binary(
                (2, 3), lower_bound=[0, 1, 0, 0, 1, 0], axes_sums_subject_to=[(0, "<=", 0)]
            )
        with self.assertRaises(ValueError):
            model.binary(
                (2, 3), upper_bound=[0, 1, 0, 0, 1, 0], axes_sums_subject_to=[(0, ">=", 2)]
            )

        # incorrect number of operators and or bounds
        with self.assertRaises(TypeError):
            model.binary((2, 3), sum_subject_to=[("!=", 1)])  # `!=` is not allowed
        with self.assertRaises(TypeError):
            model.binary((2, 3), sum_subject_to=[("==", [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), sum_subject_to=[(["==", "<=", "=="], [0])])
        with self.assertRaises(ValueError):
            model.binary((2, 3), axes_sums_subject_to=[(0, "==", [0, 0, 0])])
        with self.assertRaises(ValueError):
            model.binary((2, 3), axes_sums_subject_to=[(0, ["==", "<=", "=="], [0, 0])])

        # check bad argument format
        with self.assertRaises(TypeError):
            model.binary((2, 3), axes_sums_subject_to=[(1.1, "<=", [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), axes_sums_subject_to=[(1, 4, [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), axes_sums_subject_to=[(1, ["!="], [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), axes_sums_subject_to=[(1, ["=="], [[0, 0, 0]])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), axes_sums_subject_to=[(1, [["<="]], [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.binary((2, 3), sum_subject_to=[([["<="]], [0, 0, 0])])

        # invalid number of sum constraints
        with self.assertRaises(ValueError):
            model.binary((2, 3), sum_subject_to=[("==", 1), ("<=", 0)])
        with self.assertRaises(ValueError):
            model.binary(
                (2, 3), sum_subject_to=[("==", 1)], axes_sums_subject_to=[(1, "<=", [1, 1, 1])]
            )
        with self.assertRaises(ValueError):
            model.binary((2, 3), axes_sums_subject_to=[(0, "==", 1), (1, "<=", [1, 1, 1])])

    def test_index_wise_bounds(self):
        model = Model()
        x = model.binary(lower_bound=0, upper_bound=1)
        self.assertEqual(x.lower_bound(), 0)
        self.assertEqual(x.upper_bound(), 1)

        x = model.binary((2, 2), upper_bound=0)
        self.assertTrue(x.upper_bound() == 0)

        x = model.binary((2, 3), -3, [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(x.lower_bound(), 0.0)
        self.assertTrue(np.all(x.upper_bound() == [[1, 0, 0], [1, 0, 0]]))

        with self.assertRaises(ValueError):
            model.binary((2, 3), upper_bound=np.nan)

        with self.assertRaises(ValueError):
            model.binary((2, 3), upper_bound=np.arange(6))

    def test_sum_constraints(self):
        model = Model()

        # stores correct sum constraint
        x = model.binary((2, 3), sum_subject_to=[("==", 1)])
        self.assertEqual(x.sum_constraints(), [(["=="], [1])])
        x = model.binary((2, 3), sum_subject_to=[("==", 1)])
        self.assertEqual(x.sum_constraints(), [(["=="], [1])])
        x = model.binary((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], [1, 2])])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1, 2])])
        x = model.binary((2, 3), axes_sums_subject_to=[(1, "<=", [1, 2, 1])])
        self.assertEqual(x.sum_constraints(), [(1, ["<="], [1, 2, 1])])
        x = model.binary((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], 1)])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1])])
        x = model.binary((2, 3), axes_sums_subject_to=[(0, "<=", 1)])
        self.assertEqual(x.sum_constraints(), [(0, ["<="], [1])])
        x = model.binary((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], np.asarray([1, 2]))])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1, 2])])

    def test_no_shape(self):
        model = Model()
        x = model.binary()

        self.assertEqual(x.shape(), tuple())
        model.states.resize(1)
        self.assertEqual(x.state(0).shape, tuple())

    def test_subscript(self):
        model = Model()

        x = model.binary(5)

        self.assertEqual(x[0].shape(), tuple())
        self.assertEqual(x[1:3].shape(), (2,))

    # Todo: we can generalize many of these tests for all decisions that can have
    # their state set

    @typing.no_type_check
    def test_shape(self):
        model = Model()

        with self.assertRaises(TypeError):
            model.binary(3.5)

        with self.assertRaises(ValueError):
            model.binary([0.5])

    def test_serialization(self):
        model = Model()
        binary_vars = [
            model.binary((5, 2)),
            model.binary(),
            model.binary(3, lower_bound=1),
            model.binary(2, upper_bound=[0, 1]),
            model.binary(6, sum_subject_to=[("<=", 2)]),
            model.binary((2, 3), sum_subject_to=[("<=", 2)]),
            model.binary((2, 3), axes_sums_subject_to=[(1, "<=", [0, 1, 2])]),
            model.binary((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], 1)]),
        ]

        model.lock()
        with model.to_file() as f:
            copy = Model.from_file(f)

        new: dwave.optimization.symbols.BinaryVariable
        for old, new in zip(binary_vars, copy.iter_decisions()):  # ty: ignore[invalid-assignment]
            self.assertEqual(old.shape(), new.shape())
            size: int = old.size()  # ty: ignore[invalid-assignment]
            self.assertIsInstance(size, int)
            for i in range(size):
                self.assertTrue(np.all(old.lower_bound() == new.lower_bound()))
                self.assertTrue(np.all(old.upper_bound() == new.upper_bound()))
                self.assertEqual(old.sum_constraints(), new.sum_constraints())

    def test_state_serialization_uninitialized(self):
        model = Model()
        x = model.binary(5)
        model.lock()
        model.states.resize(2)

        x.set_state(1, [0, 1, 0, 0, 1])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        np.testing.assert_array_equal(x.state(1), [0, 1, 0, 0, 1])

    def test_set_state(self):
        with self.subTest("array-like"):
            model = Model()
            model.states.resize(1)
            x = model.binary([5, 5])

            x.set_state(0, np.arange(25) % 2)
            np.testing.assert_array_equal(x.state(), np.arange(25).reshape((5, 5)) % 2)
            x.set_state(0, 1 - np.arange(25).reshape((5, 5)) % 2)
            np.testing.assert_array_equal(x.state(), 1 - np.arange(25).reshape((5, 5)) % 2)

        with self.subTest("Default bounds test"):
            model = Model()
            model.states.resize(1)
            x = model.binary(1)
            x.set_state(0, 0)
            with np.testing.assert_raises(ValueError):
                x.set_state(0, -1)
            with np.testing.assert_raises(ValueError):
                x.set_state(0, 2)

        with self.subTest("Simple index-wise bounds test"):
            model = Model()
            model.states.resize(1)
            x = model.binary(2, lower_bound=[-1, 0.9], upper_bound=[1.1, 1.2])
            x.set_state(0, [0, 1])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, 2)
            with np.testing.assert_raises(ValueError):
                x.set_state(1, 0)

        with self.subTest("Simple sum constraint test"):
            model = Model()
            model.states.resize(1)

            x = model.binary((2, 2), sum_subject_to=[("<=", 1)])
            x.set_state(0, [0, 1, 0, 0])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 1, 0, 1])

            x = model.binary((2, 3), axes_sums_subject_to=[(0, "==", 1)])
            x.set_state(0, [0, 1, 0, 1, 0, 0])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 1, 0, 1, 0, 0])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [0, 1, 0, 0, 0, 0])

            x = model.binary((2, 2), axes_sums_subject_to=[(1, ["<=", ">="], [0, 2])])
            x.set_state(0, [0, 1, 0, 1])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 1, 0, 1])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [0, 0, 0, 1])

        with self.subTest("invalid state index"):
            model = Model()
            x = model.binary(5)

            # No states have been created
            with self.assertRaisesRegex(ValueError, r"^index out of range: 0$"):
                x.set_state(0, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, range(5))

            # Some states have been created
            model.states.resize(5)
            with self.assertRaisesRegex(ValueError, r"^index out of range: 5$"):
                x.set_state(5, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, range(5))

        with self.subTest("non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x = model.binary(5)

            x.set_state(0, [0.5, 0.75, 0.5, 1.0, 0.1])
            np.testing.assert_array_equal(x.state(), [0, 0, 0, 1, 0])

        with self.subTest("invalid"):
            model = Model()
            model.states.resize(1)
            x = model.binary([5])

            # wrong entries
            with self.assertRaisesRegex(ValueError, r"Invalid data provided for node"):
                x.set_state(0, [0, 0, 1, 2, 0])

            # wrong size
            with self.assertRaises(ValueError):
                x.set_state(0, [0, 1, 2])


class TestBroadcastTo(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.constant(np.asarray([[0], [1], [2]]))
        b0 = broadcast_to(x, (3, 4))
        b1 = broadcast_to(x, (2, 3, 1))
        y = model.constant(5)
        b2 = broadcast_to(y, 10)
        with model.lock():
            yield from [b0, b1, b2]

    def test_exceptions(self):
        model = Model()
        x = model.integer(5)
        y = model.integer((5, 3))
        z = model.set(5)

        with self.assertRaisesRegex(
            ValueError,
            r"cannot broadcast shape \(5,\) to \(3,\)",
        ):
            broadcast_to(x, 3)

        with self.assertRaisesRegex(
            ValueError,
            r"cannot broadcast shape \(5, 3\) to \(3,\); cannot broadcast to a smaller number of dimensions",
        ):
            broadcast_to(y, (3,))

        with self.assertRaisesRegex(
            ValueError,
            r"cannot broadcast shape \(-1,\) to \(1,\); cannot broadcast a dynamic shape to a fixed shape",
        ):
            broadcast_to(z, (1,))

        with self.assertRaisesRegex(
            ValueError,
            r"cannot broadcast shape \(5,\) to \(5, 1\)",
        ):
            broadcast_to(x, (5, 1))

        with self.assertRaisesRegex(
            ValueError,
            r"cannot broadcast shape \(5,\) to \(-1, 5\); cannot broadcast a fixed shape to a dynamic shape",
        ):
            broadcast_to(x, (-1, 5))

        with self.assertRaises(ValueError):
            broadcast_to(x, "hello")  # ty: ignore[invalid-argument-type]

        self.assertEqual(model.num_symbols(), 3)  # no side effects

    def test_state_size(self):
        for symbol in self.generate_symbols():
            self.assertEqual(symbol.state_size(), 0)

        model = Model()
        x = model.constant(5)
        dwave.optimization.broadcast_to(x, (10, 5))
        self.assertEqual(model.num_symbols(), 2)
        self.assertEqual(model.state_size(), x.state_size())


class TestBSpline(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.constant([2])
        k = 2
        t = [0, 1, 2, 3, 4, 5, 6]
        c = [-1, 2, 0, -1]
        bspline_node = bspline(x, k, t, c)
        model.lock()
        yield bspline_node

    def test_simple(self):
        model = Model()
        x = model.constant([2.0, 2.5, 3.0, 3.5, 4.0])
        k = 2
        t = [0, 1, 2, 3, 4, 5, 6]
        c = [-1, 2, 0, -1]
        bspline_node = bspline(x, k, t, c)
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(bspline_node.state(), [0.5, 1.375, 1.0, 0.125, -0.5])

    def test_errors(self):
        model = Model()
        with self.subTest("node pointer does not accept multi-d arrays"):
            x = model.constant([[0, 2.0], [2.5, 3.0]])
            k = 2
            t = [0, 1, 2, 3, 4, 5, 6]
            c = [-1, 2, 0, -1]
            with self.assertRaisesRegex(ValueError, ("node pointer cannot be multi-d array")):
                bspline(x, k, t, c)
        with self.subTest("degree is less than 5"):
            x = model.constant([2.0, 2.5, 3.0, 3.5, 4.0])
            k = 5
            t = [0, 1, 2, 3, 4, 5, 6]
            c = [-1, 2, 0, -1]
            with self.assertRaisesRegex(ValueError, ("bspline degree should be smaller than 5")):
                bspline(x, k, t, c)
        with self.subTest("number of knots is smaller than 20"):
            x = model.constant([2.0, 2.5, 3.0, 3.5, 4.0])
            k = 4
            t = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 15, 16, 17, 18, 19]
            c = [-1, 2, 0, -1]
            with self.assertRaisesRegex(ValueError, ("number of knots should be smaller than 20")):
                bspline(x, k, t, c)
        with self.subTest("degree, len(knots) and len(coefficients)"):
            x = model.constant([2.0, 2.5, 3.0, 3.5, 4.0])
            k = 2
            t = [0, 1, 2, 3, 4, 5]
            c = [-1, 2, 0, -1]
            with self.assertRaisesRegex(
                ValueError,
                ("number of knots should be equal to sum ofdegree, number of coefficients and 1"),
            ):
                bspline(x, k, t, c)
        with self.subTest("bspline node only interpolates inside the base interval"):
            x = model.constant([0, 5])
            k = 2
            t = [0, 1, 2, 3, 4, 5, 6]
            c = [-1, 2, 0, -1]
            with self.assertRaisesRegex(
                ValueError,
                ("bspline node only interpolates inside the base interval: 2.000000 to 4.000000"),
            ):
                bspline(x, k, t, c)


class TestConcatenate(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.constant(np.arange(12)).reshape((2, 1, 2, 3))
        y = model.constant(np.arange(24)).reshape((2, 2, 2, 3))
        z = model.constant(np.arange(36)).reshape((2, 3, 2, 3))
        c = dwave.optimization.symbols.Concatenate((x, y, z), axis=1)
        model.lock()
        yield c

    def test_simple_concatenate(self):
        model = Model()
        with self.subTest("Concatenate ndarray of binary returns Concatenate"):
            A = [model.binary(5), model.binary(5)]
            self.assertIsInstance(
                dwave.optimization.concatenate(tuple(A)), dwave.optimization.symbols.Concatenate
            )
        with self.subTest("Concatenate Iterable and Sized of length 1 returns ArraySymbol"):
            self.assertIsInstance(
                dwave.optimization.concatenate((model.binary(5),)),
                dwave.optimization.model.ArraySymbol,
            )

    def test_errors(self):
        model = Model()
        with self.subTest("zero dimensions"):
            a = model.constant(1)
            with self.assertRaisesRegex(
                ValueError,
                "axis 0 is out of bounds for array of dimension 0",
            ):
                dwave.optimization.concatenate((a,))

        with self.subTest("same number of dimensions"):
            A = model.constant(np.arange(6)).reshape((1, 2, 3))
            B = model.constant(np.arange(24)).reshape((1, 2, 3, 4))
            with self.assertRaisesRegex(
                ValueError,
                (
                    r"^all the input arrays must have the same "
                    r"number of dimensions, but the array at index 0 "
                    r"has 3 dimension\(s\) and the array at index 1 "
                    r"has 4 dimension\(s\)"
                ),
            ):
                dwave.optimization.symbols.Concatenate((A, B))

        with self.subTest("array shapes are the same"):
            A = model.constant(np.arange(6)).reshape((1, 2, 3))
            B = model.constant(np.arange(6)).reshape((3, 2, 1))
            axis = 1
            with self.assertRaisesRegex(
                ValueError,
                (
                    r"^all the input array dimensions except for the "
                    r"concatenation axis must match exactly, but "
                    r"along dimension 0, the array at index 0 has "
                    r"size 1 and the array at index 1 has size 3"
                ),
            ):
                dwave.optimization.symbols.Concatenate((A, B), axis)

        with self.subTest("axis out of bounds"):
            A = model.constant(np.arange(6)).reshape((1, 2, 3))
            B = model.constant(np.arange(6)).reshape((1, 2, 3))
            axis = 3
            with self.assertRaisesRegex(
                ValueError, r"^axis 3 is out of bounds for array of dimension 3"
            ):
                dwave.optimization.symbols.Concatenate((A, B), axis)


class TestConstant(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(25, dtype=np.double).reshape((5, 5)))
        B = model.constant([0, 1, 2, 3, 4])
        model.constant(np.arange(25, dtype=np.double))
        model.constant(np.arange(1, 26, dtype=np.double).reshape((5, 5)))
        model.lock()
        yield A
        yield B

    def test_truthy(self):
        model = Model()

        self.assertTrue(model.constant(1))
        self.assertFalse(model.constant(0))
        self.assertTrue(model.constant(1.1))
        self.assertFalse(model.constant(0.0))

        self.assertTrue(not model.constant(0))
        self.assertFalse(not model.constant(1))

        # these are all ambiguous
        with self.assertRaises(ValueError):
            bool(model.constant([]))
        with self.assertRaises(ValueError):
            bool(model.constant([0, 1]))
        with self.assertRaises(ValueError):
            bool(model.constant([0]))

        # the type is correct
        self.assertIsInstance(model.constant(123.4).__bool__(), bool)

    @unittest.skipIf(
        (sys.version_info.major, sys.version_info.minor) < (3, 12),
        "Python-level access to the buffer protocol requires Python 3.12+",
    )
    @typing.no_type_check
    def test_buffer_flags(self):
        import inspect  # for the buffer flags

        model = Model()

        A = model.constant(np.arange(25).reshape(5, 5))

        # A few smoke tests to make sure we're not being overly restrictive with
        # our flags for the cases we care about
        memoryview(A)
        np.asarray(A)

        # We never allow a writeable buffer
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.WRITABLE)

        # While we often incidentally export contiguous buffers, we don't
        # respect the request (for now)
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.ANY_CONTIGUOUS)
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.C_CONTIGUOUS)
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.F_CONTIGUOUS)

        # Currently we always expose stride information
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.ND)
        with self.assertRaises(BufferError):
            A.__buffer__(inspect.BufferFlags.SIMPLE)

    def test_comparisons(self):
        model = Model()

        # zero = model.constant(0)
        one = model.constant(1)
        onetwo = model.constant([1, 2])

        operators = [operator.eq, operator.ge, operator.gt, operator.le, operator.lt, operator.ne]

        for op in operators:
            with self.subTest(op):
                self.assertEqual(op(one, 1), op(1, 1))
                self.assertEqual(op(1, one), op(1, 1))

                self.assertEqual(op(one, 2), op(1, 2))
                self.assertEqual(op(2, one), op(2, 1))

                self.assertEqual(op(one, 0), op(1, 0))
                self.assertEqual(op(0, one), op(0, 1))

                np.testing.assert_array_equal(op(onetwo, [1, 2]), op(np.asarray([1, 2]), [1, 2]))
                np.testing.assert_array_equal(op(onetwo, [1, 0]), op(np.asarray([1, 2]), [1, 0]))
                np.testing.assert_array_equal(op([1, 2], onetwo), op(np.asarray([1, 2]), [1, 2]))
                np.testing.assert_array_equal(op([1, 0], onetwo), op(np.asarray([1, 0]), [1, 2]))

    def test_copy(self):
        model = Model()

        arr = np.arange(25, dtype=np.double).reshape((5, 5))
        A = model.constant(arr)

        np.testing.assert_array_equal(A, arr)
        self.assertTrue(np.shares_memory(np.asarray(A), arr))

    def test_index(self):
        model = Model()

        self.assertEqual(list(range(model.constant(0))), [])
        self.assertEqual(list(range(model.constant(4))), [0, 1, 2, 3])

        with self.assertRaises(TypeError):
            range(model.constant([0]))  # not a scalar

        self.assertEqual(int(model.constant(0)), 0)
        self.assertEqual(int(model.constant(1)), 1)

        with self.assertRaises(TypeError):
            int(model.constant([0]))  # not a scalar

    def test_info(self):
        model = Model()

        with self.subTest(5):
            info = model.constant(5).info()
            self.assertEqual(info.min, 5)
            self.assertEqual(info.max, 5)
            self.assertTrue(info.integral)
            self.assertEqual(info.size, 1)

        with self.subTest([0, 2.4, 4.2]):
            info = model.constant([0, 2.4, 4.2]).info()
            self.assertEqual(info.min, 0)
            self.assertEqual(info.max, 4.2)
            self.assertFalse(info.integral)
            self.assertEqual(info.size, 3)

    def test_noncontiguous(self):
        model = Model()
        c = model.constant(np.arange(6)[::2])
        np.testing.assert_array_equal(c, [0, 2, 4])

    def test_scalar(self):
        model = Model()
        c = model.constant(5)
        self.assertEqual(c.shape(), tuple())
        np.testing.assert_array_equal(c, 5)

    def test_nonfinite_values(self):
        model = Model()

        with self.assertRaises(ValueError):
            model.constant(float("nan"))

        with self.assertRaises(ValueError):
            model.constant(float("inf"))

        with self.assertRaises(ValueError):
            model.constant(-float("inf"))

        with self.assertRaises(ValueError):
            model.constant(np.array([0, 5, np.nan]))

    def test_readonly(self):
        model = Model()

        arr = np.ones(3)
        arr.setflags(write=False)
        c = model.constant(arr)
        np.testing.assert_array_equal(arr, c)

    def test_interning(self):
        model = Model()

        c = model.constant(5)
        self.assertEqual(model.num_symbols(), 1)

        d = model.constant(5)
        self.assertEqual(model.num_symbols(), 1)
        self.assertEqual(c.id(), d.id())

        d = model.constant([5])
        self.assertEqual(model.num_symbols(), 2)
        self.assertNotEqual(c.id(), d.id())

        a = model.constant([1, 2, 3, 4])
        self.assertEqual(model.num_symbols(), 3)

        b = model.constant([1, 2, 3, 4])
        self.assertEqual(model.num_symbols(), 3)
        self.assertEqual(a.id(), b.id())

        x = model.constant([[1, 2, 3, 4], [5, 6, 7, 8]])
        self.assertEqual(model.num_symbols(), 4)
        self.assertEqual(x.shape(), (2, 4))

        y = model.constant([[1, 2, 3, 4], [5, 6, 7, 8]])
        self.assertEqual(model.num_symbols(), 4)
        self.assertEqual(y.shape(), (2, 4))
        self.assertEqual(x.id(), y.id())

        z = model.constant([[1, 2], [3, 4], [5, 6], [7, 8]])
        self.assertEqual(model.num_symbols(), 5)
        self.assertEqual(z.shape(), (4, 2))
        self.assertNotEqual(x.id(), z.id())


class TestCopy(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant(np.arange(25).reshape(5, 5))
        c_copy = c.copy()
        c_indexed_copy = c[::2, 1:4].copy()
        with model.lock():
            yield c_copy
            yield c_indexed_copy

    def test_simple(self):
        model = Model()
        c = model.constant(np.arange(25).reshape(5, 5))
        copy = c[::2, 1:4].copy()
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(copy.state(), np.arange(25).reshape(5, 5)[::2, 1:4])


class TestCos(utils.UnaryOpTests):
    def op(self, x):
        return np.cos(x)

    def symbol_op(self, x):
        return dwave.optimization.cos(x)


class TestDisjointBitSetsVariable(utils.SymbolTests):
    def test_inequality(self):
        # TODO re-enable this once equality has been fixed
        pass

    def generate_symbols(self):
        model = Model()
        d, ds = model.disjoint_bit_sets(10, 4)
        model.lock()
        yield d
        yield from ds

    def test(self):
        model = Model()

        model.disjoint_bit_sets(10, 4)

    def test_construction(self):
        model = Model()

        with self.assertRaises(ValueError):
            model.disjoint_bit_sets(-5, 1)
        with self.assertRaises(ValueError):
            model.disjoint_bit_sets(1, -5)

        model.states.resize(1)

        _, (x,) = model.disjoint_bit_sets(0, 1)
        self.assertEqual(x.shape(), (0,))

    def test_num_returned_nodes(self):
        model = Model()

        model.disjoint_bit_sets(10, 4)

    def test_set_state(self):
        with self.subTest("array-like output lists"):
            model = Model()
            model.states.resize(1)
            x, ys = model.disjoint_bit_sets(5, 3)
            model.lock()

            x.set_state(0, [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])

            np.testing.assert_array_equal(ys[0].state(), [1, 1, 0, 0, 0])
            np.testing.assert_array_equal(ys[1].state(), [0, 0, 1, 1, 0])
            np.testing.assert_array_equal(ys[2].state(), [0, 0, 0, 0, 1])

        with self.subTest("invalid state index"):
            model = Model()
            x, _ = model.disjoint_bit_sets(5, 3)

            state = [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]]

            # No states have been created
            with self.assertRaisesRegex(ValueError, r"^index out of range: 0$"):
                x.set_state(0, state)
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, state)

            # Some states have been created
            model.states.resize(5)
            with self.assertRaisesRegex(ValueError, r"^index out of range: 5$"):
                x.set_state(5, state)
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, state)

        with self.subTest("non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x, ys = model.disjoint_bit_sets(5, 3)
            model.lock()

            x.set_state(0, [[1.1, 1, 0.0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])
            np.testing.assert_array_equal(ys[0].state(), [1, 1, 0, 0, 0])

        with self.subTest("invalid"):
            model = Model()
            model.states.resize(1)
            x, ys = model.disjoint_bit_sets(5, 3)
            model.lock()

            with self.assertRaisesRegex(
                ValueError, r"^disjoint set elements must be in exactly one bit-set once$"
            ):
                x.set_state(0, [[1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]])

            with self.assertRaisesRegex(
                ValueError, r"^disjoint set elements must be in exactly one bit-set once$"
            ):
                x.set_state(0, [[0, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])

            # wrong number of lists
            with self.assertRaises(ValueError):
                x.set_state(0, [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])

    def test_state_serialization_explicit(self):
        model = Model()
        model.states.resize(1)
        x, ys = model.disjoint_bit_sets(5, 3)
        model.lock()

        x.set_state(0, [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])
        with model.states.to_file() as f:
            model.states.from_file(f)

        np.testing.assert_array_equal(ys[0].state(), [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(ys[1].state(), [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(ys[2].state(), [0, 0, 0, 0, 1])

    def test_state_serialization_uninitialized(self):
        model = Model()
        x, ys = model.disjoint_bit_sets(5, 3)
        model.lock()
        model.states.resize(2)

        x.set_state(1, [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        self.assertFalse(ys[0].has_state(0))
        self.assertFalse(ys[1].has_state(0))
        self.assertFalse(ys[2].has_state(0))

        np.testing.assert_array_equal(ys[0].state(1), [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(ys[1].state(1), [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(ys[2].state(1), [0, 0, 0, 0, 1])


class TestDisjointCover(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        sets = [model.constant([0, 1, 2]), model.constant([3, 4])]
        cover = dwave.optimization.symbols.IsDisjointCover(sets, 5)

        with model.lock():
            yield cover

    def test(self):
        from dwave.optimization.symbols import IsDisjointCover

        model = Model()
        sets = [model.constant([0, 1, 2]), model.constant([3, 4])]
        cover = dwave.optimization.symbols.IsDisjointCover(sets, 5)
        self.assertIsInstance(cover, IsDisjointCover)

    def test_state(self):
        model = Model()
        # a disjoint cover
        sets = [model.constant([0, 1, 2]), model.constant([3, 4])]
        cover = dwave.optimization.symbols.IsDisjointCover(sets, 5)
        model.states.resize(1)
        with model.lock():
            expected = np.array([1.0])
            np.testing.assert_array_almost_equal(cover.state(0), expected)

        # not disjoint
        sets = [model.constant([0, 1, 2]), model.constant([2, 3, 4])]
        cover = dwave.optimization.symbols.IsDisjointCover(sets, 5)
        with model.lock():
            expected = np.array([0.0])
            np.testing.assert_array_almost_equal(cover.state(0), expected)

    def test_lists(self):
        """One intended use is to replace disjoint_lists_symbol"""
        model = Model()
        x = model.list(4, 0, 4)
        y = model.list(4, 0, 4)
        cover = is_disjoint_cover([x, y])
        self.assertEqual(cover.primary_set_size, 4)
        model.states.resize(1)
        with model.lock():
            x.set_state(0, [0, 1])
            y.set_state(0, [2, 3])
            expected = np.array([1.0])
            np.testing.assert_array_almost_equal(cover.state(0), expected)

            x.set_state(0, [0])
            y.set_state(0, [2, 3])
            expected = np.array([0.0])
            np.testing.assert_array_almost_equal(cover.state(0), expected)

    def test_lists_empty(self):
        """An edge case that we should handle for backwards compatibility"""
        # model.disjoint_lists_symbol(0, 1) is valid and does not intrinsically make model infeasible
        model = Model()
        x = model.list(0, 0, 0)
        cover = is_disjoint_cover([x], primary_set_size=0)
        model.states.resize(1)
        with model.lock():
            x.set_state(0, [])
            expected = np.array([1.0])
            np.testing.assert_array_almost_equal(cover.state(0), expected)


class TestDisjointListsVariable(utils.SymbolTests):
    def test_inequality(self):
        # TODO re-enable this once equality has been fixed
        pass

    def generate_symbols(self):
        model = Model()
        d = model.disjoint_lists_symbol(10, 4)
        model.lock()
        yield d
        yield from d

    def test(self):
        model = Model()

        dls = model.disjoint_lists_symbol(10, 4)

        self.assertEqual(dls.primary_set_size(), 10)
        self.assertEqual(dls.num_disjoint_lists(), 4)

    def test_deprecated_creation_method(self):
        model = Model()
        with self.assertWarnsRegex(
            DeprecationWarning, r"The return behavior of Model.disjoint_lists\(\) is deprecated"
        ):
            d, dls = model.disjoint_lists(10, 4)

        self.assertIsInstance(d, dwave.optimization.symbols.DisjointLists)
        self.assertEqual(len(dls), 4)
        self.assertIsInstance(dls[0], dwave.optimization.symbols.DisjointList)

    def test_indexing(self):
        model = Model()

        dls = model.disjoint_lists_symbol(10, 4)

        self.assertEqual(len(list(dls)), 4)
        self.assertIsInstance(dls[0], dwave.optimization.symbols.DisjointList)
        self.assertIsInstance(dls[3], dwave.optimization.symbols.DisjointList)

        with self.assertRaises(IndexError):
            dls[4]

    def test_construction(self):
        model = Model()

        with self.assertRaises(ValueError):
            model.disjoint_lists_symbol(-5, 1)
        with self.assertRaises(ValueError):
            model.disjoint_lists_symbol(1, -5)

        model.states.resize(1)

        ds = model.disjoint_lists_symbol(0, 1)
        self.assertEqual(ds[0].shape(), (-1,))  # todo: handle this special case

    def test_num_returned_nodes(self):
        model = Model()

        model.disjoint_lists_symbol(10, 4)

        # One DisjointListsNode, and one node for each of the 4 successor lists
        self.assertEqual(model.num_nodes(), 5)

    def test_set_state(self):
        with self.subTest("array-like output lists"):
            model = Model()
            model.states.resize(1)
            x = model.disjoint_lists_symbol(5, 3)
            model.lock()

            x.set_state(0, [[0, 1], [2, 3], [4]])

            np.testing.assert_array_equal(x[0].state(), [0, 1])
            np.testing.assert_array_equal(x[1].state(), [2, 3])
            np.testing.assert_array_equal(x[2].state(), [4])

        with self.subTest("invalid state index"):
            model = Model()
            x = model.disjoint_lists_symbol(5, 3)

            state = [[0, 1, 2, 3, 4], [], []]

            # No states have been created
            with self.assertRaisesRegex(ValueError, r"^index out of range: 0$"):
                x.set_state(0, state)
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, state)

            # Some states have been created
            model.states.resize(5)
            with self.assertRaisesRegex(ValueError, r"^index out of range: 5$"):
                x.set_state(5, state)
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, state)

        with self.subTest("non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x = model.disjoint_lists_symbol(5, 3)
            model.lock()

            x.set_state(0, [[4.5, 3, 2, 1, 0], [], []])
            np.testing.assert_array_equal(x[0].state(), [4, 3, 2, 1, 0])

        with self.subTest("invalid"):
            model = Model()
            model.states.resize(1)
            x = model.disjoint_lists_symbol(5, 3)
            model.lock()

            with self.assertRaisesRegex(
                ValueError, r"^disjoint list elements must be in exactly one list once$"
            ):
                x.set_state(0, [[0, 0, 1, 2, 3], [], []])

            with self.assertRaisesRegex(
                ValueError, r"^disjoint list elements must be in exactly one list once$"
            ):
                x.set_state(0, [[0, 1, 2, 3], [3], [4]])

            with self.assertRaisesRegex(
                ValueError,
                (
                    r"^disjoint lists must contain all elements in the range "
                    r"\[0, primary_set_size\)$"
                ),
            ):
                x.set_state(0, [[0, 1, 2], [], [4]])

            # wrong number of lists
            with self.assertRaises(ValueError):
                x.set_state(0, [[0, 1, 2, 3, 4], [], [], []])

    def test_state_size(self):
        model = Model()

        d = model.disjoint_lists_symbol(10, 4)

        self.assertEqual(d.state_size(), 0)
        for s in d:
            self.assertEqual(s.state_size(), 10 * 8)

    def test_state_serialization_uninitialized(self):
        model = Model()
        d = model.disjoint_lists_symbol(5, 3)
        d0, d1, d2 = d[0], d[1], d[2]
        model.lock()
        model.states.resize(2)

        d.set_state(1, [[0, 1], [2], [3, 4]])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(d.has_state(0))
        self.assertFalse(d0.has_state(0))
        self.assertFalse(d1.has_state(0))
        self.assertFalse(d2.has_state(0))

        np.testing.assert_array_equal(d0.state(1), [0, 1])
        np.testing.assert_array_equal(d1.state(1), [2])
        np.testing.assert_array_equal(d2.state(1), [3, 4])


class TestDivide(utils.BinaryOpTests):
    def assertDictSuperset(self, super, sub):
        # Allow ourselves to add more information to `ArraySymbol.info`
        for key, value in sub.items():
            self.assertIn(key, super)
            self.assertEqual(super[key], value)

    def generate_symbols(self):
        model = Model()

        a = model.constant(1)
        b = model.constant(2)
        zero = model.constant(0)

        # all of these syntax encode the same operation
        w = a / b
        x = b / a

        y = dwave.optimization.divide(a, zero)
        z = dwave.optimization.safe_divide(zero, a)  # deprecated alias

        with model.lock():
            yield from (w, x, y, z)

    def op(self, lhs, rhs):
        return np.divide(lhs, rhs, out=None, where=(rhs != 0))

    def symbol_op(self, lhs, rhs):
        return safe_divide(lhs, rhs)

    @typing.no_type_check
    def test_serialization_backward(self):
        """
        Given a model generated with 0.8.0 (before we made safe division default)

        .. code-block: python

            model = Model()

            x = model.integer(lower_bound=-10, upper_bound=+10)

            pos = model.constant(+0.0000000001)
            neg = model.constant(-0.0000000001)
            span = model.constant([-0.0000000001, +0.0000000001])

            dwave.optimization.mathematical.divide(x, pos)
            dwave.optimization.mathematical.divide(x, neg)

            dwave.optimization.mathematical.safe_divide(x, pos)
            dwave.optimization.mathematical.safe_divide(x, neg)
            dwave.optimization.mathematical.safe_divide(x, span)

            model.into_file(...)

        Make sure we can correctly deserialize it
        """

        fname = os.path.join(
            os.path.dirname(__file__),
            "data",
            "test_symbols-TestDivide-test_serialization_backward.nl",
        )

        model = Model.from_file(fname)

        _, _, _, _, a, b, q, r, s = model.iter_symbols()

        self.assertIsInstance(a, dwave.optimization.symbols.Divide)
        self.assertDictSuperset(
            dataclasses.asdict(a.info()),
            dict(min=-100000000000.0, max=100000000000.0, integral=False, size=1),
        )

        self.assertIsInstance(b, dwave.optimization.symbols.Divide)
        self.assertDictSuperset(
            dataclasses.asdict(b.info()),
            dict(min=-100000000000.0, max=100000000000.0, integral=False, size=1),
        )

        self.assertIsInstance(q, dwave.optimization.symbols.Divide)
        self.assertDictSuperset(
            dataclasses.asdict(q.info()),
            dict(min=-100000000000.0, max=100000000000.0, integral=False, size=1),
        )

        self.assertIsInstance(r, dwave.optimization.symbols.Divide)
        self.assertDictSuperset(
            dataclasses.asdict(r.info()),
            dict(min=-100000000000.0, max=100000000000.0, integral=False, size=1),
        )

        self.assertIsInstance(s, dwave.optimization.symbols.Divide)
        s_info = s.info()
        self.assertLessEqual(np.finfo(np.float64).max, s_info.max)
        self.assertGreaterEqual(np.finfo(np.float64).min, s_info.min)
        self.assertFalse(s_info.integral)
        self.assertEqual(s_info.size, 2)

    def test_doc_example(self):
        model = Model()
        i = model.integer(2, lower_bound=1)
        j = model.integer(2, lower_bound=1)
        k = i / j
        with model.lock():
            model.states.resize(1)
            i.set_state(0, [21, 10])
            j.set_state(0, [7, 2])
            self.assertListEqual([3.0, 5.0], list(k.state(0)))

    def test_mixed(self):
        model = Model()
        a = model.constant([-1, 0, 1, 2])
        b = model.constant([2, 1, 0, -1])
        x = a / b

        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(x.state(), [-0.5, 0, 0, -2])

    def test_simple_division(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a / b
        self.assertEqual(model.num_symbols(), 3)

        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        self.assertEqual(x.state(0), 5.0 / 7.0)

    def test_unlike_shapes(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(ValueError):
            a / b

    def test_unsupported_floor_division(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(TypeError):
            a // b  # ty: ignore[unsupported-operator]


class TestExp(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1.3)
        op_a = exp(a)
        model.lock()
        yield op_a

    def test_simple_inputs(self):
        model = Model()
        empty = exp(model.constant(0))
        model.lock()
        model.states.resize(1)
        self.assertEqual(empty.state(), 1.0)

        # confirm consistency with numpy exp
        simple_inputs = [-1.0, 1.23, 3.14]
        numpy_outputs = [0.36787944117144233, 3.4212295362896734, 23.103866858722185]
        for i, si in enumerate(simple_inputs):
            model = Model()
            exp_node = exp(model.constant(si))
            model.lock()
            model.states.resize(1)
            self.assertEqual(exp_node.state(), numpy_outputs[i])


class TestExpit(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1.3)
        op_a = expit(a)
        model.lock()
        yield op_a

    def test_simple_inputs(self):
        model = Model()
        empty = expit(model.constant(0))
        model.lock()
        model.states.resize(1)
        self.assertEqual(empty.state(), 0.5)  # confirm consistency with SciPy expit

        simple_inputs = [
            -4.233307123062264,
            10.342474115374873,
            -5.365114707829095,
            0.5642821364057298,
        ]
        scipy_expit_output = [
            0.014296975254548053,
            0.9999677665669093,
            0.004655151939447702,
            0.6374427639097291,
        ]
        for i, si in enumerate(simple_inputs):
            model = Model()
            expit_node = expit(model.constant(si))
            model.lock()
            model.states.resize(1)

            self.assertEqual(
                expit_node.state(), scipy_expit_output[i]
            )  # confirm consistency with SciPy expit


class TestExtract(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        condition = model.binary(3)
        arr = model.constant([1, 2, 3])
        extract = dwave.optimization.extract(condition, arr)
        with model.lock():
            yield extract

    def test(self):
        model = Model()
        condition = model.binary(3)
        arr = model.integer(3)
        extract = dwave.optimization.extract(condition, arr)
        with model.lock():
            model.states.resize(1)
            condition.set_state(0, [False, True, True])
            arr.set_state(0, [1, 2, 3])
            np.testing.assert_array_equal(extract.state(), [2, 3])
            condition.set_state(0, [False, False, True])
            np.testing.assert_array_equal(extract.state(), [3])

        with self.assertRaises(ValueError):
            # wrong shape
            dwave.optimization.extract(model.binary(4), arr)


class TestInput(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        inp = model.input(lower_bound=-10, upper_bound=10, integral=False)
        inp10 = model.input((10,))
        model.lock()

        yield inp
        yield inp10

    def test_set_state(self):
        model = Model()
        inp = model.input(shape=(2, 1, 2))

        model.states.resize(1)

        with self.assertRaises(TypeError):
            inp.set_state(0, [[[0, 1]], [[2, 3]]])

        model.lock()

        inp.set_state(0, [[[0, 1]], [[2, 3]]])

        np.testing.assert_array_equal(inp.state(), [[[0, 1]], [[2, 3]]])

        with self.assertRaises(ValueError):
            inp.set_state(0, [0, 1, 2, 3])

    def test_state_serialization(self):
        for version in dwave.optimization.model.KNOWN_SERIALIZATION_VERSIONS:
            if version < self.MIN_SERIALIZATION_VERSION:
                continue
            with self.subTest(version=version):
                model = Model()
                inp = model.input(lower_bound=-10, upper_bound=10, integral=False)
                model.lock()

                model.states.resize(1)

                # ensure serialization works if no state is set
                with model.states.to_file(version=version) as f:
                    model.states.clear()
                    model.states.from_file(f)

                # ensure serialization saves the state if set
                inp.set_state(0, -7)

                self.assertTrue(inp.has_state(0))
                self.assertEqual(inp.state(), -7)

                with model.states.to_file(version=version) as f:
                    model.states.clear()
                    model.states.from_file(f)

                self.assertEqual(inp.state(), -7)

                # test with a larger shape
                model = Model()
                inp = dwave.optimization.symbols.Input(model, shape=(2, 1, 2))
                model.lock()

                model.states.resize(1)

                inp.set_state(0, [[[0, 1]], [[2, 3]]])

                self.assertTrue(inp.has_state(0))

                with model.states.to_file(version=version) as f:
                    model.states.clear()
                    model.states.from_file(f)

                np.testing.assert_array_equal(inp.state(), [[[0, 1]], [[2, 3]]])

    def test_state_serialization_uninitialized(self):
        model = Model()
        x = model.input()
        model.lock()
        model.states.resize(2)

        x.set_state(1, 2)

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        np.testing.assert_array_equal(x.state(1), 2)

    def test_initializing_unset_state(self):
        # ensure proper error is raised when initializing the model state without having
        # set the input's state
        model = Model()
        inp = model.input()
        x = model.binary()
        model.minimize(inp + x)

        model.lock()

        model.states.resize(1)

        with self.assertRaisesRegex(
            RuntimeError, r"^InputNode must have state explicitly initialized"
        ):
            model.objective_symbol.state()

    def test_bounds_and_integrality(self):
        model = Model()

        i0 = model.input()
        default_lower_bound = i0.lower_bound()
        default_upper_bound = i0.upper_bound()
        default_integral = i0.integral()

        i1 = model.input(lower_bound=-10)
        self.assertEqual(i1.lower_bound(), -10)
        self.assertEqual(i1.upper_bound(), default_upper_bound)
        self.assertEqual(i1.integral(), default_integral)

        i2 = model.input(upper_bound=100)
        self.assertEqual(i2.lower_bound(), default_lower_bound)
        self.assertEqual(i2.upper_bound(), 100)
        self.assertEqual(i2.integral(), default_integral)

        i3 = model.input(integral=True)
        self.assertEqual(i3.lower_bound(), default_lower_bound)
        self.assertEqual(i3.upper_bound(), default_upper_bound)
        self.assertEqual(i3.integral(), True)

        with self.assertRaises(ValueError):
            model.input(lower_bound=100, upper_bound=-100)
        with self.assertRaises(ValueError):
            model.input(lower_bound=0.1, upper_bound=0.9, integral=True)


class TestIntegerVariable(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        x = model.integer(10)
        y = model.integer((3, 3))
        model.lock()
        yield x
        yield y

        model = Model()
        z = model.integer([5])
        model.lock()
        yield z

    def test(self):
        model = Model()

        model.integer([10])

    def test_subscript(self):
        model = Model()

        x = model.integer(5)

        self.assertEqual(x[0].shape(), tuple())
        self.assertEqual(x[1:3].shape(), (2,))

    def test_no_shape(self):
        model = Model()
        x = model.integer()

        self.assertEqual(x.shape(), tuple())
        model.states.resize(1)
        self.assertEqual(x.state(0).shape, tuple())

    def test_index_wise_bounds(self):
        model = Model()
        x = model.integer(lower_bound=4, upper_bound=5)
        self.assertEqual(x.lower_bound(), 4)
        self.assertEqual(x.upper_bound(), 5)

        x = model.integer((2, 2), upper_bound=7)
        self.assertTrue(x.upper_bound() == 7)

        x = model.integer((2, 3), -3, [[1, 2, 3], [4, 5, 6]])
        self.assertTrue(np.all(x.upper_bound() == [[1, 2, 3], [4, 5, 6]]))
        self.assertTrue(x.lower_bound() == -3)

        with self.assertRaises(ValueError):
            model.integer((2, 3), upper_bound=np.nan)

        with self.assertRaises(ValueError):
            model.integer((2, 3), upper_bound=np.arange(6))

    def test_sum_constraints(self):
        model = Model()

        # stores correct sum constraints
        x = model.integer((2, 3), sum_subject_to=[("==", 2)])
        self.assertEqual(x.sum_constraints(), [(["=="], [2])])
        x = model.integer((2, 3), sum_subject_to=[("==", 2)])
        self.assertEqual(x.sum_constraints(), [(["=="], [2])])
        x = model.integer((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], [1, 2])])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1, 2])])
        x = model.integer((2, 3), axes_sums_subject_to=[(1, "<=", [1, 2, 1])])
        self.assertEqual(x.sum_constraints(), [(1, ["<="], [1, 2, 1])])
        x = model.integer((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], 1)])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1])])
        x = model.integer((2, 3), axes_sums_subject_to=[(0, "<=", 1)])
        self.assertEqual(x.sum_constraints(), [(0, ["<="], [1])])
        x = model.integer((2, 3), axes_sums_subject_to=[(0, ["<=", "=="], np.asarray([1, 2]))])
        self.assertEqual(x.sum_constraints(), [(0, ["<=", "=="], [1, 2])])

    @typing.no_type_check
    def test_sum_constraint_exceptions(self):
        model = Model()

        # infeasible sum constraint
        with self.assertRaises(ValueError):
            model.integer((2, 2), upper_bound=2, sum_subject_to=[(">=", 9)])
        with self.assertRaises(ValueError):
            model.integer((2, 3), axes_sums_subject_to=[(0, "==", -1)])
        with self.assertRaises(ValueError):
            model.integer((2, 3), lower_bound=0, axes_sums_subject_to=[(0, "<=", -1)])
        with self.assertRaises(ValueError):
            model.integer((2, 3), upper_bound=2, axes_sums_subject_to=[(0, ">=", 7)])

        # incorrect number of operators and or bounds
        with self.assertRaises(TypeError):
            model.integer((2, 3), sum_subject_to=[("==", [10, 20, 30])])
        with self.assertRaises(TypeError):
            model.integer((2, 3), sum_subject_to=[(["==", "<=", "=="], 10)])
        with self.assertRaises(ValueError):
            model.integer((2, 3), axes_sums_subject_to=[(0, "==", [10, 20, 30])])
        with self.assertRaises(ValueError):
            model.integer((2, 3), axes_sums_subject_to=[(0, ["==", "<=", "=="], [10, 20])])

        # bad argument format
        with self.assertRaises(TypeError):
            model.integer((2, 3), sum_subject_to=[([["=="]], 0)])
        with self.assertRaises(TypeError):
            model.integer((2, 3), axes_sums_subject_to=[(1.1, "<=", [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.integer((2, 3), axes_sums_subject_to=[(1, 4, [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.integer((2, 3), axes_sums_subject_to=[(1, ["!="], [0, 0, 0])])
        with self.assertRaises(TypeError):
            model.integer((2, 3), axes_sums_subject_to=[(1, ["=="], [[0, 0, 0]])])
        with self.assertRaises(TypeError):
            model.integer((2, 3), axes_sums_subject_to=[(1, [["=="]], [0, 0, 0])])

        # invalid number of sum constraints
        with self.assertRaises(ValueError):
            model.integer((2, 3), sum_subject_to=[("==", 1), ("<=", 0)])
        with self.assertRaises(ValueError):
            model.integer(
                (2, 3), sum_subject_to=[("==", 1)], axes_sums_subject_to=[(1, "<=", [1, 1, 1])]
            )
        with self.assertRaises(ValueError):
            model.integer((2, 3), axes_sums_subject_to=[(0, "==", 1), (1, "<=", [1, 1, 1])])

    # Todo: we can generalize many of these tests for all decisions that can have
    # their state set

    @typing.no_type_check
    def test_shape(self):
        model = Model()

        with self.assertRaises(TypeError):
            model.integer(3.5)

        with self.assertRaises(ValueError):
            model.integer([0.5])

    def test_serialization(self):
        model = Model()
        integers = [
            model.integer((5, 2)),
            model.integer(3, lower_bound=-1),
            model.integer(upper_bound=105),
            model.integer(15, lower_bound=4, upper_bound=6),
            model.integer(2, lower_bound=[1, 2], upper_bound=[3, 4]),
            model.integer(6, sum_subject_to=[("<=", 2)]),
            model.integer((2, 3), sum_subject_to=[("<=", 2)]),
            model.integer((2, 3), axes_sums_subject_to=[(1, "<=", [0, 1, 2])]),
            model.integer((2, 3), axes_sums_subject_to=[(0, ["<=", ">="], 2)]),
        ]

        model.lock()
        with model.to_file() as f:
            copy = Model.from_file(f)

        new: dwave.optimization.symbols.IntegerVariable
        for old, new in zip(integers, copy.iter_decisions()):  # ty: ignore[invalid-assignment]
            self.assertEqual(old.shape(), new.shape())
            size: int = old.size()  # ty: ignore[invalid-assignment]
            for i in range(size):
                self.assertTrue(np.all(old.lower_bound() == new.lower_bound()))
                self.assertTrue(np.all(old.upper_bound() == new.upper_bound()))
                self.assertEqual(old.sum_constraints(), new.sum_constraints())

    def test_state_serialization_uninitialized(self):
        model = Model()
        x = model.integer(5)
        model.lock()
        model.states.resize(2)

        x.set_state(1, [4, 1, 0, 0, 2])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        np.testing.assert_array_equal(x.state(1), [4, 1, 0, 0, 2])

    def test_set_state(self):
        with self.subTest("Simple positive integer"):
            model = Model()
            model.states.resize(1)
            x = model.integer(1)
            x.set_state(0, 1234)
            np.testing.assert_equal(x.state(), 1234)

        with self.subTest("Simple negative integer"):
            model = Model()
            model.states.resize(1)
            x = model.integer(1, lower_bound=-2000, upper_bound=2000)
            x.set_state(0, -1234)
            np.testing.assert_equal(x.state(), -1234)

        with self.subTest("Default bounds test"):
            model = Model()
            model.states.resize(1)
            x = model.integer(1)
            x.set_state(0, 1234)
            with np.testing.assert_raises(ValueError):
                x.set_state(0, -1234)

        with self.subTest("Simple index-wise bounds test"):
            model = Model()
            model.states.resize(1)
            x = model.integer(1, lower_bound=-1, upper_bound=1)
            x.set_state(0, 1)
            x.set_state(0, -1)
            with np.testing.assert_raises(ValueError):
                x.set_state(0, 2)
            with np.testing.assert_raises(ValueError):
                x.set_state(0, -2)

        with self.subTest("Simple sum constraint test"):
            model = Model()
            model.states.resize(1)

            x = model.integer((2, 2), sum_subject_to=[("==", 2)])
            x.set_state(0, [0, 2, 0, 0])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 1, 1, 1])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [0, 0, 0, 1])

            x = model.integer((2, 3), axes_sums_subject_to=[(0, "==", 3)])
            x.set_state(0, [0, 3, 0, 1, 1, 1])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [0, 3, 1, 1, 1, 1])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [0, 3, 0, 1, 1, 0])

            x = model.integer((2, 2), axes_sums_subject_to=[(1, ["<=", ">="], [2, 6])])
            x.set_state(0, [1, 6, 1, 10])
            # Do not satisfy sum constraint
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 2, 1, 1])
            with np.testing.assert_raises(ValueError):
                x.set_state(0, [1, 6, 2, 10])

        with self.subTest("array-like"):
            model = Model()
            model.states.resize(1)
            x = model.integer([5, 5], lower_bound=-100, upper_bound=100)

            x.set_state(0, np.arange(25))
            np.testing.assert_array_equal(x.state(), np.arange(25).reshape((5, 5)))
            x.set_state(0, 1 - np.arange(25).reshape((5, 5)))
            np.testing.assert_array_equal(x.state(), 1 - np.arange(25).reshape((5, 5)))

        with self.subTest("positive non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x = model.integer(5)

            x.set_state(0, [0.5, 0.75, 0.5, 1.0, 0.1])
            np.testing.assert_array_equal(x.state(), [0, 0, 0, 1, 0])

        with self.subTest("negative non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x = model.integer(5, lower_bound=-1, upper_bound=0)

            x.set_state(0, [-0.5, -0.75, -0.5, -1.0, -0.1])
            np.testing.assert_array_equal(x.state(), [0, 0, 0, -1, 0])


class TestIsIn(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        element = model.constant([-1.9, -2, 1.7, 1.6])
        test_elements = model.constant([0, -2, 9.5, 3.2])
        contains = dwave.optimization.symbols.IsIn(element, test_elements)

        with model.lock():
            yield contains

    def test(self):
        from dwave.optimization.symbols import IsIn

        model = Model()
        element = model.constant([-1.9, -2, 1.7, 1.6])
        test_elements = model.constant([0, -2, 9.5, 3.2])
        contains = dwave.optimization.isin(element, test_elements)

        self.assertIsInstance(contains, IsIn)

    def test_state(self):
        model = Model()
        element = model.constant([-1.9, -2, 1.7, 1.6])
        test_elements = model.constant([0, -2, 9.5, -1.9])
        contains = dwave.optimization.symbols.IsIn(element, test_elements)
        model.states.resize(1)
        with model.lock():
            expected = np.array([1.0, 1.0, 0.0, 0.0])
            np.testing.assert_array_almost_equal(contains.state(0), expected)


class TestLessEqual(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        a_le_b = a <= b
        b_le_a = b <= a
        model.lock()
        yield a_le_b
        yield b_le_a

    def test_scalar_le(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a <= b
        self.assertEqual(model.num_symbols(), 3)

        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        self.assertEqual(x.state(0), 1)

    def test_1d_le(self):
        model = Model()
        a = model.constant([0, 5, 10])
        b = model.constant([3, 1, 10])
        x = a <= b
        self.assertEqual(model.num_symbols(), 3)
        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        np.testing.assert_array_equal(x.state(), (1, 0, 1))

    def test_unlike_shapes(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(ValueError):
            a <= b  # noqa: B015


class TestListVariable(utils.SymbolTests):
    def generate_symbols(self) -> collections.abc.Iterator[dwave.optimization.symbols.ListVariable]:
        model = Model()
        x = model.list(10)
        y = model.list(0)
        model.lock()
        yield x
        yield y

        model = Model()
        z = model.list(5)
        model.lock()
        yield z

        # Fixed-size
        model = Model()
        x = model.list(5, min_size=2, max_size=2)
        model.lock()
        yield x

        # Variable-size
        model = Model()
        x = model.list(5, min_size=1, max_size=2)
        model.lock()
        yield x

        # Variable-size with non-default max size
        model = Model()
        x = model.list(5, max_size=1)
        model.lock()
        yield x

    def test_construction(self):
        model = Model()

        with self.assertRaises(ValueError):
            model.list(-1)

    def test_subscript(self):
        model = Model()

        x = model.list(5)

        self.assertEqual(x[0].shape(), tuple())
        self.assertEqual(x[1:3].shape(), (2,))

    # Todo: we can generalize many of these tests for all decisions that can have
    # their state set

    def test_set_state(self):
        with self.subTest("array-like"):
            model = Model()
            model.states.resize(1)
            x = model.list(5)

            x.set_state(0, range(5))
            np.testing.assert_array_equal(x.state(), range(5))
            x.set_state(0, [4, 3, 2, 1, 0])
            np.testing.assert_array_equal(x.state(), [4, 3, 2, 1, 0])
            x.set_state(0, (2, 1, 0, 3, 4))
            np.testing.assert_array_equal(x.state(), (2, 1, 0, 3, 4))

        with self.subTest("array-like non-default min size"):
            model = Model()
            model.states.resize(1)
            x = model.list(5, min_size=2)

            x.set_state(0, [1, 0])
            np.testing.assert_array_equal(x.state(), [1, 0])
            with self.assertRaisesRegex(ValueError, r"values does not contain enough values"):
                x.set_state(0, [0])

        with self.subTest("array-like non-default max size"):
            model = Model()
            model.states.resize(1)
            x = model.list(5, max_size=2)

            x.set_state(0, [3, 2])
            np.testing.assert_array_equal(x.state(), [3, 2])
            with self.assertRaisesRegex(ValueError, r"values contains too many values"):
                x.set_state(0, [0, 1, 2])

        with self.subTest("array-like non-default min / max size"):
            model = Model()
            model.states.resize(1)
            x = model.list(5, min_size=2, max_size=3)

            x.set_state(0, [3, 2])
            np.testing.assert_array_equal(x.state(), [3, 2])
            x.set_state(0, [3, 2, 0])
            np.testing.assert_array_equal(x.state(), [3, 2, 0])
            with self.assertRaisesRegex(ValueError, r"values contains too many values"):
                x.set_state(0, [0, 1, 2, 3])

        with self.subTest("array-like invalid min / max size"):
            model = Model()
            with self.assertRaisesRegex(ValueError, r"min_size cannot be greater than max_size"):
                x = model.list(5, min_size=5, max_size=3)
            with self.assertRaisesRegex(ValueError, r"min_size cannot be greater than max_size"):
                x = model.list(5, min_size=6)

        with self.subTest("invalid state index"):
            model = Model()
            x = model.list(5)

            # No states have been created
            with self.assertRaisesRegex(ValueError, r"^index out of range: 0$"):
                x.set_state(0, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, range(5))

            # Some states have been created
            model.states.resize(5)
            with self.assertRaisesRegex(ValueError, r"^index out of range: 5$"):
                x.set_state(5, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                x.set_state(-1, range(5))

        with self.subTest("non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            x = model.list(5)

            x.set_state(0, [4.5, 3, 2, 1, 0])
            np.testing.assert_array_equal(x.state(), [4, 3, 2, 1, 0])

        with self.subTest("invalid"):
            model = Model()
            model.states.resize(1)
            x = model.list(5)

            # repeated entries
            with self.assertRaisesRegex(ValueError, r"^values must be a subset of range\(5\)$"):
                x.set_state(0, [0, 0, 1, 2, 3])

            # wrong size
            with self.assertRaises(ValueError):
                x.set_state(0, [0, 1, 2])

    def test_state_serialization_uninitialized(self):
        model = Model()
        x = model.list(5)
        model.lock()
        model.states.resize(2)

        x.set_state(1, [4, 1, 0, 2, 3])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        np.testing.assert_array_equal(x.state(1), [4, 1, 0, 2, 3])


class TestLog(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1.3)
        op_a = log(a)
        model.lock()
        yield op_a

    def test_simple_inputs(self):
        model = Model()
        empty = log(model.constant(1))
        model.lock()
        model.states.resize(1)
        self.assertEqual(empty.state(), 0.0)

        simple_inputs = [1.0077188, 0.74163411, 5.06644204, 2.92553724]
        numpy_log_output = [
            0.007689162476326917,
            -0.29889927064260485,
            1.6226388039908046,
            1.0734781356130927,
        ]
        for i, si in enumerate(simple_inputs):
            model = Model()
            log_node = log(model.constant(si))
            model.lock()
            model.states.resize(1)
            # confirm consistency with numpy log
            self.assertEqual(log_node.state(), numpy_log_output[i])


class TestLogical(utils.UnaryOpTests):
    def op(self, x):
        return x != 0

    def symbol_op(self, x):
        return logical(x)


class TestLinearProgram(utils.SymbolTests):
    MIN_SERIALIZATION_VERSION = (1, 0)

    def generate_symbols(self):
        # test serialization on a few different scenarios of different arguments
        # to the LinearProgram symbol

        # just c
        model = Model()
        c = model.integer(2, lower_bound=-10, upper_bound=10)
        res = dwave.optimization.linprog(c)
        feasible = res.success
        obj = res.fun
        sol = res.x
        model.lock()

        yield res.lp
        yield feasible
        yield obj
        yield sol

        # provide c, A, b_ub, and ub
        model = Model()
        c = model.integer(2, lower_bound=-10, upper_bound=10)
        A = model.integer((3, 2), lower_bound=-10, upper_bound=10)
        b_ub = model.integer(3, lower_bound=-10, upper_bound=10)
        ub = model.integer(2, lower_bound=0, upper_bound=1)
        res = dwave.optimization.linprog(c, A=A, b_ub=b_ub, ub=ub)
        feasible = res.success
        obj = res.fun
        sol = res.x
        model.lock()

        yield res.lp
        yield feasible
        yield obj
        yield sol

        # provide all arguments
        model = Model()
        c = model.integer(2, lower_bound=-10, upper_bound=10)
        b_lb = model.integer(3, lower_bound=-10, upper_bound=10)
        A = model.integer((3, 2), lower_bound=-10, upper_bound=10)
        b_ub = model.integer(3, lower_bound=-10, upper_bound=10)
        A_eq = model.integer((4, 2), lower_bound=-10, upper_bound=10)
        b_eq = model.integer(4, lower_bound=-10, upper_bound=10)
        lb = model.integer(2, lower_bound=0, upper_bound=1)
        ub = model.integer(2, lower_bound=0, upper_bound=1)
        res = dwave.optimization.linprog(
            c, b_lb=b_lb, A=A, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, lb=lb, ub=ub
        )
        feasible = res.success
        obj = res.fun
        sol = res.x
        model.lock()

        yield res.lp
        yield feasible
        yield obj
        yield sol

    def test_inputs_valid(self):
        from dwave.optimization.symbols import (
            LinearProgram,
            LinearProgramFeasible,
            LinearProgramObjectiveValue,
            LinearProgramSolution,
        )

        for name, kwargs in utils.iter_valid_lp_kwargs():
            with self.subTest(name):
                lp = LinearProgram(**kwargs)
                feas = LinearProgramFeasible(lp)
                res = LinearProgramObjectiveValue(lp)
                sol = LinearProgramSolution(lp)

                # smoke test that we can access the state in various ways without errors
                lp.model.states.resize(1)
                with lp.model.lock():
                    lp.state()
                    feas.state()
                    res.state()
                    sol.state()

                    # check consistency
                    np.testing.assert_array_equal(sol.state(), lp.state())
                    self.assertEqual(feas.state(), lp.feasible())
                    self.assertEqual(res.state(), lp.objective_value())

    def test_inputs_invalid(self):
        for name, kwargs, msg in utils.iter_invalid_lp_kwargs():
            with self.subTest(name), self.assertRaisesRegex(ValueError, msg):
                dwave.optimization.symbols.LinearProgram(**kwargs)

    def test_unconstrained(self):
        model = Model()
        model.states.resize(1)
        c = model.integer(2, lower_bound=-10, upper_bound=10)
        res = dwave.optimization.linprog(c)
        sol = res.x
        with model.lock():
            c.set_state(0, [5, 5])
            np.testing.assert_array_equal(sol.state(), [0, 0])

    def test_two_variable_two_row(self):
        # min: -x0 + 4x1
        # such that:
        #      -3x0 + x1 <= 6
        #      -x0 - 2x1 >= -4
        #      x1 >= -3

        model = Model()
        model.states.resize(1)

        c = model.integer(2, lower_bound=-10)
        A_ub = model.integer((2, 2), lower_bound=-10)
        b_ub = model.integer(2, lower_bound=-10)
        lb = model.constant([-1e30, -3])

        res = dwave.optimization.linprog(c, A=A_ub, b_ub=b_ub, lb=lb)

        feasible = res.success
        obj = res.fun
        sol = res.x

        with model.lock():
            c.set_state(0, [-1, 4])
            A_ub.set_state(0, [[-3, 1], [1, 2]])
            b_ub.set_state(0, [6, 4])

            np.testing.assert_allclose(sol.state(), [10, -3])
            np.testing.assert_allclose(feasible.state(), 1)
            np.testing.assert_allclose(obj.state(), -1 * 10 + 4 * -3)

            # check consistency
            np.testing.assert_array_equal(sol.state(), res.lp.state())
            self.assertEqual(feasible.state(), res.lp.feasible())
            self.assertEqual(obj.state(), res.lp.objective_value())

    def test_set_state(self):
        # min:
        #   -x0 - x1
        # such that:
        #   x0 + x1 <= 1
        #       -x0 <= 0
        #       -x1 <= 0
        model = Model()
        model.states.resize(1)

        c = model.constant([-1, -1])
        A = model.constant([[1, 1], [0, -1], [-1, 0]])
        b = model.constant([1, 0, 0])
        res = dwave.optimization.linprog(c, A=A, b_ub=b)

        feas = res.success
        lp = res.lp

        model.lock()

        lp._set_state(0, [0, 1])  # ty: ignore[missing-attribute]
        np.testing.assert_array_equal(lp.state(), [0, 1])
        self.assertEqual(feas.state(), True)
        self.assertEqual(feas.state(), lp.feasible())

        lp._set_state(0, [1, 0])  # ty: ignore[missing-attribute]
        np.testing.assert_array_equal(lp.state(), [1, 0])
        self.assertEqual(feas.state(), True)
        self.assertEqual(feas.state(), lp.feasible())

        lp._set_state(0, [1, 1])  # ty: ignore[missing-attribute]
        np.testing.assert_array_equal(lp.state(), [1, 1])
        self.assertEqual(feas.state(), False)
        self.assertEqual(feas.state(), lp.feasible())

    def test_fallback(self):
        expected_c = np.asarray([1, 2, 3])
        expected_A_eq = np.asarray([[4, 5, 6], [7, 8, 9]])
        expected_b_eq = np.asarray([1, 2])
        expected_lb = np.asarray([-1, -2, -3])
        expected_ub = np.asarray([100, 101, 102])
        expected_x = np.asarray([50, 51, 52], dtype=np.double)
        count = [0]

        def mock_linprog(**kwargs):
            count[0] += 1

            np.testing.assert_array_equal(kwargs["c"], expected_c)
            np.testing.assert_array_equal(kwargs["A_eq"], expected_A_eq)
            np.testing.assert_array_equal(kwargs["b_eq"], expected_b_eq)
            np.testing.assert_array_equal(
                kwargs["bounds"],
                np.vstack((expected_lb, expected_ub)).T,
            )

            self.assertEqual(len(kwargs), 4)

            class Res:
                x: numpy.typing.NDArray

            res = Res()
            res.x = expected_x

            return res

        with unittest.mock.patch("dwave.optimization.symbols.lp.linprog", new=mock_linprog):
            model = Model()
            model.states.resize(1)

            c = model.integer(3)
            c.set_state(0, expected_c)

            x = dwave.optimization.linprog(
                c,
                A_eq=expected_A_eq,
                b_eq=expected_b_eq,
                lb=expected_lb,
                ub=expected_ub,
            ).x

            with model.lock():
                np.testing.assert_array_equal(x.state(), expected_x)

        # having established that the fallback works, let's make sure we're
        # pointing to scipy
        try:
            import scipy  # ty: ignore[import-not-found]
        except ImportError:
            return  # all done

        self.assertIs(dwave.optimization.symbols.lp.linprog, scipy.optimize.linprog)  # ty: ignore[missing-attribute]

    def test_infeasible_lp(self):
        model = dwave.optimization.Model()
        c = model.integer(2, lower_bound=-10, upper_bound=10)
        res = dwave.optimization.linprog(c, lb=[1, 1], ub=[0, 0])
        success = res.success  # ensure the LinearProgramFeasibleNode is added
        model.lock()
        model.states.resize(1)
        self.assertFalse(success.state())


class TestMatrixMultiply(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant(self._shaped_range(3, 4))
        c_reshape = c.reshape((4, 3))
        mm = dwave.optimization.symbols.MatrixMultiply(c, c_reshape)

        with model.lock():
            yield mm

    def test_blas(self):
        self.assertIn(
            dwave.optimization.symbols.MatrixMultiply.implementation(),
            ("blas", "fallback"),
        )

    def test_matmul(self):
        model = Model()
        c = model.constant(self._shaped_range(3, 4))
        c_reshape = c.reshape((4, 3))
        mm = matmul(c, c_reshape)
        self.assertIsInstance(mm, dwave.optimization.symbols.MatrixMultiply)

    def test_matmul_overload(self):
        model = Model()

        x = model.integer(10)
        y = model.integer((10, 5))
        mm = x @ y
        self.assertIsInstance(mm, dwave.optimization.symbols.MatrixMultiply)
        self.assertEqual(mm.shape(), (5,))
        with self.assertRaises(ValueError):
            y @ x

        # We can also use with numpy arrays
        y_with_np = y @ np.ones((5, 7))
        self.assertIsInstance(y_with_np, dwave.optimization.symbols.MatrixMultiply)
        self.assertEqual(y_with_np.shape(), (10, 7))

        with self.assertRaises(ValueError):
            y @ np.ones((3, 5))

        np_with_y = np.ones((3, 10)) @ y
        self.assertIsInstance(np_with_y, dwave.optimization.symbols.MatrixMultiply)
        self.assertEqual(np_with_y.shape(), (3, 5))

        with self.assertRaises(ValueError):
            np.ones((4, 4)) @ y

        # Check that broadcast works
        self.assertIsInstance(
            model.integer((1, 7, 4, 2)) @ np.ones((5, 1, 2, 3)),
            dwave.optimization.symbols.MatrixMultiply,
        )
        self.assertIsInstance(
            np.ones((5, 1, 3, 2)) @ model.integer((1, 7, 2, 4)),
            dwave.optimization.symbols.MatrixMultiply,
        )

    def test_matmul_scalar(self):
        model = Model()
        with self.assertRaises(ValueError):
            matmul(model.constant(np.arange(4)), model.constant(2))
        with self.assertRaises(ValueError):
            matmul(model.constant(2), model.constant(np.arange(4)))
        with self.assertRaises(ValueError):
            matmul(model.constant(self._shaped_range(2, 3)), model.constant(2))
        with self.assertRaises(ValueError):
            matmul(model.constant(2), model.constant(self._shaped_range(2, 3)))

    def test_matmul_broadcast_x(self):
        model = Model()
        x_data = self._shaped_range(5, 2, 3, 4)
        x = model.constant(x_data)

        for shape in [
            (4,),
            (4, 6),
            (1, 4, 3),
            (5, 2, 4, 3),
            (5, 1, 4, 3),
            (2, 1, 1, 4, 3),
        ]:
            y_data = self._shaped_range(*shape)
            np_res = np.matmul(x_data, y_data)
            y = model.constant(y_data)
            mm = matmul(x, y)
            with model.lock():
                model.states.resize(1)
                self.assertTrue(np.array_equal(mm.state(0), np_res))

        with self.assertRaises(ValueError):
            matmul(x, model.constant(np.ones((5, 7, 4, 3))))

    def test_matmul_broadcast_y(self):
        model = Model()
        y_data = self._shaped_range(5, 2, 3, 4)
        y = model.constant(y_data)

        for shape in [
            (3,),
            (6, 3),
            (1, 2, 3),
            (5, 2, 4, 3),
            (5, 1, 4, 3),
            (2, 1, 1, 4, 3),
        ]:
            x_data = self._shaped_range(*shape)
            np_res = np.matmul(x_data, y_data)
            x = model.constant(x_data)
            mm = matmul(x, y)
            with model.lock():
                model.states.resize(1)
                self.assertTrue(np.array_equal(mm.state(0), np_res))

        with self.assertRaises(ValueError):
            matmul(y, model.constant(np.ones((5, 7, 4, 3))))

    def test_matmul_broadcast_both_operands(self):
        model = Model()

        for x_shape, y_shape in [
            [(3,), (3,)],
            [(7, 3, 2), (1, 2, 5)],
            [(5, 7, 3, 2), (1, 1, 2, 5)],
            [(1, 7, 3, 2), (5, 1, 2, 5)],
            [(1, 7, 3, 2), (4, 5, 1, 2, 5)],
        ]:
            x_data = self._shaped_range(*x_shape)
            x = model.constant(x_data)

            y_data = self._shaped_range(*y_shape)
            y = model.constant(y_data)

            np_res = np.matmul(x_data, y_data)

            mm = matmul(x, y)
            with model.lock():
                model.states.resize(1)
                self.assertTrue(np.array_equal(mm.state(0), np_res))

    def test_outer_product(self):
        # https://github.com/dwavesystems/dwave-optimization/issues/553
        model = Model()

        x = model.integer(shape=(1, 3))
        xTx = matmul(dwave.optimization.transpose(x), x)

        y = model.integer(shape=(3, 1))
        yyT = matmul(y, dwave.optimization.transpose(y))

        with model.lock():
            model.states.resize(1)
            x.set_state(0, [5] * 3)
            y.set_state(0, [5] * 3)
            np.testing.assert_array_equal(xTx.state(), yyT.state())

    def test_strided_one_dimension(self):
        # We want an (n,n) matrix that's strided in one of the two dimensions
        model = Model()

        arr = np.zeros((6, 3), dtype=int)
        arr[::2, :] = np.arange(9).reshape(3, 3)

        a = arr[::2, :]  # array version
        A = model.constant(arr)[::2, :]  # symbol version

        AA = A @ A
        ATA = dwave.optimization.transpose(A) @ A
        AAT = A @ dwave.optimization.transpose(A)
        ATAT = dwave.optimization.transpose(A) @ dwave.optimization.transpose(A)

        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(a @ a, AA.state())
            np.testing.assert_array_equal(a.T @ a, ATA.state())
            np.testing.assert_array_equal(a @ a.T, AAT.state())
            np.testing.assert_array_equal(a.T @ a.T, ATAT.state())

    def test_strided_two_dimensions(self):
        # We want an (n,n) matrix that's strided in one of the two dimensions
        model = Model()

        arr = np.zeros((6, 6), dtype=int)
        arr[::2, ::2] = np.arange(9).reshape(3, 3)

        a = arr[::2, ::2]  # array version
        A = model.constant(arr)[::2, ::2]  # symbol version

        AA = A @ A
        ATA = dwave.optimization.transpose(A) @ A
        AAT = A @ dwave.optimization.transpose(A)
        ATAT = dwave.optimization.transpose(A) @ dwave.optimization.transpose(A)

        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(a @ a, AA.state())
            np.testing.assert_array_equal(a.T @ a, ATA.state())
            np.testing.assert_array_equal(a @ a.T, AAT.state())
            np.testing.assert_array_equal(a.T @ a.T, ATAT.state())

    @staticmethod
    def _shaped_range(*shape):
        return np.arange(np.prod(shape)).reshape(shape)


class TestMax(utils.ReduceTests):
    empty_requires_initial = True

    def op(self, x, *args, **kwargs):
        return x.max(*args, **kwargs)

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.max(axis=1)
        y = r.max(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_empty(self):
        model = Model()
        with self.assertRaisesRegex(ValueError, "no identity"):
            model.constant([]).max()

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        a = A.max()
        b = B.max()
        c = B.max(initial=6)
        d = B.max(initial=105)
        model.states.resize(1)
        model.lock()

        self.assertEqual(a.state(0), 4)
        self.assertEqual(b.state(0), 9)
        self.assertEqual(c.state(0), 9)
        self.assertEqual(d.state(0), 105)


class TestMaximum(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        m1 = dwave.optimization.maximum(A, B)
        m2 = dwave.optimization.maximum(B, A)
        model.lock()
        yield m1
        yield m2

    def test(self):
        from dwave.optimization.symbols import Maximum

        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        m = dwave.optimization.maximum(A, B)

        self.assertIsInstance(m, Maximum)

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5, 10))
        x = model.list(5)
        m = dwave.optimization.maximum(A, x)
        model.states.resize(1)
        model.lock()

        np.testing.assert_array_equal(m.state(0), np.arange(5, 10))


class TestMean(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant([2, 3, 5, 1])
        mean = dwave.optimization.symbols.Mean(c)

        with model.lock():
            yield mean

    def test(self):
        from dwave.optimization.symbols import Mean

        model = Model()
        c = model.constant([2, 3, 5, 1])
        mean = dwave.optimization.mean(c)

        self.assertIsInstance(mean, Mean)

    def test_state(self):
        model = Model()
        c = model.constant([2, 3, 5, 1])
        mean = dwave.optimization.symbols.Mean(c)
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(mean.state(0), np.array([2.75]))


class TestMin(utils.ReduceTests):
    empty_requires_initial = True

    def op(self, x, *args, **kwargs):
        return x.min(*args, **kwargs)

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.min(axis=1)
        y = r.min(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_empty(self):
        model = Model()
        with self.assertRaisesRegex(ValueError, "no identity"):
            model.constant([]).min()

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        a = A.min()
        b = B.min()
        c = B.min(initial=6)
        d = B.min(initial=-105)
        model.states.resize(1)
        model.lock()

        self.assertEqual(a.state(0), 0)
        self.assertEqual(b.state(0), 5)
        self.assertEqual(c.state(0), 5)
        self.assertEqual(d.state(0), -105)


class TestMinimum(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        m1 = dwave.optimization.minimum(A, B)
        m2 = dwave.optimization.minimum(B, A)
        model.lock()
        yield m1
        yield m2

    def test(self):
        from dwave.optimization.symbols import Minimum

        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        m = dwave.optimization.minimum(A, B)

        self.assertIsInstance(m, Minimum)

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5, 10))
        x = model.list(5)
        m = dwave.optimization.minimum(A, x)
        model.states.resize(1)
        model.lock()

        np.testing.assert_array_equal(m.state(0), x.state(0))


class TestModule(unittest.TestCase):
    def test__all__(self):
        # make sure every name in __all__ actually exists
        for name in dwave.optimization.symbols.__all__:
            getattr(dwave.optimization.symbols, name)


class TestModulus(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(-5)
        c = model.constant(3)
        d = model.constant(-3)
        ac = a % c
        ad = a % d
        bc = b % c
        bd = b % d
        with model.lock():
            yield from (ac, ad, bc, bd)

    def op(self, lhs, rhs):
        return np.mod(lhs, rhs)

    def symbol_op(self, lhs, rhs):
        return lhs % rhs

    def test_function_operator_equivalence(self):
        model = Model()
        i = model.constant([5, -5, 5, -5])
        j = model.constant([3, 3, -3, -3])

        mod_1 = i % j
        mod_2 = mod(i, j)
        with model.lock():
            model.states.resize(1)
            np.testing.assert_array_equal(mod_1.state(0), mod_2.state(0))

    def test_scalar_mod(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(-5)
        c = model.constant(3)
        d = model.constant(-3)
        ac = a % c
        ad = a % d
        bc = b % c
        bd = b % d

        with model.lock():
            model.states.resize(1)
            self.assertEqual(ac.state(0), 2)
            self.assertEqual(ad.state(0), -1)
            self.assertEqual(bc.state(0), 1)
            self.assertEqual(bd.state(0), -2)

    def test_array_mod(self):
        model = Model()
        a = model.constant([5, -5, 5, -5])
        b = model.constant([3, 3, -3, -3])
        ab = a % b

        with model.lock():
            model.states.resize(1)
            np.testing.assert_array_equal(ab.state(0), [2, 1, -1, -2])

    def test_float_mod(self):
        model = Model()
        a = model.constant([5, -5, 5, -5])
        b = model.constant([3.33, 3.33, -3.33, -3.33])
        ab = a % b

        with model.lock():
            model.states.resize(1)
            np.testing.assert_allclose(ab.state(0), [1.67, 1.66, -1.66, -1.67], rtol=1e-10)

    def test_zero_mod(self):
        model = Model()
        values: list[int | list[int]] = [
            0,
            1,
            -1,
            [1, -2, 3],
            [0, -1, 2],
        ]
        for lhs, rhs in itertools.product(values, repeat=2):
            with np.errstate(divide="ignore"):
                np_result = np.mod(lhs, rhs)

            lhs_c = model.constant(lhs)
            rhs_c = model.constant(rhs)
            result = lhs_c % rhs_c

            with model.lock():
                model.states.resize(1)
                np.testing.assert_equal(np_result, result.state(0))


class TestMultiply(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        ab = a * b
        ba = b * a
        model.lock()
        yield ab
        yield ba

    def test_scalar_addition(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a * b
        self.assertEqual(model.num_symbols(), 3)

        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        self.assertEqual(x.state(0), 35)

    def test_unlike_shapes(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(ValueError):
            a * b


class TestNaryAdd(utils.NaryOpTests):
    def op(self, *xs):
        return sum(xs)

    def node_op(self, *xs):
        return dwave.optimization.add(*xs)

    def node_class(self):
        return dwave.optimization.symbols.NaryAdd

    def test_iadd(self):
        model = Model()
        x: dwave.optimization.model.ArraySymbol = model.binary()  # typing is for mypy
        binary = x
        a = model.constant(5)
        b = model.constant(4)

        x += a  # type promotion to a NaryAdd
        self.assertIsInstance(x, dwave.optimization.symbols.NaryAdd)

        y = x
        x += b
        self.assertIs(x, y)  # subsequent should be in-place

        x += 5
        self.assertIs(x, y)  # subsequent should be in-place

        # Now we test adding an indexing node that depends on the output range
        i = model.constant(np.arange(20))[x]
        x += 1000000000
        self.assertIsNot(x, y)

        with model.lock():
            model.states.resize(1)
            binary.set_state(0, 0)
            self.assertEqual(x.state(), 1000000000 + 14)
            self.assertEqual(i.state(), 14)

    def test_mismatched_shape(self):
        model = Model()
        x: dwave.optimization.model.ArraySymbol = model.binary()  # typing is for mypy
        a = model.constant(0)

        b = model.constant([0, 1])

        with self.assertRaises(ValueError):
            x += b  # before promotion

        x += a  # get a NaryAdd
        self.assertIsInstance(x, dwave.optimization.symbols.NaryAdd)

        with self.assertRaises(ValueError):
            x += b  # after promotion


class TestNaryExpressionOp(utils.SymbolTests):
    rng = np.random.default_rng(1)

    def generate_symbols(self):
        model = Model()

        @dwave.optimization.expression
        def expr(x, y, z):
            return x + y + z

        a = model.constant(1.3)
        b = model.constant(1.4)
        c = model.constant(1.5)

        bin_op = dwave.optimization.symbols.NaryExpressionOp(expr, (a, b, c))

        model.lock()

        yield bin_op

    def test_mismatched_expression(self):
        model = Model()

        a = model.constant(1.3)
        b = model.constant(1.4)

        # Disjoint domain
        @dwave.optimization.expression(x=dict(lower_bound=-2, upper_bound=-1))
        def expr1(x, y):
            return x + y

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.NaryExpressionOp(expr1, (a, b))

        # Integral domain
        @dwave.optimization.expression(x=dict(integral=True))
        def expr2(x, y):
            return x + y

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.NaryExpressionOp(expr2, (a, b))

    def test_shaped(self):
        model = Model()

        a_data = np.array([[1, 2, 3], [4, 5, 6]])
        a = model.constant(a_data)
        b = model.constant(a_data + 1)

        @dwave.optimization.expression
        def expr(x, y):
            return x + y - 1

        op_a = dwave.optimization.symbols.NaryExpressionOp(expr, (a, b))

        model.lock()

        model.states.resize(1)

        np.testing.assert_array_equal(2 * a_data, op_a.state())


class TestNaryMaximum(utils.NaryOpTests):
    def op(self, *xs):
        return max(xs)

    def node_op(self, *xs):
        return dwave.optimization.maximum(*xs)

    def node_class(self):
        return dwave.optimization.symbols.NaryMaximum


class TestNaryMinimum(utils.NaryOpTests):
    def op(self, *xs):
        return min(xs)

    def node_op(self, *xs):
        return dwave.optimization.minimum(*xs)

    def node_class(self):
        return dwave.optimization.symbols.NaryMinimum


class TestNaryMultiply(utils.NaryOpTests):
    def op(self, *xs):
        return math.prod(xs)

    def node_op(self, *xs):
        return dwave.optimization.multiply(*xs)

    def node_class(self):
        return dwave.optimization.symbols.NaryMultiply

    def test_imul(self):
        model = Model()
        x: dwave.optimization.model.ArraySymbol = model.binary()  # typing is for mypy
        binary = x
        a = model.constant(5)
        b = model.constant(4)

        x *= a  # type promotion to a NaryAdd
        self.assertIsInstance(x, dwave.optimization.symbols.NaryMultiply)

        y = x
        x *= b
        self.assertIs(x, y)  # subsequent should be in-place

        x *= 5
        self.assertIs(x, y)  # subsequent should be in-place

        # Now we test adding an indexing node that depends on the output range
        i = model.constant(np.arange(101))[x]
        x *= 10
        self.assertIsNot(x, y)

        with model.lock():
            model.states.resize(1)
            binary.set_state(0, 1)
            self.assertEqual(x.state(), 1000)
            self.assertEqual(i.state(), 100)

    def test_mismatched_shape(self):
        model = Model()
        x: dwave.optimization.model.ArraySymbol = model.binary()  # typing is for mypy
        a = model.constant(0)

        b = model.constant([0, 1])

        with self.assertRaises(ValueError):
            x *= b  # before promotion

        x *= a  # get a NaryMultiply
        self.assertIsInstance(x, dwave.optimization.symbols.NaryMultiply)

        with self.assertRaises(ValueError):
            x *= b  # after promotion


class TestNegate(utils.UnaryOpTests):
    def op(self, x):
        return -x


class TestNot(utils.UnaryOpTests):
    def op(self, x):
        return np.logical_not(x)

    def symbol_op(self, x):
        return logical_not(x)


class TestOr(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(1)
        c = model.constant(0)
        d = model.constant(0)
        ab = logical_or(a, b)
        ac = logical_or(a, c)
        cd = logical_or(c, d)
        cb = logical_or(c, b)
        with model.lock():
            yield from (ab, ac, cd, cb)

    def op(self, lhs, rhs):
        return np.logical_or(lhs, rhs)

    def symbol_op(self, lhs, rhs):
        return logical_or(lhs, rhs)

    def test_scalar_or(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(2)
        c = model.constant(0)
        ab = logical_or(a, b)
        ac = logical_or(a, c)
        cc = logical_or(c, c)
        cb = logical_or(c, b)
        self.assertEqual(model.num_symbols(), 7)

        model.lock()
        model.states.resize(1)
        self.assertEqual(ab.state(0), 1)
        self.assertEqual(ac.state(0), 1)
        self.assertEqual(cc.state(0), 0)
        self.assertEqual(cb.state(0), 1)

        with self.assertRaises(TypeError):
            a | b  # ty: ignore[unsupported-operator]
        with self.assertRaises(AttributeError):
            a.logical_or(b)  # ty: ignore[missing-attribute]

    def test_array_or(self):
        model = Model()
        a = model.constant([1, 0, 1, 0])
        b = model.constant([1, 1, 1, 1])
        c = model.constant([0, 0, 0, 0])
        ab = logical_or(a, b)
        ac = logical_or(a, c)

        model.lock()
        model.states.resize(1)

        np.testing.assert_array_equal(ab.state(0), [1, 1, 1, 1])
        np.testing.assert_array_equal(ac.state(0), [1, 0, 1, 0])


class TestPartialProd(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(8).reshape((2, 2, 2)))
        B = model.constant(np.arange(25).reshape((5, 5)))
        C = model.constant(np.arange(9).reshape(3, 3))
        a = A.prod(axis=0)
        b = B.prod(axis=1)
        c = C.prod(axis=1, initial=3)
        model.lock()
        yield a
        yield b
        yield c

    def test_initial(self):
        model = Model()
        model.states.resize(1)

        A = model.constant(np.arange(8).reshape((2, 2, 2)))

        with self.subTest(initial="howdy"):
            with self.assertRaises(TypeError):
                A.prod(axis=1, initial="howdy")  # ty: ignore[invalid-argument-type]
            self.assertEqual(model.num_symbols(), 1)  # no side-effects

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(8).reshape((2, 2, 2)))
        B = model.constant(np.arange(25).reshape((5, 5)))
        C = model.constant(np.arange(9).reshape(3, 3))
        a = A.prod(axis=0)
        b = B.prod(axis=1)
        c = C.prod(axis=1, initial=3)
        model.lock()
        model.states.resize(1)
        np.testing.assert_array_equal(a.state(0), np.prod(np.arange(8).reshape((2, 2, 2)), axis=0))
        np.testing.assert_array_equal(b.state(0), np.prod(np.arange(25).reshape((5, 5)), axis=1))
        np.testing.assert_array_equal(
            c.state(0), np.prod(np.arange(9).reshape(3, 3), axis=1, initial=3)
        )

    def test_indexed(self):
        model = Model()
        A = model.constant(np.arange(125).reshape((5, 5, 5)))
        x = model.list(5)
        ax = A[:, x, :].prod(axis=1)
        model.lock()
        model.states.resize(1)
        x.set_state(0, [0, 4, 1, 3, 2])
        np.testing.assert_array_equal(
            ax.state(0), np.prod(np.arange(125).reshape((5, 5, 5))[:, [0, 4, 1, 3, 2], :], axis=1)
        )


class TestPartialSum(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(8).reshape((2, 2, 2)))
        B = model.constant(np.arange(25).reshape((5, 5)))
        C = model.constant(np.arange(9).reshape(3, 3))
        a = A.sum(axis=0)
        b = B.sum(axis=1)
        c = C.sum(axis=1, initial=3)
        model.lock()
        yield a
        yield b
        yield c

    def test_initial(self):
        model = Model()
        model.states.resize(1)

        A = model.constant(np.arange(8).reshape((2, 2, 2)))

        with self.subTest(initial="howdy"):
            with self.assertRaises(TypeError):
                A.sum(axis=1, initial="howdy")  # ty: ignore[invalid-argument-type]
            self.assertEqual(model.num_symbols(), 1)  # no side-effects

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(8).reshape((2, 2, 2)))
        B = model.constant(np.arange(25).reshape((5, 5)))
        C = model.constant(np.arange(9).reshape(3, 3))
        a = A.sum(axis=0)
        b = B.sum(axis=1)
        c = C.sum(axis=1, initial=3)
        model.lock()
        model.states.resize(1)
        np.testing.assert_array_equal(a.state(0), np.sum(np.arange(8).reshape((2, 2, 2)), axis=0))
        np.testing.assert_array_equal(b.state(0), np.sum(np.arange(25).reshape((5, 5)), axis=1))
        np.testing.assert_array_equal(
            c.state(0), np.sum(np.arange(9).reshape(3, 3), axis=1, initial=3)
        )

    def test_indexed(self):
        model = Model()
        A = model.constant(np.arange(125).reshape((5, 5, 5)))
        x = model.list(5)
        ax = A[:, x, :].sum(axis=1)
        model.lock()
        model.states.resize(1)
        x.set_state(0, [0, 4, 1, 3, 2])
        np.testing.assert_array_equal(
            ax.state(0), np.sum(np.arange(125).reshape((5, 5, 5))[:, [0, 4, 1, 3, 2], :], axis=1)
        )


class TestPermutation(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(25).reshape((5, 5)))
        x = model.list(5)
        y = model.list(5, 3, 3)
        p = A[x, :][:, x]
        p_submatrix = A[y, :][:, y]
        model.lock()
        yield p
        yield p_submatrix

    def test(self):
        from dwave.optimization.symbols import Permutation

        model = Model()

        A = model.constant(np.arange(25).reshape((5, 5)))
        x = model.list(5)
        y = model.list(5, 3, 3)

        self.assertIsInstance(A[x, :][:, x], Permutation)
        self.assertIsInstance(A[:, x][x, :], Permutation)
        self.assertIsInstance(A[y, :][:, y], Permutation)
        self.assertIsInstance(A[:, y][y, :], Permutation)

        b = model.constant(np.arange(30).reshape((5, 6)))

        self.assertNotIsInstance(b[x, :][:, x], Permutation)
        self.assertNotIsInstance(b[:, x][x, :], Permutation)


class TestProd(utils.ReduceTests):
    empty_requires_initial = False

    def op(self, x, *args, **kwargs):
        return x.prod(*args, **kwargs)

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.prod(axis=1)
        y = r.prod(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_empty(self):
        model = Model()
        empty = model.constant([]).prod()
        model.lock()
        model.states.resize(1)

        self.assertEqual(empty.state(), 1)
        self.assertEqual(empty.state(), np.asarray([]).prod())  # confirm consistency with NumPy

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        a = A.prod()
        b = B.prod()
        model.states.resize(1)
        model.lock()

        self.assertEqual(a.state(0), 0)
        self.assertEqual(b.state(0), 5 * 6 * 7 * 8 * 9)


class TestPut(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()

        array = model.constant([0, 1, 2])
        indices = model.constant([1])
        values = model.constant([-1])
        p = put(array, indices, values)
        with model.lock():
            yield p

    def test_1d(self):
        model = Model()

        array = model.constant(np.zeros((3, 3)))
        indices = model.constant([0, 1, 2])
        values = model.integer(3)
        array = put(array, indices, values)

        model.states.resize(1)
        with model.lock():
            values.set_state(0, [10, 20, 30])
            np.testing.assert_array_equal(array.state(), [[10, 20, 30], [0, 0, 0], [0, 0, 0]])
            values.set_state(0, [100, 200, 300])
            np.testing.assert_array_equal(array.state(), [[100, 200, 300], [0, 0, 0], [0, 0, 0]])

    def test_disallow_scalar(self):
        model = Model()

        array = model.constant(0)
        indices = model.constant([0])
        values = model.constant([1])

        with self.assertRaises(ValueError):
            put(array, indices, values)

    def test_disallow_different_shapes(self):
        model = Model()

        array = model.constant(np.zeros((3, 3)))
        indices = model.set(3)
        values = model.set(3)  # may be a different size than indices
        with self.assertRaises(ValueError):
            put(array, indices, values)

    def test_disallow_out_of_range(self):
        model = Model()

        array = model.constant(np.zeros((3, 3)))
        indices = model.integer(3, upper_bound=100)  # may be out of bounds
        values = model.constant([0, 1, 2])
        with self.assertRaises(IndexError):
            put(array, indices, values)


class TestQuadraticModel(utils.SymbolTests):
    def generate_symbols(self):
        num_variables = 5
        model = Model()
        x = model.binary(num_variables)
        y = model.integer(num_variables)
        Q = dict()

        for i in range(num_variables):
            Q[i, i] = i
            for j in range(i + 1, num_variables):
                Q[i, j] = i + j

        xQx = model.quadratic_model(x, Q)
        yQy = model.quadratic_model(y, Q)
        model.lock()

        yield xQx
        yield yQy

    def test_exceptions(self):
        model = Model()

        x = model.binary(1)

        with self.assertRaises(ValueError):
            model.quadratic_model(x, {})

        with self.assertRaises(ValueError):
            model.quadratic_model(x, tuple())

        with self.assertRaises(ValueError):
            model.quadratic_model(x, ([[]], []))

        with self.assertRaises(ValueError):
            model.quadratic_model(x, ([], []))

    def test_remove_redundant_symbols(self):
        model = Model()
        x = model.binary(2)

        model.quadratic_model(x, {(0, 1): 1})
        model.quadratic_model(x, {(0, 1): 2})
        self.assertEqual(model.remove_redundant_symbols(), 0)  # different biases

        model.quadratic_model(x, {(0, 1): 1})
        self.assertEqual(model.remove_redundant_symbols(), 1)  # same as the first

    def test_qubo(self):
        num_variables = 5
        model = Model()
        x = model.binary(num_variables)

        Q = dict()
        for i in range(num_variables):
            Q[i, i] = i
            for j in range(i + 1, num_variables):
                Q[i, j] = i + j

        q = model.quadratic_model(x, Q)
        q_with_linear = model.quadratic_model(x, Q, {v: -2 * v for v in range(num_variables)})
        model.lock()

        with self.assertRaises(ValueError):
            q.get_linear(-1)
        with self.assertRaises(ValueError):
            q.get_linear(5)

        for v in range(num_variables):
            self.assertEqual(q.get_linear(v), v)
            self.assertEqual(q_with_linear.get_linear(v), -v)
        for u, v in itertools.combinations(range(num_variables), 2):
            self.assertEqual(q.get_quadratic(u, v), u + v)
            self.assertEqual(q_with_linear.get_quadratic(u, v), u + v)

        self.assertEqual(model.num_nodes(), 3)

    def test_iqp(self):
        num_variables = 5
        model = Model()
        x = model.integer(num_variables, 0, 10)

        Q = dict()
        for i in range(num_variables):
            Q[i, i] = i
            for j in range(i + 1, num_variables):
                Q[i, j] = i + j

        q = model.quadratic_model(x, Q)
        model.lock()

        for v in range(num_variables):
            self.assertEqual(q.get_linear(v), 0)
            self.assertEqual(q.get_quadratic(v, v), v)
        for u, v in itertools.combinations(range(num_variables), 2):
            self.assertEqual(q.get_quadratic(u, v), u + v)

        self.assertEqual(model.num_nodes(), 2)


class TestReshape(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        A = model.constant(np.arange(12))
        syms = [A.reshape(12), A.reshape((2, 6)), A.reshape(3, 4)]

        B = model.constant(np.arange(12).reshape(3, 4))[model.set(3), :]
        syms.extend([B.reshape(-1), B.reshape(-1, 2, 2)])

        model.lock()
        yield from syms

    def test_dynamic(self):
        model = Model()
        s = model.set(10)
        r = s.reshape(-1, 1)
        self.assertEqual(r.shape(), (-1, 1))

        model.states.resize(1)
        with model.lock():
            s.set_state(0, [0, 1, 2])
            np.testing.assert_array_equal(r.state(), [[0], [1], [2]])

    def test_identity(self):
        model = Model()
        x = model.constant(np.arange(15).reshape(3, 5))
        self.assertEqual(x.id(), x.reshape(3, 5).id())

    def test_implicit_reshape(self):
        model = Model()
        A = model.constant(np.arange(12).reshape(3, 4))
        B = A.reshape(2, -1)
        C = A.reshape(-1, 6)
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(B.state(), np.arange(12).reshape(2, 6))
            np.testing.assert_array_equal(C.state(), np.arange(12).reshape(2, 6))

    def test_flatten(self):
        model = Model()
        A = model.constant(np.arange(25).reshape(5, 5))
        B = A.flatten()
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(B.state(), np.arange(25))

    def test_noncontiguous(self):
        model = Model()
        A = model.constant(np.arange(20).reshape(4, 5))
        B = A[::2, :]  # 2x5 array
        C = B.reshape(5, 2)
        model.states.resize(1)
        with model.lock():
            np.testing.assert_array_equal(
                C.state(),
                np.arange(20).reshape(4, 5)[::2, :].reshape(5, 2),
            )


class TestResize(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        s = model.set(10)
        s_2x2 = s.resize((2, 2))
        c = model.constant(range(6))
        c_3 = dwave.optimization.mathematical.resize(c, 3)
        c_3x2 = c.resize((3, 2))
        with model.lock():
            yield from [s_2x2, c_3, c_3x2]

    def test_set(self):
        model = Model()
        model.states.resize(1)

        s = model.set(10)
        s_2x2 = s.resize((2, 2))
        s_5 = s.resize(5, fill_value=-1)

        with model.lock():
            s.set_state(0, [0, 1, 2])
            np.testing.assert_array_equal(s_2x2.state(), [[0, 1], [2, 0]])
            np.testing.assert_array_equal(s_5.state(), [0, 1, 2, -1, -1])

            s.set_state(0, list(reversed(range(10))))
            np.testing.assert_array_equal(s_2x2.state(), [[9, 8], [7, 6]])
            np.testing.assert_array_equal(s_5.state(), [9, 8, 7, 6, 5])


class TestRint(utils.SymbolTests):
    rng = np.random.default_rng(1)

    def generate_symbols(self):
        model = Model()
        a = model.constant(1.3)
        op_a = rint(a)
        model.lock()
        yield op_a

    def test_simple_inputs(self):
        model = Model()
        empty = rint(model.constant(0))
        model.lock()
        model.states.resize(1)
        self.assertEqual(empty.state(), np.rint(0))  # confirm consistency with NumPy

        simple_inputs = (self.rng.random(size=(100)) * 2 - 1) * 1000000
        for si in simple_inputs:
            model = Model()
            rint_node = rint(model.constant(si))
            model.lock()
            model.states.resize(1)

            self.assertEqual(rint_node.state(), np.rint(si))  # confirm consistency with NumPy

    def test_indexing_using_rint(self):
        model = Model()
        rint_node_idx3 = rint(model.constant(3.1))
        rint_node_idx6 = rint(model.constant(5.8))
        rint_node_idx8 = rint(model.constant(8))

        arr = model.constant(2 * np.arange(10))  # value at each index is (index * 2)
        six = arr[rint_node_idx3]
        twelve = arr[rint_node_idx6]
        sixteen = arr[rint_node_idx8]

        model.lock()
        model.states.resize(1)
        self.assertEqual(six.state(0), 6)
        self.assertEqual(twelve.state(0), 12)
        self.assertEqual(sixteen.state(0), 16)


class TestRoll(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()

        x = model.constant(np.arange(10))
        x2 = model.constant(np.arange(10).reshape(5, 2))
        one = model.constant(1)

        symbols = [
            roll(x, shift=1),
            roll(x, shift=one),
            roll(x, shift=-1),
            roll(x, shift=-one),
            roll(x2, (1, 1), axis=(1, 0)),
            roll(x2, -1, axis=1),
            roll(x2, one, axis=(0, 1)),
            roll(x2, 2, axis=(0, 1)),
        ]

        with model.lock():
            yield from symbols

    def test_empty(self):
        model = Model()
        model.states.resize(1)

        x = model.set(5)  # starts with min_size=0 elements, so empty
        r = roll(x, shift=1)

        with model.lock():
            np.testing.assert_array_equal(r.state(0), [])

    def test_exceptions(self):
        model = Model()

        x = model.constant(np.arange(10))

        # Shift typing
        with self.assertRaises(TypeError):
            roll(x, shift="a")  # ty: ignore[invalid-argument-type]
        with self.assertRaises(TypeError):
            roll(x, shift=1.5)  # ty: ignore[invalid-argument-type]

        # Invalid shifts
        with self.assertRaises(ValueError):
            roll(x, shift=[0, 1, 2])
        with self.assertRaises(ValueError):
            roll(x, shift=model.integer(3))
        with self.assertRaises(ValueError):
            roll(x, shift=model.integer((3, 1, 1, 1, 1)))
        with self.assertRaises(ValueError):
            roll(x, shift=model.set(10))
        with self.assertRaises(ValueError):
            roll(x, shift=(0, 1), axis=(0, 0, 0))

        # Out of bound axis
        with self.assertRaises(ValueError):
            roll(x, shift=1, axis=[1])


class TestSin(utils.UnaryOpTests):
    def op(self, x):
        return np.sin(x)

    def symbol_op(self, x):
        return dwave.optimization.sin(x)


class TestSoftMax(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant([-1.9, -2, 1.7, 1.6])
        sm = dwave.optimization.symbols.SoftMax(c)

        with model.lock():
            yield sm

    def test(self):
        from dwave.optimization.symbols import SoftMax

        model = Model()
        c = model.constant([-1.9, -2, 1.7, 1.6])
        sm = dwave.optimization.softmax(c)

        self.assertIsInstance(sm, SoftMax)

    def test_state(self):
        model = Model()
        c = model.constant([-1.9, -2, 1.7, 1.6])
        sm = dwave.optimization.symbols.SoftMax(c)
        model.states.resize(1)
        with model.lock():
            expected = np.array([0.0139628680773, 0.012634125499, 0.5110163194015, 0.4623866870215])
            np.testing.assert_array_almost_equal(sm.state(0), expected)


class TestBinCount(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        c = model.constant([1.0, 1.0, 4.0, 6.0])
        bc = dwave.optimization.symbols.BinCount(c)

        with model.lock():
            yield bc

    def test(self):
        from dwave.optimization.symbols import BinCount

        model = Model()
        c = model.constant([1.0, 1.0, 4.0, 6.0])
        bc = dwave.optimization.bincount(c)

        self.assertIsInstance(bc, BinCount)

    def test_state_constant(self):
        model = Model()
        c = model.constant([1.0, 1.0, 4.0, 6.0])
        bc = dwave.optimization.symbols.BinCount(c)
        model.states.resize(1)
        with model.lock():
            expected = np.array([0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0])
            np.testing.assert_array_almost_equal(bc.state(0), expected)

    def test_state_integer(self):
        model = Model()
        i = model.integer(4, 0, 6)
        bc = dwave.optimization.symbols.BinCount(i)
        with model.lock():
            model.states.resize(1)
            i.set_state(0, [1.0, 1.0, 4.0, 6.0])
            expected = np.array([0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0])
            np.testing.assert_array_almost_equal(bc.state(0), expected)


class TestSquare(utils.UnaryOpTests):
    def op(self, x):
        return x**2


class TestSquareRoot(utils.SymbolTests):
    rng = np.random.default_rng(1)

    def generate_symbols(self):
        model = Model()
        a = model.constant(125)
        op_a = sqrt(a)
        model.lock()
        yield op_a

    def test_simple_inputs(self):
        model = Model()
        empty = sqrt(model.constant(0))
        model.lock()
        model.states.resize(1)

        self.assertEqual(empty.state(), np.sqrt(0))  # confirm consistency with NumPy

        simple_inputs = self.rng.random(size=(100)) * 1000000
        for si in simple_inputs:
            model = Model()
            sqrt_node = sqrt(model.constant(si))
            model.lock()
            model.states.resize(1)

            self.assertEqual(sqrt_node.state(), np.sqrt(si))  # confirm consistency with NumPy

    def test_negative_inputs(self):
        model = Model()
        neg_one = model.constant(-1)
        self.assertRaises(ValueError, sqrt, neg_one)


class TestSetVariable(utils.SymbolTests):
    def generate_symbols(self) -> collections.abc.Iterator[dwave.optimization.symbols.SetVariable]:
        # Typical
        model = Model()
        s = model.set(10)
        model.lock()
        yield s

        # Empty
        model = Model()
        s = model.set(0)
        model.lock()
        yield s

        # Fixed-size
        model = Model()
        s = model.set(5, 5)
        model.lock()
        yield s

    def test_info(self):
        model = Model()

        s = model.set(7)
        info = s.info()
        self.assertEqual(info.min, 0)
        self.assertEqual(info.max, 6)
        self.assertTrue(info.integral)

        sizeinfo: dwave.optimization._mixins.ArraySizeInfo = info.size  # ty: ignore[invalid-assignment]
        self.assertEqual(sizeinfo.multiplier, 1)
        self.assertEqual(sizeinfo.offset, 0)
        self.assertEqual(sizeinfo.symbol.id(), s.id())
        self.assertEqual(sizeinfo.min, 0)
        self.assertEqual(sizeinfo.max, 7)

    def test_shape(self):
        model = Model()

        s = model.set(10)
        self.assertEqual(s.shape(), (-1,))
        self.assertEqual(s.strides(), (np.dtype(np.double).itemsize,))

        t = model.set(5, 5)  # this is exactly range(5)
        self.assertEqual(t.shape(), (5,))
        self.assertEqual(t.size(), 5)
        self.assertEqual(t.strides(), (np.dtype(np.double).itemsize,))

    def test_set_state(self):
        with self.subTest("array-like"):
            model = Model()
            model.states.resize(1)
            s = model.set(5)

            s.set_state(0, range(5))
            np.testing.assert_array_equal(s.state(), range(5))
            s.set_state(0, [4, 3, 2, 1, 0])
            np.testing.assert_array_equal(s.state(), [4, 3, 2, 1, 0])
            s.set_state(0, (2, 1, 0, 3, 4))
            np.testing.assert_array_equal(s.state(), (2, 1, 0, 3, 4))

        with self.subTest("set"):
            model = Model()
            model.states.resize(1)
            s = model.set(5)

            s.set_state(0, set(range(5)))
            np.testing.assert_array_equal(s.state(), range(5))
            s.set_state(0, set([4, 3, 2, 1, 0]))
            np.testing.assert_array_equal(s.state(), range(5))

        with self.subTest("invalid state index"):
            model = Model()
            s = model.set(5)

            # No states have been created
            with self.assertRaisesRegex(ValueError, r"^index out of range: 0$"):
                s.set_state(0, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                s.set_state(-1, range(5))

            # Some states have been created
            model.states.resize(5)
            with self.assertRaisesRegex(ValueError, r"^index out of range: 5$"):
                s.set_state(5, range(5))
            with self.assertRaisesRegex(ValueError, r"^index out of range: -1$"):
                s.set_state(-1, range(5))

        with self.subTest("non-integer"):
            # gets translated into integer according to NumPy rules
            model = Model()
            model.states.resize(1)
            s = model.set(5)

            s.set_state(0, [4.5, 3, 2, 1, 0])
            np.testing.assert_array_equal(s.state(), [4, 3, 2, 1, 0])

        with self.subTest("invalid"):
            model = Model()
            model.states.resize(1)
            s = model.set(5)

            # repeated entries
            with self.assertRaisesRegex(ValueError, r"^values must be a subset of range\(5\)$"):
                s.set_state(0, [0, 0, 1, 2, 3])

    def test_state_size(self):
        model = Model()
        self.assertEqual(model.set(10).state_size(), 10 * 8)
        self.assertEqual(model.set(10, min_size=5).state_size(), 10 * 8)
        self.assertEqual(model.set(10, max_size=5).state_size(), 5 * 8)

    def test_state_serialization_uninitialized(self):
        model = Model()
        x = model.set(5)
        model.lock()
        model.states.resize(2)

        x.set_state(1, [4, 1])

        with model.states.to_file() as f:
            model.states.from_file(f)

        self.assertFalse(x.has_state(0))
        np.testing.assert_array_equal(x.state(1), [4, 1])


class TestSize(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()

        a = dwave.optimization.symbols.Size(model.constant(5))
        b = dwave.optimization.symbols.Size(model.constant([0, 1, 2]))
        c = model.set(5).size()

        with model.lock():
            yield a
            yield b
            yield c

    def test_dynamic(self):
        model = Model()
        model.states.resize(2)

        set_ = model.set(5)
        length: dwave.optimization.symbols.Size = set_.size()  # ty: ignore[invalid-assignment]

        set_.set_state(0, [])
        set_.set_state(1, [0, 2, 3])

        with model.lock():
            self.assertEqual(length.state(0), 0)
            self.assertEqual(length.state(1), 3)

    def test_scalar(self):
        model = Model()
        model.states.resize(1)

        length = dwave.optimization.symbols.Size(model.constant(1))

        with model.lock():
            self.assertEqual(length.state(), 1)


class TestSubtract(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a - b
        y = b - a
        with model.lock():
            yield x
            yield y

    def op(self, lhs, rhs):
        return lhs - rhs

    def test_scalar_subtract(self):
        model = Model()
        a = model.constant(5)
        b = model.constant(7)
        x = a - b
        self.assertEqual(model.num_symbols(), 3)

        self.assertEqual(x.shape(), a.shape())
        self.assertEqual(x.shape(), b.shape())
        self.assertEqual(x.size(), a.size())
        self.assertEqual(x.size(), b.size())

        model.lock()
        model.states.resize(1)
        self.assertEqual(x.state(0), -2)

    def test_unlike_shapes(self):
        model = Model()

        a = model.constant(np.zeros((5, 5)))
        b = model.constant(np.zeros((6, 4)))

        with self.assertRaises(ValueError):
            a - b

        a = model.constant(np.zeros((4, 5)))
        b = model.constant(np.zeros((5, 4)))

        with self.assertRaises(ValueError):
            a - b


class TestSum(utils.ReduceTests):
    empty_requires_initial = False

    def op(self, x, *args, **kwargs):
        return x.sum(*args, **kwargs)

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        r = s.reshape([-1, 1])
        x = r.sum(axis=1)
        y = r.sum(axis=1)
        # only possible if both `x` and `y` know their size is derived from `r`.
        y + x

    def test_axis(self):
        model = Model()
        model.states.resize(1)

        threeD = model.constant(np.arange(2 * 3 * 4).reshape(4, 2, 3))

        x = threeD.sum(axis=(0, 1))
        self.assertEqual(x.shape(), (3,))
        with model.lock():
            np.testing.assert_array_equal(x.state(), [84, 92, 100])

        y = threeD.sum(axis=(1, -3))
        self.assertEqual(x.shape(), (3,))
        with model.lock():
            self.assertEqual(y.shape(), (3,))
            np.testing.assert_array_equal(y.state(), [84, 92, 100])

        with self.assertRaisesRegex(
            ValueError,
            "axis -4 is out of bounds for array of dimension 3",
        ):
            threeD.sum(axis=(2, -4))
        with self.assertRaisesRegex(
            ValueError,
            "axis 3 is out of bounds for array of dimension 3",
        ):
            threeD.sum(axis=(-3, 3))

    def test_empty(self):
        model = Model()
        empty = model.constant([]).sum()

        with self.assertRaises(ValueError):
            model.constant([]).sum(initial=None)

        model.lock()
        model.states.resize(1)

        self.assertEqual(empty.state(), 0)
        self.assertEqual(empty.state(), np.asarray([]).sum())  # confirm consistency with NumPy

    def test_exceptions(self):
        model = Model()

        with self.assertRaises(ValueError):
            model.constant(np.ones((5, 3))).sum(axis=100)
        with self.assertRaises(ValueError):
            model.constant(np.ones((5, 3))).sum(axis=-100)

    def test_initial(self):
        model = Model()

        empty = model.constant([])

        with self.assertRaises(ValueError):
            empty.sum(initial=None)

    def test_state(self):
        model = Model()

        A = model.constant(np.arange(5))
        B = model.constant(np.arange(5, 10))
        a = A.sum()
        b = B.sum()
        model.states.resize(1)
        model.lock()

        self.assertEqual(a.state(0), np.arange(5).sum())
        self.assertEqual(b.state(0), np.arange(5, 10).sum())


class TestTanh(utils.UnaryOpTests):
    def op(self, x):
        return np.tanh(x)

    def symbol_op(self, x):
        return dwave.optimization.tanh(x)


class TestTranspose(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        array = model.constant([[0, 1], [2, 3]])
        transpose = dwave.optimization.symbols.Transpose(array)

        with model.lock():
            yield transpose

    def test_sizeinfo_awareness(self):
        model = Model()
        s = model.set(10)
        x = dwave.optimization.symbols.Transpose(s)
        y = dwave.optimization.symbols.Transpose(s)
        # only possible if both `x` and `y` know their size is derived from `s`.
        y + x

    def test(self):
        from dwave.optimization.symbols import Transpose

        model = Model()
        array = model.constant([[0, 1], [2, 3]])
        contains = dwave.optimization.transpose(array)

        self.assertIsInstance(contains, Transpose)

    def test_state(self):
        model = Model()
        array = model.constant([[0, 1, 2], [3, 4, 5]])
        transpose = dwave.optimization.symbols.Transpose(array)
        model.states.resize(1)
        with model.lock():
            expected = np.array([[0, 3], [1, 4], [2, 5]])
            np.testing.assert_array_almost_equal(transpose.state(0), expected)


class TestUnaryExpressionOp(utils.SymbolTests):
    rng = np.random.default_rng(1)

    def generate_symbols(self):
        model = Model()

        @dwave.optimization.expression
        def expr(a):
            return a + 1

        a = model.constant(1.3)

        op_a = dwave.optimization.symbols.UnaryExpressionOp(expr, a)

        model.lock()

        yield op_a

    def test_malformed_expression(self):
        model = Model()

        a = model.constant(1.3)

        # Too many inputs
        @dwave.optimization.expression
        def expr1(x, y):
            return x + y

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.UnaryExpressionOp(expr1, a)

    def test_mismatched_expression(self):
        model = Model()

        a = model.constant(1.3)

        # Disjoint domain
        @dwave.optimization.expression(x=dict(lower_bound=-2, upper_bound=-1))
        def expr1(x):
            return x + 1

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.UnaryExpressionOp(expr1, a)

        # Integral domain
        @dwave.optimization.expression(x=dict(integral=True))
        def expr2(x):
            return x + 1

        with self.assertRaises(ValueError):
            dwave.optimization.symbols.UnaryExpressionOp(expr2, a)

    def test_shaped(self):
        model = Model()

        a_data = np.array([[1, 2, 3], [4, 5, 6]])
        a = model.constant(a_data)

        @dwave.optimization.expression
        def expr(a):
            return a + 1

        op_a = dwave.optimization.symbols.UnaryExpressionOp(expr, a)

        model.lock()

        model.states.resize(1)

        np.testing.assert_array_equal(a_data + 1, op_a.state())


class TestWhere(utils.SymbolTests):
    def generate_symbols(self):
        model = Model()
        condition = model.binary()
        x = model.constant([1, 2, 3])
        y = model.constant([10, 20, 30])
        where = dwave.optimization.where(condition, x, y)
        with model.lock():
            yield where

    def test_dynamic(self):
        model = Model()
        condition = model.binary()
        x = model.set(10)  # any subset of range(10)
        y = model.set(10)  # any subset of range(10)
        where = dwave.optimization.where(condition, x, y)
        with model.lock():
            model.states.resize(1)
            condition.set_state(0, True)
            x.set_state(0, [0.0, 2.0, 3.0])
            y.set_state(0, [1])
            np.testing.assert_array_equal(where.state(), [0, 2, 3])
            condition.set_state(0, False)
            np.testing.assert_array_equal(where.state(), [1])

        with self.assertRaises(ValueError):
            # wrong shape
            dwave.optimization.where(model.binary(3), x, y)


class TestXor(utils.BinaryOpTests):
    def generate_symbols(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(1)
        c = model.constant(0)
        d = model.constant(0)
        ab = logical_xor(a, b)
        ac = logical_xor(a, c)
        cd = logical_xor(c, d)
        cb = logical_xor(c, b)
        with model.lock():
            yield from (ab, ac, cd, cb)

    def op(self, lhs, rhs):
        return np.logical_xor(lhs, rhs)

    def symbol_op(self, lhs, rhs):
        return logical_xor(lhs, rhs)

    def test_scalar_xor(self):
        model = Model()
        a = model.constant(1)
        b = model.constant(2)
        c = model.constant(0)
        ab = logical_xor(a, b)
        ac = logical_xor(a, c)
        cc = logical_xor(c, c)
        cb = logical_xor(c, b)
        self.assertEqual(model.num_symbols(), 7)

        model.lock()
        model.states.resize(1)
        self.assertEqual(ab.state(0), 0)
        self.assertEqual(ac.state(0), 1)
        self.assertEqual(cc.state(0), 0)
        self.assertEqual(cb.state(0), 1)

        with self.assertRaises(TypeError):
            a ^ b  # ty: ignore[unsupported-operator]
        with self.assertRaises(AttributeError):
            a.logical_xor(b)  # ty: ignore[missing-attribute]

    def test_array_xor(self):
        model = Model()
        a = model.constant([1, 0, 1, 0])
        b = model.constant([1, 1, 1, 1])
        c = model.constant([0, 0, 0, 0])
        ab = logical_xor(a, b)
        ac = logical_xor(a, c)

        model.lock()
        model.states.resize(1)

        np.testing.assert_array_equal(ab.state(0), [0, 1, 0, 1])
        np.testing.assert_array_equal(ac.state(0), [1, 0, 1, 0])
