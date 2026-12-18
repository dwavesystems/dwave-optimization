# Copyright 2025 D-Wave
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

"""
This file is designed for backwards compatibility! So it tries to use
the most stable APIs.
Specifically, it needs to work with dwave-optimization 0.5.2, the last
version that only supported serialization version 0.1
"""

from __future__ import annotations

import os.path
import typing
import unittest

import numpy as np

import dwave.optimization
from dwave.optimization import Model
from dwave.optimization.mathematical import where
from dwave.optimization.symbols import NaryExpressionOp


def requires_version(version: tuple[int, int]):
    """Replace a method with None if the dwave.optimization.__version__ < version"""
    major, minor, *_ = dwave.optimization.__version__.split(".")
    if (int(major), int(minor)) < version:

        def wrapper(method):
            return None
    else:

        def wrapper(method):
            return method

    return wrapper


class TestSerialization(unittest.TestCase):
    """For each model to be tested we expect a ``make_<model>()`` method."""

    def assertModelEqual(self, lhs: Model, rhs: Model):
        """Assert two models are the same."""
        with lhs.lock(), rhs.lock():
            # The models must have the same number of symbols
            self.assertEqual(lhs.num_symbols(), rhs.num_symbols())

            # The models must have the same number of states
            self.assertEqual(lhs.states.size(), rhs.states.size())

            # All nodes in the model need to match, and to have the same states
            for ls, rs in zip(lhs.iter_symbols(), rhs.iter_symbols()):
                self.assertIs(type(ls), type(rs))

                # If the nodes have states, check that they are all equal
                # If all are maybe_equal then this amounts to a full equality
                # check for the model as a whole.
                if isinstance(ls, dwave.optimization.model.ArraySymbol) and isinstance(
                    rs, dwave.optimization.model.ArraySymbol
                ):
                    for i in range(lhs.states.size()):
                        self.assertEqual(ls.has_state(i), rs.has_state(i))
                        if ls.has_state(i):
                            np.testing.assert_array_equal(ls.state(i), rs.state(i))

    @classmethod
    def iter_names(cls) -> typing.Iterator[str]:
        """Iterate over the model names."""
        for method_name in dir(cls):
            if method_name.startswith("make_"):
                # handle the ones disabled by requires_version
                if getattr(cls, method_name) is None:
                    continue
                yield method_name.removeprefix("make_")

    def load(self, directory: str):
        """Load & test all models in the given directory"""
        for name in self.iter_names():
            base_model = getattr(self, "make_" + name)()

            fname = os.path.join(directory, "model", name + ".nl")
            if not os.path.exists(fname):
                print(f"no {fname} found")  # could add a verbose flag to toggle
                continue

            print(
                f"loading with version {dwave.optimization.__version__}:", name
            )  # could add a verbose flag to toggle
            self.assertModelEqual(Model.from_file(fname), base_model)

            # test states equality
            test_model: Model = getattr(self, "make_" + name)()
            test_model.states.clear()
            test_model.states.from_file(os.path.join(directory, "states", name + ".nl"))
            self.assertModelEqual(base_model, test_model)

    def save(self, directory: str, version: tuple[int, int] | None):
        """Save all models to the given directory with the given serialization version."""
        os.makedirs(os.path.join(directory, "model"), exist_ok=True)
        os.makedirs(os.path.join(directory, "states"), exist_ok=True)

        for name in self.iter_names():
            print(
                f"saving with version {dwave.optimization.__version__}:", name
            )  # could add a verbose flag to toggle

            model = getattr(self, "make_" + name)()
            with open(os.path.join(directory, "model", name + ".nl"), "wb") as f:
                model.into_file(f, version=version, max_num_states=100)
            with open(os.path.join(directory, "states", name + ".nl"), "wb") as f:
                model.states.into_file(f, version=version)

    def test_model(self):
        """For all models, test the serializing and deserializing results in the same model."""
        for version in dwave.optimization.model.KNOWN_SERIALIZATION_VERSIONS:
            for name in self.iter_names():
                with self.subTest(version=version, model=name):
                    base_model = getattr(self, "make_" + name)()
                    with base_model.to_file(version=version, max_num_states=100) as f:
                        test_model = Model.from_file(f)
                    self.assertModelEqual(base_model, test_model)

    def test_states(self):
        """For all models, test the serializing and deserializing results in the same states."""
        for version in dwave.optimization.model.KNOWN_SERIALIZATION_VERSIONS:
            for name in self.iter_names():
                _ = getattr(self, "make_" + name)

                with self.subTest(version=version, model=name):
                    base_model = getattr(self, "make_" + name)()
                    test_model = getattr(self, "make_" + name)()

                    test_model.states.clear()
                    with base_model.states.to_file(version=version) as f:
                        test_model.states.from_file(f)

                    self.assertModelEqual(base_model, test_model)

    def make_binary_and_integer(self) -> Model:
        """A model with binary and integer variables"""
        model = Model()

        model.binary()
        model.binary((2, 3))
        model.binary(2)

        model.integer()
        model.integer((3, 2))
        model.integer(3, upper_bound=5)

        return model

    def make_empty(self) -> Model:
        return Model()

    def make_ragged(self) -> Model:
        """A model with a ragged state"""
        model = Model()
        x = model.set(5)
        model.minimize(x.sum())

        model.states.resize(5)

        x.set_state(0, [0, 1])
        # no state at 1
        x.set_state(2, [])
        x.set_state(3, [0, 1, 2, 3, 4])
        x.set_state(4, [0, 1, 2, 3, 4])

        return model

    def make_same_shape(self) -> Model:
        """A model with a state of all the same shape"""
        model = Model()
        x = model.binary(5)
        model.minimize(x.sum())

        model.states.resize(5)

        x.set_state(0, [0, 0, 0, 0, 0])
        x.set_state(1, [0, 0, 0, 0, 1])
        x.set_state(2, [0, 0, 0, 1, 1])
        x.set_state(3, [0, 0, 1, 1, 1])
        x.set_state(4, [0, 1, 1, 1, 1])

        return model

    @requires_version((0, 6))  # LP node was introduced in 0.6.0
    def make_lp(self) -> Model:
        model = Model()

        c = model.integer(3)

        A = model.constant([[1, 1, 1]])
        b = model.constant([1])

        res = dwave.optimization.linprog(c, A_eq=A, b_eq=b)

        model.minimize(res.fun)
        model.add_constraint(res.success)

        model.states.resize(3)

        c.set_state(0, [0, 0, 0])
        # no state
        c.set_state(2, [0, 1, 0])

        model.lock()

        return model

    def make_dynamic_size(self) -> Model:
        # We are trying to make a model where some node caches its sizeinfo, and moreso, gets an
        # extra predecessor that the sizeinfo points to
        model = Model()
        x = model.list(5, 0, 5)
        smallnums = model.constant([1, 2, 3, 4, 5])
        bignums = model.constant([10, 20, 30, 40, 50])
        # permuted_small and permuted_big have sizeinfo pointing to x
        permuted_small = smallnums[x]
        permuted_big = bignums[x]
        # `even` has sizeinfo pointing to `x`, which is not a direct predecessor (so its added)
        even = x % 2 == 0
        # `small_and_big` has sizeinfo pointing to `x`, which is not a direct predecessor (so its added)
        small_and_big = where(even, permuted_small, permuted_big)

        @dwave.optimization.expression
        def expr(x, y, z):
            return x + y + z

        # `nary` has sizeinfo pointing to `x`, which is not a direct predecessor (so its added)
        nary = NaryExpressionOp(expr, (small_and_big, permuted_small, permuted_big))
        model.minimize(nary.sum())
        model.lock()
        return model


if __name__ == "__main__":
    import argparse

    def as_directory(directory: str) -> str:
        if not os.path.isdir(directory):
            raise ValueError(f"{directory} does not exist")
        return directory

    def as_version(version: str) -> tuple[int, int]:
        return tuple(map(int, version.split(".")))  # ty: ignore[invalid-explicit-return]

    parser = argparse.ArgumentParser(description="Save/load models for testing")

    parser.add_argument(
        "saveload",
        choices=("save", "load"),
        help="Whether to save or load the files.",
    )
    parser.add_argument(
        "directory",
        help=(
            "The directory to save/load the files. Must already exist. "
            "Files are overwritten when saving."
        ),
        type=as_directory,
    )
    parser.add_argument(
        "--version",
        help=(
            "The directory to save/load the files. Must already exist. "
            "Files are overwritten when saving."
        ),
        type=as_version,
    )
    args = parser.parse_args()

    tests = TestSerialization()
    if args.saveload == "save":
        tests.save(args.directory, version=args.version)
    elif args.saveload == "load":
        tests.load(args.directory)
    else:
        raise RuntimeError("unexpected saveload option")
