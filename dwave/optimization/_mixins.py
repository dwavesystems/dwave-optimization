# Copyright 2026 D-Wave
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

from __future__ import annotations

import abc
import collections.abc
import dataclasses
import fractions
import functools
import hashlib
import itertools
import json
import numbers
import struct
import tempfile
import typing
import warnings
import weakref
import zipfile

import numpy as np

from dwave.optimization.utilities import (
    _file_object_arg,
    _lock,
    _NoValue,
    _split_indices,
    _TypeError_to_NotImplemented,
)

if typing.TYPE_CHECKING:
    import io
    import os
    import types

    from dwave.optimization import symbols
    from dwave.optimization.model import ArraySymbol, Model, Symbol
    from dwave.optimization.typing import (
        ArraySymbolLike,
        ShapeLike,
        _AxesSumsSubjectToType,
        _SumSubjectToType,
    )
    from dwave.optimization.utilities import _NoValueType

    # Some types we can re-use until we get 3.12+ generic functions.
    P = typing.ParamSpec("P")
    T = typing.TypeVar("T")
    R = typing.TypeVar("R")

__all__ = []


DEFAULT_SERIALIZATION_VERSION = (1, 0)
"""A 2-tuple encoding the default serialization format used for serializing models."""

KNOWN_SERIALIZATION_VERSIONS = (
    (0, 1),
    (1, 0),
)
"""A tuple of 2-tuples listing all serialization versions supported."""


class _ConstantCache:
    __slots__ = ("constant_cache", "model_ref")

    constant_cache: dict[bytes, symbols.Constant]
    model_ref: weakref.ReferenceType[Model]  # avoid circular ownership

    def __init__(self, model: Model):
        self.model_ref = weakref.ref(model)
        self.constant_cache = dict()

    def __call__(self, array_like: np.typing.ArrayLike) -> symbols.Constant:
        """Create a constant symbol.

        See :meth:`~Model.constant`.
        """
        # Constant will ultimately convert the array into a contiguous array
        # of doubles, so that's what we hash on. We defer to the Constant
        # symbol itself on the handling of inf/nan
        array = np.asarray(array_like, dtype=np.double, order="C")

        # Hash the incoming array to a unique key for use in the constant cache.
        # Using BLAKE2b as it is the fastest hash available in hashlib.
        # Note that we don't care about cryptographic guarantees BLAKE2b or the other
        # hashing algorithms that hashlib provides.
        h = hashlib.blake2b()
        h.update(np.atleast_1d(array).view(dtype=np.byte))
        h.update(b"|" + str(array.shape).encode())
        hash_val = h.digest()

        if hash_val in self.constant_cache:
            assert np.array_equal(array, self.constant_cache[hash_val].state())
            return self.constant_cache[hash_val]

        from dwave.optimization.symbols import Constant

        model: Model = self.model_ref()  # ty: ignore[invalid-assignment] because it's not None
        constant = self.constant_cache[hash_val] = Constant(model, array)
        return constant

    def clear_cache(self):
        """Clear the cache for constant symbols.

        To prevent redundancy, constants are cached: Repeated calls to the
        :meth:`~dwave.optimization.model.Model.constant` method with the same
        argument, return the first :class:`~dwave.optimization.symbols.Constant`
        instance. After clearing the cache, subsequent such calls create new
        symbols.

        Examples:
            >>> from dwave.optimization import Model
            >>>
            >>> model = Model()
            >>> a = model.constant(4)
            >>> b = model.constant(4)
            >>> model.constant.clear_cache()
            >>> c = model.constant(4)
            >>> b is a
            True
            >>> c is a
            False

        See Also:
            :meth:`~dwave.optimization.model.Model.constant`
        """
        self.constant_cache.clear()


# The `.constant()` method replaces itself with a `_ConstantCache` the first
# time it's called. So we lie about the type on the class to match.
@typing.no_type_check  # only applies to the contents
def _annotate_constant_method(
    method: collections.abc.Callable[P, R],
) -> _ConstantCache:

    # Make sure the clear_cache method is available even if `.constant()` has never
    # been called. An edge case for sure, but an easy one to support.
    method.clear_cache = functools.update_wrapper(lambda: None, _ConstantCache.clear_cache)

    return method


class _ModelMixin:
    __slots__ = ()

    def binary(
        self: Model,
        shape: ShapeLike | None = None,
        lower_bound: np.typing.ArrayLike | None = None,
        upper_bound: np.typing.ArrayLike | None = None,
        *,
        sum_subject_to: _SumSubjectToType | None = None,
        axes_sums_subject_to: _AxesSumsSubjectToType | None = None,
    ) -> symbols.BinaryVariable:
        r"""Add a binary decision variable to the model.

        A binary symbol is an array of :math:`0, 1` values assigned as a solution
        to the problem being modeled.

        .. tip::
            Your choice of decision variables significantly impacts the solver's
            performance.

            Where possible, prefer more-abstract variable types (e.g.,
            :meth:`.list` or :meth:`.set`) or to derive auxiliary variables
            rather than adding them as explicit decision variables.

            See :ref:`opt_model_construction_nl_guidance`.

        Args:
            shape:
                Shape of the binary array to create, formatted as an integer or
                a tuple of integers.
                If ``None``, creates a zero-dimensional (scalar) binary variable.
            lower_bound:
                Lower bound(s) for the symbol.
                Can be scalar (one bound for all variables) or an array (one
                bound for each variable).
                Non-Boolean values are rounded up to the domain `{0, 1}`.
                If ``None``, the default value of ``0`` is used.

                .. versionadded:: 0.6.7
                    Support for index-wise bounds.
            upper_bound:
                Upper bound(s) for the symbol.
                Can be scalar (one bound for all variables) or an array (one bound for
                each variable).
                Non-Boolean values are rounded down to the domain `{0, 1}`.
                If ``None``, the default value of ``1`` is used.

                .. versionadded:: 0.6.7
                    Support for index-wise bounds.
            sum_subject_to:
                Constraint on the sum of the values in the array.
                Must be a sequence of tuples where each tuple has the form:
                ``(operator, bound)``

                - **operator** (``str``) - The constraint operator
                  (``"<="``, ``"=="``, or ``">="``).
                - **bound** (``float``) - The constraint bound.

                If provided, the sum of values within the array must satisfy
                the corresponding operator–bound pair.
                E.g.,

                .. code-block:: python

                    x = model.binary(10, sum_subject_to=[("<=", 5)])

                enforces

                .. math::

                    \sum_{i=0}^9 x_i \leq 5

                **Currently, at most one sum constraint may be provided.**
                If provided, ``axes_sums_subject_to`` must be ``None``.

                .. versionadded:: 0.6.13
            axes_sums_subject_to:
                Constraint on the sum of the values in each slice along a fixed
                axis in the array.
                Must be a sequence of tuples where each tuple has the form:
                ``(axis, operator(s), bound(s))``

                - **axis** (``int``) - The axis that the constraint is applied to.
                - **operator(s)** (``str`` or ``list[str]``) - The constraint
                  operator (``"<="``, ``"=="``, or ``">="``).
                  A single operator applies to all slice along the axis; an
                  array specifies one operator per slice.
                - **bound(s)** (``float | list[float]``) - The constraint bound. A
                  single value applies to all slices; an array specifies one
                  bound per slice.

                If provided, the sum of values within each slice along the
                specified axis must satisfy the corresponding operator–bound pair.
                E.g.,

                .. code-block:: python

                    x = model.binary(
                        (2, 3),
                        axes_sums_subject_to=[(1, "<=", 2)],
                    )

                enforces

                .. math::

                    \forall i, \sum_{j=0}^2 x_{i,j} \leq 2

                **Currently, at most one sum constraint may be provided.**
                If provided, ``sum_subject_to`` must be ``None``.

                .. versionadded:: 0.6.13

        Returns:
            A binary symbol as a decision variable in the model.

        Examples:
            This example adds a :math:`(20, 30)`-shaped binary variable to a
            model.

            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> x = model.binary((20, 30))
            >>> x.shape()
            (20, 30)

            This example adds a :math:`(2,)`-shaped binary symbol with a scalar
            lower bound and index-wise upper bounds to a model.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> b = model.binary(2, lower_bound=-1.1, upper_bound=[1.1, 0.9])
            >>> b.upper_bound()
            array([1., 0.])

            This example adds a :math:`(2, 3)`-shaped binary symbol with
            index-wise lower bounds and a sum constraint along axis
            :math:`1`. Let :math:`x_i` denote the sum of the values within
            slice :math:`i` along axis :math:`1`. For each state defined for
            this symbol: :math:`(x_0 \leq 0)`, :math:`(x_1 = 2)`, and
            :math:`(x_2 \geq 1)`.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> b = model.binary(
            ...     [2, 3],
            ...     lower_bound=[[0, 1, 1], [0, 1, 0]],
            ...     axes_sums_subject_to=[(1, ["<=", "==", ">="], [0, 2, 1])],
            ... )
            >>> np.all(b.sum_constraints() == [(1, ["<=", "==", ">="], [0, 2, 1])])
            True

            This example adds a :math:`(6,)`-shaped binary symbol such that
            the sum of the values within the array is equal to 2.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> b = model.binary(6, sum_subject_to=[("==", 2)])
            >>> np.all(b.sum_constraints() == [(["=="], [2])])
            True

        See Also:
            :class:`~dwave.optimization.symbols.BinaryVariable`: Generated
            symbol

            :meth:`.constant`, :meth:`.input`, :meth:`.integer`

            :meth:`.iter_decisions`
        """
        from dwave.optimization.symbols import BinaryVariable  # avoid circular import

        return BinaryVariable(
            self,
            shape,
            lower_bound,
            upper_bound,
            sum_subject_to=sum_subject_to,
            axes_sums_subject_to=axes_sums_subject_to,
        )

    @_annotate_constant_method
    def constant(self: Model, array_like: np.typing.ArrayLike) -> symbols.Constant:
        r"""Add a constant to the model.

        A constant symbol is an array of floats used in the model's formulation.

        To prevent redundancy, constants are cached. Repeated calls to
        :meth:`.constant` with the same ``array_like`` argument return the
        first :class:`~dwave.optimization.symbols.Constant` instance. You can
        clear cache by calling the
        :meth:`~dwave.optimization.model.Model.constant.clear_cache` method.

        Args:
            array_like: An |array-like|_ representing a constant. Can be a scalar
                or a NumPy array. If the :class:`numpy.dtype` of the array is
                :class:`numpy.double`, the array is not copied.

        Returns:
            A constant symbol at the root of the :term:`directed acyclic graph`
            for the model.

        Examples:
            This example creates a :math:`1 \times 4`-sized constant symbol
            with the specified values.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> time_limits = model.constant([10, 15, 5, 8.5])

        See Also:
            :class:`~dwave.optimization.symbols.Constant`: Generated symbol

            :meth:`.binary`, :meth:`.input`, :meth:`.integer`

            :meth:`.iter_symbols`

        .. versionchanged:: 0.6.4
            Beginning in version 0.6.4, constants are cached. Also known as
            `memoization <https://en.wikipedia.org/wiki/Memoization>`_.
        """
        self.__dict__["constant"] = cache = _ConstantCache(self)
        return cache(array_like)

    def disjoint_bit_sets(
        self: Model,
        primary_set_size: int,
        num_disjoint_sets: int,
    ) -> tuple[symbols.DisjointBitSets, tuple[symbols.DisjointBitSet, ...]]:
        """Add a disjoint-sets decision variable to the model.

        A disjoint-sets symbol divides a set of elements into ordered
        partitions of bit sets, with ones signifying elements in the set, where
        the placement of these ones is assigned as a solution to the problem
        being modeled.

        The elements are values of ``range(primary_set_size)``. Each of the
        ``num_disjoint_sets`` ordered partitions is a bit set (array) of length
        ``primary_set_size`` with ones at the indices of elements currently in
        the set, and zeros elsewhere. The set is disjoint in that for every
        index :math:`i` between zero and ``primary_set_size``, there is a single
        partition assigned a value of one at that position.

        Also creates from the symbol ``num_disjoint_sets`` successors that
        output the disjoint sets as arrays.

        Args:
            primary_set_size: Number of elements in the primary set that are
                partitioned into disjoint sets. Must be non-negative.
            num_disjoint_sets: Number of disjoint sets. Must be positive.

        Returns:
            A tuple where the first element is a disjoint-sets symbol at the
            root of the :term:`directed acyclic graph` for the model and the
            second is a set of ``num_disjoint_sets`` successors.

        Examples:
            This example creates a symbol of five elements that is divided into
            two sets, which could be part a
            :func:`~dwave.optimization.generators.bin_packing` problem of
            packing five items into two bins with an interest in the number of
            items packed in the first bin (three in the example solution shown
            here).

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> bins_set, bins_subsets = model.disjoint_bit_sets(5, 2)
            >>> in_bin0 = bins_subsets[0].sum()
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     bins_set.set_state(0, [[0, 1, 1, 1, 0], [1, 0, 0, 0, 1]])  # Example solution
            ...     print(in_bin0.state(0))
            3.0

            .. figure:: /_images/optimization/disjoint_bit_sets.svg
                :width: 500 px
                :name: dwave-optimization-disjoint-bit-sets-example
                :alt: Image of the model constructed in this example

                Visualization of the model as a :term:`directed acyclic graph`.
                See the :func:`~dwave.optimization.model.Model.to_networkx`
                function for information on visualizing models.

        See Also:
            :class:`~dwave.optimization.symbols.DisjointBitSets`,
            :class:`~dwave.optimization.symbols.DisjointBitSet`: Generated
            symbols

            :meth:`.disjoint_lists_symbol`, :meth:`.list`, :meth:`.set`

            :meth:`.iter_decisions`, :meth:`.iter_successors`
        """
        # avoid circular import
        from dwave.optimization.symbols import DisjointBitSet, DisjointBitSets

        main = DisjointBitSets(self, primary_set_size, num_disjoint_sets)
        sets = tuple(DisjointBitSet(main, i) for i in range(num_disjoint_sets))
        return main, sets

    def disjoint_lists(
        self: Model,
        primary_set_size: int,
        num_disjoint_lists: int,
    ) -> tuple[symbols.DisjointLists, tuple[symbols.DisjointList, ...]]:
        """Add a disjoint-lists decision variable to the model.

        .. deprecated:: 0.6.7

            The return behavior of this method will be changed in
            dwave.optimization 0.8.0. Use :meth:`.disjoint_lists_symbol`.

        A disjoint-lists symbol divides a set of the elements of
        ``range(primary_set_size)`` into ``num_disjoint_lists`` ordered
        partitions, with the division being assigned as a solution to the
        problem being modeled.

        Also creates from the symbol ``num_disjoint_lists`` successors  that
        output the disjoint lists as arrays.

        Args:
            primary_set_size: Number of elements in the primary set to
                be partitioned into disjoint lists. Must be non-negative.
            num_disjoint_lists: Number of disjoint lists. Must be positive.

        Returns:
            A tuple where the first element is the disjoint-lists symbol at the
            root of the :term:`directed acyclic graph` for the model
            and the second is a list of ``num_disjoint_lists`` successors.

        Examples:
            This example creates a symbol of 10 elements that is divided
            into 4 lists.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> destinations, routes = model.disjoint_lists(10, 4)

        See Also:
            :class:`~dwave.optimization.symbols.DisjointLists`,
            :class:`~dwave.optimization.symbols.DisjointList`: Generated
            symbols

            :meth:`.disjoint_bit_sets`, :meth:`.disjoint_lists_symbol`,
            :meth:`.list`, :meth:`.set`

            :meth:`.iter_decisions`, :meth:`.iter_successors`
        """
        warnings.warn(
            "The return behavior of Model.disjoint_lists() is deprecated "
            "since dwave.optimization 0.6.7 and will be changed to the "
            "behavior of Model.disjoint_lists_symbol() in 0.8.0. Use "
            "Model.disjoint_lists_symbol().",
            DeprecationWarning,
        )

        disjoint_lists = self.disjoint_lists_symbol(primary_set_size, num_disjoint_lists)
        return disjoint_lists, tuple(disjoint_lists)

    def disjoint_lists_symbol(
        self: Model,
        primary_set_size: int,
        num_disjoint_lists: int,
    ) -> symbols.DisjointLists:
        """Create a disjoint-lists symbol as a decision variable.

        A disjoint-lists symbol divides a set of the elements of
        ``range(primary_set_size)`` into ``num_disjoint_lists`` ordered
        partitions, where the division is assigned as a solution to the problem
        being modeled.

        Also creates from the symbol ``num_disjoint_lists`` successors  that
        output the disjoint lists as arrays.

        Args:
            primary_set_size: Number of elements in the primary set to
                be partitioned into disjoint lists. Must be non-negative.
            num_disjoint_lists: Number of disjoint lists. Must be positive.

        Returns:
            A disjoint-lists symbol at the root of the
            :term:`directed acyclic graph` for the model.

        Examples:
            This example creates a symbol of 10 elements that is divided
            into 4 lists.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> disjoint_lists = model.disjoint_lists_symbol(10, 4)
            >>> disjoint_lists.primary_set_size()
            10
            >>> disjoint_lists.num_disjoint_lists()
            4
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     disjoint_lists.set_state(0, [[0, 1, 2], [3, 5, 6], [4], [7, 8, 9]])
            ...     for i, disjoint_list in enumerate(disjoint_lists):
            ...         print(f"Element {i}: {disjoint_list.state(0)}")
            Element 0: [0. 1. 2.]
            Element 1: [3. 5. 6.]
            Element 2: [4.]
            Element 3: [7. 8. 9.]

            .. figure:: /_images/optimization/disjoint_lists_symbol.svg
                :width: 500 px
                :name: dwave-optimization-disjoint-lists-symbol-example
                :alt: Image of the model constructed in this example

                Visualization of the model as a :term:`directed acyclic graph`.
                See the :func:`~dwave.optimization.model.Model.to_networkx`
                function for information on visualizing models.

        See Also:
            :class:`~dwave.optimization.symbols.DisjointLists`,
            :class:`~dwave.optimization.symbols.DisjointList`: Generated
            symbols

            :meth:`.disjoint_bit_sets`, :meth:`.list`, :meth:`.set`

            :meth:`.iter_decisions`, :meth:`.iter_successors`
        """
        from dwave.optimization.symbols import DisjointList, DisjointLists  # avoid circular import

        disjoint_lists = DisjointLists(self, primary_set_size, num_disjoint_lists)

        # create the DisjointList symbols, which will create the successor nodes, even
        # though we won't use them directly here
        for i in range(num_disjoint_lists):
            DisjointList(disjoint_lists, i)

        return disjoint_lists

    def feasible(self: Model, index: int = 0) -> bool:
        """Check the feasibility of a state.

        Args:
            index: Index of the state to check for feasibility.

        Returns:
            Feasibility of the state.

        Examples:
            This example demonstrates checking the feasibility of a simple model with
            feasible and infeasible states.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> b = model.binary()
            >>> _ = model.add_constraint(b)
            >>> model.states.resize(2)
            >>> b.set_state(0, 1)  # Feasible
            >>> b.set_state(1, 0)  # Infeasible
            >>> with model.lock():
            ...     model.feasible(0)
            True
            >>> with model.lock():
            ...     model.feasible(1)
            False

        See Also:
            :meth:`.iter_constraints`, :meth:`.num_constraints`,
            :meth:`.objective`, :meth:`~dwave.optimization.states.States.size`
        """
        return all(sym.state(index) for sym in self.iter_constraints())

    @classmethod
    @_file_object_arg(arg_index=1, arg_name="file", mode="rb")  # convert path-like into file-like
    @typing.no_type_check  # we rely a lot on duck typing in this method
    def from_file(
        cls,
        file: str | os.PathLike[str] | typing.BinaryIO,
        *,
        check_header: bool = True,
        substitute: collections.abc.Mapping[str, collections.abc.Callable[..., type]] | None = None,
        lock: bool = False,
    ) -> typing.Self:
        """Construct a model from the given file.

        Args:
            file:
                File pointer to a readable, seekable file-like object encoding
                a model. Strings are interpreted as a file name. Files are not
                rewound to the beginning.
            check_header:
                Whether to check the header.
            substitute:
                A mapping of symbol substitutions to make when loading the file.
                The keys are strings giving the node class name to be substituted.
                The values are callables to create a different node.
                The callable should have the same signature as the substituted
                symbol's constructor.
            lock:
                Whether to return a locked model. Only locked models will include
                any saved intermediate states.

        Returns:
            A model.

        Examples:
            This example serializes a model to a
            `buffered I/O <https://docs.python.org/3/library/io.html#binary-i-o>`_
            object, then creates a new model from that object.

            >>> from dwave.optimization.generators import flow_shop_scheduling
            >>>
            >>> processing_times = [[10, 5, 7], [20, 10, 15]]
            >>> model = flow_shop_scheduling(processing_times=processing_times)
            >>> my_file = model.to_file()
            >>>
            >>> from dwave.optimization import Model
            >>> new_model = Model.from_file(my_file)

        See Also:
            :meth:`.into_file`, :meth:`.to_file`

            :meth:`~dwave.optimization.states.States.from_file` Restores states
            from a file

        .. versionchanged:: 0.6.0
            Add the ``substitute`` and ``lock`` keyword-only arguments.

        """
        from dwave.optimization import symbols
        from dwave.optimization.model import Symbol

        if substitute is None:
            substitute = dict()
        elif not isinstance(substitute, collections.abc.Mapping):
            raise TypeError("expected substitute to be a mapping of node names to classes")

        # The type annotation on the function lies, this is safe
        version, header_data = cls._from_file_header(file)

        model: Model = cls()

        with zipfile.ZipFile(file, mode="r") as zf:
            model_info = json.loads(zf.read("info.json"))

            num_nodes = model_info.get("num_nodes")
            if not isinstance(num_nodes, int) or num_nodes < 0:
                raise ValueError("expected num_nodes to be a positive integer")

            with zf.open("nodetypes.txt", "r") as fcls, zf.open("adj.adjlist", "r") as fadj:
                for lineno, (classname, adjlist) in enumerate(zip(fcls, fadj)):
                    # get the predecessors
                    node_id, *predecessor_ids = map(int, adjlist.split(b" "))
                    if node_id != lineno:  # sanity check
                        raise ValueError("unexpected adj.adjlist format")

                    predecessors = []
                    for pid in predecessor_ids:
                        if not 0 <= pid < node_id:
                            raise ValueError("unexpected predecessor id")
                        predecessors.append(model._ith_node(pid))

                    # now make the node
                    directory = f"nodes/{node_id}/"
                    classname = classname.decode("UTF-8").rstrip("\n")

                    # take advanctage of the symbols all being in the same namespace
                    # and the fact that we (currently) encode them all by name
                    node_cls = substitute.get(classname, getattr(symbols, classname, None))

                    if not issubclass(node_cls, Symbol):
                        raise TypeError("encoded model has an unsupported node type")

                    node_cls._from_zipfile(zf, directory, model, predecessors=predecessors)

            objective_buff = zf.read("objective.json")
            if objective_buff:
                objective_id = json.loads(objective_buff)
                if not isinstance(objective_id, int) or objective_id >= model.num_nodes():
                    raise ValueError("objective must be an integer and a valid node id")
                model.minimize(model._ith_node(objective_id))

            for cid in json.loads(zf.read("constraints.json")):
                model.add_constraint(model._ith_node(cid))

            if lock:
                model.lock()

            # Finally load any states from the file.
            model.states._from_zipfile(zf, version=version)

        if check_header:
            expected = model._header_data(only_decision=False)

            if not expected.items() <= header_data.items():
                raise ValueError(
                    "header data does not match the deserialized CQM. "
                    f"Expected {expected!r} to be a subset of {header_data!r}"
                )

        return model

    @staticmethod
    def _from_file_header(file: io.BytesIO) -> tuple[tuple[int, int], dict]:
        """Read/validate the header from a model file.

        Advances the stream position to the end of the header.

        Returns:
            The serialization version as a 2-tuple.

            The header data as a dict.
        """
        prefix = b"DWNL"

        read_prefix = file.read(len(prefix))
        if read_prefix != prefix:
            raise ValueError(
                "Unknown file type. Expected magic string "
                f"{prefix!r} but received {read_prefix!r} "
                "instead"
            )

        version: tuple[int, int] = tuple(file.read(2))  # ty: ignore[invalid-assignment]

        if version not in KNOWN_SERIALIZATION_VERSIONS:
            raise ValueError(
                "Unknown serialization format. Expected one of "
                f"{KNOWN_SERIALIZATION_VERSIONS} but received {version} "
                "instead. Upgrading your dwave-optimization version may help."
            )

        header_len = struct.unpack("<I", file.read(4))[0]
        header_data: dict = json.loads(file.read(header_len).decode("ascii"))

        return version, header_data

    def _header_data(
        self: Model, *, only_decision: bool, max_num_states: int | None = None
    ) -> dict[str, int]:
        """The header data associated with the model (but not the states)."""
        num_nodes = self.num_decisions() if only_decision else self.num_nodes()

        try:
            if max_num_states is None:
                num_states = self.states.size()
            elif max_num_states < 0:
                raise ValueError("max_num_states must be non-negative")
            else:
                num_states = min(self.states.size(), max_num_states)
        except AttributeError:
            num_states = 0

        decision_state_size = self.decision_state_size()
        state_size = decision_state_size if only_decision else self.state_size()

        return dict(
            decision_state_size=decision_state_size,
            num_nodes=num_nodes,
            state_size=state_size,
            num_states=num_states,
        )

    def input(
        self: Model,
        shape: tuple[int, ...] = (),
        lower_bound: float | None = -np.inf,
        upper_bound: float | None = +np.inf,
        integral: bool | None = None,
    ) -> symbols.Input:
        """Add an input symbol as a placeholder for a decision variable.

        An input symbol functions similarly to a decision variable,
        in that it takes no predecessors, but its state is always set manually
        (and not updated if the model is submitted for solution to a solver).
        Used as a placeholder for input to a model.

        The shape of the output array is fixed at initialization and cannot be
        changed.

        The provided bounds and integrality are used to validate the state when
        set manually; for example, supplied values cannot violate the lower
        bound.

        Args:
            shape: Shape of the output array, formatted as an integer or a tuple
                of integers. If None, creates a zero-dimensional (scalar) input.
            lower_bound: Lower bound on any possible output of the node.
            upper_bound: Upper bound on any possible output of the node.
            integral: Whether the output of the node should always be integral.

        Returns:
            An input symbol at the root of the :term:`directed acyclic graph`
            for the model.

        Examples:
            This example creates an integer decision symbol and an input symbol
            it uses to multiply the sums of the integer symbol's rows.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer(shape=(2, 3), lower_bound=-5, upper_bound=5)
            >>> x = model.input(shape=(2, 1), lower_bound=-2, upper_bound=2, integral=True)
            >>> y = x * i.sum(axis=1)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[1, 2, 3], [1, 1, 2]])
            ...     x.set_state(0, [[1], [-1]])
            ...     print(y.state(0))
            [[ 6.  4.]
             [-6. -4.]]

        See Also:
            :class:`~dwave.optimization.symbols.Input`: Generated symbol

            :meth:`.constant`

        .. versionadded:: 0.6.2
        """
        # avoid circular import
        from dwave.optimization.symbols import Input

        return Input(
            self, shape=shape, lower_bound=lower_bound, upper_bound=upper_bound, integral=integral
        )

    def integer(
        self: Model,
        shape: ShapeLike | None = None,
        lower_bound: np.typing.ArrayLike | None = None,
        upper_bound: np.typing.ArrayLike | None = None,
        *,
        sum_subject_to: _SumSubjectToType | None = None,
        axes_sums_subject_to: _AxesSumsSubjectToType | None = None,
    ) -> symbols.IntegerVariable:
        r"""Add an integer decision variable to the model.

        An integer symbol is an array of integer values assigned as a solution
        to the problem being modeled.

        .. tip::
            Your choice of decision variables significantly impacts the solver's
            performance.

            Where possible, prefer more-abstract variable types (e.g.,
            :meth:`.list` or :meth:`.set`) or to derive auxiliary variables
            rather than adding them as explicit decision variables.

            See :ref:`opt_model_construction_nl_guidance`.

        Args:
            shape:
                Shape of the integer array to create, formatted as an integer or
                a tuple of integers.
                If ``None``, creates a zero-dimensional (scalar) variable.
            lower_bound:
                Lower bound(s) for the symbol.
                Can be scalar (one bound for all variables) or an array (one
                bound for each variable).
                Non-integer values are rounded up.

                .. versionadded:: 0.6.7
                    Support for index-wise bounds.
            upper_bound:
                Upper bound(s) for the symbol.
                Can be scalar (one bound for all variables) or an array (one bound for
                each variable).
                Non-integer values are rounded down.

                .. versionadded:: 0.6.7
                    Support for index-wise bounds.
            sum_subject_to:
                Constraint on the sum of the values in the array.
                Must be a sequence of tuples where each tuple has the form:
                ``(operator, bound)``

                - **operator** (``str``) - The constraint operator
                  (``"<="``, ``"=="``, or ``">="``).
                - **bound** (``float``) - The constraint bound.

                If provided, the sum of values within the array must satisfy
                the corresponding operator–bound pair.
                E.g.,

                .. code-block:: python

                    y = model.integer(10, sum_subject_to=[("<=", 5)])

                enforces

                .. math::

                    \sum_{i=0}^9 y_i \leq 5

                **Currently, at most one sum constraint may be provided.**
                If provided, ``axes_sums_subject_to`` must be ``None``.

                .. versionadded:: 0.6.13
            axes_sums_subject_to:
                Constraint on the sum of the values in each slice along a fixed
                axis in the array.
                Must be a sequence of tuples where each tuple has the form:
                ``(axis, operator(s), bound(s))``

                - **axis** (``int``) - The axis that the constraint is applied to.
                - **operator(s)** (``str`` or ``list[str]``) - The constraint
                  operator (``"<="``, ``"=="``, or ``">="``).
                  A single operator applies to all slice along the axis; an
                  array specifies one operator per slice.
                - **bound(s)** (``float | list[float]``) - The constraint bound. A
                  single value applies to all slices; an array specifies one
                  bound per slice.

                If provided, the sum of values within each slice along the
                specified axis must satisfy the corresponding operator–bound pair.
                E.g.,

                .. code-block:: python

                    y = model.integer(
                        (2, 3),
                        axes_sums_subject_to=[(1, "<=", 2)],
                    )

                enforces

                .. math::

                    \forall i, \sum_{j=0}^2 y_{i,j} \leq 2

                **Currently, at most one sum constraint may be provided.**
                If provided, ``sum_subject_to`` must be ``None``.

                .. versionadded:: 0.6.13

        Returns:
            An integer symbol as a decision variable in the model.

        Examples:
            This example adds a :math:`(5,)`-shaped integer decision variable with
            scalar bounds to a model, and takes the logarithm of its elements.

            >>> from dwave.optimization.model import Model
            >>> from dwave.optimization.mathematical import log
            >>>
            >>> model = Model()
            >>> i = model.integer(5, lower_bound=1, upper_bound=10)
            >>> i.shape()
            (5,)
            >>> a = log(i)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[1, 2, 3, 1, 2]])
            ...     print(a.state(0)[0])
            0.0

            This example adds a :math:`(2,)`-shaped integer symbol with a scalar
            lower bound and index-wise upper bounds to a model.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> i = model.integer(2, lower_bound=-1.1, upper_bound=[1.1, 2.9])
            >>> np.all([-1, -1] == i.lower_bound())
            True
            >>> np.all([1, 2] == i.upper_bound())
            True

            This example adds a :math:`(2, 3)`-shaped integer symbol with general
            lower and upper bounds and a sum constraint along axis :math:`1`.
            Let :math:`x_i` denote the sum of the values within slice :math:`i`
            along axis :math:`1`. For each state defined for this symbol:
            :math:`(x_0 \leq 2)`, :math:`(x_1 \leq 4)`, and :math:`(x_2 \leq 5)`.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> i = model.integer(
            ...     [2, 3],
            ...     lower_bound=1,
            ...     upper_bound=3,
            ...     axes_sums_subject_to=[(1, "<=", [2, 4, 5])],
            ... )
            >>> np.all(i.sum_constraints() == [(1, ["<="], [2, 4, 5])])
            True

            This example adds a :math:`(6,)`-shaped integer symbol such that
            the sum of the values within the array is less than or equal
            to :math:`20`.

            >>> import numpy as np
            >>> from dwave.optimization.model import Model
            >>>
            >>> model = Model()
            >>> i = model.integer(6, sum_subject_to=[("<=", 20)])
            >>> np.all(i.sum_constraints() == [(["<="], [20])])
            True

        See Also:
            :class:`~dwave.optimization.symbols.numbers.IntegerVariable`:
            Generated symbol.

            :meth:`.binary`, :meth:`.constant`, :meth:`.input`

            :meth:`.iter_decisions`
        """
        from dwave.optimization.symbols import IntegerVariable  # avoid circular import

        return IntegerVariable(
            self,
            shape,
            lower_bound,
            upper_bound,
            sum_subject_to=sum_subject_to,
            axes_sums_subject_to=axes_sums_subject_to,
        )

    @_file_object_arg(arg_index=1, arg_name="file", mode="wb")  # convert path-like into file-like
    @_lock
    def into_file(
        self: Model,
        file: str | os.PathLike[str] | typing.BinaryIO,
        *,
        max_num_states: int = 0,
        only_decision: bool = False,
        version: tuple[int, int] | None = None,
    ) -> None:
        """Serialize the model into an existing file.

        Args:
            file:
                File pointer to an existing writeable, seekable
                file-like object encoding a model. Strings are
                interpreted as a file name.
            max_num_states:
                Maximum number of states to serialize along with the model.
                The number of states serialized is the minimum between
                :meth:`~dwave.optimization.states.States.size` and the specified
                ``max_num_states`` value.
            only_decision:
                If ``True``, only decision variables are serialized.
                If ``False``, all symbols are serialized.
            version:
                A 2-tuple indicating which serialization version to use.

        See Also:
            :meth:`.from_file`, :meth:`.to_file`

            :meth:`~dwave.optimization.states.States.into_file` Saves states to
            an existing file

        Format Specification (Version 1.0):

            This format is inspired by the `NPY format`_

            The first 4 bytes are a magic string: exactly "DWNL".

            The next 1 byte is an unsigned byte: the major version of the file
            format.

            The next 1 byte is an unsigned byte: the minor version of the file
            format.

            The next 4 bytes form a little-endian unsigned int, the length of
            the header data HEADER_LEN.

            The next HEADER_LEN bytes form the header data. This is a
            json-serialized dictionary. The dictionary contains the following
            key/values: ``decision_state_size``, ``num_nodes``, ``num_states``,
            and ``state_size``. It is terminated by a newline character and
            padded with spaces to make the entire length of the entire header
            divisible by 64.

            Following the header, the remaining data is encoded as a zip file.
            All arrays are saved using the NumPy serialization format, see
            :func:`numpy.save()`.

            The information in the header is also saved in a json-formatted
            file ``info.json``.

            The serialization version is saved in a file ``version.txt``.

            Each node is listed by type in a file ``nodetypes.txt``.

            The adjacency of the nodes is saved in an adjacency format file,
            ``adj.adjlist``. E.g., a graph with edges `a->b`, `a->c`, `b->d`
            would be saved as

            .. code-block::

                a b c
                b d
                c
                d

            The id of the object is stored in ``objective.json``, and the list
            of constraint symbols are stored by id in ``constraints.json``.

            Finally each symbol has symbol-specific storage in a directory.

            .. code-block::

                nodes/
                    <symbol id>/
                        <symbol-specific storage>
                    ...

            The states, if also saved, are saved according to
            :meth:`States.into_file()`.

        Format Specification (Version 0.1):

            Prior to version 1.0, states were saved differently.

        .. versionchanged:: 0.5.2
            Added the ``version`` keyword-only argument.
        .. versionchanged:: 0.6.0
            Added support for serialization format version 1.0.

        .. _NPY format: https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html
        """
        from dwave.optimization.symbols.reduce import Prod, Sum  # see note below

        version, model_info = self._into_file_header(
            file,  # ty: ignore[invalid-argument-type] the type annotation for this object is a lie
            version=version,
            max_num_states=max_num_states,
            only_decision=only_decision,
        )

        num_states = model_info["num_states"]

        encoder = json.JSONEncoder(separators=(",", ":"))

        # The rest of it is a zipfile
        with zipfile.ZipFile(file, mode="w") as zf:
            zf.writestr("info.json", encoder.encode(model_info))
            zf.writestr("version.txt", ".".join(map(str, version)))

            # Do three passes over the nodes

            # If we're only encoding the decision variables then we want to stop early.
            # We know that we're topologically sorted so the first num_decisions are
            # exactly the decision variables.
            stop = self.num_decisions() if only_decision else self.num_nodes()

            # On the first pass we made a nodetypes.txt file that has the node names
            with zf.open("nodetypes.txt", "w", force_zip64=True) as f:
                for node in itertools.islice(self.iter_symbols(), 0, stop):
                    # There is a backwards compatibility break here in 0.6.8 where
                    # we unified PartialReduce and Reduce. For compatibility going
                    # backwards though, we want to use the PartialReduce alias
                    if isinstance(node, Prod) and node.axes():
                        f.write(b"PartialProd\n")
                        continue
                    if isinstance(node, Sum) and node.axes():
                        f.write(b"PartialSum\n")
                        continue

                    f.write(type(node).__name__.encode("UTF-8"))
                    f.write(b"\n")

            # On the second pass we encode the adjacency
            with zf.open("adj.adjlist", "w", force_zip64=True) as f:
                # We don't actually need to make the Python symbols here, but it's convenient
                # Also, if we're only_decision then there will never be predecessors, but
                # let's reuse the code for now.
                stop = self.num_decisions() if only_decision else self.num_nodes()
                for node in itertools.islice(self.iter_symbols(), 0, stop):
                    f.write(f"{node.topological_index()}".encode())
                    for pred in node.iter_predecessors():
                        f.write(f" {pred.topological_index()}".encode())
                    f.write(b"\n")

            # On the third pass, we allow nodes to save whatever info they want
            # to in a nested node/<topological_index> directory
            for node in itertools.islice(self.iter_symbols(), 0, stop):
                directory = f"nodes/{node.topological_index()}/"
                node._into_zipfile(zf, directory)

            # If we're saving states, do a fourth pass saving the states.
            if num_states > 0:
                self.states._into_zipfile(zf, num_states=num_states, version=version)

            if self.objective is not None and self.objective.topological_index() < stop:
                zf.writestr("objective.json", encoder.encode(self.objective.topological_index()))
            else:
                zf.writestr("objective.json", b"")

            constraints = []  # todo: not yet available at the python level
            for c in self.iter_constraints():
                if c is not None and c.topological_index() < stop:
                    constraints.append(c.topological_index())
            zf.writestr("constraints.json", encoder.encode(constraints))

    def _into_file_header(
        self: Model,
        file: io.BytesIO,
        *,
        version: tuple[int, int] | None,
        max_num_states: int,
        only_decision: bool,
    ) -> tuple[tuple[int, int], dict]:
        """Write the header that precedes the zipfile part of the serialization.

        Also handles some input checking.
        """
        if version is None:
            version = DEFAULT_SERIALIZATION_VERSION
        elif version not in KNOWN_SERIALIZATION_VERSIONS:
            raise ValueError(
                "Unknown serialization format. Expected one of "
                f"{KNOWN_SERIALIZATION_VERSIONS} but received {version} "
                "instead. Upgrading your dwave-optimization version may help."
            )

        model_info = self._header_data(
            max_num_states=max_num_states,
            only_decision=only_decision,
        )

        encoder = json.JSONEncoder(separators=(",", ":"))

        # The first 4 bytes are DWNL
        file.write(b"DWNL")

        # The next 1 byte is an unsigned byte encoding the major version of the
        # file format
        # The next 1 byte is an unsigned byte encoding the minor version of the
        # file format
        file.write(bytes(version))

        # The next 4 bytes form a little-endian unsigned int, the length of
        # the header data `HEADER_LEN`.

        # The next `HEADER_LEN` bytes form the header data. This will be `data`
        # json-serialized and encoded with 'ascii'.
        header_data = encoder.encode(model_info).encode("ascii")

        # Now pad to make the entire header divisible by 64
        padding = b" " * (64 - (len(header_data) + 4 + 2 + 4) % 64)

        file.write(struct.pack("<I", len(header_data) + len(padding)))  # header length
        file.write(header_data)
        file.write(padding)

        return version, model_info

    @abc.abstractmethod
    def is_locked(self) -> bool: ...

    def list(
        self: Model,
        n: int,
        min_size: int | None = None,
        max_size: int | None = None,
    ) -> symbols.ListVariable:
        """Add a list decision variable to the model.

        A list symbol is a list containing a permutation of the values in
        :math:`[0, n-1]`, where the permutation is assigned as a solution to the
        problem being modeled.

        Args:
            n: Range of values in the permutations list (zero to :math:`n - 1`).
            min_size: Minimum list size. Defaults to ``max_size``.
            max_size: Maximum list size. Defaults to ``n``.

        Returns:
            A list symbol at the root of the :term:`directed acyclic graph`
            for the model.

        Examples:
            This example creates a list symbol of 200 elements.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> routes = model.list(200)

            This example creates a list symbol with at least 2 elements and at
            most 4 elements with values between 0 to 99. It sets two states of
            the decision variable with different lengths.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> routes = model.list(99, min_size=2, max_size=4)
            >>> with model.lock():
            ...     model.states.resize(2)
            ...     routes.set_state(0, [10, 2, 44])
            ...     routes.set_state(1, [67, 1])

        See Also:
            :class:`~dwave.optimization.symbols.ListVariable`: Generated
            symbol

            :meth:`.disjoint_bit_sets`, :meth:`.disjoint_lists_symbol`,
            :meth:`.set`

            :meth:`.iter_decisions`

        .. versionchanged:: 0.6.12
            Beginning in version 0.6.12, sub-lists are supported.
        """
        from dwave.optimization.symbols import ListVariable  # avoid circular import

        if max_size is None:
            max_size = n

        if min_size is None:
            min_size = max_size

        return ListVariable(self, n, min_size, max_size)

    @abc.abstractmethod
    def minimize(self, value: ArraySymbol): ...

    @property
    @abc.abstractmethod
    def objective(self) -> ArraySymbol | None: ...

    @objective.setter
    @abc.abstractmethod
    def objective(self, value: ArraySymbol): ...

    @property
    def objective_symbol(self) -> ArraySymbol:
        """Objective to be minimized, as an :class:`~dwave.optimization.model.ArraySymbol`.

        Unlike :attr:`.objective` which may be :obj:`None`, this property will
        always be an :class:`~dwave.optimization.model.ArraySymbol`.

        If no objective has been set, a new :class:`~dwave.optimization.symbols.Constant`
        is added and returned.

        Raises:
            ValueError: If no objective has been set and the model is locked (:meth:`.is_locked`).

        See Also:
            :attr:`.objective`: May be :obj:`None`, but never adds a symbol to the model.
        """
        if (obj := self.objective) is not None:
            return obj

        if self.is_locked():
            raise ValueError("no objective set and cannot add a symbol to a locked model")

        return self.constant(0)

    @objective_symbol.setter
    def objective_symbol(self, value: ArraySymbol):
        self.minimize(value)

    # dev note: the typing is underspecified, but it would be quite complex to fully
    # specify the linear/quadratic so let's leave it alone for now.
    def quadratic_model(self, x: ArraySymbol, quadratic, linear=None) -> symbols.QuadraticModel:
        """Add a quadratic model to the model.

        Creates a :term:`quadratic model` from a predecessor
        :class:`~dwave.optimization.model.ArraySymbol` and a quadratic model,
        such as a :term:`QUBO`.

        Args:
            x: Predecessor array symbol.

            quadratic: Quadratic values for the quadratic model. Can also
                include linear values as self loops (e.g., ``(3, 3): 2.5``).

            linear: Linear values for the quadratic model.

        Returns:
            A successor symbol that outputs the values of a quadratic model on
            its predecessor symbol's state.

        Examples:
            This example creates a :term:`binary quadratic model` (BQM).

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> x = model.binary(3)
            >>> Q = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 1, (1, 2): 3, (2, 2): 2}
            >>> qm = model.quadratic_model(x, Q)

            This example creates a quadratic example and prints a state.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer(3, lower_bound=-5, upper_bound=10)
            >>> quad = {(0, 1): 1, (0, 2): 2, (1, 2): 3}
            >>> lin = {0: 0.5, 1: 1.2, 2: 2.0}
            >>> qm = model.quadratic_model(i, quadratic=quad, linear=lin)
            >>>
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [1, 3, 0])
            ...     print(qm.state(0).round())
            7.0

        See Also:
            :class:`~dwave.optimization.symbols.QuadraticModel`: Generated
            symbol
        """
        from dwave.optimization.symbols import QuadraticModel

        return QuadraticModel(x, quadratic, linear)

    def set(
        self: Model,
        n: int,
        min_size: int = 0,
        max_size: int | None = None,
    ) -> symbols.SetVariable:
        """Add a set decision variable to the model.

        A set symbol is an unordered collection of values in :math:`[0, n-1]`,
        with the values assigned as a solution to the problem being modeled.

        Args:
            n: Range of values (zero to :math:`n-1)` for the set.
            min_size: Minimum set size. Defaults to ``0``.
            max_size: Maximum set size. Defaults to ``n``.

        Returns:
            A set symbol  at the root of the :term:`directed acyclic graph`
            for the model.

        Examples:
            This example creates a set symbol of up to four elements with values
            between 0 to 99, and sets a set of three elements as a state of the
            decision variable.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> destinations = model.set(100, max_size=4)
            >>>
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     destinations.set_state(0, [0, 22, 58])

        See Also:
            :class:`~dwave.optimization.symbols.SetVariable`: Generated
            symbol

            :meth:`.disjoint_bit_sets`, :meth:`.disjoint_lists_symbol`,
            :meth:`.list`

            :meth:`.iter_decisions`
        """
        from dwave.optimization.symbols import SetVariable  # avoid circular import

        return SetVariable(self, n, min_size, n if max_size is None else max_size)

    def to_file(self: Model, **kwargs) -> typing.BinaryIO:
        """Serialize the model to a new file-like object.

        Examples:
            This example serializes a model to a
            `buffered I/O <https://docs.python.org/3/library/io.html#binary-i-o>`_
            object.

            >>> from dwave.optimization.generators import flow_shop_scheduling
            >>>
            >>> processing_times = [[10, 5, 7], [20, 10, 15]]
            >>> model = flow_shop_scheduling(processing_times=processing_times)
            >>>
            >>> my_file = model.to_file()

            The temporary file created above can be saved to disk, for example,
            using Python's :mod:`shutil` module.

            .. testcode::
                :skipif: True

                import shutil

                my_file.seek(0)  # Move cursor to start
                with open("my_file.bin", "wb") as f:
                    shutil.copyfileobj(my_file, f)

        See Also:
            :meth:`.into_file`, :meth:`.from_file`

            :meth:`~dwave.optimization.states.States.to_file` Saves states to a
            file
        """
        file = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115

        # into_file can raise an exception, in which case we close off the
        # tempfile before returning
        try:
            self.into_file(file, **kwargs)
        except Exception:
            file.close()
            raise

        file.seek(0)
        return file

    # NetworkX might not be installed so we just say we return an object
    @typing.no_type_check  # NetworkX doesn't have typing as of networkx==3.7
    def to_networkx(self) -> object:
        """Convert the model to a NetworkX graph.

        Returns:
            A :obj:`NetworkX <networkx:networkx.MultiDiGraph>` graph.

        Examples:
            This example converts a model to a graph.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> one = model.constant(1)
            >>> two = model.constant(2)
            >>> i = model.integer()
            >>> model.minimize(two * i - one)
            >>> G = model.to_networkx()  # doctest: +SKIP

            One advantage of converting to NetworkX is the wide availability
            of drawing tools. See NetworkX's
            `drawing <https://networkx.org/documentation/stable/reference/drawing.html>`_
            documentation.

            This example uses `DAGVIZ <https://wimyedema.github.io/dagviz/>`_ to
            draw the NetworkX graph created in the example above.

            >>> import dagviz  # doctest: +SKIP
            >>> r = dagviz.render_svg(G)  # doctest: +SKIP
            >>> with open("model.svg", "w") as f:  # doctest: +SKIP
            ...     f.write(r)

            This creates the following image:

            .. figure:: /_images/optimization/to_networkx_example.svg
               :width: 500 px
               :name: dwave-optimization-to-networkx-example
               :alt: Image of NetworkX Directed Graph

        """
        import networkx

        G = networkx.MultiDiGraph()

        # Add the symbols, in order if we happen to be topologically sorted
        G.add_nodes_from(repr(symbol) for symbol in self.iter_symbols())

        # Sanity check. If several nodes map to the same symbol repr we'll see
        # too few nodes in the graph
        if len(G) != self.num_symbols():
            raise RuntimeError("symbol repr() is not unique to the underlying node")

        # Now add the edges
        for symbol in self.iter_symbols():
            for successor in symbol.iter_successors():
                G.add_edge(repr(symbol), repr(successor))

        # Sanity check again. If the repr of symbols isn't unique to the underlying
        # node then we'll see too many nodes in the graph here
        if len(G) != self.num_symbols():
            raise RuntimeError("symbol repr() is not unique to the underlying node")

        # Add the objective if it's present. We call it "minimize" to be
        # consistent with the minimize() function
        if self.objective is not None:
            G.add_edge(repr(self.objective), "minimize")

        # Likewise if we have constraints, add a special node for them
        for symbol in self.iter_constraints():
            G.add_edge(repr(symbol), "constraint(s)")

        return G


@dataclasses.dataclass(frozen=True)
class ArraySizeInfo:
    """Information about the size of an :class:`ArraySymbol`."""

    multiplier: fractions.Fraction
    symbol: Symbol
    offset: fractions.Fraction
    min: None | float = None
    max: None | float = None


@dataclasses.dataclass(frozen=True)
class ArrayInfo:
    """Information about an :class:`ArraySymbol`."""

    min: float
    max: float
    integral: bool
    size: int | ArraySizeInfo
    c_contiguous: bool


# We don't inherit from abc.ABC because Cython ends up ignoring it anyway.
# We *do* still mark the methods and then we can check them in the tests.
class _SymbolMixin:
    __slots__ = ()

    def __repr__(self) -> str:
        """Return a representation of the symbol.

        The representation refers to the identity of the underlying node, rather than
        the identity of the Python symbol.
        """
        cls = type(self)
        return f"<{cls.__module__}.{cls.__qualname__} at {self.id():#x}>"

    @classmethod
    def _from_zipfile(
        cls,
        zf: zipfile.ZipFile,
        directory: str,
        model: Model,
        predecessors: collections.abc.Iterable[Symbol],
    ):
        """Construct a symbol from a compressed file.

        Args:
            zf:
                File pointer to a compressed file encoding
                a symbol. Strings are interpreted as a file name.
            directory:
                Directory where the file is located.
            model:
                The relevant :class:`~dwave.optimization.model.Model`.
            predecessors:
                Not currently supported.

        Returns:
            A symbol.

        See Also:
            :meth:`._into_zipfile`
        """
        # Many symbols are constructed using this pattern, so we do it as default.
        return cls(*predecessors)

    @abc.abstractmethod
    def id(self) -> int: ...

    def _into_zipfile(self, zf: zipfile.ZipFile, directory: str):
        """Store symbol-specific information to a compressed file.

        Args:
            zf:
                File pointer to a compressed file to store the
                symbol. Strings are interpreted as a file name.
            directory:
                Directory where the file is located.

        See Also:
            :meth:`._from_zipfile`
        """
        # By default we don't save anything beyond what is saved by the model

    def _states_from_zipfile(
        self, zf: zipfile.ZipFile, *, num_states: int, version: tuple[int, int]
    ) -> typing.NoReturn:
        # unlike node serialization, by default we raise an error because if
        # this is being called, it must have a state
        raise NotImplementedError(
            f"{type(self).__name__} has not implemented state deserialization"
        )

    def _states_into_zipfile(
        self, zf, *, num_states: int, version: tuple[int, int]
    ) -> typing.NoReturn:
        # unlike node serialization, by default we raise an error because if
        # this is being called, it must have a state
        raise NotImplementedError(f"{type(self).__name__} has not implemented state serialization")

    def state_size(self) -> int:
        """Return an estimated size, in bytes, of a symbol's state.

        The number of bytes returned by this method is only an estimate. Some
        symbols hold additional information that is not accounted for.

        For most symbols, which are arrays, this method is
        subclassed by the :class:`~dwave.optimization.model.ArraySymbol`
        class's :meth:`~dwave.optimization.model.ArraySymbol.state_size`
        method.

        Returns:
            int: Estimated size in bytes.

        See Also:
            :meth:`ArraySymbol.state_size()` An estimate of the size of an array
            symbol's state.

            :meth:`Model.state_size()` An estimate of the size of a model's
            state.
        """
        return 0


class _ArraySymbolMixin(_SymbolMixin):
    __slots__ = ()

    # Opt ArraySymbol out of default interoperability with NumPy ufuncs. We then
    # add explicit support with our various __<op>__() and __r<op>__ methods.
    # This prevents NumPy from interpreting our ArraySymbols as object arrays.
    __array_ufunc__ = None

    # Likewise, we want to opt out of default interoperability with NumPy
    # functions.
    # See https://numpy.org/neps/nep-0018-array-function-protocol.html#nep18
    def __array_function__(self, *_, **__) -> types.NotImplementedType:
        return NotImplemented

    def __abs__(self: ArraySymbol) -> symbols.Absolute:
        # Dev note: we could check whether self is non-negative and return self
        # in that case.
        from dwave.optimization.symbols import Absolute  # avoid circular import

        return Absolute(self)

    @_TypeError_to_NotImplemented
    def __add__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.Add:
        from dwave.optimization.mathematical import add  # avoid circular import

        return add(self, rhs)  # ty: ignore[invalid-explicit-return] we know it's never NaryAdd

    @_TypeError_to_NotImplemented
    def __iadd__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.NaryAdd:
        # If the user is doing +=, we make the assumption that they will want to
        # do it again, so we use NaryAdd
        # Like NumPy, we only support this if the rhs can be broadcast to our
        # shape.
        from dwave.optimization.mathematical import as_array_symbols, broadcast_to
        from dwave.optimization.symbols import NaryAdd

        rhs = broadcast_to(
            *as_array_symbols(rhs, model=self.model),
            self.shape(),
        )
        return NaryAdd(self, rhs)

    @_TypeError_to_NotImplemented
    def __radd__(self: ArraySymbol, lhs: ArraySymbolLike) -> symbols.Add:
        from dwave.optimization.mathematical import add  # avoid circular import

        return add(lhs, self)  # ty: ignore[invalid-explicit-return] we know it's never NaryAdd

    def __bool__(self) -> typing.NoReturn:
        # Follow NumPy as disallow conversion to boolean
        raise ValueError("the truth value of an array symbol is ambiguous")

    @_TypeError_to_NotImplemented
    def __eq__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.Equal:
        from dwave.optimization.mathematical import equal  # avoid circular import

        return equal(self, rhs)

    @_TypeError_to_NotImplemented
    def __ge__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.LessEqual:
        from dwave.optimization.mathematical import less_equal  # avoid circular import

        return less_equal(rhs, self)

    def __getitem__(
        self: ArraySymbol,
        index: int
        | slice
        | types.EllipsisType
        | ArraySymbol
        | None
        | tuple[int | slice | types.EllipsisType | ArraySymbol | None, ...],
    ) -> symbols.AdvancedIndexing | symbols.BasicIndexing:
        if not isinstance(index, tuple):
            return self[(index,)]

        import dwave.optimization.symbols  # avoid circular import

        newaxes, basic, advanced = _split_indices(self.shape(), index)

        out = self

        if newaxes:
            raise NotImplementedError

        if not all(isinstance(index, slice) and index == slice(None) for index in basic):
            out = dwave.optimization.symbols.BasicIndexing(out, *basic)

        if not all(isinstance(index, slice) and index == slice(None) for index in advanced):
            # Do the type promotion to ArraySymbol
            try:
                adv = [
                    index
                    if isinstance(index, slice)
                    else dwave.optimization.mathematical.as_array_symbols(index, model=self.model)[
                        0
                    ]
                    for index in advanced
                ]
            except ValueError as err:
                raise IndexError(err)

            out = dwave.optimization.symbols.AdvancedIndexing(out, *adv)

        return out  # ty: ignore[invalid-explicit-return] it will be some sort of indexer

    def __iter__(self: ArraySymbol) -> collections.abc.Iterator[ArraySymbol]:
        if self.ndim() <= 0:
            # NumPy's error is TypeError("iteration over a 0-d array"), so match
            # that.
            raise TypeError("iteration over a 0-d array symbol")

        if self.shape()[0] < 0:
            # NumPy doesn't have a notion of dynamic size, but let's keep our
            # error message consistent
            raise TypeError("iteration over a dynamically sized array symbol")

        yield from (self[i] for i in range(self.shape()[0]))

    @_TypeError_to_NotImplemented
    def __le__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.LessEqual:
        from dwave.optimization.mathematical import less_equal  # avoid circular import

        return less_equal(self, rhs)

    @_TypeError_to_NotImplemented
    def __matmul__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.MatrixMultiply:
        from dwave.optimization.mathematical import matmul  # avoid circular import

        return matmul(self, rhs)

    @_TypeError_to_NotImplemented
    def __rmatmul__(self: ArraySymbol, lhs: ArraySymbolLike) -> symbols.MatrixMultiply:
        from dwave.optimization.mathematical import matmul  # avoid circular import

        return matmul(lhs, self)

    @_TypeError_to_NotImplemented
    def __mod__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.Modulus:
        from dwave.optimization.mathematical import mod  # avoid circular import

        return mod(self, rhs)

    @_TypeError_to_NotImplemented
    def __rmod__(self: ArraySymbol, lhs: ArraySymbolLike) -> symbols.Modulus:
        from dwave.optimization.mathematical import mod  # avoid circular import

        return mod(lhs, self)

    @_TypeError_to_NotImplemented
    def __mul__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.Multiply:
        from dwave.optimization.mathematical import multiply  # avoid circular import

        return multiply(self, rhs)  # ty: ignore[invalid-explicit-return] never NaryMultiply

    @_TypeError_to_NotImplemented
    def __rmul__(self: ArraySymbol, lhs: ArraySymbolLike) -> symbols.Multiply:
        from dwave.optimization.mathematical import multiply  # avoid circular import

        return multiply(lhs, self)  # ty: ignore[invalid-explicit-return] never NaryMultiply

    @_TypeError_to_NotImplemented
    def __imul__(self: ArraySymbol, rhs: ArraySymbolLike) -> symbols.NaryMultiply:
        # If the user is doing *=, we make the assumption that they will want to
        # do it again, so we use NaryMultiply
        # Like NumPy, we only support this if the rhs can be broadcast to our
        # shape.
        from dwave.optimization.mathematical import as_array_symbols, broadcast_to
        from dwave.optimization.symbols import NaryMultiply

        rhs = broadcast_to(
            *as_array_symbols(rhs, model=self.model),
            self.shape(),
        )
        return NaryMultiply(self, rhs)

    def __neg__(self: ArraySymbol) -> symbols.Negative:
        from dwave.optimization.symbols import Negative  # avoid circular import

        return Negative(self)

    def __pow__(
        self, rhs: int
    ) -> symbols.Constant | typing.Self | symbols.Square | symbols.NaryMultiply:
        if not isinstance(rhs, numbers.Integral):
            return NotImplemented

        try:
            exponent = int(rhs)
        except TypeError:
            return NotImplemented

        if exponent < 0:
            raise ValueError("only non-negative exponents are supported")
        elif exponent == 0:
            return self.model.constant(1)
        elif exponent == 1:
            return self
        elif exponent == 2:
            from dwave.optimization.symbols import Square  # avoid circular import

            return Square(self)  # ty: ignore[invalid-argument-type]
        else:
            from dwave.optimization.mathematical import multiply

            return multiply(*([self] * exponent))  # ty: ignore[invalid-explicit-return] not Nary

    @_TypeError_to_NotImplemented
    def __sub__(self, rhs: ArraySymbolLike) -> symbols.Subtract:
        from dwave.optimization.mathematical import subtract  # avoid circular import

        return subtract(self, rhs)

    @_TypeError_to_NotImplemented
    def __rsub__(self, lhs: ArraySymbolLike) -> symbols.Subtract:
        from dwave.optimization.mathematical import subtract  # avoid circular import

        return subtract(lhs, self)

    @_TypeError_to_NotImplemented
    def __truediv__(self, rhs: ArraySymbolLike) -> symbols.Divide:
        from dwave.optimization.mathematical import divide  # avoid circular import

        return divide(self, rhs)

    @_TypeError_to_NotImplemented
    def __rtruediv__(self, lhs: ArraySymbolLike) -> symbols.Divide:
        from dwave.optimization.mathematical import divide  # avoid circular import

        return divide(lhs, self)

    def all(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ) -> symbols.All:
        r"""Create a symbol that tests whether all array elements evaluate to True.

        Args:
            axis:
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.6.8

            initial:
                This argument is ignored.

                .. versionadded:: 0.6.8

        Returns:
            :class:`~dwave.optimization.symbols.All`: A successor symbol that
            returns True if all elements of the predecessor symbol are True.

        Examples:
            This example tests the columns of a :math:`2 \times 3` array.

            >>> from dwave.optimization import Model
            >>> model = Model()
            >>> x = model.binary((2, 3))
            >>> all_x = x.all(axis=0)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     x.set_state(0, [[True, False, True], [True, True, False]])
            ...     print(all_x.state())
            [1. 0. 0.]

        See Also:
            *   :class:`~dwave.optimization.symbols.All`: Generated symbol
            *   :meth:`.any`
            *   :func:`~numpy.all`: :doc:`NumPy <numpy:index>` function

        """
        from dwave.optimization.symbols import All  # avoid circular import

        return All(self, axis=axis, initial=_NoValue)

    def any(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ):
        r"""Create a symbol that tests whether any array element evaluates to True.

        Args:
            axis:
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.6.8

            initial:
                This argument is ignored.

                .. versionadded:: 0.6.8

        Returns:
            :class:`~dwave.optimization.symbols.Any`: A successor symbol that
            returns True when any element of the predecessor symbol is True.

        .. versionadded:: 0.4.1

        Examples:
            This example tests the rows of a :math:`2 \times 3` array.

            >>> from dwave.optimization import Model
            >>> model = Model()
            >>> x = model.binary((2, 3))
            >>> any_x = x.any(axis=1)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     x.set_state(0, [[False, False, False], [True, False, False]])
            ...     print(any_x.state())
            [0. 1.]

        See Also:
            *   :class:`~dwave.optimization.symbols.Any`: Generated symbol
            *   :meth:`.all`
            *   :func:`~numpy.any`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Any  # avoid circular import

        return Any(self, axis=axis, initial=_NoValue)

    def copy(self: ArraySymbol) -> symbols.Copy:
        """Create a duplicating symbol.

        Returns:
            :class:`~dwave.optimization.symbols.Copy`: A successor symbol that
            maintains an identical copy of the values of the predecessor symbol,
            using contiguous memory for performance.

        .. versionadded:: 0.5.1

        Examples:
            >>> from dwave.optimization import Model
            >>> model = Model()
            >>> x = model.binary((2, 2))
            >>> y = x.copy()
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     x.set_state(0, [[False, False], [True, False]])
            ...     print((y.state() == x.state()).all())
            True

        See Also:
            *   :class:`~dwave.optimization.symbols.Copy`: Generated symbol
            *   :func:`~numpy.copy`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Copy  # avoid circular import

        return Copy(self)

    def flatten(self) -> typing.Self | symbols.Reshape:
        """Create a symbol with the array reshaped to one dimension.

        Returns:
            :class:`~dwave.optimization.symbols.Reshape`: A successor symbol
            that is equivalent to ``symbol.reshape(-1)``, with the predecessor
            symbol's array collapsed into one dimension.

        .. versionadded:: 0.5.1

        Examples:
            >>> from dwave.optimization import Model
            >>> model = Model()
            >>> x = model.binary((2, 2))
            >>> y = x.flatten()
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     x.set_state(0, [[False, False], [True, False]])
            ...     print(x.state()[1, 0] == y.state()[2] == True)
            True

        See Also:
            *   :class:`~dwave.optimization.symbols.Reshape`: generated symbol
            *   :func:`~dwave.optimization.model.ArraySymbol.reshape`
            *   :meth:`~numpy.ndarray.flatten`: :doc:`NumPy <numpy:index>`
                method
        """
        return self.reshape(-1)

    @abc.abstractmethod
    def info(self) -> ArrayInfo: ...

    def max(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ) -> symbols.Max:
        r"""Create a symbol that returns the maximum value of the array.

        Args:
            axis (int or tuple[int, ...], optional, default=None):
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.6.8

            initial (float or None, optional):
                Starting value for the reduction. If unspecified, the first
                element of the reduction is used.

                .. versionadded:: 0.6.4

        Returns:
            :class:`~dwave.optimization.symbols.Max`: A successor symbol that
            returns the maximum value among elements of the predecessor symbol.

        Examples:
            This example creates a symbol that returns the maximum values in
            columns of a :math:`2 \times 3` array, with the ``initial``
            argument set to zero to prevent the return of negative values.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer((2, 3), lower_bound=-10, upper_bound=10)
            >>> i_max = i.max(axis=0, initial=0)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[2, -4, 5], [8, -2, 7]])
            ...     print(i_max.state())
            [8. 0. 7.]

        See Also:
            *   :class:`~dwave.optimization.symbols.Max`: Generated symbol
            *   :func:`~dwave.optimization.model.ArraySymbol.min`
            *   :func:`~numpy.max`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Max  # avoid circular import

        return Max(self, axis=axis, initial=initial)

    def min(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ) -> symbols.Min:
        r"""Create a symbol that returns the minimum value of the array.

        Args:
            axis (int or tuple[int, ...], optional, default=None):
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.6.8

            initial (float or None, optional):
                Starting value for the reduction. If unspecified, the first
                element of the reduction is used.

                .. versionadded:: 0.6.4

        Returns:
            :class:`~dwave.optimization.symbols.Min`: A successor symbol that
            returns the minimum value among elements of the predecessor symbol.

        Examples:
            This example creates a symbol that returns the minimum values in
            rows of a :math:`3 \times 2` array, with the ``initial``
            argument set to zero to prevent the return of positive values.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer((3, 2), lower_bound=-10, upper_bound=10)
            >>> i_min = i.min(axis=1, initial=0)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[2, -4], [5, 8], [-2, -7]])
            ...     print(i_min.state())
            [-4.  0. -7.]

        See Also:
            *   :class:`~dwave.optimization.symbols.Min`: Generated symbol
            *   :func:`~dwave.optimization.model.ArraySymbol.max`
            *   :func:`~numpy.min`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Min  # avoid circular import

        return Min(self, axis=axis, initial=initial)

    @property
    @abc.abstractmethod
    def model(self) -> Model: ...

    @abc.abstractmethod
    def ndim(self) -> int: ...

    def prod(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ) -> symbols.Prod:
        r"""Create a symbol that returns the product of the array elements.

        Args:
            axis (int or tuple[int, ...], optional, default=None):
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.5.1

            initial (float or None, optional):
                Starting value for the reduction. If unspecified, the first
                element of the reduction is used.

                .. versionadded:: 0.6.4

        Returns:
            :class:`~dwave.optimization.symbols.Prod`: A successor symbol that
            returns the product of the elements of the predecessor symbol.

        Examples:
            This example creates a symbol that returns the product of values in
            columns of a :math:`2 \times 3` array, with the ``initial``
            argument set to two to double the returned values.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer((2, 3), lower_bound=-10, upper_bound=10)
            >>> prod_i = i.prod(axis=0, initial=2)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[2, -4, 5], [8, -2, 7]])
            ...     print(prod_i.state())
            [32. 16. 70.]

        See Also:
            *   :class:`~dwave.optimization.symbols.Prod`: Generated symbol
            *   :func:`~numpy.prod`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Prod

        return Prod(self, axis=axis, initial=initial)

    def reshape(self, *shape: ShapeLike) -> typing.Self | symbols.Reshape:
        r"""Create a symbol with the array reshaped.

        Args:
            shape (int or tuple[int, ...]):
                Shape of the created symbol, specified as an integer argument
                per dimension or a single argument formatted as a tuple or list;
                e.g., :code:`a.reshape((1, 2))` is equivalent to
                :code:`a.reshape(1, 2)`.
                One dimension can be :math:`-1`, in which case its size is
                inferred from the other dimensions.
                For dynamically sized array symbols, the first dimension must
                be specified as :math:`-1` and the remaining dimensions must be
                even divisions or multiplications of the dimensions of the
                predecessor array symbol, as shown in the examples below.

        Returns:
            :class:`~dwave.optimization.symbols.Reshape` or ``self``: A
            successor symbol that reshapes the predecessor symbol without
            changing its values, except when the provided shape exactly matches
            the shape of the symbol, in which case the predecessor symbol is
            returned.

        Examples:
            This example reshapes a 1D vector into a :math:`1 \times 3` matrix.

            >>> from dwave.optimization import Model
            >>> model = Model()
            >>> j = model.integer(3, lower_bound=-10, upper_bound=10)
            >>> j.shape()
            (3,)
            >>> k = j.reshape((1, 3))
            >>> k.shape()
            (1, 3)

            This example reshapes a dynamic 2D array symbol.

            >>> import numpy as np
            >>>
            >>> model = Model()
            >>> a = model.constant(np.ones((10, 4)))[model.set(10), :]
            >>> a.shape()
            (-1, 4)
            >>> b = a.reshape(-1, 2, 2)  # OK because 2*2 = 4
            >>> b.shape()
            (-1, 2, 2)
            >>> c = a.reshape(-1, 4, 1, 1)  # OK because 4*1*1 = 4
            >>> c.shape()
            (-1, 4, 1, 1)
            >>> d = a.reshape(-1, 2)  # OK because 2 evenly divides 4
            >>> d.shape()
            (-1, 2)
            >>> a.reshape(
            ...     -1, 8
            ... )  # Fails because 8 does not evenly divide 4 # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ValueError: cannot reshape array of shape (-1, 4) into shape (-1, 8)

        .. versionadded:: 0.5.1
        .. versionadded:: 0.6.5
            Add support for reshaping dynamic array symbols.

        See Also:
            *   :class:`~dwave.optimization.symbols.Reshape`: Generated symbol
            *   :func:`~dwave.optimization.mathematical.resize`,
                :func:`~dwave.optimization.model.ArraySymbol.flatten`
            *   :func:`~numpy.reshape`: :doc:`NumPy <numpy:index>` function

        """
        from dwave.optimization.symbols import Reshape  # avoid circular import

        # Handle .reshape(0, 1) vs .reshape((0, 1))
        if len(shape) <= 1:
            shape = shape[0]  # ty: ignore[invalid-assignment]

        # If the given shape exactly matches self.shape() then we don't need
        # any sort of reshape. This doesn't handle the case where we're inferring
        # -1s, but I think that's enough of an edge case that it's not worth
        # duplicating the logic here.
        if isinstance(shape, int):
            shape = (shape,)
        if shape == self.shape():
            return self

        if not self.info().c_contiguous:
            return Reshape(self.copy(), shape)  # ty: ignore[invalid-argument-type]

        return Reshape(self, shape)  # ty: ignore[invalid-argument-type]

    def resize(
        self: ArraySymbol,
        shape: ShapeLike,
        fill_value: float | None = None,
    ) -> symbols.Resize:
        """Create a symbol with the specified shape.

        Args:
            shape (tuple[int, ...]): Shape of the successor array. Dimension
                values must be non-negative.
            fill_value (int, optional, default=None): Value to use if the
                successor array is larger than the predecessor array. Defaults
                to 0.

        Returns:
            :class:`~dwave.optimization.symbols.Resize`: A successor symbol with
            the specified shape.

        Examples:
            >>> from dwave.optimization import Model
            >>>
            >>> model = Model()
            >>> s = model.set(10)  # subsets of range(10)
            >>> s_2x2 = s.resize((2, 2), fill_value=-1)
            >>>
            >>> model.states.resize(1)
            >>> with model.lock():
            ...     s.set_state(0, [0, 1, 2])
            ...     print(s_2x2.state(0))
            [[ 0.  1.]
             [ 2. -1.]]

        See Also:
            *   :class:`~dwave.optimization.symbols.Resize`: Generated
                symbol
            *   :func:`~dwave.optimization.model.ArraySymbol.reshape`
            *   :func:`~numpy.resize`: :doc:`NumPy <numpy:index>` function

        .. versionadded:: 0.6.4
        """
        from dwave.optimization.mathematical import resize  # avoid circular import

        return resize(self, shape, fill_value)

    @abc.abstractmethod
    def shape(self) -> tuple[int, ...]: ...

    @typing.no_type_check
    def _states_from_zipfile(
        self, zf: zipfile.ZipFile, *, num_states: int, version: tuple[int, int]
    ):
        directory = f"nodes/{self.topological_index()}/"

        # Test whether we saved all of the state together. We can detect it
        # based on the existance of an arrays.npy file.
        try:
            states_info = zf.getinfo(f"{directory}states.npy")
        except KeyError:
            states_info = None

        if states_info is None:
            for i in range(num_states):
                try:
                    state_info = zf.getinfo(f"{directory}states/{i}/array.npy")
                except KeyError:
                    # states can be missing, in which case just skip this
                    # index
                    continue

                with zf.open(state_info, mode="r") as f:
                    state = np.load(f, allow_pickle=False)

                self.set_state(i, state)
        else:
            with zf.open(states_info, mode="r") as f:
                states = np.load(f, allow_pickle=False)

            # iterate over axis 0, each "row" is then its own state
            for i, state in enumerate(states):
                self.set_state(i, state)

    @typing.no_type_check
    def _states_into_zipfile(
        self, zf: zipfile.ZipFile, *, num_states: int, version: tuple[int, int]
    ):
        states = [self.state(i) if self.has_state(i) else None for i in range(num_states)]

        # If we have any missing states, or if the states don't all have the
        # same shape then we save each state in a separate directory.
        # Also, before serialization version 1.0 we always saved in a ragged format.
        save_ragged = (
            not states  # implicit to other conditions, but no harm being explicit
            or version < (1, 0)
            or any(state is None for state in states)
            or len(set(state.shape for state in states)) != 1
        )

        directory = f"nodes/{self.topological_index()}/"

        if save_ragged:
            # each state gets its own sub-directory
            for i, state in enumerate(states):
                if state is None:
                    continue
                with zf.open(f"{directory}states/{i}/array.npy", mode="w", force_zip64=True) as f:
                    np.save(f, state, allow_pickle=False)

        else:
            # the states are all saved in one file
            states = np.asarray(states)  # stacks them along axis 0
            with zf.open(f"{directory}states.npy", mode="w", force_zip64=True) as f:
                np.save(f, states, allow_pickle=False)

    def sum(
        self: ArraySymbol,
        *,
        axis: int | tuple[int, ...] | None = None,
        initial: _NoValueType | float | None = _NoValue,
    ) -> symbols.Sum:
        r"""Create a symbol that returns the sum of the array elements.

        Args:
            axis (int or tuple[int, ...], optional):
                Axis or axes along which the operation is performed.
                If unspecified, reduction is performed over all dimensions.
                If ``tuple[int, ...]``, reduction is performed along the
                specified axes.

                .. versionadded:: 0.4.1

            initial (float or None, optional):
                Starting value for the reduction. If unspecified, the first
                element of the reduction is used.

                .. versionadded:: 0.6.4

        Returns:
            :class:`~dwave.optimization.symbols.Sum`: A successor symbol that
            returns the sum of the elements of the predecessor symbol.

        Examples:
            This example creates a symbol that returns the sum of values in
            columns of a :math:`2 \times 3` array, with the ``initial``
            argument set to :math:`-3` to offset the returned values.

            >>> from dwave.optimization.model import Model
            >>> model = Model()
            >>> i = model.integer((2, 3), lower_bound=-10, upper_bound=10)
            >>> sum_i = i.sum(axis=0, initial=-3)
            >>> with model.lock():
            ...     model.states.resize(1)
            ...     i.set_state(0, [[2, -4, 5], [8, -2, 7]])
            ...     print(sum_i.state())
            [ 7. -9.  9.]

        See Also:
            *   :class:`~dwave.optimization.symbols.Sum`: Genertaed symbol
            *   :func:`~numpy.sum`: :doc:`NumPy <numpy:index>` function
        """
        from dwave.optimization.symbols import Sum

        return Sum(self, axis=axis, initial=initial)

    @abc.abstractmethod
    def topological_index(self) -> int: ...


# We don't inherit from abc.ABC because Cython ends up ignoring it anyway.
# We *do* still mark the methods and then we can check them in the tests.
class _StatesMixin:
    __slots__ = ()

    @abc.abstractmethod
    def _model(self) -> Model: ...

    @_file_object_arg(arg_index=1, arg_name="file", mode="rb")  # convert path-like into file-like
    def from_file(
        self,
        file: str | os.PathLike[str] | typing.BinaryIO,
        *,
        replace: bool = True,  # undoc until supported
        check_header: bool = True,  # undocumented until fixed, see
        # https://github.com/dwavesystems/dwave-optimization/issues/22
    ):
        """Construct states from the given file.

        Args:
            file:
                File pointer to a readable, seekable file-like object encoding
                the states. Strings are interpreted as a file name.
            replace (bool):
                Currently only the default is supported.
            check_header (bool):
                Currently unsupported.

        Returns:
            States as assigned in the file.

        Examples:
            This example creates a simple model, sets two states, and then saves
            those states to a
            `buffered I/O <https://docs.python.org/3/library/io.html#binary-i-o>`_
            object. It clears and then restores the states from file.

            >>> import io
            >>>
            >>> from dwave.optimization import Model
            >>>
            >>> model = Model()
            >>> i = model.integer(5, lower_bound=-10, upper_bound=10)
            >>> j = i**2 + 1
            >>>
            >>> model.states.resize(2)
            >>> i.set_state(0, [-10, -5, 0, 5, 10])
            >>> i.set_state(1, [-8, -3, 1, 4, 9])
            >>>
            >>> with model.lock(), model.states.to_file() as f:
            ...     buffer = f.read()  # Save the states to a temporary buffer
            >>>
            >>> model.states.clear()
            >>>
            >>> with model.lock(), io.BytesIO(buffer) as f:
            ...     model.states.from_file(f)  # Restore the states
            >>>
            >>> with model.lock():
            ...     print(j.state(0))
            ...     print(j.state(1))
            [101.  26.   1.  26. 101.]
            [65. 10.  2. 17. 82.]

        See Also:
            :meth:`.into_file`, :meth:`.to_file`

            :meth:`~dwave.optimization.model.Model.from_file` Restores a model
            from a file
        """
        if not replace:
            raise NotImplementedError("appending states is not (yet) implemented")

        # Validate the header, and get the serialization version.
        version, _ = self._model()._from_file_header(file)  # ty: ignore[invalid-argument-type]

        with zipfile.ZipFile(file, mode="r") as zf:
            self._from_zipfile(zf, version=version)

    def from_future(self, future: T, result_hook: typing.Callable[[Model, T], None]):
        """Populate the states from the result of a future computation.

        A :class:`~dwave.cloud.computation.Future` object is returned by the
        :term:`solver` to which you submit your problem model. This enables
        asynchronous problem submission.

        This method is intended for use by developers of the Ocean SDK.

        Args:
            future: A :ref:`future <asyncio-futures>` object such as a
                :class:`~dwave.cloud.computation.Future` object.

            result_hook: Method executed to retrieve the Future.

        See Also:
            :meth:`.from_file`, :meth:`.resolve`

            :meth:`~dwave.optimization.model.Model.from_file` Restores a model
            from a file
        """
        self.resize(0)  # always clears self first

        self._future = future
        self._result_hook = result_hook

    def _from_zipfile(self, zf: zipfile.ZipFile, *, version: tuple[int, int]):
        """Extract any states from the given zipfile.

        ``zf`` must be a :class:`zipfile.ZipFile`.
        """
        self.resolve()

        model_info = json.loads(zf.read("info.json"))

        # Read any states that have been encoded
        num_states = model_info.get("num_states")
        if not isinstance(num_states, int) or num_states < 0:
            raise ValueError("expected num_states to be a positive integer")
        elif not num_states:
            return  # no states to load, so just return early

        # Get a refcounted model for the duration of this function.
        model = self._model()

        # We'll be overwriting the states, so clear everything that's in there
        model.states.resize(0)
        model.states.resize(num_states)

        for symbol in model.iter_decisions():
            symbol._states_from_zipfile(
                zf,
                num_states=num_states,
                version=version,
            )

        for symbol in model.iter_inputs():
            symbol._states_from_zipfile(
                zf,
                num_states=num_states,
                version=version,
            )

    @property
    @abc.abstractmethod
    def _future(self) -> object: ...

    @_future.setter
    @abc.abstractmethod
    def _future(self, future: object): ...

    @_file_object_arg(arg_index=1, arg_name="file", mode="wb")  # convert path-like into file-like
    def into_file(
        self,
        file: str | os.PathLike[str] | typing.BinaryIO,
        *,
        version: tuple[int, int] | None = None,
    ):
        """Serialize the states into an existing  file.

        Args:
            file:
                File pointer to an existing writeable, seekable file-like
                object encoding a model. Strings are interpreted as a file
                name.
            version:
                A 2-tuple indicating which serialization version to use; for
                example, ``(1, 0)`` represents version 1.0. By default, uses the
                latest version.

        Examples:
            This example creates a simple model, sets two states, and then saves
            those states to a
            `buffered I/O <https://docs.python.org/3/library/io.html#binary-i-o>`_
            object. It then changes a state and saves into the previously
            created file.

            >>> from dwave.optimization import Model
            >>>
            >>> model = Model()
            >>> i = model.integer(5, lower_bound=-10, upper_bound=10)
            >>> j = i**2 + 1
            >>>
            >>> model.states.resize(2)
            >>> i.set_state(0, [-10, -5, 0, 5, 10])
            >>> i.set_state(1, [-8, -3, 1, 4, 9])
            >>>
            >>> with model.lock():
            ...     model.states.into_file("model.nl")  # doctest: +SKIP

        See Also:
            :meth:`.from_file`, :meth:`.to_file`

            :meth:`~dwave.optimization.model.Model.into_file` Saves a model
            into an existing file

        Format Specification (Version 1.0):

            The first section of the file is the header, as described in
            :meth:`Model.into_file()`.

            Following the header, the remaining data is encoded as a zip file.
            All arrays are saved using the NumPy serialization format, see
            :func:`numpy.save()`.

            The information in the header is also saved in a json-formatted
            file ``info.json``.

            The serialization version is saved in a file ``version.txt``.

            The states have the following structure.

            Symbols with a state that's uniquely determined by their predecessor's
            states do not have their states serialized.

            .. _dwopt-nondeterministic-state-ref:

            .. note::

                Beginning with ``dwave-optimization`` version 0.8.0, all
                non-decisions are treated as having a deterministic state.
                This means any intermediate states in the serialized file are
                ignored as an implementation detail.

            For symbols with a fixed shape and which have all states initialized,
            the states are stored as a ``(num_states, *symbol.shape())`` array.

            .. code-block::

                nodes/
                    <symbol id>/
                        states.npy
                    ...

            For symbols without a fixed shape, or for which not all states are
            initialized, the states are each saved in a separate array.

            .. code-block::

                nodes/
                    <node id>/
                        states/
                            <state index>/
                                array.npy
                            ...
                    ...

            This format allows the states and the model to be saved in the same
            file, sharing the header.

        Format Specification (Version 0.1):

            Saved as a :class:`Model` encoding only the decision symbols.

        .. versionchanged:: 0.5.2
            Added the ``version`` keyword-only argument.
        .. versionchanged:: 0.6.0
            Added support for serialization format version 1.0.
        .. versionchanged:: 0.8.0
            Non-decisions no longer serialize their states.
            See :ref:`Note <dwopt-nondeterministic-state-ref>` above.
        """
        self.resolve()

        if isinstance(version, tuple) and version < (1, 0):
            # In serialization version 0.1, we saved a model with only
            # decisions encoding the states.
            return self._model().into_file(
                file,
                only_decision=True,
                max_num_states=self.size(),
                version=version,
            )

        model = self._model()  # get a ref-counted model

        version, model_info = model._into_file_header(
            file,  # ty: ignore[invalid-argument-type] type annotation is lying
            version=version,
            max_num_states=self.size(),
            only_decision=False,
        )

        num_states = model_info["num_states"]

        encoder = json.JSONEncoder(separators=(",", ":"))

        with zipfile.ZipFile(file, mode="w") as zf:
            zf.writestr("info.json", encoder.encode(model_info))
            zf.writestr("version.txt", ".".join(map(str, version)))

            self._into_zipfile(zf, num_states=num_states, version=version)

    def _into_zipfile(self, zf: zipfile.ZipFile, *, num_states: int, version: tuple[int, int]):
        """Save any states into the given zipfile.

        ``zf`` must be a :class:`zipfile.ZipFile`.
        """
        if num_states <= 0:
            # nothing so save, so shortcut
            return

        model = self._model()  # get a ref-counted model

        for symbol in model.iter_decisions():
            symbol._states_into_zipfile(
                zf,
                num_states=num_states,
                version=version,
            )

        # If the model is not locked then the Inputs definitely won't have
        # states.
        if model.is_locked():
            for symbol in model.iter_inputs():
                symbol._states_into_zipfile(
                    zf,
                    num_states=num_states,
                    version=version,
                )

    @abc.abstractmethod
    def resize(self, n: int) -> None: ...

    def resolve(self):
        """Block until states are retrieved from any pending future computations.

        A :class:`~dwave.cloud.computation.Future` object is returned by the
        :term:`solver` to which you submit your problem model. This enables
        asynchronous problem submission.

        This method is intended for use by developers of the Ocean SDK.

        See Also:
            :meth:`.from_future`
        """
        if self._future is not None:
            # The existance of _future means that anything we do to the
            # state will block. So we remove it before calling the hook.
            future: object = self._future
            self._future = None
            result_hook: typing.Callable[[Model, object], None] = self._result_hook  # ty: ignore[invalid-assignment]
            self._result_hook = None

            result_hook(self._model(), future)

    @property
    @abc.abstractmethod
    def _result_hook(self) -> typing.Callable[[Model, object], None] | None: ...

    @_future.setter
    @abc.abstractmethod
    def _result_hook(self, result_hook: typing.Callable[[Model, T], None] | None): ...

    @abc.abstractmethod
    def size(self) -> int: ...

    def to_file(self, **kwargs) -> io.BufferedRandom:
        """Serialize the states to a new file-like object.

        Examples:
            This example creates a simple model, sets two states, and then creates a
            `buffered I/O <https://docs.python.org/3/library/io.html#binary-i-o>`_
            object.

            .. testcode::

                from dwave.optimization import Model

                model = Model()

                i = model.integer(5, lower_bound=-10, upper_bound=10)
                j = i**2 + 1

                model.states.resize(2)

                with model.lock(), model.states.to_file() as f:
                    pass

            The temporary file created above can be saved to disk, for example,
            using Python's :mod:`shutil` module.

        See Also:
            :meth:`.from_file`, :meth:`.into_file`

            :meth:`~dwave.optimization.model.Model.to_file` Saves a model
            into a file
        """
        file = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115

        # into_file can raise an exception, in which case we close off the
        # tempfile before returning
        try:
            self.into_file(file, **kwargs)
        except Exception:
            file.close()
            raise

        file.seek(0)
        return file
