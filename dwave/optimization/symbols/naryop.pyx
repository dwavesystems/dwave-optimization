# cython: auto_pickle=False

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

from cython.operator cimport typeid
from libcpp.vector cimport vector

from dwave.optimization.model cimport Model, _register, ArraySymbol, Symbol
from dwave.optimization.libcpp cimport dynamic_cast_ptr
from dwave.optimization.libcpp.graph cimport ArrayNode
from dwave.optimization.libcpp.nodes.naryop cimport (
    NaryAddNode,
    NaryMaximumNode,
    NaryMinimumNode,
    NaryMultiplyNode,
)


def _as_array_symbol(model, symbol):
    if isinstance(symbol, ArraySymbol):
        return symbol
    try:
        return model.constant(symbol)
    except TypeError as err:
        raise TypeError(f"{symbol!r} cannot be interpreted as an array symbol") from err


cdef class NaryAdd(ArraySymbol):
    """Addition element-wise of `N` symbols.

    See Also:
        :func:`~dwave.optimization.mathematical.add`: Instantiation and usage of
        this symbol.

        :class:`~dwave.optimization.symbols.Add`
    """
    def __init__(self, *inputs):
        if len(inputs) == 0:
            raise TypeError("must have at least one predecessor node")

        cdef Model model = None
        cdef vector[ArrayNode*] cppinputs

        cdef ArraySymbol array
        for node in inputs:
            if not isinstance(node, ArraySymbol):
                raise TypeError("all predecessors must be ArraySymbols")
            array = <ArraySymbol>node
            if model is None:
                model = array.model
            elif array.model != model:
                raise ValueError("all predecessors must be from the same model")
            cppinputs.push_back(array.array_ptr)

        self.ptr = model._graph.emplace_node[NaryAddNode](cppinputs)
        self.initialize_arraynode(model, self.ptr)

    @classmethod
    def _from_ptr(cls, model, capsule):
        cdef NaryAdd sym = super()._from_ptr(model, capsule)

        sym.ptr = dynamic_cast_ptr[NaryAddNode](sym.node_ptr)
        if not sym.ptr:
            raise TypeError(f"given pointer cannot construct a NaryAdd")

        return sym

    def __iadd__(self, rhs):
        if not self.node_ptr.successors().empty():
            return super().__iadd__(rhs)

        try:
            rhs = _as_array_symbol(self.model, rhs)
            self.ptr.add_node((<ArraySymbol>rhs).array_ptr)
            return self
        except TypeError:
            # this should be handled by the call to ArraySymbol.__iadd__ below
            pass

        return super().__iadd__(rhs)

    cdef NaryAddNode* ptr

_register(NaryAdd, typeid(NaryAddNode))


cdef class NaryMaximum(ArraySymbol):
    """Maximum values in an element-wise comparison of `N` symbols.

    See Also:
        :func:`~dwave.optimization.mathematical.maximum`: Instantiation and
        usage of this symbol.

        :class:`~dwave.optimization.symbols.Maximum`
    """
    def __init__(self, *inputs):
        if len(inputs) == 0:
            raise TypeError("must have at least one predecessor node")

        cdef Model model = None
        cdef vector[ArrayNode*] cppinputs

        cdef ArraySymbol array
        for node in inputs:
            if not isinstance(node, ArraySymbol):
                raise TypeError("all predecessors must be ArraySymbols")
            array = <ArraySymbol>node
            if model is None:
                model = array.model
            elif array.model != model:
                raise ValueError("all predecessors must be from the same model")
            cppinputs.push_back(array.array_ptr)

        cdef NaryMaximumNode* ptr = model._graph.emplace_node[NaryMaximumNode](cppinputs)
        self.initialize_arraynode(model, ptr)

_register(NaryMaximum, typeid(NaryMaximumNode))


cdef class NaryMinimum(ArraySymbol):
    """Minimum values in an element-wise comparison of `N` symbols.

    See Also:
        :func:`~dwave.optimization.mathematical.minimum`: Instantiation and
        usage of this symbol.

        :class:`~dwave.optimization.symbols.Minimum`
    """
    def __init__(self, *inputs):
        if len(inputs) == 0:
            raise TypeError("must have at least one predecessor node")

        cdef Model model = None
        cdef vector[ArrayNode*] cppinputs

        cdef ArraySymbol array
        for node in inputs:
            if not isinstance(node, ArraySymbol):
                raise TypeError("all predecessors must be ArraySymbols")
            array = <ArraySymbol>node
            if model is None:
                model = array.model
            elif array.model != model:
                raise ValueError("all predecessors must be from the same model")
            cppinputs.push_back(array.array_ptr)

        cdef NaryMinimumNode* ptr = model._graph.emplace_node[NaryMinimumNode](cppinputs)
        self.initialize_arraynode(model, ptr)

_register(NaryMinimum, typeid(NaryMinimumNode))


cdef class NaryMultiply(ArraySymbol):
    """Multiplication element-wise between `N` symbols.

    See Also:
        :func:`~dwave.optimization.mathematical.multiply`: Instantiation and
        usage of this symbol.

        :class:`~dwave.optimization.symbols.Multiply`
    """
    def __init__(self, *inputs):
        if len(inputs) == 0:
            raise TypeError("must have at least one predecessor node")

        cdef Model model = None
        cdef vector[ArrayNode*] cppinputs

        cdef ArraySymbol array
        for node in inputs:
            if not isinstance(node, ArraySymbol):
                raise TypeError("all predecessors must be ArraySymbols")
            array = <ArraySymbol>node
            if model is None:
                model = array.model
            elif array.model != model:
                raise ValueError("all predecessors must be from the same model")
            cppinputs.push_back(array.array_ptr)

        self.ptr = model._graph.emplace_node[NaryMultiplyNode](cppinputs)
        self.initialize_arraynode(model, self.ptr)

    @classmethod
    def _from_ptr(cls, model, capsule):
        cdef NaryMultiply sym = super()._from_ptr(model, capsule)

        sym.ptr = dynamic_cast_ptr[NaryMultiplyNode](sym.node_ptr)
        if not sym.ptr:
            raise TypeError(f"given pointer cannot construct a NaryMultiply")

        return sym

    def __imul__(self, rhs):
        if not self.node_ptr.successors().empty():
            return super().__imul__(rhs)

        try:
            rhs = _as_array_symbol(self.model, rhs)
            self.ptr.add_node((<ArraySymbol>rhs).array_ptr)
            return self
        except TypeError:
            # this should be handled by the call to ArraySymbol.__imul__ below
            pass

        return super().__imul__(rhs)

    cdef NaryMultiplyNode* ptr

_register(NaryMultiply, typeid(NaryMultiplyNode))
