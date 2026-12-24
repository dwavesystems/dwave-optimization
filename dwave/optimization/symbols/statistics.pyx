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

from dwave.optimization.model cimport Model, _register, ArraySymbol
from dwave.optimization.libcpp.nodes.statistics cimport BinCountNode, MeanNode


cdef class BinCount(ArraySymbol):
    """Counting number of occurences of the elements of a symbol with integer values.

    See Also:
        :meth:`~dwave.optimization.mathematical.bincount`: Instantiation and
        usage of this symbol.

    .. versionadded:: 0.8.1
    """
    def __init__(self, ArraySymbol arr not None):
        cdef Model model = arr.model

        cdef BinCountNode* ptr = model._graph.emplace_node[BinCountNode](arr.array_ptr)
        self.initialize_arraynode(model, ptr)

_register(BinCount, typeid(BinCountNode))

cdef class Mean(ArraySymbol):
    """Mean value of the elements of a symbol.

    See Also:
        :meth:`~dwave.optimization.mathematical.mean`: Instantiation and
        usage of this symbol.

    .. versionadded:: 0.6.4
    """
    def __init__(self, ArraySymbol arr not None):
        cdef Model model = arr.model

        cdef MeanNode* ptr = model._graph.emplace_node[MeanNode](arr.array_ptr)
        self.initialize_arraynode(model, ptr)

_register(Mean, typeid(MeanNode))
