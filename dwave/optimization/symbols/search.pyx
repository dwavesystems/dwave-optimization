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

import json
import numbers

from cython.operator cimport typeid

from dwave.optimization.model cimport Model, _register, ArraySymbol
from dwave.optimization.libcpp.nodes.search cimport ArgMaxNode
from libcpp.optional cimport optional


cdef class ArgMax(ArraySymbol):
    """Indices of the maximum values along an axis or of the flattened array.

    See Also:
        :func:`~dwave.optimization.mathematical.argmax`: Instantiation and
        usage of this symbol.

    .. versionadded:: 0.8.2
    """
    def __init__(self, ArraySymbol arr not None, *, axis=None):
        cdef Model model = arr.model

        cdef optional[Py_ssize_t] cppaxis  # Default construction to nullopt
        if axis is None:
            pass
        elif isinstance(axis, numbers.Integral) and not isinstance(axis, bool):
            cppaxis = <Py_ssize_t?>axis
        else:
            raise TypeError(f"axis must be an integer or None, got {type(axis).__name__}")

        cdef ArgMaxNode* ptr = model._graph.emplace_node[ArgMaxNode](arr.array_ptr, cppaxis)
        self.initialize_arraynode(model, ptr)

    @classmethod
    def _from_zipfile(cls, zf, directory, Model model, predecessors):
        if len(predecessors) != 1:
            raise ValueError(f"{cls.__name__} must have exactly one predecessor")

        axis = None
        try:
            info = zf.getinfo(directory + "axis.json")
        except KeyError:
            pass
        else:
            with zf.open(info, "r") as f:
                axis = json.load(f)

        return cls(*predecessors, axis=axis)

    def _into_zipfile(self, zf, directory):
        cdef optional[Py_ssize_t] cppaxis = (<ArgMaxNode*>self.array_ptr).axis()
        if cppaxis.has_value():
            zf.writestr(directory + "axis.json", json.dumps(cppaxis.value()))

_register(ArgMax, typeid(ArgMaxNode))
