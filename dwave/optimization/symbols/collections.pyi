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

import typing

import numpy as _np

from dwave.optimization.model import ArraySymbol, Model, Symbol
from dwave.optimization.symbols.manipulation import Size

class DisjointBitSet(ArraySymbol):
    def __init__(self, parent: DisjointBitSets, set_index: int): ...

class DisjointBitSets(Symbol):
    def __init__(self, model: Model, primary_set_size: int, num_disjoint_sets: int): ...
    def set_state(self, index: int, state: _np.typing.ArrayLike) -> None: ...

class DisjointList(ArraySymbol):
    def __init__(self, parent: DisjointLists, list_index: int): ...
    def size(self) -> Size: ...  # always dynamic

class DisjointLists(Symbol):
    def __init__(self, model: Model, primary_set_size: int, num_disjoint_lists: int): ...
    def __getitem__(self, index: int) -> DisjointList: ...
    def __iter__(self) -> typing.Generator[DisjointList]: ...
    def set_state(self, index: int, state: _np.typing.ArrayLike) -> None: ...

class ListVariable(ArraySymbol):
    def __init__(self, model: Model, n: int, min_size: int, max_size: int): ...
    def set_state(self, index: int, values: _np.typing.ArrayLike) -> None: ...

class SetVariable(ArraySymbol):
    def __init__(self, model: Model, n: int, min_size: int, max_size: int): ...
    def set_state(self, index: int, values: _np.typing.ArrayLike) -> None: ...
