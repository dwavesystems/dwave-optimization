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

import collections.abc

from dwave.optimization.model import ArraySymbol
from dwave.optimization.typing import ShapeLike

class BroadcastTo(ArraySymbol):
    def __init__(self, node: ArraySymbol, shape: ShapeLike): ...

class Concatenate(ArraySymbol):
    def __init__(
        self,
        inputs: collections.abc.Sequence[ArraySymbol],
        axis: int = 0,
    ): ...

class Copy(ArraySymbol):
    def __init__(self, node: ArraySymbol): ...

class Put(ArraySymbol):
    def __init__(self, array: ArraySymbol, indices: ArraySymbol, values: ArraySymbol): ...

class Reshape(ArraySymbol):
    def __init__(self, node: ArraySymbol, shape: ShapeLike): ...

class Resize(ArraySymbol):
    def __init__(self, symbol: ArraySymbol, shape: ShapeLike, fill_value: float | None = None): ...

class Roll(ArraySymbol):
    def __init__(
        self, array: ArraySymbol, shift: ArraySymbol | ShapeLike, axis: ShapeLike | None = None
    ): ...

class Size(ArraySymbol):
    def __init__(self, array: ArraySymbol): ...

class Transpose(ArraySymbol):
    def __init__(self, array: ArraySymbol): ...
