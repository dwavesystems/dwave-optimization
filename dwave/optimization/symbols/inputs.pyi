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

import numpy.typing

from dwave.optimization.model import ArraySymbol, Model
from dwave.optimization.typing import ShapeLike

class Input(ArraySymbol):
    def __init__(
        self,
        model: Model,
        shape: ShapeLike | None = None,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        integral: bool | None = None,
    ): ...
    def integral(self) -> bool: ...
    def lower_bound(self) -> float: ...
    def set_state(self, index: int, state: numpy.typing.ArrayLike) -> None: ...
    def upper_bound(self) -> float: ...
