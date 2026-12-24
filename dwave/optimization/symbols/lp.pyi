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

import numpy

from dwave.optimization.model import ArraySymbol, Symbol

class LinearProgram(Symbol):
    def __init__(
        self,
        c: ArraySymbol,
        b_lb: ArraySymbol | None = None,
        A: ArraySymbol | None = None,
        b_ub: ArraySymbol | None = None,
        A_eq: ArraySymbol | None = None,
        b_eq: ArraySymbol | None = None,
        lb: ArraySymbol | None = None,
        ub: ArraySymbol | None = None,
    ): ...
    def feasible(self, index: int = 0) -> bool: ...
    def objective_value(self, index: int = 0) -> float: ...
    def state(self, index: int = 0) -> numpy.typing.NDArray[numpy.double]: ...

class LinearProgramFeasible(ArraySymbol):
    def __init__(self, lp: Symbol): ...

class LinearProgramObjectiveValue(ArraySymbol):
    def __init__(self, lp: Symbol): ...

class LinearProgramSolution(ArraySymbol):
    def __init__(self, lp: Symbol): ...
