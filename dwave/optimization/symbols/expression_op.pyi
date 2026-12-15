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

from collections.abc import Sequence

from dwave.optimization.expression import Expression
from dwave.optimization.model import ArraySymbol

class AccumulateZip(ArraySymbol):
    def __init__(
        self,
        expression: Expression,
        operands: Sequence[ArraySymbol],
        initial: float | ArraySymbol = 0,
    ): ...

class BinaryExpressionOp(ArraySymbol):
    def __init__(self, expression: Expression, lhs: ArraySymbol, rhs: ArraySymbol): ...

class NaryExpressionOp(ArraySymbol):
    def __init__(self, expression: Expression, operands: Sequence[ArraySymbol]): ...

class UnaryExpressionOp(ArraySymbol):
    def __init__(self, expression: Expression, operand: ArraySymbol): ...
