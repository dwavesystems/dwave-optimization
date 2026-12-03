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

from collections.abc import Sequence

from dwave.optimization.expression import Expression
from dwave.optimization.model import ArraySymbol as _ArraySymbol

class AccumulateZip(_ArraySymbol):
    def __init__(
        self,
        expression: Expression,
        operands: Sequence[_ArraySymbol],
        initial: float | _ArraySymbol,
    ): ...

class BinaryExpressionOp(_ArraySymbol):
    def __init__(self, expression: Expression, lhs: _ArraySymbol, rhs: _ArraySymbol): ...

class NaryExpressionOp(_ArraySymbol):
    def __init__(self, expression: Expression, operands: Sequence[_ArraySymbol]): ...

class UnaryExpressionOp(_ArraySymbol):
    def __init__(self, expression: Expression, operand: _ArraySymbol): ...
