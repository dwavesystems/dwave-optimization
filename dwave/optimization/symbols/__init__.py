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

# This is the namespace we want the user to import symbols from. So let's
# pull everything into here

from dwave.optimization.symbols.binaryop import (
    Add,
    And,
    Divide,
    Equal,
    LessEqual,
    Maximum,
    Minimum,
    Modulus,
    Multiply,
    Or,
    SafeDivide,
    Subtract,
    Xor,
)
from dwave.optimization.symbols.collections import (
    DisjointBitSet,
    DisjointBitSets,
    DisjointList,
    DisjointLists,
    ListVariable,
    SetVariable,
)
from dwave.optimization.symbols.constants import Constant
from dwave.optimization.symbols.creation import ARange
from dwave.optimization.symbols.expression_op import (
    AccumulateZip,
    BinaryExpressionOp,
    NaryExpressionOp,
    UnaryExpressionOp,
)
from dwave.optimization.symbols.flow import (
    Extract,
    Where,
)
from dwave.optimization.symbols.indexing import (
    AdvancedIndexing,
    BasicIndexing,
    Permutation,
)
from dwave.optimization.symbols.inputs import Input
from dwave.optimization.symbols.interpolation import BSpline
from dwave.optimization.symbols.linear_algebra import MatrixMultiply
from dwave.optimization.symbols.lp import (
    LinearProgram,
    LinearProgramFeasible,
    LinearProgramObjectiveValue,
    LinearProgramSolution,
)
from dwave.optimization.symbols.manipulation import (
    BroadcastTo,
    Concatenate,
    Copy,
    Put,
    Reshape,
    Resize,
    Roll,
    Size,
    Transpose,
)
from dwave.optimization.symbols.naryop import (
    NaryAdd,
    NaryMaximum,
    NaryMinimum,
    NaryMultiply,
)
from dwave.optimization.symbols.numbers import (
    BinaryVariable,
    IntegerVariable,
)
from dwave.optimization.symbols.quadratic_model import QuadraticModel
from dwave.optimization.symbols.reduce import (
    All,
    Any,
    Max,
    Min,
    PartialProd,
    PartialSum,
    Prod,
    Sum,
)
from dwave.optimization.symbols.search import ArgMax
from dwave.optimization.symbols.set_routines import IsDisjointCover, IsIn
from dwave.optimization.symbols.softmax import SoftMax
from dwave.optimization.symbols.sorting import ArgSort
from dwave.optimization.symbols.statistics import BinCount, Mean
from dwave.optimization.symbols.testing import _ArrayValidation  # noqa: F401
from dwave.optimization.symbols.unaryop import (
    Absolute,
    Cos,
    Exp,
    Expit,
    Log,
    Logical,
    Negative,
    Not,
    Rint,
    Sin,
    Square,
    SquareRoot,
    Tanh,
)

__all__ = [
    "ARange",
    "Absolute",
    "AccumulateZip",
    "Add",
    "AdvancedIndexing",
    "All",
    "And",
    "Any",
    "ArgMax",
    "ArgSort",
    "BSpline",
    "BasicIndexing",
    "BinCount",
    "BinaryExpressionOp",
    "BinaryVariable",
    "BroadcastTo",
    "Concatenate",
    "Constant",
    "Copy",
    "Cos",
    "DisjointBitSet",
    "DisjointBitSets",
    "DisjointList",
    "DisjointLists",
    "Divide",
    "Equal",
    "Exp",
    "Expit",
    "Extract",
    "Input",
    "IntegerVariable",
    "IsDisjointCover",
    "IsIn",
    "LessEqual",
    "LinearProgram",
    "LinearProgramFeasible",
    "LinearProgramObjectiveValue",
    "LinearProgramSolution",
    "ListVariable",
    "Log",
    "Logical",
    "MatrixMultiply",
    "Max",
    "Maximum",
    "Mean",
    "Min",
    "Minimum",
    "Modulus",
    "Multiply",
    "NaryAdd",
    "NaryExpressionOp",
    "NaryMaximum",
    "NaryMinimum",
    "NaryMultiply",
    "Negative",
    "Not",
    "Or",
    "PartialProd",
    "PartialSum",
    "Permutation",
    "Prod",
    "Put",
    "QuadraticModel",
    "Reshape",
    "Resize",
    "Rint",
    "Roll",
    "SafeDivide",
    "SetVariable",
    "Sin",
    "Size",
    "SoftMax",
    "Square",
    "SquareRoot",
    "Subtract",
    "Sum",
    "Tanh",
    "Transpose",
    "UnaryExpressionOp",
    "Where",
    "Xor",
]
