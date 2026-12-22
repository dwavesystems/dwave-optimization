# Copyright 2023 D-Wave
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

from dwave.optimization.expression import expression
from dwave.optimization.mathematical import (
    absolute,
    add,
    arange,
    argmax,
    argsort,
    as_array_symbols,
    atleast_1d,
    atleast_2d,
    bincount,
    broadcast_shapes,
    broadcast_symbols,
    broadcast_to,
    bspline,
    concatenate,
    cos,
    divide,
    equal,
    exp,
    expit,
    extract,
    hstack,
    is_disjoint_cover,
    isin,
    less_equal,
    linprog,
    log,
    logical,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    matmul,
    maximum,
    mean,
    minimum,
    mod,
    multiply,
    put,
    resize,
    rint,
    roll,
    safe_divide,
    sin,
    softmax,
    sqrt,
    stack,
    subtract,
    tanh,
    transpose,
    vstack,
    where,
)
from dwave.optimization.model import Model

__all__ = [
    "Model",
    "absolute",
    "add",
    "arange",
    "argmax",
    "argsort",
    "as_array_symbols",
    "atleast_1d",
    "atleast_2d",
    "bincount",
    "broadcast_shapes",
    "broadcast_symbols",
    "broadcast_to",
    "bspline",
    "concatenate",
    "cos",
    "divide",
    "equal",
    "exp",
    "expit",
    "expression",
    "extract",
    "get_include",
    "get_library",
    "get_library_dir",
    "hstack",
    "is_disjoint_cover",
    "isin",
    "less_equal",
    "linprog",
    "log",
    "logical",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "matmul",
    "maximum",
    "mean",
    "minimum",
    "mod",
    "multiply",
    "put",
    "resize",
    "rint",
    "roll",
    "safe_divide",
    "sin",
    "softmax",
    "sqrt",
    "stack",
    "subtract",
    "tanh",
    "transpose",
    "vstack",
    "where",
]

__version__ = "0.8.1.dev"


def get_include() -> str:
    """Return the directory with dwave-optimization's header files."""
    import os.path

    return os.path.join(os.path.dirname(__file__), "include")


def get_library_dir() -> str:
    """Return a list of all of the source files."""
    import os.path
    import platform

    if platform.system() == "Windows":
        raise RuntimeError("dwave-optimization does not distribute a library on Windows")
    return os.path.dirname(__file__)


def get_library() -> str:
    """Return the shared library name."""
    import platform

    if platform.system() == "Windows":
        raise RuntimeError("dwave-optimization does not distribute a library on Windows")
    return "dwave-optimization"
