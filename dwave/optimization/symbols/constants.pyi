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

import numpy

from dwave.optimization.model import ArraySymbol, Model

class Constant(ArraySymbol):
    def __init__(self, model: Model, array_like: numpy.typing.ArrayLike): ...
    def __bool__(self) -> bool: ...  # ty: ignore[incompatible-method-override]
    def __index__(self) -> int: ...
    @typing.overload
    def __ge__(self, rhs: ArraySymbol) -> ArraySymbol: ...
    @typing.overload
    def __ge__(self, rhs: numpy.typing.ArrayLike) -> numpy.typing.NDArray[numpy.bool]: ...  # ty: ignore[incompatible-method-override]
    # No ArraySymbol version
    def __gt__(self, rhs: numpy.typing.ArrayLike) -> numpy.typing.NDArray[numpy.bool]: ...
    # No ArraySymbol version
    def __lt__(self, rhs: numpy.typing.ArrayLike) -> numpy.typing.NDArray[numpy.bool]: ...
    @typing.overload
    def __eq__(self, rhs: ArraySymbol) -> ArraySymbol: ...
    @typing.overload
    def __eq__(self, rhs: numpy.typing.ArrayLike) -> numpy.typing.NDArray[numpy.bool]: ...  # ty: ignore[incompatible-method-override]
    @typing.overload
    def __le__(self, rhs: ArraySymbol) -> ArraySymbol: ...
    @typing.overload
    def __le__(self, rhs: numpy.typing.ArrayLike) -> numpy.typing.NDArray[numpy.bool]: ...  # ty: ignore[incompatible-method-override]
