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

import contextlib
import functools
import numbers
import os
import types
import typing

__all__ = []

# Some types we can re-use until we get 3.12+ generic functions.
P = typing.ParamSpec("P")
R = typing.TypeVar("R")
M = typing.TypeVar("M")


# Adopted from NumPy under BSD license
# https://github.com/numpy/numpy/blob/0959a54/LICENSE.txt
# https://github.com/numpy/numpy/blob/0959a54/numpy/_globals.py#L32-L63
#
# We could just use numpy._globals._NoValue directly but because that's private
# and subject to change, we choose to instead maintain our own.
class _NoValueType:
    """Special keyword value to use when no other default is appropriate.

    Specifically useful to distinguish from ``None``.
    """

    __instance = None

    def __new__(cls):
        # ensure that only one instance ever exists
        if not cls.__instance:
            cls.__instance = super().__new__(cls)
        return cls.__instance

    def __repr__(self):
        return "<no value>"


_NoValue = _NoValueType()


def _file_object_arg(
    *,
    arg_index: int,
    arg_name: str,
    mode: str,
) -> typing.Callable[[typing.Callable[P, R]], typing.Callable[P, R]]:
    """Replace an path-like argument with a file-like object.

    This decorator could be generalized, but for now let's err on the side of
    simplicity and add features only as-needed.

    Cython doesn't work nicely with inspect.Signature, so we specify the index and the
    name of the argument we wish to replace explicitly.
    This also means that the file argument cannot be keyword-only.
    We also don't check for consistency.

    We use `mode` for path-like inputs.
    We don't check that open files match
    It's up to the wrapped function to check that the file-like has the properties
    it desires.

    Decorated functions/methods should widen the typing of the file arg to
    include all pathlike/filelike `str | os.Path[str] | typing.IO`.
    """
    if arg_index < 0:
        raise ValueError("arg_index must be non-negative")

    def decorator(method):
        @functools.wraps(method)
        def _method(*args, **kwargs):
            if arg_index < len(args):
                file = args[arg_index]
                is_arg = True
            elif arg_name in kwargs:
                file = kwargs[arg_name]
                is_arg = False
            else:
                raise TypeError(f"missing argument: {arg_name}")

            if isinstance(file, (str, bytes, os.PathLike)):
                args = list(args)  # want to be able to mutate it

                with open(os.fspath(file), mode) as f:
                    if is_arg:
                        args[arg_index] = f
                    else:
                        kwargs[arg_name] = f

                    return method(*args, **kwargs)
            else:
                # assume it's a file and pass through
                return method(*args, **kwargs)

        return _method

    return decorator


def _lock(
    method: typing.Callable[typing.Concatenate[M, P], R],
) -> typing.Callable[typing.Concatenate[M, P], R]:
    """Decorator for Model methods that lock the model for the duration."""

    @functools.wraps(method)
    def _method(obj, *args, **kwargs):
        if not obj.is_locked():
            with obj.lock():
                return method(obj, *args, **kwargs)
        else:
            return method(obj, *args, **kwargs)

    return _method


@contextlib.contextmanager
def _locked(model):
    """Context manager that holds a locked model and unlocks it upon exiting.

    Instantiated through the :meth:`~dwave.optimization.model.Model.lock`
    method.

    Examples:
        This example creates a model, locks it, sets a state for a decision
        variable, and prints a successor symbol.

        >>> from dwave.optimization import Model
        >>>
        >>> model = Model()
        >>> i = model.integer(lower_bound=-5, upper_bound=5)
        >>> j = i**2
        >>> with model.lock():
        ...     model.states.resize(1)
        ...     i.set_state(0, 2)
        ...     print(j.state(0))
        4.0
    """
    try:
        yield
    finally:
        model.unlock()


def _split_indices(
    shape: tuple[int, ...],
    index: tuple[int | slice | types.EllipsisType | object | None, ...],
) -> tuple[
    tuple[int, ...],
    tuple[slice | int, ...],
    tuple[slice | object, ...],
]:
    """Given a combined indexing operation, split into several steps.

    Args:
        shape: The shape of the indexed array.
        index: A tuple of indexers.

    Returns:
        In order that they should be applied:
            * A list of new axes that should be added, as with ``np.expand_dims()``.
            * Indexers that can be given to ``BasicIndexing``
            * Indexers that can be given to ``AdvancedIndexing``.

    """
    # developer note: there is a known issue where splitting the indexers in this
    # way cannot account for all cases.
    # See https://github.com/dwavesystems/dwave-optimization/issues/465 for more
    # information.

    indices: list = list(index)

    # Handle the ellipses if it's present
    if (count := sum(idx is ... for idx in indices)) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    elif count == 1:
        # We have an ellipses, so we need to replace it with empty slice(s) until
        # we hit the correct length

        # First, find where the ellipses is
        for loc, idx in enumerate(indices):
            if idx is ...:
                break
        else:
            raise RuntimeError  # shouldn't be able to get here

        # Now that we know where the ellipses is, we remove it and then replace
        # it with empty slices until we hit our desired ndim. Though we need
        # to make sure not to count the newaxes towards that count
        indices.pop(loc)
        for _ in range(sum(idx is not None for idx in indices), len(shape)):
            indices.insert(loc, slice(None))

    # Now divide everything that's remaining between basic and advanced indexing
    newaxes: list[int] = []
    basic: list[slice | int] = []
    advanced: list[slice | object] = []
    for i, idx in enumerate(indices):
        if idx is None:
            # We'll insert the new axis before calling basid/advanced indexing
            newaxes.append(i)
            basic.append(slice(None))
            advanced.append(slice(None))
        elif isinstance(idx, numbers.Integral):
            # Only basic handles numeric indices and it removes the axis so
            # only basic gets the index
            basic.append(int(idx))
        elif isinstance(idx, slice) and idx == slice(None):
            # Empty slices are handled by both basic and advanced indexing
            basic.append(slice(None))
            advanced.append(slice(None))
        elif isinstance(idx, slice):
            # Non-empty slice are only handled by basic indexing
            basic.append(idx)
            advanced.append(slice(None))
        else:
            # For anything else, we defer to advanced indexing for the type
            # checking
            basic.append(slice(None))
            advanced.append(idx)

    return tuple(newaxes), tuple(basic), tuple(advanced)


def _TypeError_to_NotImplemented(f: typing.Callable[P, R]) -> typing.Callable[P, R]:
    """Convert any TypeErrors raised by the given function into NotImplemented."""

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except TypeError:
            return NotImplemented

    return wrapper
