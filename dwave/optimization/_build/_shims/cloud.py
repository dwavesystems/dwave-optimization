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

"""Shim for dwave-cloud-client.

As of Dec 2026, `meson-python` `--editable` installs prevent importing other
packages with the `dwave` namespace.
See https://github.com/mesonbuild/meson-python/issues/775
To get around that, we install this shim when the `--editable-shims`
`meson.option` is selected.
"""

import importlib.machinery
import importlib.util
import os
import sys

if __name__ != "dwave.cloud":
    raise RuntimeError("this shim should be imported as dwave.cloud")

# Search for the `dwave.cloud` namespace package, bypassing meson-python.
spec = importlib.machinery.PathFinder.find_spec(
    "dwave.cloud", [os.path.join(entry, "dwave") for entry in sys.path]
)
if spec is None:
    raise ModuleNotFoundError(
        "dwave-cloud-client not found on sys.path (is it installed?)",
        name="dwave.cloud",
    )

module = importlib.util.module_from_spec(spec)
sys.modules["dwave.cloud"] = module
spec.loader.exec_module(module)
