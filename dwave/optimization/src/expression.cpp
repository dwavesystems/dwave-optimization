// Copyright 2026 D-Wave
//
//    Licensed under the Apache License, Version 2.0 (the "License");
//    you may not use this file except in compliance with the License.
//    You may obtain a copy of the License at
//
//        http://www.apache.org/licenses/LICENSE-2.0
//
//    Unless required by applicable law or agreed to in writing, software
//    distributed under the License is distributed on an "AS IS" BASIS,
//    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//    See the License for the specific language governing permissions and
//    limitations under the License.

#include "dwave-optimization/expression.hpp"

#include <stdexcept>

#include "dwave-optimization/graph.hpp"
// These must be included so that we don't use the incomplete types for unary and binary op nodes
#include "dwave-optimization/nodes/binaryop.hpp"
#include "dwave-optimization/nodes/constants.hpp"
#include "dwave-optimization/nodes/unaryop.hpp"

namespace dwave::optimization::expression {

void validate_expression(const Graph& expression) {
    if (!expression.topologically_sorted()) {
        throw std::invalid_argument("expression must be topologically sorted");
    }

    if (!expression.objective()) {
        throw std::invalid_argument("expression must have an objective set");
    }

    if (expression.num_decisions()) {
        throw std::invalid_argument("expression must not have any decisions");
    }

    for (const auto& node_uptr : expression.nodes()) {
        const Node* const node_ptr = node_uptr.get();
        const ArrayNode* const array_ptr = dynamic_cast<const ArrayNode*>(node_uptr.get());

        if (!array_ptr) {
            throw std::invalid_argument(
                std::string("expression must contain only array nodes, ") + node_ptr->repr() +
                " is not supported"
            );
        }

        if (!expression::SupportedNodes::add_const::add_pointer::check(node_ptr)) {
            throw std::invalid_argument(
                std::string("expression contains an unsupported node type, ") + node_ptr->repr() +
                " is not supported"
            );
        }

        if (array_ptr->ndim() != 0) {
            throw std::invalid_argument(
                std::string("expression nodes should all be scalars, ") + node_ptr->repr() +
                " is " + std::to_string(array_ptr->ndim()) + " dimensional"
            );
        }
    }
}

}  // namespace dwave::optimization::expression
