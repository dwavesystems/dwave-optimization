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

#pragma once

#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/operator.hpp"
#include "dwave-optimization/type_list.hpp"

/// Dev note: all the binary/unary op nodes have to be forward-declared and we cannot use the
/// `using` aliases defined in the nodes headers. Otherwise, we get a circular dependency because of
/// the binary/unary operators that depend on this list. We forward-declare the other nodes for
/// consistency.
namespace dwave::optimization {

template <class BinaryOp>
class BinaryOpNode;

class ConstantNode;

class InputNode;

template <class UnaryOp>
class UnaryOpNode;

}  // namespace dwave::optimization

namespace dwave::optimization::op {

struct add;
struct divide;
struct equal;
struct less_equal;
struct logical_and;
struct logical_or;
struct logical_xor;
struct maximum;
struct minimum;
struct multiply;
struct negative;
struct remainder;
struct subtract;

}  // namespace dwave::optimization::op

namespace dwave::optimization::expression {

/// The node types that are allowed to be used in the expression.
using SupportedNodes = type_list<
    BinaryOpNode<op::add>,          // AddNode
    BinaryOpNode<op::divide>,       // DivideNode
    BinaryOpNode<op::equal>,        // EqualNode
    BinaryOpNode<op::less_equal>,   // LessEqualNode
    BinaryOpNode<op::logical_and>,  // AndNode
    BinaryOpNode<op::logical_or>,   // OrNode
    BinaryOpNode<op::logical_xor>,  // XorNode
    BinaryOpNode<op::maximum>,      // MaximumNode
    BinaryOpNode<op::minimum>,      // MinimumNode
    BinaryOpNode<op::multiply>,     // MultiplyNode
    BinaryOpNode<op::remainder>,    // ModulusNode
    BinaryOpNode<op::subtract>,     // SubtractNode
    ConstantNode,
    InputNode,
    UnaryOpNode<op::negative>  // NegativeNode
>;

void validate_expression(const Graph& expression);

}  // namespace dwave::optimization::expression
