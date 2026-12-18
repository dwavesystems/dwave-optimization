// Copyright 2025 D-Wave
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

#include <memory>
#include <variant>
#include <vector>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/expression.hpp"
#include "dwave-optimization/graph.hpp"

namespace dwave::optimization {

// Performs an n-ary element-wise accumulate operation on the 1d array operands.
//
// The operation is taken in as another (separate) `Graph`, which is expected
// to have n + 1 `InputNode`s, where n is the number of operands. The extra
// `InputNode` will be used for the previous/initial value of the output of
// the accumulate. Following the convention of `numpy.ufunc.accumulate()` and
// `std::accumulate()`, the special input should be the first `InputNode`
// on the given `Graph`, with the remaining inputs used for the values of
// the operands.
class AccumulateZipNode : public ArrayOutputMixin<EqualityMixin<ArrayNode, AccumulateZipNode>> {
 public:
    // Initial value can either be a double or another node
    using array_or_double = std::variant<ArrayNode*, double>;

    AccumulateZipNode(
        std::shared_ptr<Graph> expression_ptr,
        const std::vector<ArrayNode*>& operands,
        array_or_double initial
    );

    AccumulateZipNode(
        Graph&& expression,
        const std::vector<ArrayNode*>& operands,
        array_or_double initial
    ) :
        AccumulateZipNode(std::make_shared<Graph>(std::move(expression)), operands, initial) {}
    AccumulateZipNode(Graph&& expression, const std::vector<ArrayNode*>& operands, double initial) :
        AccumulateZipNode(std::move(expression), operands, array_or_double(initial)) {}
    AccumulateZipNode(
        Graph&& expression,
        const std::vector<ArrayNode*>& operands,
        ArrayNode* initial
    ) :
        AccumulateZipNode(std::move(expression), operands, array_or_double(initial)) {}

    /// @copydoc Array::buff()
    double const* buff(const State& state) const override;

    /// Do a "dry run" of the constructor and raise any errors that constructor would
    /// raise.
    static void check(
        const Graph& expression,
        std::span<const ArrayNode* const> operands,
        array_or_double initial
    );

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Array::diff()
    std::span<const Update> diff(const State& state) const override;

    /// @copydoc Node::equal_to()
    bool equal_to(const AccumulateZipNode& rhs) const override;

    /// Access the underlying shared_ptr holding the Graph.
    /// Modifying the Graph leads to undefined behavior.
    std::shared_ptr<Graph>& expression_ptr() { return expression_ptr_; }

    const array_or_double& initial() const { return initial_; }

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// @copydoc Array::integral()
    bool integral() const override;

    /// @copydoc Array::max()
    double max() const override;

    /// @copydoc Array::min()
    double min() const override;

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

    /// @copydoc Node::revert()
    void revert(State& state) const override;

    std::span<const ssize_t> shape(const State& state) const override;

    ssize_t size(const State& state) const override;
    ssize_t size_diff(const State& state) const override;
    SizeInfo sizeinfo() const override;

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

    void replace_size_predecessor_(Node* node_ptr);

 private:
    double evaluate_expression_(State& register_) const;

    double get_initial_value_(const State& state) const;

    std::span<const InputNode* const> operand_inputs_() const;
    const InputNode* const accumulate_input_() const;

    std::shared_ptr<Graph> expression_ptr_;
    array_or_double initial_;
    std::vector<ArrayNode*> operands_;

    // Cached fully substituted SizeInfo
    SizeInfo sizeinfo_;
    bool has_sizeinfo_predecessor_;
};

class NaryExpressionOpNode
    : public ArrayOutputMixin<EqualityMixin<ArrayNode, NaryExpressionOpNode>> {
 public:
    NaryExpressionOpNode(
        std::shared_ptr<Graph> expression_ptr,
        const std::vector<ArrayNode*>& operands
    );

    NaryExpressionOpNode(Graph&& expression, const std::vector<ArrayNode*>& operands) :
        NaryExpressionOpNode(std::make_shared<Graph>(std::move(expression)), operands) {}
    NaryExpressionOpNode(
        Graph&& expression,
        const std::vector<ArrayNode*>& operands,
        double initial
    ) :
        NaryExpressionOpNode(std::move(expression), operands) {}
    NaryExpressionOpNode(
        Graph&& expression,
        const std::vector<ArrayNode*>& operands,
        ArrayNode* initial
    ) :
        NaryExpressionOpNode(std::move(expression), operands) {}

    /// @copydoc Array::buff()
    double const* buff(const State& state) const override;

    /// Do a "dry run" of the constructor and raise any errors that constructor would
    /// raise.
    static void check(const Graph& expression, std::span<const ArrayNode* const> operands);

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Array::diff()
    std::span<const Update> diff(const State& state) const override;

    /// @copydoc Node::equal_to()
    bool equal_to(const NaryExpressionOpNode& rhs) const override;

    /// Access the underlying shared_ptr holding the Graph.
    /// Modifying the Graph leads to undefined behavior.
    std::shared_ptr<Graph>& expression_ptr() { return expression_ptr_; }

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// @copydoc Array::integral()
    bool integral() const override;

    /// @copydoc Array::max()
    double max() const override;

    /// @copydoc Array::min()
    double min() const override;

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

    /// @copydoc Node::revert()
    void revert(State& state) const override;

    using ArrayOutputMixin::shape;

    std::span<const ssize_t> shape(const State& state) const override;

    using ArrayOutputMixin::size;

    ssize_t size(const State& state) const override;
    ssize_t size_diff(const State& state) const override;
    SizeInfo sizeinfo() const override;

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

    void replace_size_predecessor_(Node* node_ptr);

 private:
    double evaluate_expression_(State& register_) const;

    std::shared_ptr<Graph> expression_ptr_;
    std::vector<ArrayNode*> operands_;

    // Cached fully substituted SizeInfo
    SizeInfo sizeinfo_;
    bool has_sizeinfo_predecessor_;
};

}  // namespace dwave::optimization
