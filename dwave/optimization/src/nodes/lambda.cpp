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

#include "dwave-optimization/nodes/lambda.hpp"

#include <utility>

#include "_state.hpp"
#include "dwave-optimization/array.hpp"
#include "dwave-optimization/expression.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/nodes/inputs.hpp"
#include "dwave-optimization/state.hpp"

namespace dwave::optimization {

namespace {
class ExpressionOpNodeData_ : public ArrayNodeStateData {
 public:
    explicit ExpressionOpNodeData_(
        const std::span<const ssize_t>& shape,
        std::vector<double>&& values,
        std::vector<Array::const_iterator>&& iterators,
        State&& state
    ) :
        ArrayNodeStateData(std::move(values)),
        shape(shape.begin(), shape.end()),
        iterators(std::move(iterators)),
        register_(std::move(state)) {}

    // Used in the case of a dynamic shape
    std::vector<ssize_t> shape;

    // Used to avoid reallocating memory for predecessor iterators every propagation
    std::vector<Array::const_iterator> iterators;

    State register_;
};
}  // namespace

AccumulateZipNode::AccumulateZipNode(
    std::shared_ptr<Graph> expression_ptr,
    const std::vector<ArrayNode*>& operands,
    array_or_double initial
) :
    ArrayOutputMixin(operands.empty() ? std::span<ssize_t, 0>() : operands[0]->shape()),
    expression_ptr_(std::move(expression_ptr)),
    initial_(initial),
    operands_(operands),
    sizeinfo_(operands.empty() ? SizeInfo(0) : SizeInfo(operands[0]).substitute_fully()),
    has_sizeinfo_predecessor_(true) {
    check(*expression_ptr_, operands, initial_);

    // If our (fully-substituted) SizeInfo points to some Array, that is not this or already a
    // predecessor, add it
    has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and sizeinfo_.array_ptr;
    has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and (sizeinfo_.array_ptr != this);

    if (std::holds_alternative<ArrayNode*>(initial_)) {
        // was checked in check() method
        add_predecessor_(std::get<ArrayNode*>(initial_));
        has_sizeinfo_predecessor_ =
            has_sizeinfo_predecessor_ and (sizeinfo_.array_ptr != std::get<ArrayNode*>(initial_));
    }
    for (const auto& op : operands_) {
        add_predecessor_(op);
        has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and (sizeinfo_.array_ptr != op);
    }

    if (has_sizeinfo_predecessor_) {
        // Our (fully-substituted) SizeInfo points to some (other) Array; add it as a predecessor.
        // SizeInfo::array_ptr points (as it should) to a const Array. We could chase
        // down the predecessors to get a pointer to non-const, but const_cast seems safe enough
        auto* node_ptr = const_cast<Node*>(dynamic_cast<const Node*>(sizeinfo_.array_ptr));
        assert(node_ptr);
        add_predecessor_(node_ptr);
    }
}

double const* AccumulateZipNode::buff(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->buff();
}

void AccumulateZipNode::check(
    const Graph& expression,
    std::span<const ArrayNode* const> operands,
    array_or_double initial
) {
    // First, let's check that the expression is valid
    expression::validate_expression(expression);

    // And that it has at least two inputs (one for previous value, and at least one operand)
    if (expression.num_inputs() < 2) {
        throw std::invalid_argument("expression must have at least two inputs");
    }

    // Check the shape of the initial value
    if (std::holds_alternative<ArrayNode*>(initial)) {
        ArrayNode* initial_node = std::get<ArrayNode*>(initial);
        if (initial_node->ndim() != 0) {
            throw std::invalid_argument(
                "when using a node for the initial value, it must have scalar output"
            );
        }
    }

    // Now we need to check whether the expression is consistent with the operands
    // and the operands are consistent with eachother
    {
        if (operands.empty()) {
            throw std::invalid_argument("must have at least one operands");
        }

        if (static_cast<ssize_t>(operands.size()) + 1 != expression.num_inputs()) {
            throw std::invalid_argument(
                std::string("expression must have one more input than operands, ") +
                "expression.num_inputs()=" + std::to_string(expression.num_inputs()) +
                ", operands.size()=" + std::to_string(operands.size())
            );
        }

        // For array_shape_equal we need Array*, not ArrayNode* so we do a copy.
        // In the future we should consider another overload
        std::vector<const Array*> array_operands;
        for (const ArrayNode* op : operands) array_operands.emplace_back(op);
        if (!array_shape_equal(array_operands)) {
            throw std::invalid_argument("all operands must have the same shape");
        }

        // Make sure the min/max are consistent
        auto operand_inputs = expression.inputs().subspan(1);
        for (ssize_t op_idx = 0, stop = operands.size(); op_idx < stop; ++op_idx) {
            // make sure the values provided by the array don't exceed the values allowed by
            // the expression
            const auto outmin = operands[op_idx]->min();
            const auto outmax = operands[op_idx]->max();
            const auto inmin = operand_inputs[op_idx]->min();
            const auto inmax = operand_inputs[op_idx]->max();

            if (outmin < inmin) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand has minimum smaller than the corresponding "
                    "input in the expression"
                );
            } else if (outmax > inmax) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand has maximum larger than the corresponding "
                    "input in the expression"
                );
            } else if (operand_inputs[op_idx]->integral() && !operands[op_idx]->integral()) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand is not integral, but the corresponding input is integral"
                );
            }
        }

        const auto expmin = expression.objective()->min();
        const auto expmax = expression.objective()->max();
        const auto accmin = expression.inputs()[0]->min();
        const auto accmax = expression.inputs()[0]->max();
        if (expression.inputs()[0]->integral() && !expression.objective()->integral()) {
            throw std::invalid_argument(
                "if expression output can be non-integral, first input must not be integral"
            );
        } else if (expmin < accmin) {
            throw std::invalid_argument(
                "expression output must not have a lower min than the first input"
            );
        } else if (expmax > accmax) {
            throw std::invalid_argument(
                "expression output must not have a higher max than the first input"
            );
        }

        if (std::holds_alternative<ArrayNode*>(initial)) {
            const auto initmin = std::get<ArrayNode*>(initial)->min();
            const auto initmax = std::get<ArrayNode*>(initial)->max();
            if (initmin < accmin) {
                throw std::invalid_argument(
                    "initial value must not have a lower min than the first input"
                );
            }
            if (initmax > accmax) {
                throw std::invalid_argument(
                    "initial value must not have a higher max than the first input"
                );
            }
        } else {
            assert(std::holds_alternative<double>(initial));
            if (std::get<double>(initial) < accmin) {
                throw std::invalid_argument("initial value must not be lower than the first input");
            }
            if (std::get<double>(initial) > accmax) {
                throw std::invalid_argument(
                    "initial value must not be greater than the first input"
                );
            }
        }
    }
}

void AccumulateZipNode::commit(State& state) const {
    data_ptr_<ExpressionOpNodeData_>(state)->commit();
}

std::span<const Update> AccumulateZipNode::diff(const State& state) const {
    auto* data = data_ptr_<ExpressionOpNodeData_>(state);
    return data->diff();
}

double AccumulateZipNode::evaluate_expression_(State& register_) const {
    // First propagate all the nodes
    for (const auto& node_ptr : expression_ptr_->nodes()) {
        node_ptr->propagate(register_);
    }
    // Then commit to clear the diffs
    for (const auto& node_ptr : expression_ptr_->nodes()) {
        node_ptr->commit(register_);
    }
    return expression_ptr_->objective()->view(register_)[0];
}

double AccumulateZipNode::get_initial_value_(const State& state) const {
    if (std::holds_alternative<double>(initial_)) {
        return std::get<double>(initial_);
    } else {
        return std::get<ArrayNode*>(initial_)->view(state)[0];
    }
}

void AccumulateZipNode::initialize_state(State& state) const {
    int node_idx = topological_index();
    assert(node_idx >= 0 && "must be topologically sorted");
    assert(state[node_idx] == nullptr && "already initialized state");

    const ssize_t start_size = operands_[0]->size(state);
    const ssize_t num_args = operands_.size();
    std::vector<double> values;
    State reg;
    reg = expression_ptr_->empty_state();

    std::vector<Array::const_iterator> iterators;
    for (const ArrayNode* array_ptr : operands_) {
        iterators.push_back(array_ptr->begin(state));
    }

    // Initialize the inputs. This ensures that we can call `assign()` on the input
    // nodes in loop below (or in future propagations, if predecessors are dynamic
    // and start empty).
    for (const InputNode* inp : expression_ptr_->inputs()) {
        // This is just an initial value to set the state up, it will be immediately
        // overwritten. Choose a value close to zero instead of using min/max directly
        // in case they are unbounded (set to +/-inf).
        inp->initialize_state(reg, {std::clamp(0.0, inp->min(), inp->max())});
    }

    // Finish the initialization after the input states have been set
    expression_ptr_->initialize_state(reg);

    double val = get_initial_value_(state);

    // Compute the expression for each subsequent index
    for (ssize_t index = 0; index < start_size; ++index) {
        // First input comes from the previous expression
        val = std::clamp(val, accumulate_input_()->min(), accumulate_input_()->max());
        accumulate_input_()->assign(reg, {val});

        for (ssize_t arg_index = 0; arg_index < num_args; ++arg_index) {
            double input_val = *iterators[arg_index];
            operand_inputs_()[arg_index]->assign(reg, std::span<double>(&input_val, 1));
            iterators[arg_index]++;
        }
        val = evaluate_expression_(reg);
        values.push_back(val);
    }

    state[node_idx] = std::make_unique<ExpressionOpNodeData_>(
        operands_[0]->shape(state), std::move(values), std::move(iterators), std::move(reg)
    );
}

bool AccumulateZipNode::equal_to(const AccumulateZipNode& rhs) const {
    // note that we don't have a notion of Graph equality, so we instead
    // just check whether we have the same underlying shared ptr
    return (
        expression_ptr_ == rhs.expression_ptr_ and  //
        operands_ == rhs.operands_ and              //
        initial_ == rhs.initial_
    );
}

bool AccumulateZipNode::integral() const { return expression_ptr_->objective()->integral(); }

double AccumulateZipNode::max() const { return expression_ptr_->objective()->max(); }

double AccumulateZipNode::min() const { return expression_ptr_->objective()->min(); }

std::span<const InputNode* const> AccumulateZipNode::operand_inputs_() const {
    return expression_ptr_->inputs().subspan(1);
}

void AccumulateZipNode::propagate(State& state) const {
    ExpressionOpNodeData_* data = data_ptr_<ExpressionOpNodeData_>(state);
    const ssize_t new_size = operands_[0]->size(state);
    const ssize_t num_args = operands_.size();

    data->iterators.clear();
    for (const ArrayNode* array_ptr : operands_) {
        data->iterators.push_back(array_ptr->begin(state));
    }

    double val = get_initial_value_(state);

    for (ssize_t index = 0; index < new_size; ++index) {
        // First input comes from the previous expression
        val = std::clamp(val, accumulate_input_()->min(), accumulate_input_()->max());
        accumulate_input_()->assign(data->register_, {val});

        for (ssize_t arg_index = 0; arg_index < num_args; ++arg_index) {
            double arg_val = *data->iterators[arg_index];
            operand_inputs_()[arg_index]->assign(data->register_, std::span(&arg_val, 1));
            data->iterators[arg_index]++;
        }
        val = evaluate_expression_(data->register_);

        if (index < data->size()) {
            data->set(index, val);
        } else if (index == data->size()) {
            data->emplace_back(val);
        } else {
            assert(false && "index is too large for current buffer");
            std::unreachable();
        }
    }

    data->trim_to(new_size);

    if (ndim()) data->shape[0] = operands_[0]->shape(state)[0];

    if (data->diff().size()) Node::propagate(state);
}

const InputNode* const AccumulateZipNode::accumulate_input_() const {
    return expression_ptr_->inputs()[0];
}

void AccumulateZipNode::replace_predecessor_(ssize_t index, Node* node_ptr) {
    Node::replace_predecessor_(index, node_ptr);

    assert(0 <= index);
    if (std::holds_alternative<ArrayNode*>(initial_)) {
        if (index == 0) {
            // we're replacing the initial array
            initial_ = dynamic_cast<ArrayNode*>(node_ptr);
            assert(std::get<ArrayNode*>(initial_) != nullptr);
            return;
        }

        // If initial is not the array we're looking for, decrement the index
        // so we can search in operands
        index -= 1;
        assert(0 <= index);
    }

    assert(0 <= index and static_cast<size_t>(index) < operands_.size() + 1);
    if (static_cast<size_t>(index) < operands_.size()) {
        operands_[index] = dynamic_cast<ArrayNode*>(node_ptr);
        assert(operands_[index] != nullptr);
        if (index == 0) {
            sizeinfo_ = SizeInfo(operands_[0]).substitute_fully();
            if (has_sizeinfo_predecessor_) {
                auto* node_ptr = const_cast<Node*>(dynamic_cast<const Node*>(sizeinfo_.array_ptr));
                assert(node_ptr);
                ssize_t num_preds = predecessors().size();
                Node::replace_predecessor_(num_preds - 1, node_ptr);
                replace_size_predecessor_(node_ptr);
            }
        }
    } else {
        assert(has_sizeinfo_predecessor_);
        replace_size_predecessor_(node_ptr);
    }
}

void AccumulateZipNode::replace_size_predecessor_(Node* node_ptr) {
    // We should be dynamic and have a SizeInfo pointing to something
    assert(this->dynamic());
    assert(sizeinfo_.array_ptr != nullptr);

    const auto* array_ptr = dynamic_cast<const Array*>(node_ptr);
    assert(array_ptr);
    // Replace directly on the SizeInfo
    sizeinfo_.array_ptr = array_ptr;
}

void AccumulateZipNode::revert(State& state) const {
    ExpressionOpNodeData_* data = data_ptr_<ExpressionOpNodeData_>(state);
    if (ndim()) data->shape[0] = operands_[0]->shape(state)[0];
    data->revert();
}

std::span<const ssize_t> AccumulateZipNode::shape(const State& state) const {
    return operands_[0]->shape(state);
}

ssize_t AccumulateZipNode::size(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->size();
}

SizeInfo AccumulateZipNode::sizeinfo() const { return this->sizeinfo_; }

ssize_t AccumulateZipNode::size_diff(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->size_diff();
}

NaryExpressionOpNode::NaryExpressionOpNode(
    std::shared_ptr<Graph> expression_ptr,
    const std::vector<ArrayNode*>& operands
) :
    ArrayOutputMixin(operands.empty() ? std::span<ssize_t, 0>() : operands[0]->shape()),
    expression_ptr_(std::move(expression_ptr)),
    operands_(operands),
    sizeinfo_(operands.empty() ? SizeInfo(0) : SizeInfo(operands_[0]).substitute_fully()),
    has_sizeinfo_predecessor_(true) {
    check(*expression_ptr_, operands);

    // If our (fully-substituted) SizeInfo points to some Array, that is not this or already a
    // predecessor, add it
    has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and sizeinfo_.array_ptr;
    has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and (sizeinfo_.array_ptr != this);

    for (const auto& op : operands_) {
        add_predecessor_(op);
        has_sizeinfo_predecessor_ = has_sizeinfo_predecessor_ and (sizeinfo_.array_ptr != op);
    }

    if (has_sizeinfo_predecessor_) {
        // Our (fully-substituted) SizeInfo points to some (other) Array; add it as a predecessor.
        // SizeInfo::array_ptr points (as it should) to a const Array. We could chase
        // down the predecessors to get a pointer to non-const, but const_cast seems safe enough
        auto* node_ptr = const_cast<Node*>(dynamic_cast<const Node*>(sizeinfo_.array_ptr));
        assert(node_ptr);
        add_predecessor_(node_ptr);
    }
}

double const* NaryExpressionOpNode::buff(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->buff();
}

void NaryExpressionOpNode::check(
    const Graph& expression,
    std::span<const ArrayNode* const> operands
) {
    // First, let's check that the expression is valid
    expression::validate_expression(expression);

    // Now we need to check whether the expression is consistent with the operands
    // and the operands are consistent with eachother
    {
        if (operands.empty()) {
            throw std::invalid_argument("must have at least one operands");
        }

        if (static_cast<ssize_t>(operands.size()) != expression.num_inputs()) {
            throw std::invalid_argument(
                std::string("expression must have the same number of inputs as operands, ") +
                "expression.num_inputs()=" + std::to_string(expression.num_inputs()) +
                ", operands.size()=" + std::to_string(operands.size())
            );
        }

        // For array_shape_equal we need Array*, not ArrayNode* so we do a copy.
        // In the future we should consider another overload
        std::vector<const Array*> array_operands;
        for (const ArrayNode* op : operands) array_operands.emplace_back(op);
        if (!array_shape_equal(array_operands)) {
            throw std::invalid_argument("all operands must have the same shape");
        }

        // Make sure the min/max are consistent
        for (ssize_t op_idx = 0, stop = operands.size(); op_idx < stop; ++op_idx) {
            // make sure the values provided by the array don't exceed the values allowed by
            // the expression
            const auto outmin = operands[op_idx]->min();
            const auto outmax = operands[op_idx]->max();
            const auto inmin = expression.inputs()[op_idx]->min();
            const auto inmax = expression.inputs()[op_idx]->max();

            if (outmin < inmin) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand has minimum smaller than the corresponding "
                    "input in the expression"
                );
            } else if (outmax > inmax) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand has maximum larger than the corresponding "
                    "input in the expression"
                );
            } else if (expression.inputs()[op_idx]->integral() && !operands[op_idx]->integral()) {
                throw std::invalid_argument(
                    std::string("the ") + std::to_string(op_idx) +
                    "th operand is not integral, but the corresponding input is integral"
                );
            }
        }
    }
}

void NaryExpressionOpNode::commit(State& state) const {
    data_ptr_<ExpressionOpNodeData_>(state)->commit();
}

std::span<const Update> NaryExpressionOpNode::diff(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->diff();
}

double NaryExpressionOpNode::evaluate_expression_(State& register_) const {
    // First propagate all the nodes
    for (const auto& node_ptr : expression_ptr_->nodes()) {
        node_ptr->propagate(register_);
    }
    // Then commit to clear the diffs
    for (const auto& node_ptr : expression_ptr_->nodes()) {
        node_ptr->commit(register_);
    }
    return expression_ptr_->objective()->view(register_)[0];
}

void NaryExpressionOpNode::initialize_state(State& state) const {
    int node_idx = topological_index();
    assert(node_idx >= 0 && "must be topologically sorted");
    assert(state[node_idx] == nullptr && "already initialized state");

    const ssize_t start_size = operands_[0]->size(state);
    const ssize_t num_args = operands_.size();
    std::vector<double> values;
    State reg;
    reg = expression_ptr_->empty_state();

    std::vector<Array::const_iterator> iterators;
    for (const ArrayNode* array_ptr : operands_) {
        iterators.push_back(array_ptr->begin(state));
    }

    // Initialize the inputs. This ensures that we can call `assign()` on the input
    // nodes in loop below (or in future propagations, if predecessors are dynamic
    // and start empty).
    for (const InputNode* inp : expression_ptr_->inputs()) {
        // This is just an initial value to set the state up, it will be immediately
        // overwritten. Choose a value close to zero instead of using min/max directly
        // in case they are unbounded (set to +/-inf).
        inp->initialize_state(reg, {std::clamp(0.0, inp->min(), inp->max())});
    }

    // Finish the initialization after the input states have been set
    expression_ptr_->initialize_state(reg);

    // Compute the expression for each index
    for (ssize_t index = 0; index < start_size; ++index) {
        for (ssize_t arg_index = 0; arg_index < num_args; ++arg_index) {
            double input_val = *iterators[arg_index];
            expression_ptr_->inputs()[arg_index]->assign(reg, std::span<double>(&input_val, 1));
            iterators[arg_index]++;
        }
        values.push_back(evaluate_expression_(reg));
    }

    state[node_idx] = std::make_unique<ExpressionOpNodeData_>(
        operands_[0]->shape(state), std::move(values), std::move(iterators), std::move(reg)
    );
}

bool NaryExpressionOpNode::equal_to(const NaryExpressionOpNode& rhs) const {
    // note that we don't have a notion of Graph equality, so we instead
    // just check whether we have the same underlying shared ptr
    return (expression_ptr_ == rhs.expression_ptr_ and operands_ == rhs.operands_);
}

bool NaryExpressionOpNode::integral() const { return expression_ptr_->objective()->integral(); }

double NaryExpressionOpNode::max() const { return expression_ptr_->objective()->max(); }

double NaryExpressionOpNode::min() const { return expression_ptr_->objective()->min(); }

void NaryExpressionOpNode::propagate(State& state) const {
    ExpressionOpNodeData_* data = data_ptr_<ExpressionOpNodeData_>(state);
    const ssize_t new_size = operands_[0]->size(state);
    const ssize_t num_args = operands_.size();

    data->iterators.clear();
    for (const ArrayNode* array_ptr : operands_) {
        data->iterators.push_back(array_ptr->begin(state));
    }

    for (ssize_t index = 0; index < new_size; ++index) {
        for (ssize_t arg_index = 0; arg_index < num_args; ++arg_index) {
            double arg_val = *data->iterators[arg_index];
            expression_ptr_->inputs()[arg_index]->assign(data->register_, std::span(&arg_val, 1));
            data->iterators[arg_index]++;
        }
        double val = evaluate_expression_(data->register_);

        if (index < data->size()) {
            data->set(index, val);
        } else if (index == data->size()) {
            data->emplace_back(val);
        } else {
            assert(false && "index is too large for current buffer");
            std::unreachable();
        }
    }

    data->trim_to(new_size);

    if (ndim()) data->shape[0] = operands_[0]->shape(state)[0];

    if (data->diff().size()) Node::propagate(state);
}

void NaryExpressionOpNode::replace_predecessor_(ssize_t index, Node* node_ptr) {
    Node::replace_predecessor_(index, node_ptr);

    assert(0 <= index and static_cast<size_t>(index) < operands_.size() + 1);
    if (static_cast<size_t>(index) < operands_.size()) {
        operands_[index] = dynamic_cast<ArrayNode*>(node_ptr);
        assert(operands_[index] != nullptr);
        if (index == 0) {
            sizeinfo_ = SizeInfo(operands_[0]).substitute_fully();
            if (has_sizeinfo_predecessor_) {
                auto* node_ptr = const_cast<Node*>(dynamic_cast<const Node*>(sizeinfo_.array_ptr));
                assert(node_ptr);
                ssize_t num_preds = predecessors().size();
                Node::replace_predecessor_(num_preds - 1, node_ptr);
                replace_size_predecessor_(node_ptr);
            }
        }
    } else {
        assert(has_sizeinfo_predecessor_);
        replace_size_predecessor_(node_ptr);
    }
}

void NaryExpressionOpNode::replace_size_predecessor_(Node* node_ptr) {
    // We should be dynamic and have a SizeInfo pointing to something
    assert(this->dynamic());
    assert(sizeinfo_.array_ptr != nullptr);

    const auto* array_ptr = dynamic_cast<const Array*>(node_ptr);
    assert(array_ptr);
    // Replace directly on the SizeInfo
    sizeinfo_.array_ptr = array_ptr;
}

void NaryExpressionOpNode::revert(State& state) const {
    ExpressionOpNodeData_* data = data_ptr_<ExpressionOpNodeData_>(state);
    if (ndim()) data->shape[0] = operands_[0]->shape(state)[0];
    data->revert();
}

std::span<const ssize_t> NaryExpressionOpNode::shape(const State& state) const {
    if (not dynamic()) return this->shape();
    return data_ptr_<ExpressionOpNodeData_>(state)->shape;
}

ssize_t NaryExpressionOpNode::size(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->size();
}

SizeInfo NaryExpressionOpNode::sizeinfo() const { return this->sizeinfo_; }

ssize_t NaryExpressionOpNode::size_diff(const State& state) const {
    return data_ptr_<ExpressionOpNodeData_>(state)->size_diff();
}

}  // namespace dwave::optimization
