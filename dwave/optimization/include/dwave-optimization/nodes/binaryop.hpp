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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/common.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/interval.hpp"
#include "dwave-optimization/operator.hpp"
#include "dwave-optimization/state.hpp"

namespace dwave::optimization {

template <class BinaryOp>
class BinaryOpNode : public ArrayOutputMixin<EqualityMixin<ArrayNode, BinaryOpNode<BinaryOp>>> {
 public:
    BinaryOpNode(BinaryOp&& op, ArrayNode* lhs_ptr, ArrayNode* rhs_ptr) :
        ArrayOutputMixin<EqualityMixin<ArrayNode, BinaryOpNode<BinaryOp>>>(
            broadcast_shapes(lhs_ptr->shape(), rhs_ptr->shape())
        ),
        op(std::move(op)),
        operands_({lhs_ptr, rhs_ptr}),
        domain_(calculate_domain_(this->op, operands_[0], operands_[1])),
        integral_(calculate_integral_(this->op, operands_[0], operands_[1])),
        sizeinfo_(calculate_sizeinfo_(shape(), operands_[0], operands_[1])),
        has_sizeinfo_predecessor_(false) {
        if constexpr (std::same_as<BinaryOp, op::binary_expression_op>) {
            // Check that the integrality of the predecessor and the expression match
            if ((this->op.domain_integrality()[0] and not lhs_ptr->integral()) or
                (this->op.domain_integrality()[1] and not rhs_ptr->integral())) {
                throw std::invalid_argument(
                    "Predecessor must be integral if the expression input is integral"
                );
            }
        }

        this->add_predecessor_(lhs_ptr);
        this->add_predecessor_(rhs_ptr);
        if (sizeinfo_.array_ptr and sizeinfo_.array_ptr != lhs_ptr and
            sizeinfo_.array_ptr != rhs_ptr) {
            // If our (fully-substituted) SizeInfo points to some Array that is not already a
            // predecessor, add it as a predecessor.
            has_sizeinfo_predecessor_ = true;
            // SizeInfo::array_ptr points (as it should) to a const Array. We could chase down the
            // predecessors to get a pointer to non-const, but const_cast seems safe enough
            auto* node_ptr = const_cast<Node*>(dynamic_cast<const Node*>(sizeinfo_.array_ptr));
            assert(node_ptr);
            this->add_predecessor_(node_ptr);
        }
    }

    BinaryOpNode(ArrayNode* lhs_ptr, ArrayNode* rhs_ptr)
        requires(std::default_initializable<BinaryOp>)
        : BinaryOpNode({}, lhs_ptr, rhs_ptr) {}

    /// @copydoc Array::buff()
    const double* buff(const State& state) const override;

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Array::diff()
    std::span<const Update> diff(const State& state) const override;

    /// Two BinaryOpNodes are equal if they have the same operation and the
    /// same predecessors. If the BinaryOp is commutative, then permutations
    /// of predecessors are allowed.
    bool equal_to(const BinaryOpNode& rhs) const override {
        if (op != rhs.op) return false;

        if constexpr (BinaryOp::commutative) {
            return std::ranges::is_permutation(operands_, rhs.operands_);
        } else {
            return std::ranges::equal(operands_, rhs.operands_);
        }
    }

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// @copydoc Array::integral()
    bool integral() const override { return integral_; }

    /// @copydoc Array::max()
    double max() const override { return domain_.supremum; }

    /// @copydoc Array::min()
    double min() const override { return domain_.infimum; }

    /// The predecessors of the operation, as Array*.
    std::span<Array* const> operands() {
        assert(
            this->predecessors().size() == operands_.size() or
            this->predecessors().size() == operands_.size() + 1
        );
        return operands_;
    }
    std::span<const Array* const> operands() const {
        assert(this->predecessors().size() == operands_.size());
        return operands_;
    }

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

    /// @copydoc Node::revert()
    void revert(State& state) const override;

    /// @copydoc Array::shape()
    std::span<const ssize_t> shape(const State& state) const override;
    using ArrayOutputMixin<EqualityMixin<ArrayNode, BinaryOpNode<BinaryOp>>>::shape;

    /// @copydoc Array::size()
    ssize_t size(const State& state) const override;
    using ArrayOutputMixin<EqualityMixin<ArrayNode, BinaryOpNode<BinaryOp>>>::size;

    /// @copydoc Array::size_diff()
    ssize_t size_diff(const State& state) const override;

    /// @copydoc Array::sizeinfo()
    SizeInfo sizeinfo() const override { return this->sizeinfo_; }

    [[no_unique_address]] BinaryOp op;

 private:
    static interval<double> calculate_domain_(
        const BinaryOp& op,
        const Array* lhs_ptr,
        const Array* rhs_ptr
    ) {
        auto lhs_enclosure = interval<double>(lhs_ptr->min(), lhs_ptr->max());
        auto rhs_enclosure = interval<double>(rhs_ptr->min(), rhs_ptr->max());

        // We'd like to use the integer overloads of our various operators to
        // calculate the domains in the case of integral predecessors. But unfortunately
        // that would lead to incorrect bounds in many cases. So instead we call out an
        // enumerated list of exceptions here.

        if constexpr (std::same_as<BinaryOp, op::divide>) {
            // If we're doing division by a node that can be represented in the
            // long long range, then we use that overload instead

            // Get the smallest/largest value that can be cast from `double` to `long long`.
            using LL = std::numeric_limits<long long>;
            constexpr double min = static_cast<double>(LL::lowest());
            constexpr double max = static_cast<double>(LL::max() / 2 + 1) * 2;

            // check whether we're safely integral - that is that we can cast the
            // min/max to `long long`.
            if (rhs_ptr->integral() and min <= rhs_ptr->min() and rhs_ptr->max() <= max) {
                auto rhs_enclosure = interval<long long>(rhs_ptr->min(), rhs_ptr->max());
                return op(lhs_enclosure, rhs_enclosure);
            }
        }

        if (not(lhs_enclosure <= op.template domain<double>()[0] and
                rhs_enclosure <= op.template domain<double>()[1])) {
            throw std::invalid_argument(
                "Predecessor has output range that is not contained with the domain of one "
                "of the operator's operands"
            );
        }

        return op(lhs_enclosure, rhs_enclosure);
    }

    static bool calculate_integral_(
        const BinaryOp& op,
        const Array* lhs_ptr,
        const Array* rhs_ptr
    ) {
        // For now, we query binary_expression_op whether it's integral because it always returns a
        // double on invocation
        if constexpr (std::same_as<BinaryOp, op::binary_expression_op>) return op.integral();

        // Otherwise we assume that the integer and double overloads of the operator
        // correspond closely enough that we can use the integer overloads to
        // determine the integrality of the output.
        // For very large integral double (exceeding the range of long long)
        // this assumption doesn't hold, but neither does the notion of integrality.
        if (lhs_ptr->integral() and rhs_ptr->integral()) {
            return std::integral<decltype(op((long long){}, (long long){}))>;
        } else if (lhs_ptr->integral()) {
            return std::integral<decltype(op((long long){}, double{}))>;
        } else if (rhs_ptr->integral()) {
            return std::integral<decltype(op(double{}, (long long){}))>;
        } else {
            return std::integral<decltype(op(double{}, double{}))>;
        }
    }

    // Determine the size of the resulting array.
    // Raises an error if they are incompatible.
    // Requires that lhs and rhs be broadcastable.
    static SizeInfo calculate_sizeinfo_(
        std::span<const ssize_t> shape,
        const Array* lhs_ptr,
        const Array* rhs_ptr
    ) {
        // Full SizeInfo substitution can be expensive. Lets not do it more than we have to.
        // However, if lhs or rhs is not dynamic, substitution is cheap (at most depth 1) -
        // Thus, in all paths through this function we either need the fully substituted SizeInfo
        // anyway or its cheap to calculate.
        SizeInfo lhs_sizeinfo = lhs_ptr->sizeinfo().substitute_fully();
        SizeInfo rhs_sizeinfo = rhs_ptr->sizeinfo().substitute_fully();

        // Do some checks to ensure these array nodes can be used together with this op
        // We support limited broadcasting - one side must be a scalar.
        // If one size is a scalar, we also support dynamic arrays.
        // Otherwise both arrays must be the same shape and not be dynamic
        if (lhs_ptr->size() == 1 or rhs_ptr->size() == 1) {
            // This is allowed. Note that in this case, since `broadcast_shapes()`
            // was called prior to `calculate_values_minmax()` in the constructor
            // of this node, we do not need to check `lhs_ptr->shape()` against
            // `rhs_ptr->shape()` since `broadcast_shapes()` has certified that we
            // can broadcast safely.
        } else if (lhs_sizeinfo != rhs_sizeinfo) {
            throw std::invalid_argument("arrays must have the same size or one must be a scalar");
        } else if (
            lhs_ptr->shape().size() != rhs_ptr->shape().size() or
            not std::equal(
                lhs_ptr->shape().begin(), lhs_ptr->shape().end(), rhs_ptr->shape().begin()
            )
        ) {
            throw std::invalid_argument("arrays must have the same shape or one must be a scalar");
        }

        // If the shape isn't dynamic, then the size if fixed and so is SizeInfo
        if (shape.empty() or 0 <= shape[0]) {
            return SizeInfo(std::ranges::fold_left(shape, ssize_t{1}, op::multiply{}));
        }

        if (lhs_ptr->dynamic() and rhs_ptr->dynamic()) {
            assert(lhs_sizeinfo == rhs_sizeinfo);
            return lhs_sizeinfo;
        } else if (lhs_ptr->dynamic()) {
            assert(rhs_ptr->size() == 1);
            return lhs_sizeinfo;
        } else if (rhs_ptr->dynamic()) {
            assert(lhs_ptr->size() == 1);
            return rhs_sizeinfo;
        }

        // not possible for us to be dynamic and none of our predecessors to be
        assert(false and "not implemeted");
        std::unreachable();
    }

    void replace_predecessor_(ssize_t previous_index, Node* node_ptr) override;

    void replace_size_predecessor_(Node* node_ptr);

    // There are redundant, because we could dynamic_cast each time from
    // predecessors(), but this is more performant
    std::array<Array*, 2> operands_;

    const interval<double> domain_;  // the range of possible output values
    const bool integral_;            // whether the node will always output integral values

    // Cached fully-substituted SizeInfo
    SizeInfo sizeinfo_;
    bool has_sizeinfo_predecessor_;
};

// We follow NumPy naming convention rather than C++ to distinguish between
// binary operations and reduce operations.
// https://numpy.org/doc/stable/reference/routines.math.html
using AddNode = BinaryOpNode<op::add>;
extern template class BinaryOpNode<op::add>;

using AndNode = BinaryOpNode<op::logical_and>;
extern template class BinaryOpNode<op::logical_and>;

using BinaryExpressionOpNode = BinaryOpNode<op::binary_expression_op>;
extern template class BinaryOpNode<op::binary_expression_op>;

using DivideNode = BinaryOpNode<op::divide>;
extern template class BinaryOpNode<op::divide>;

using EqualNode = BinaryOpNode<op::equal>;
extern template class BinaryOpNode<op::equal>;

using LessEqualNode = BinaryOpNode<op::less_equal>;
extern template class BinaryOpNode<op::less_equal>;

using MaximumNode = BinaryOpNode<op::maximum>;
extern template class BinaryOpNode<op::maximum>;

using MinimumNode = BinaryOpNode<op::minimum>;
extern template class BinaryOpNode<op::minimum>;

using ModulusNode = BinaryOpNode<op::remainder>;
extern template class BinaryOpNode<op::remainder>;

using MultiplyNode = BinaryOpNode<op::multiply>;
extern template class BinaryOpNode<op::multiply>;

using OrNode = BinaryOpNode<op::logical_or>;
extern template class BinaryOpNode<op::logical_or>;

using SubtractNode = BinaryOpNode<op::subtract>;
extern template class BinaryOpNode<op::subtract>;

using XorNode = BinaryOpNode<op::logical_xor>;
extern template class BinaryOpNode<op::logical_xor>;

}  // namespace dwave::optimization
