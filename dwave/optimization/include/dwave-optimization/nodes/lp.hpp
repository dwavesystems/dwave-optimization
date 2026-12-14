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

#include <functional>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/common.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/interval.hpp"
#include "dwave-optimization/state.hpp"

namespace dwave::optimization {

class LinearProgramNodeBase;

/// A logical node that propagates whether or not its predecessor LinearProgram is feasible.
class LinearProgramFeasibleNode : public ScalarOutputMixin<EqualityMixin<ArrayNode>, true> {
 public:
    explicit LinearProgramFeasibleNode(LinearProgramNodeBase* lp_ptr);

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

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

 private:
    const LinearProgramNodeBase* lp_ptr_;
};

class LinearProgramNodeBase : public Node {
 public:
    /// Feasibility tolerance
    static constexpr double feasibility_tolerance() { return 1e-07; }

    /// The value of infinity
    static constexpr double infinity() { return std::numeric_limits<double>::infinity(); }

    /// The default lower bound for variables
    static constexpr double default_lower_bound() { return 0.0; }

    /// The default upper bound for variables
    static constexpr double default_upper_bound() { return infinity(); }

    /// The default lower bound for rows (inequality constraints)
    static constexpr double default_row_lower_bound() { return -infinity(); }

    /// The default upper bound for rows (inequality constraints)
    static constexpr double default_row_upper_bound() { return infinity(); }

    /// Return whether the state is feasible for the LP model.
    virtual bool feasible(const State& state) const = 0;

    /// Return the arguments mapped to predecessor indices
    virtual std::unordered_map<std::string, ssize_t> get_arguments() const = 0;

    /// The minimum and maximum possible values for the state found by the
    /// linear program.
    virtual double max() const = 0;
    virtual double min() const = 0;

    /// Return the objective value. Undefined when the LP is not feasible.
    virtual double objective_value(const State& state) const = 0;

    /// The shape of the state found by the linear program, exactly `(|c|,)`.
    virtual std::span<const ssize_t> shape() const = 0;

    /// Return the solution found by the LP solver. May return an empty span in the case
    /// that the solver did not succeed or the solution is unchanged.
    virtual std::span<const double> solution(const State& state) const = 0;

 protected:
    /// Enforce the rules on the input node(s).
    static void check_input_arguments(
        const ArrayNode* c_ptr,
        const ArrayNode* b_lb_ptr,
        const ArrayNode* A_ptr,
        const ArrayNode* b_ub_ptr,
        const ArrayNode* A_eq_ptr,
        const ArrayNode* b_eq_ptr,
        const ArrayNode* lb_ptr,
        const ArrayNode* ub_ptr
    );
};

/// Node that solves a given LP defined by its predecessors, and outputs the optimal solution
/// (if found).
///
/// Following https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html
/// linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None),
///         callback=None, options=None, x0=None, integrality=None)
class LinearProgramNode : public EqualityMixin<LinearProgramNodeBase, LinearProgramNode> {
 public:
    using linprog_type = std::function<std::vector<double>(
        std::span<const double> c,
        std::span<const double> b_lb,
        std::span<const double> A,
        std::span<const double> b_ub,
        std::span<const double> A_eq,
        std::span<const double> b_eq,
        std::span<const double> lb,
        std::span<const double> ub
    )>;

    /// Construct a LinearProgramNode
    ///
    /// Note: parameter names are chosen to match scipy.optimize.lingprog()
    LinearProgramNode(
        ArrayNode* c_ptr,
        ArrayNode* b_lb_ptr,
        ArrayNode* A_ptr,
        ArrayNode* b_ub_ptr,
        ArrayNode* A_eq_ptr,
        ArrayNode* b_eq_ptr,
        ArrayNode* lb_ptr,
        ArrayNode* ub_ptr,
        linprog_type linprog = linprog_type()
    );

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Node::equal_to()
    bool equal_to(const LinearProgramNode& rhs) const override;

    /// @copydoc LinearProgramNodeBase::feasible()
    bool feasible(const State& state) const override;

    /// @copydoc LinearProgramNodeBase::get_arguments()
    std::unordered_map<std::string, ssize_t> get_arguments() const override;

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// Initialize the state with the given solution
    void initialize_state(State& state, const std::span<const double> solution) const;

    /// @copydoc LinearProgramNodeBase::max()
    double max() const override;

    /// @copydoc LinearProgramNodeBase::min()
    double min() const override;

    /// @copydoc LinearProgramNodeBase::objective_value()
    double objective_value(const State& state) const override;

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

    /// @copydoc Node::revert()
    void revert(State& state) const override;

    /// @copydoc LinearProgramNodeBase::shape()
    std::span<const ssize_t> shape() const override;

    /// @copydoc LinearProgramNodeBase::solution()
    std::span<const double> solution(const State& state) const override;

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

 private:
    /// Read out each of the predecessor arrays and copy the data to `lp`, where
    /// it can be easily passed in to linprog (which expects (contiguous) vectors).
    template <class LPData>
    void readout_predecessor_data(const State& state, LPData& lp) const;

    // The coefficients of the linear objective function to be minimized.
    // minimize c @ x
    // Should never be nullptr
    const ArrayNode* c_ptr_;

    // The inequality constraint matrix and vector.
    // b_lb <= A @ x <= b_ub
    // Either all are nullptr or A and at least one of b_lb/b_ub exist
    const ArrayNode* b_lb_ptr_;
    const ArrayNode* A_ptr_;
    const ArrayNode* b_ub_ptr_;

    // The equality constaint matrix and vector.
    // A_eq @ x == b_eq
    // Either both are nullptr or neither
    const ArrayNode* A_eq_ptr_;
    const ArrayNode* b_eq_ptr_;

    // The bounds on the variables. Can be nullptr, scalar, or size n
    // lb <= x <= ub
    const ArrayNode* lb_ptr_;
    const ArrayNode* ub_ptr_;

    linprog_type linprog_;

    const interval<double> minmax_;
    const ssize_t size_;
};

/// A scalar node that propagates the objective value of the solution found by the
/// LinearProgramNode. Note that the output is undefined if the solution is not feasible.
class LinearProgramObjectiveValueNode : public ScalarOutputMixin<EqualityMixin<ArrayNode>, true> {
 public:
    explicit LinearProgramObjectiveValueNode(LinearProgramNodeBase* lp_ptr);

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// @copydoc Array::integral()
    bool integral() const override { return false; }

    /// @copydoc Array::max()
    double max() const override { return std::numeric_limits<double>::max(); }

    /// @copydoc Array::min()
    double min() const override { return std::numeric_limits<double>::lowest(); }

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

 private:
    const LinearProgramNodeBase* lp_ptr_;
};

/// An array node that propagates the solution found by the LinearProgramNode. Note that the
/// solution may not be feasible or optimial.
class LinearProgramSolutionNode : public ArrayOutputMixin<EqualityMixin<ArrayNode>> {
 public:
    explicit LinearProgramSolutionNode(LinearProgramNodeBase* lp_ptr);

    /// @copydoc Array::buff()
    double const* buff(const State& state) const override;

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Array::diff()
    std::span<const Update> diff(const State& state) const override;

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

    using ArrayOutputMixin::size;

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

 private:
    const LinearProgramNodeBase* lp_ptr_;
};

}  // namespace dwave::optimization
