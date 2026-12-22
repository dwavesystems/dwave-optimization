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

#include <optional>
#include <span>

#include "dwave-optimization/array.hpp"
#include "dwave-optimization/graph.hpp"
#include "dwave-optimization/state.hpp"

namespace dwave::optimization {

class ArgMaxNode : public ArrayOutputMixin<EqualityMixin<ArrayNode, ArgMaxNode>> {
 public:
    ArgMaxNode(ArrayNode* array_ptr, std::optional<ssize_t> axis);

    /// The normalized search axis, or nullopt for a flattened search.
    std::optional<ssize_t> axis() const { return axis_; }

    /// @copydoc Array::buff()
    double const* buff(const State& state) const override;

    /// @copydoc Node::commit()
    void commit(State& state) const override;

    /// @copydoc Array::diff()
    std::span<const Update> diff(const State& state) const override;

    /// @copydoc Node::equal_to()
    bool equal_to(const ArgMaxNode& rhs) const override;

    /// @copydoc Node::initialize_state()
    void initialize_state(State& state) const override;

    /// @copydoc Array::integral()
    bool integral() const override;

    /// @copydoc Array::min()
    double min() const override;

    /// @copydoc Array::max()
    double max() const override;

    /// @copydoc Node::propagate()
    void propagate(State& state) const override;

    /// @copydoc Node::revert()
    void revert(State& state) const override;

    using ArrayOutputMixin::shape;

    /// @copydoc Array::shape()
    std::span<const ssize_t> shape(const State& state) const override;

    using ArrayOutputMixin::size;

    /// @copydoc Array::size()
    ssize_t size(const State& state) const override;

    /// @copydoc Array::size_diff()
    ssize_t size_diff(const State& state) const override;

    /// @copydoc Array::sizeinfo()
    SizeInfo sizeinfo() const override { return sizeinfo_; }

 protected:
    void replace_predecessor_(ssize_t index, Node* node_ptr) override;

 private:
    // Collapse the shape to (outer, n, inner), where outer and inner are the products
    // of the dimensions before and after the search axis, respectively.
    struct Indexing {
        Indexing(std::span<const ssize_t> shape, std::optional<ssize_t> axis) noexcept;

        // Index of a predecessor element in the collapsed "outer" dimension
        constexpr ssize_t outer_index(const ssize_t predecessor_index) const noexcept {
            return single_outer ? 0 : predecessor_index / (n * inner);
        }

        // Output index corresponding to the given predecessor element index
        constexpr ssize_t output_index(const ssize_t predecessor_index) const noexcept {
            return outer_index(predecessor_index) * inner + predecessor_index % inner;
        }

        // Removed rows retain their original index even after a dynamic input shrinks.
        constexpr ssize_t search_axis_index(const ssize_t predecessor_index) const noexcept {
            const ssize_t row = predecessor_index / inner;
            return single_outer ? row : row - outer_index(predecessor_index) * n;
        }

        // First predecessor index belonging to a given output position
        constexpr ssize_t search_start(const ssize_t output_index) const noexcept {
            if (single_outer) return output_index;
            return (output_index / inner) * n * inner + output_index % inner;
        }

        const ssize_t n;  // Array::DYNAMIC_SIZE for dynamic predecessors
        const ssize_t inner;
        const bool single_outer;
    };

    ssize_t search_length_(const State& state) const;

    const Array* array_ptr_;
    const std::optional<ssize_t> axis_;
    const Indexing indexing_;
    const ValuesInfo values_info_;
    const SizeInfo sizeinfo_;
};
}  // namespace dwave::optimization
