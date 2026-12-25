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

#include "dwave-optimization/nodes/search.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "_state.hpp"
#include "dwave-optimization/array.hpp"

namespace dwave::optimization {
namespace {
std::optional<ssize_t> normalize_axis(const Array* array_ptr, std::optional<ssize_t> axis) {
    if (not axis) return std::nullopt;

    const ssize_t ndim = array_ptr->ndim();
    if (*axis < -ndim or ndim <= *axis) {
        throw std::invalid_argument(
            "axis " + std::to_string(*axis) + " is out of bounds for array of dimension " +
            std::to_string(ndim)
        );
    }
    if (*axis < 0) *axis += ndim;
    return axis;
}

std::vector<ssize_t> argmax_shape(const Array* array_ptr, std::optional<ssize_t> axis) {
    if (not axis) return {};

    const ssize_t dim = *normalize_axis(array_ptr, axis);
    if (array_ptr->dynamic() and dim != 0) {
        throw std::invalid_argument("argmax does not support dynamic output shapes");
    }
    std::vector<ssize_t> shape(array_ptr->shape().begin(), array_ptr->shape().end());
    shape.erase(shape.begin() + dim);
    return shape;
}

ValuesInfo values_info(const Array* array_ptr, std::optional<ssize_t> axis) {
    const auto sizeinfo = array_ptr->sizeinfo();
    if (sizeinfo.min.value_or(0) == 0) {
        throw std::invalid_argument("cannot take the argmax of an empty array");
    }

    ssize_t length = sizeinfo.max.value_or(std::numeric_limits<ssize_t>::max());
    if (axis) {
        if (not array_ptr->dynamic()) {
            length = array_ptr->shape()[*axis];
        } else if (sizeinfo.max) {
            // Axis 0 is the only supported search axis for dynamic arrays.
            length /= Array::shape_to_size(array_ptr->shape().subspan(1));
        }
    }
    return {0, static_cast<double>(length - 1), true};
}

struct ArgMaxStateData : ArrayNodeStateData {
    ArgMaxStateData(std::vector<double>&& indices, std::vector<double>&& values) :
        ArrayNodeStateData(std::move(indices)), maxima(std::move(values)), dirty(size(), false) {}

    std::unique_ptr<NodeStateData> copy() const override {
        return std::make_unique<ArgMaxStateData>(*this);
    }

    void set_winner(ssize_t out, ssize_t index, double value) {
        set(out, index);
        maxima.set(out, value);
    }

    void commit() {
        ArrayNodeStateData::commit();
        maxima.commit();
    }

    void revert() {
        ArrayNodeStateData::revert();
        maxima.revert();
    }

    // argmax indices are stored in the inherited `buffer` member and contribute to the output diff
    // `maxima` data buffer tracks the corresponding value
    ArrayStateData maxima;

    // Each dirty output appears once in touched, so only those flags need resetting.
    std::vector<bool> dirty;
    std::vector<ssize_t> touched;
};
}  // namespace

ArgMaxNode::Indexing::Indexing(std::span<const ssize_t> shape, std::optional<ssize_t> axis) noexcept
    :
    n(axis ? shape[*axis] : Array::shape_to_size(shape)),
    inner(axis ? Array::shape_to_size(shape.subspan(*axis + 1)) : 1),
    single_outer(not axis or *axis == 0) {}

ArgMaxNode::ArgMaxNode(ArrayNode* array_ptr, std::optional<ssize_t> axis) :
    ArrayOutputMixin(argmax_shape(array_ptr, axis)),
    array_ptr_(array_ptr),
    axis_(normalize_axis(array_ptr, axis)),
    indexing_(array_ptr_->shape(), axis_),
    values_info_(values_info(array_ptr_, axis_)),
    sizeinfo_(this->size()) {
    add_predecessor_(array_ptr);
}

ssize_t ArgMaxNode::search_length_(const State& state) const {
    if (indexing_.n != Array::DYNAMIC_SIZE) return indexing_.n;
    return axis_ ? array_ptr_->shape(state)[0] : array_ptr_->size(state);
}

void ArgMaxNode::initialize_state(State& state) const {
    auto it = array_ptr_->begin(state);
    const ssize_t n = search_length_(state);
    const ssize_t inner = indexing_.inner;
    const ssize_t outer = this->size() / inner;

    std::vector<double> indices(this->size(), 0);
    std::vector<double> maxima(this->size());

    for (ssize_t o = 0; o < outer; ++o) {
        // Initialize each maximum from the first slice
        for (ssize_t i = 0; i < inner; ++i, ++it) {
            maxima[o * inner + i] = *it;
        }
        // Iterate position k along the search axis to update the initial argmax values/indices
        for (ssize_t k = 1; k < n; ++k) {
            for (ssize_t i = 0; i < inner; ++i, ++it) {
                const double value = *it;
                const ssize_t out = o * inner + i;
                if (value > maxima[out]) {
                    maxima[out] = value;
                    indices[out] = k;
                }
            }
        }
    }
    emplace_data_ptr_<ArgMaxStateData>(state, std::move(indices), std::move(maxima));
}

double const* ArgMaxNode::buff(const State& state) const {
    return data_ptr_<ArgMaxStateData>(state)->buff();
}

void ArgMaxNode::commit(State& state) const { data_ptr_<ArgMaxStateData>(state)->commit(); }

std::span<const Update> ArgMaxNode::diff(const State& state) const {
    return data_ptr_<ArgMaxStateData>(state)->diff();
}

bool ArgMaxNode::equal_to(const ArgMaxNode& rhs) const {
    return array_ptr_ == rhs.array_ptr_ and axis_ == rhs.axis_;
}

bool ArgMaxNode::integral() const { return values_info_.integral; }

double ArgMaxNode::min() const { return values_info_.min; }

double ArgMaxNode::max() const { return values_info_.max; }

void ArgMaxNode::propagate(State& state) const {
    const auto diff = array_ptr_->diff(state);
    if (diff.empty()) return;

    auto* data = data_ptr_<ArgMaxStateData>(state);
    const auto values = array_ptr_->view(state);
    const ssize_t size = array_ptr_->size(state);

    for (const auto& update : diff) {
        const ssize_t out = indexing_.output_index(update.index);
        if (data->dirty[out]) continue;

        const ssize_t k = indexing_.search_axis_index(update.index);
        if (k != data->get(out)) {
            if (update.index >= size) continue;  // Removed non-winner
            const double value = values[update.index];
            if (value < data->maxima.get(out) or
                (value == data->maxima.get(out) and k > data->get(out))) {
                continue;
            }
        }
        data->dirty[out] = true;
        data->touched.push_back(out);
    }

    // NOTE: current implementation does a re-scan for each position that is potentially
    // invalidated. If this ends up being a bottleneck, a more incremental approach
    // can be used to calculate most winners without requiring a re-scan
    const ssize_t n = search_length_(state);
    for (const ssize_t out : data->touched) {
        const ssize_t start = indexing_.search_start(out);
        ssize_t index = 0;
        double maximum = values[start];
        for (ssize_t k = 1; k < n; ++k) {
            const double value = values[start + k * indexing_.inner];
            if (value > maximum) {
                maximum = value;
                index = k;
            }
        }
        data->set_winner(out, index, maximum);
        data->dirty[out] = false;
    }
    data->touched.clear();
}

void ArgMaxNode::replace_predecessor_(ssize_t index, Node* node_ptr) {
    Node::replace_predecessor_(index, node_ptr);

    ArrayNode* array_ptr = dynamic_cast<ArrayNode*>(node_ptr);
    assert(array_ptr != nullptr);
    assert(std::ranges::equal(array_ptr_->shape(), array_ptr->shape()));

    assert(index == 0);
    array_ptr_ = array_ptr;
}

void ArgMaxNode::revert(State& state) const { data_ptr_<ArgMaxStateData>(state)->revert(); }

std::span<const ssize_t> ArgMaxNode::shape(const State& state) const { return this->shape(); }

ssize_t ArgMaxNode::size(const State& state) const {
    return data_ptr_<ArgMaxStateData>(state)->size();
}

ssize_t ArgMaxNode::size_diff(const State& state) const {
    return data_ptr_<ArgMaxStateData>(state)->size_diff();
}
}  // namespace dwave::optimization
