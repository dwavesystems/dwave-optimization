// Copyright 2023 D-Wave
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

#include "dwave-optimization/array.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <ostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dwave-optimization/common.hpp"

namespace dwave::optimization {

SizeInfo::SizeInfo(const Array* array_ptr) :
    array_ptr(array_ptr->dynamic() ? array_ptr : nullptr),
    multiplier(array_ptr->dynamic() ? 1 : 0),
    offset(array_ptr->dynamic() ? 0 : array_ptr->size()),
    min(array_ptr->dynamic() ? std::nullopt : std::make_optional(array_ptr->size())),
    max(array_ptr->dynamic() ? std::nullopt : std::make_optional(array_ptr->size())) {}

SizeInfo::SizeInfo(const Array* array_ptr, std::optional<ssize_t> min, std::optional<ssize_t> max) :
    array_ptr(array_ptr), multiplier(1), offset(0), min(min), max(max) {
    assert(array_ptr->dynamic());
    assert(!min.has_value() || !max.has_value() || *min <= *max);
}

bool SizeInfo::operator==(const SizeInfo& other) const {
    // if one or the other is a fixed number, then this is straightforward
    if (other.multiplier == 0) return *this == other.offset;
    if (this->multiplier == 0) return this->offset == other;

    // if neither is a fixed size, then they should both be pointing to arrays
    // and those arrays should be dynamic
    assert(this->array_ptr);
    assert(other.array_ptr);
    assert(this->array_ptr->dynamic());
    assert(other.array_ptr->dynamic());

    // if they aren't the same array, then we're not equal
    if (this->array_ptr != other.array_ptr) return false;

    return (
        this->multiplier == other.multiplier && this->offset == other.offset &&
        this->min.value_or(0) == other.min.value_or(0) && this->max == other.max
    );
}

SizeInfo SizeInfo::substitute(ssize_t max_depth, bool partial) const {
    if (max_depth <= 0) return *this;

    using limits = std::numeric_limits<ssize_t>;

    // Recursively iterate up to the max_depth
    SizeInfo current = *this;
    for (auto _ : std::ranges::iota_view(0, max_depth)) {
        if (current.array_ptr == nullptr) {
            assert(
                current.min.has_value() and current.max.has_value() and
                current.min.value() == current.max.value() and
                "SizeInfo should either have an associated array or have its min and max be equal"
            );
            return current;
        }

        SizeInfo next = current.array_ptr->sizeinfo();

        // If doing partial substitution and it would change the array_ptr, stop
        if (partial and current.array_ptr != next.array_ptr) return current;

        // Check if substitution will do nothing, and return if so.
        // First do a partial update of the min and max, then check if we need to do the rest.
        if (next.min) {
            next.min =
                std::max<ssize_t>(0, (*next.min * current.multiplier + current.offset).ceil());
        }
        if (next.max) {
            next.max =
                std::max<ssize_t>(0, (*next.max * current.multiplier + current.offset).ceil());
        }
        if (current.array_ptr == next.array_ptr and next.multiplier == 1 and next.offset == 0 and
            current.min.value_or(limits::lowest()) >= next.min.value_or(limits::lowest()) and
            current.max.value_or(limits::max()) <= next.max.value_or(limits::max())) {
            return current;
        }

        next.multiplier *= current.multiplier;
        assert((current.multiplier * next.offset).denominator() == 1);
        next.offset = static_cast<ssize_t>(current.multiplier * next.offset);
        next.offset += current.offset;

        if (next.min and current.min) {
            next.min = std::max<ssize_t>(*next.min, *current.min);
        } else if (current.min) {
            next.min = current.min;
        }

        if (next.max and current.max) {
            next.max = std::min<ssize_t>(*next.max, *current.max);
        } else if (current.max) {
            next.max = current.max;
        }

        // Adjust the minimum based on the offset
        if (next.min and next.max and next.min == next.max) {
            next.offset = *next.min;
            next.multiplier = 0;
        }

        current = std::move(next);
    }

    return current;
}

std::ostream& operator<<(std::ostream& os, const SizeInfo& sizeinfo) {
    if (sizeinfo.multiplier == 0) return os << sizeinfo.offset;

    if (sizeinfo.multiplier != 1) {
        os << sizeinfo.multiplier << " * ";
    }

    os << "<Array at " << sizeinfo.array_ptr << ">.size()";

    if (sizeinfo.offset) {
        os << " + " << sizeinfo.offset;
    }

    if (sizeinfo.min && sizeinfo.max) {
        os << " [min=" << *sizeinfo.min << " max=" << *sizeinfo.max << "]";
    } else if (sizeinfo.min) {
        os << " [min=" << *sizeinfo.min << "]";
    } else if (sizeinfo.max) {
        os << " [max=" << *sizeinfo.max << "]";
    }

    return os;
}

ValuesInfo::ValuesInfo(const Array* array_ptr) :
    min(array_ptr->min()), max(array_ptr->max()), integral(array_ptr->integral()) {}

ValuesInfo::ValuesInfo(std::initializer_list<const Array*> array_ptrs) :
    ValuesInfo(std::vector<const Array*>(array_ptrs)) {}

ValuesInfo::ValuesInfo(std::span<const Array* const> array_ptrs) :
    min(std::ranges::min(array_ptrs | std::views::transform([](const Array* ptr) {
                             return ptr->min();
                         }))),
    max(std::ranges::max(array_ptrs | std::views::transform([](const Array* ptr) {
                             return ptr->max();
                         }))),
    integral(std::ranges::all_of(array_ptrs, [](const Array* ptr) { return ptr->integral(); })) {}

std::ostream& operator<<(std::ostream& os, const Slice& slice) {
    // We could get a lot fancier with this, but for now let's do the simple thing
    return os << "Slice(" << slice.start << ", " << slice.stop << ", " << slice.step << ")";
}

std::ostream& operator<<(std::ostream& os, const Update& update) {
    return os << "Update(" << update.index << ": " << update.old << " -> " << update.value << ")";
}

const std::string& Array::format() const {
    static std::string d = "d";
    return d;
}

std::ostream& operator<<(
    std::ostream& os,
    const std::ranges::subrange<Array::const_iterator, std::default_sentinel_t>& view
) {
    const ssize_t size = view.size();
    os << "View{";
    auto it = view.begin();
    for (ssize_t i = 0, stop = size - 1; i < stop; ++i, ++it) {
        os << *it;
        os << ", ";
    }
    if (size) os << *it;
    os << "}";
    return os;
}

// Helper function for printing shapes in error messages
// It's not efficient but it doesn't need to be
std::string shape_to_string(const std::span<const ssize_t> shape) {
    if (shape.size() == 0) {
        return "()";
    }
    if (shape.size() == 1) {
        return "(" + std::to_string(shape[0]) + ",)";
    }

    std::string out = "(";
    for (std::size_t i = 0, n = shape.size() - 1; i < n; ++i) {
        out += std::to_string(shape[i]) + ", ";
    }
    out += std::to_string(shape.back()) + ")";
    return out;
}

bool array_shape_equal(const std::span<const Array* const> array_ptrs) {
    if (array_ptrs.size() == 0) {
        return false;
    } else if (array_ptrs.size() == 1) {
        return true;
    }

    const Array* first_ptr = array_ptrs[0];
    auto first_size = first_ptr->sizeinfo();
    while (first_size.array_ptr != nullptr && first_size.array_ptr != first_ptr) {
        first_ptr = first_size.array_ptr;
        first_size = first_size.substitute();
    }

    for (const Array* array_ptr : array_ptrs | std::views::drop(1)) {
        auto this_size = array_ptr->sizeinfo();

        if (first_size == this_size) continue;
        if (this_size.array_ptr == nullptr) return false;

        while (this_size.array_ptr != nullptr && this_size.array_ptr != array_ptr) {
            array_ptr = this_size.array_ptr;
            this_size = this_size.substitute();
            if (first_size == this_size) break;
        }

        // Have to check again as it's possible that `this_size.array_ptr` is nullptr
        if (first_size != this_size) return false;
    }

    return true;
}

bool array_shape_equal(const Array* lhs_ptr, const Array* rhs_ptr) {
    return array_shape_equal(std::array<const Array*, 2>{lhs_ptr, rhs_ptr});
}

bool array_shape_equal(const Array& lhs, const Array& rhs) { return array_shape_equal(&lhs, &rhs); }

std::vector<ssize_t> broadcast_index_to(
    std::span<const ssize_t> from_shape,
    std::span<const ssize_t> to_shape
) {
    // Check that it's valid to broadcast from_shape to to_shape. This is expensive
    // so if we wanted to throw rather than assert we should use a less blunt check.
    assert(std::ranges::equal(broadcast_shapes(from_shape, to_shape), to_shape));

    // If we're broadcasting to a size 0 array, then we just return an empty
    // vector because there are no indices to broadcast
    if (std::ranges::contains(to_shape, 0)) return {};

    // The number of dimensions we are inserting.
    // They are all treated as having size 1
    const ssize_t num_leading = std::ssize(to_shape) - std::ssize(from_shape);

    std::vector<ssize_t> offsets{0};

    // We want to avoid many reallocations, so let's do a quick pass to determine
    // the final number of offsets and allocate our vector accordingly
    {
        ssize_t num_offsets = 1;
        for (ssize_t i = 0; i < num_leading; ++i) {
            num_offsets *= to_shape[i];
        }
        for (
            const auto& [from, to] :
            std::views::zip(from_shape, to_shape | std::views::drop(num_leading))
        ) {
            if (to != from) {
                assert(from == 1 and "invalid broadcast");
                num_offsets *= to;
            }
        }
        offsets.reserve(num_offsets);
    }

    ssize_t multiplier = 1;  // the number of indices we need to increment the current row

    // We'd like to use std::views::enumerate() here but as of Nov 2026, still no support
    // in Apple Clang.
    const auto axes = std::views::iota(ssize_t{0}, std::ssize(to_shape));
    for (const auto& [axis, to] : std::views::zip(axes, to_shape) | std::views::reverse) {
        // missing dimensions are treated as having size 1
        const ssize_t from = axis >= num_leading ? from_shape[axis - num_leading] : 1;

        if (from != to) {
            assert(from == 1 and "invalid broadcast");

            // At each step we're multiplying the size of the array by `to`
            const ssize_t current_size = std::ssize(offsets);

            // We could .reserve() to try to avoid the default-initialization, but
            // that slows down transform() lower down so eat that cost.
            offsets.resize(current_size * to);

            // This part stays the same and we use it as the basis for our expansion.
            // Because we alreay did the reserve above, we don't need to worry about
            // a reallocation breaking the view.
            std::span<const ssize_t> head = std::span(offsets).first(current_size);

            for (ssize_t i = 1; i < to; ++i) {
                std::ranges::transform(
                    head,
                    offsets.begin() + i * current_size,
                    [delta = i * multiplier](ssize_t offset) { return offset + delta; }
                );
            }
        }

        multiplier *= to;
    }

    assert(std::ranges::is_sorted(offsets));
    return offsets;
}

// We follow NumPy's broadcasting rules
// See https://numpy.org/doc/stable/user/basics.broadcasting.html
std::vector<ssize_t> broadcast_shapes(
    const std::span<const ssize_t> lhs,
    const std::span<const ssize_t> rhs
) {
    // The resulting number of dimensions is the larger of the two broadcast arrays.
    std::vector<ssize_t> shape(std::max(lhs.size(), rhs.size()));

    // Walk backwards through the shapes, checking for dimension compatibility.
    auto lit = lhs.rbegin();
    const auto lend = lhs.rend();
    auto rit = rhs.rbegin();
    const auto rend = rhs.rend();
    auto sit = shape.rbegin();  // input iterator
    for (; lit != lend && rit != rend; ++lit, ++rit, ++sit) {
        // Two dimensions are compatible if:
        if (*lit == *rit) {
            // they are equal
            *sit = *lit;
        } else if (*lit == 1) {
            // one of them is 1, in which case the other determines the shape
            *sit = *rit;
        } else if (*rit == 1) {
            // one of them is 1, in which case the other determines the shape
            *sit = *lit;
        } else {
            throw std::invalid_argument(
                "operands could not be broadcast together with shapes " + shape_to_string(lhs) +
                " " + shape_to_string(rhs)
            );
        }
    }

    // Missing dimensions are assumed to have size 1
    // Either lit==lend or rit==lend or both, so only one of these for-loops
    // will be entered.
    for (; lit != lend; ++lit, ++sit) {
        *sit = *lit;
    }
    for (; rit != rend; ++rit, ++sit) {
        *sit = *rit;
    }
    assert(sit == shape.rend());

    // Check that we haven't put a dynamic axis anywhere except axis 0
    if (std::ranges::any_of(shape | std::views::drop(1), [](const auto& val) { return val < 0; })) {
        throw std::invalid_argument(
            "operands could not be broadcast together with shapes " + shape_to_string(lhs) + " " +
            shape_to_string(rhs)
        );
    }

    return shape;
}

std::vector<ssize_t> broadcast_strides_to(
    std::span<const ssize_t> from_shape,
    std::span<const ssize_t> from_strides,
    std::span<const ssize_t> to_shape
) {
    auto error_msg = [&]() -> std::string {
        return "cannot broadcast shape " + shape_to_string(from_shape) + " to " +
               shape_to_string(to_shape);
    };

    // First check for consistency between the two from_ arguments.
    if (from_shape.size() != from_strides.size()) {
        throw std::invalid_argument("from_shape and from_strides have different sizes");
    }

    // Next handle the (trivial) case where from_ corresponds to a scalar.
    // In that case all of our strides are 0.
    if (from_shape.empty()) return std::vector<ssize_t>(to_shape.size(), 0);

    if (from_shape.size() > to_shape.size()) {
        throw std::invalid_argument(
            error_msg() + "; cannot broadcast to a smaller number of dimensions"
        );
    }

    assert(to_shape.size() > 0 and from_shape.size() > 0);  // we just checked this
    if (from_shape[0] < 0) {
        // if from_ is dynamic, then to_ must also be dynamic and have the same number of dimensions
        // because otherwise we'd end up with the dynamic axis not in the first position
        if (to_shape[0] >= 0) {
            throw std::invalid_argument(
                error_msg() + "; cannot broadcast a dynamic shape to a fixed shape"
            );
        }
        if (from_shape.size() != to_shape.size()) {
            throw std::invalid_argument(
                error_msg() +
                "; cannot broadcast dynamic shapes with a different number of dimensions"
            );
        }
    } else if (to_shape[0] < 0 and from_shape[0] != 1) {
        throw std::invalid_argument(
            error_msg() + "; cannot broadcast a fixed shape to a dynamic shape"
        );
    }

    // Check that our shapes don't have any negative-sized dimensions (aside from the first)
    if (std::ranges::any_of(from_shape | std::views::drop(1), [](const ssize_t s) {
            return s < 0;
        })) {
        throw std::invalid_argument(error_msg() + "; negative axis size for axis > 0");
    }
    if (std::ranges::any_of(to_shape | std::views::drop(1), [](const ssize_t s) {
            return s < 0;
        })) {
        throw std::invalid_argument(error_msg() + "; negative axis size for axis > 0");
    }

    const ssize_t offset = to_shape.size() - from_shape.size();

    std::vector<ssize_t> to_strides;

    for (ssize_t axis = 0, ndim = to_shape.size(); axis < ndim; ++axis) {
        if (axis < offset) {
            // leading dimensions are all stride 0
            to_strides.emplace_back(0);
        } else if (from_shape[axis - offset] == to_shape[axis]) {
            // to_ and from_ match, so the strides are preserved
            to_strides.emplace_back(from_strides[axis - offset]);
        } else if (from_shape[axis - offset] == 1) {
            // from_ axis has size 1, so we stretch it to match to_
            to_strides.emplace_back(0);
        } else {
            // not compatible!
            throw std::invalid_argument(
                error_msg() + "; cannot broadcast size " +
                std::to_string(from_shape[axis - offset]) + " axis to " +
                std::to_string(to_shape[axis])
            );
        }
    }

    return to_strides;
}

void deduplicate_diff(std::vector<Update>& diff) {
    if (diff.empty()) return;

    std::ranges::stable_sort(diff);

    // Find the index of first non-noop Update. If there are none, leave it as -1
    // to represent no final updates.
    ssize_t new_index = -1;
    for (size_t i = 0; i < diff.size(); ++i) {
        if (!diff[i].identity()) {
            new_index = i;
            break;
        }
    }
    ssize_t start = 1;
    if (new_index > 0) {
        assert(new_index < static_cast<ssize_t>(diff.size()));
        // Move the first non-noop update into the first spot
        diff[0] = diff[new_index];
        start = new_index + 1;
        new_index = 0;
    }

    // For tracking the possible section at the end of removals (which will be
    // present IFF the array is overall shrinking)
    ssize_t removal_section_start = -1;

    if (new_index >= 0) {
        for (size_t i = start; i < diff.size(); ++i) {
            // If the next update is at the same index, "collapse" it into the current one
            if (diff[i].index == diff[new_index].index) {
                diff[new_index].value = diff[i].value;
                continue;
            }

            // Now we do the final processing for the current update.
            if (diff[new_index].null()) {
                // We have finished processing the current update, but both the
                // old and new value are NaN which means it was added and then deleted,
                // and should be discarded.
                // At this point we are done because all updates at following indices
                // should also have been added and deleted.
                new_index--;
                break;
            }

            // Move to the next update only if the final state of the update is not a noop
            if (not diff[i].identity()) {
                // The update at `new_index` is now finalized. Check and note if it is a removal
                if (removal_section_start == -1 and diff[new_index].removed()) {
                    removal_section_start = new_index;
                }

                // Move on to the next update in the original diff
                new_index++;
                diff[new_index] = diff[i];
            }
        }

        // In case the very last value is a place and removal, discard it
        if (new_index >= 0 and diff[new_index].null()) {
            new_index--;
        }
    }

    assert(new_index >= -1);
    assert(new_index + 1 <= static_cast<ssize_t>(diff.size()));

    // Shrink the final diff array if necessary. Since this is always reszing smaller,
    // the value passed to resize doesn't matter (just to avoid implementing a
    // construct_at method for Update)
    diff.resize(new_index + 1, Update::placement(-666, 666));

    if (removal_section_start >= 0) {
        assert([&]() {
            for (const auto& u : diff | std::views::drop(removal_section_start)) {
                if (not u.removed()) return false;
            }
            return true;
        }() and "removal section was found, but not all updates in section are removals");
        std::reverse(diff.begin() + removal_section_start, diff.end());
    }
}

bool is_contiguous(const ssize_t ndim, const ssize_t* shape, const ssize_t* strides) {
    assert(ndim >= 0);
    if (!ndim) return true;  // scalars are contiguous

    ssize_t sd = sizeof(double);
    for (ssize_t i = ndim - 1; i >= 0; --i) {
        const ssize_t dim = shape[i];

        // This method is fine with state-dependent shape/size under the
        // assumption that we only ever allow it on the 0-axis.
        assert(dim >= 0 || i == 0);

        // If dim == 0 then we're contiguous because we're empty
        if (!dim) return true;

        if (dim != 1 && strides[i] != sd) return false;
        sd *= dim;
    }

    return true;
}
bool is_contiguous(std::span<const ssize_t> shape, std::span<const ssize_t> strides) {
    assert(shape.size() == strides.size());
    return is_contiguous(shape.size(), shape.data(), strides.data());
}

bool is_integer(const double& value) {
    static double dummy = 0;
    return std::modf(value, &dummy) == 0.0;
}

std::vector<ssize_t> unravel_index(ssize_t index, std::initializer_list<ssize_t> shape) {
    return unravel_index(index, std::span(shape));
}

std::vector<ssize_t> unravel_index(ssize_t index, std::span<const ssize_t> shape) {
    assert(index >= 0 && "index must be non-negative");  // NumPy raises here so we assert

    std::vector<ssize_t> indices;
    indices.reserve(shape.size());

    if (shape.empty()) {
        assert(index == 0);  // otherwise it's out-of-bounds
        return indices;
    }

    // we'll actually fill in the indices in reverse for simplicity
    for (const ssize_t dim : shape | std::views::drop(1) | std::views::reverse) {
        assert(0 <= dim && "all dimensions except the first must be non-negative");
        indices.emplace_back(index % dim);
        index /= dim;
    }

    // Check if the index is out of bounds for non-dynamic shapes and assert
    assert(shape[0] < 0 || index < shape[0]);

    indices.emplace_back(index);

    std::reverse(indices.begin(), indices.end());
    return indices;
}

ssize_t ravel_multi_index(
    std::initializer_list<ssize_t> multi_index,
    std::initializer_list<ssize_t> shape
) {
    return ravel_multi_index(std::span(multi_index), std::span(shape));
}

ssize_t ravel_multi_index(
    const std::span<const ssize_t> multi_index,
    const std::span<const ssize_t> shape
) {
    assert(multi_index.size() == shape.size() && "mismatched number of dimensions");

    // Handle the empty case
    if (multi_index.empty()) return 0;

    ssize_t index = 0;
    ssize_t multiplier = 1;
    for (ssize_t axis = multi_index.size() - 1; axis >= 0; --axis) {
        assert(
            (!axis || 0 <= shape[axis]) && "all dimensions except the first must be non-negative"
        );

        // NumPy supports "clip" and "wrap" which we could add support for
        // but for now let's just assert.
        assert(0 <= multi_index[axis] && (!axis || multi_index[axis] < shape[axis]));

        index += multi_index[axis] * multiplier;
        multiplier *= shape[axis];
    }

    return index;
}

}  // namespace dwave::optimization
