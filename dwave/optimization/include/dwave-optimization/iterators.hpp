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
#include <cassert>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

#include "dwave-optimization/common.hpp"
#include "dwave-optimization/typing.hpp"

namespace dwave::optimization {

template <class T>
concept shape_like = std::ranges::sized_range<T> and std::ranges::random_access_range<T> and
                     std::signed_integral<std::ranges::range_value_t<T>>;

// developer note: In many places it ends up being much faster to use a for-loop over shape/strides
// than to use more abstract methods such as std::equals().
// At least when tested with gcc13.
// Probably because we're doing a very simple, contiguous operations.

/// Multi-dimensional, reinterpreting iterator for iterating over arrays.
///
/// `To` specifies the `value_type` of the iterator.
/// `From` specifies the type of the underlying buffer. `void` means that the type
/// is specified at run-time.
template <typename To, typename From = To>
requires(
    DType<std::remove_const_t<To>> and            // const is OK
    OptionalDType<std::remove_const_t<From>> and  // const is OK
    // Cannot create an output iterator when From != To
    (std::is_const_v<To> or std::same_as<To, From>)
) class BufferIterator {
 public:
    /// The type of the underlying buffer being iterated over.
    using buffer_type = From;

    /// The type of values that can be obtained by dereferencing the iterator.
    using value_type = std::remove_const_t<To>;

    /// The type that can be used to identify distance between iterators.
    using difference_type = std::ptrdiff_t;

    /// Defines a pointer to the type iterated over.
    /// `void` when BufferIterator is not an output iterator.
    using pointer = std::conditional_t<std::same_as<const To, const From>, To*, void>;

    /// The reference type. Is only a reference when To matches From.
    using reference = std::conditional_t<std::same_as<const To, const From>, To&, value_type>;

    // We satisfy the iterator_concept but not the iterator_category for a
    // random access iterator. We're not even a forward iterator! Because we
    // don't always return a reference type when dereferenced.
    using iterator_concept = std::random_access_iterator_tag;

    /// BufferIterator is not defined for 0-dimensional iteration.
    /// This factory handles that case by promoting 0-dimensional arrays (i.e.,
    /// scalars) to 1-dimensional length-1 arrays.
    static BufferIterator atleast_1d(
        DTypeLike auto* ptr,
        std::span<const ssize_t> shape,
        std::span<const ssize_t> strides
    ) {
        assert(shape.size() == strides.size());
        if (shape.empty()) {
            return BufferIterator(
                ptr, std::span<const ssize_t>({1}), std::span<const ssize_t>({0})
            );
        }

        return BufferIterator(ptr, shape, strides);
    }

    /// Default constructor.
    BufferIterator() = default;

    /// Copy constructor
    BufferIterator(const BufferIterator& other) :
        ptr_(other.ptr_), format_(other.format_), ndim_(other.ndim_), shapeinfo_(other.shapeinfo_) {
        assert(ndim_ >= 1);

        if (INLINE_NDIM_ < ndim_) [[unlikely]] {
            shapeinfo_.heap_ = new ssize_t[3 * ndim_];
            std::copy_n(other.shapeinfo_.heap_, 3 * ndim_, shapeinfo_.heap_);
        }
    }

    /// Move constructor
    BufferIterator(BufferIterator&& other) noexcept :
        ptr_(std::exchange(other.ptr_, nullptr)),
        format_(std::exchange(other.format_, FormatCharacter::double_)),
        ndim_(std::exchange(other.ndim_, 1)),
        shapeinfo_(std::exchange(other.shapeinfo_, {.inline_ = {}})) {}

    /// Construct a `BufferIterator` from a pointer, shape, and strides.
    BufferIterator(DTypeLike auto* ptr, ssize_t ndim, const ssize_t* shape, const ssize_t* strides)
        requires(std::convertible_to<decltype(ptr), From*>)
        : ptr_(ptr), format_(format_of<decltype(*ptr)>()), ndim_(ndim), shapeinfo_() {
        assert(ndim_ >= 1);

        if (ndim_ <= INLINE_NDIM_) [[likely]] {
            for (ssize_t axis = 0, ndim = ndim_; axis < ndim; ++axis) {
                shapeinfo_.inline_[axis] = shape[axis];
                shapeinfo_.inline_[axis + INLINE_NDIM_] = strides[axis];
                shapeinfo_.inline_[axis + 2 * INLINE_NDIM_] = 0;
            }
        } else {
            shapeinfo_.heap_ = new ssize_t[3 * ndim_];
            for (ssize_t axis = 0, ndim = ndim_; axis < ndim; ++axis) {
                shapeinfo_.heap_[axis] = shape[axis];
                shapeinfo_.heap_[axis + ndim_] = strides[axis];
                shapeinfo_.heap_[axis + 2 * ndim_] = 0;
            }
        }

        // there is an edge case where if the shape contains any zeros we want our
        // loc to point to the end because we're an empty iterator
        for (ssize_t axis = 0, ndim = ndim_; axis < ndim; ++axis) {
            if (shape[axis] == 0) {
                loc_()[0] = shape[0];
                break;
            }
        }
    }

    /// Convenience constructor when using shape/strides specified as spans (or things that can
    /// be read using a span).
    BufferIterator(
        DTypeLike auto* ptr,
        std::span<const ssize_t> shape,
        std::span<const ssize_t> strides
    ) requires(std::convertible_to<decltype(ptr), From*>)
        : BufferIterator(ptr, shape.size(), shape.data(), strides.data()) {
        assert(std::ranges::size(shape) == std::ranges::size(strides));
    }

    /// Copy assignment.
    BufferIterator& operator=(const BufferIterator& other) {
        // Update the ndim_, handling the pointer management.
        // Avoid allocating and reallocating if we can.
        if (ndim_ != other.ndim_) {
            // We do this first because the allocations might potentially throw
            // and we want to avoid leaving ourselves in an invalid state.
            ssize_t* heap = INLINE_NDIM_ < other.ndim_ ? new ssize_t[3 * other.ndim_] : nullptr;

            // Everything after this should be noexcept.

            // Now deallocate our own heap if we're holding one
            if (INLINE_NDIM_ < ndim_) delete[] shapeinfo_.heap_;

            // Assign the new heap (if needed)
            if (heap) shapeinfo_.heap_ = heap;

            // Finally, fix our dimensions
            ndim_ = other.ndim_;
        }

        ptr_ = other.ptr_;
        format_ = other.format_;

        // Copy the shapeinfo block.
        if (ndim_ <= INLINE_NDIM_) {
            shapeinfo_ = other.shapeinfo_;
        } else {
            std::copy_n(other.shapeinfo_.heap_, 3 * ndim_, shapeinfo_.heap_);
        }

        return *this;
    }

    /// Move assignment
    BufferIterator& operator=(BufferIterator&& other) noexcept {
        swap(*this, other);
        return *this;
    }

    /// Destructor
    ~BufferIterator() noexcept {
        if (INLINE_NDIM_ < ndim_) [[unlikely]] {
            delete[] shapeinfo_.heap_;
        }
    }

    /// Dereference the iterator. When `To` matches `From` this can return
    /// a reference, otherwise it returns a value.
    reference operator*() const noexcept {
        if constexpr (std::same_as<const To, const From>) {
            return *ptr_;
        } else {
            return value_(ptr_);
        }
    }

    /// Access the value of the iterator at the given offset
    reference operator[](difference_type index) const noexcept {
        // We want to avoid constructing a new iterator here, so we advance
        // just the pointer.
        From* ptr = ptr_;
        increment_impl_<false>(index, &ptr, loc_());
        if constexpr (std::same_as<const To, const From>) {
            return *ptr;
        } else {
            return value_(ptr);
        }
    }

    /// Preincrement operator.
    BufferIterator& operator++() { return *this += 1; }

    /// Postincrement operator.
    BufferIterator operator++(int) {
        BufferIterator tmp = *this;
        ++(*this);
        return tmp;
    }

    /// Predecrement operator.
    BufferIterator& operator--() { return *this -= 1; }

    /// Postdecrement operator.
    BufferIterator operator--(int) {
        BufferIterator tmp = *this;
        --(*this);
        return tmp;
    }

    /// Increment the iterator by `rhs` steps.
    BufferIterator& operator+=(difference_type rhs) {
        increment_impl_<true>(rhs, &ptr_, loc_());
        return *this;
    }

    /// Increment the iterator in multiple dimensions. Note that this does not
    /// roll over!
    template <shape_like Shape>
    BufferIterator& operator+=(Shape&& rhs) {
        increment_multi_(std::forward<Shape>(rhs));
        return *this;
    }
    BufferIterator& operator+=(std::initializer_list<std::ptrdiff_t> rhs) {
        return (*this) += std::span(rhs);
    }

    /// Decrement the iterator by `rhs` steps.
    BufferIterator& operator-=(difference_type rhs) { return *this += -rhs; }

    /// Equality comparison between two buffer iterators.
    /// Not defined when they don't have the same size and shape!
    friend bool operator==(const BufferIterator& lhs, const BufferIterator& rhs) {
        // Check that lhs and rhs are consistent with each other.
        assert(lhs.ndim_ == rhs.ndim_);
        assert(std::ranges::equal(lhs.shape(), rhs.shape()));
        assert(std::ranges::equal(lhs.strides(), rhs.strides()));

        const ssize_t* lhs_loc = lhs.loc_();
        const ssize_t* rhs_loc = rhs.loc_();
        for (ssize_t axis = 0; axis < lhs.ndim_; ++axis) {
            if (lhs_loc[axis] != rhs_loc[axis]) return false;
        }

        assert(lhs.ptr_ == rhs.ptr_);
        return true;
    }

    /// Equality comparison between the iterator and the default sentinel
    friend bool operator==(const BufferIterator& lhs, std::default_sentinel_t) {
        assert(0 < lhs.ndim_);
        assert(lhs.shape_()[0] >= 0 && "only defined for non-dynamic shapes");
        return lhs.loc_()[0] >= lhs.shape_()[0];
    }

    /// Three-way comparison between two iterators.
    friend std::strong_ordering operator<=>(const BufferIterator& lhs, const BufferIterator& rhs) {
        // Check that lhs and rhs are consistent with each other.
        assert(lhs.ndim_ == rhs.ndim_);
        assert(std::ranges::equal(lhs.shape(), rhs.shape()));
        assert(std::ranges::equal(lhs.strides(), rhs.strides()));

        const ssize_t* lhs_loc = lhs.loc_();
        const ssize_t* rhs_loc = rhs.loc_();
        for (ssize_t axis = 0; axis < lhs.ndim_; ++axis) {
            if (lhs_loc[axis] != rhs_loc[axis]) return lhs_loc[axis] <=> rhs_loc[axis];
        }

        assert(lhs.ptr_ == rhs.ptr_);
        return std::strong_ordering::equal;
    }

    /// Return an iterator pointing to the location `rhs` steps from `lhs`.
    friend BufferIterator operator+(BufferIterator lhs, difference_type rhs) {
        lhs += rhs;
        return lhs;
    }

    /// Return an iterator pointing to the location `lhs` steps from `rhs`.
    friend BufferIterator operator+(difference_type lhs, BufferIterator rhs) {
        rhs += lhs;
        return rhs;
    }

    /// Return an iterator pointing to the location `rhs` steps from `lhs`, where `rhs` is
    /// a multi-index. Note that this does not roll over!
    friend BufferIterator operator+(BufferIterator lhs, shape_like auto&& rhs) {
        lhs += rhs;
        return lhs;
    }

    /// Return an iterator pointing to the location `rhs` steps before `lhs`.
    friend BufferIterator operator-(BufferIterator lhs, difference_type rhs) {
        lhs -= rhs;
        return lhs;
    }

    /// Return the number of times we would need to increment `rhs` in order to reach `lhs`.
    friend difference_type operator-(const BufferIterator& lhs, const BufferIterator& rhs) {
        // Check that lhs and rhs are consistent with each other.
        assert(lhs.ndim_ == rhs.ndim_);
        assert(std::ranges::equal(lhs.shape(), rhs.shape()));
        assert(std::ranges::equal(lhs.strides(), rhs.strides()));

        // calculate the difference in steps based on the respective locs
        difference_type difference = 0;
        difference_type step = 1;
        const ssize_t* lhs_loc = lhs.loc_();
        const ssize_t* rhs_loc = rhs.loc_();
        const ssize_t* lhs_shape = lhs.shape_();
        for (ssize_t axis = lhs.ndim_ - 1; axis >= 0; --axis) {
            difference += (lhs_loc[axis] - rhs_loc[axis]) * step;
            step *= lhs_shape[axis];
        }

        return difference;
    }

    /// Return the number of steps from `rhs` to the end.
    friend difference_type operator-(std::default_sentinel_t, const BufferIterator& rhs) {
        assert(0 < rhs.ndim_);
        difference_type difference = 0;
        difference_type step = 1;
        const ssize_t* rhs_loc = rhs.loc_();
        const ssize_t* rhs_shape = rhs.shape_();
        for (ssize_t axis = rhs.ndim_ - 1; axis > 0; --axis) {
            difference -= rhs_loc[axis] * step;
            step *= rhs_shape[axis];
        }
        difference += (rhs_shape[0] - rhs_loc[0]) * step;

        return difference;
    }

    /// Return the number of steps from end to `rhs`.
    friend difference_type operator-(const BufferIterator& lhs, std::default_sentinel_t) {
        return -(std::default_sentinel - lhs);
    }

    /// Return the location in the shaped array that the iterator currently points to.
    std::span<const ssize_t> location() const { return std::span<const ssize_t>(loc_(), ndim_); }

    /// The shape of the array.
    std::span<const ssize_t> shape() const { return std::span<const ssize_t>(shape_(), ndim_); }

    /// The strides over the array the iterator is using.
    std::span<const ssize_t> strides() const { return std::span<const ssize_t>(strides_(), ndim_); }

    friend void swap(BufferIterator& lhs, BufferIterator& rhs) noexcept {
        std::swap(lhs.ptr_, rhs.ptr_);
        std::swap(lhs.format_, rhs.format_);
        std::swap(lhs.ndim_, rhs.ndim_);
        std::swap(lhs.shapeinfo_, rhs.shapeinfo_);
    }

 private:
    void increment_multi_(shape_like auto&& multi_increment) {
        assert(static_cast<ssize_t>(std::ranges::size(multi_increment)) == ndim_);

        // multi_increment[...] is technically undefined, so we create an iterator
        // we can access instead
        const auto increments = std::ranges::begin(multi_increment);

        std::ptrdiff_t offset = 0;  // the number of bytes we need to move

        ssize_t* loc = loc_();
        const ssize_t* strides = strides_();
        for (ssize_t axis = 0, ndim = ndim_; axis < ndim; ++axis) {
            // Make sure the new loc is in range, otherwise this function is undefined!
            assert([&]() {
                if (axis == 0) return true;  // we allow out of bounds on axis 0
                ssize_t new_loc = loc_()[axis] + increments[axis];
                return 0 <= new_loc and new_loc < shape_()[axis];
            }());

            offset += strides[axis] * increments[axis];
            loc[axis] += increments[axis];
        }

        using ptr_type = std::conditional<std::is_const<From>::value, const char*, char*>::type;
        ptr_ = reinterpret_cast<From*>(reinterpret_cast<ptr_type>(ptr_) + offset);
    }

    // This method has a confusing signature! But this way we avoid a lot of code duplication.
    // Args:
    //   `n` is the number of steps to increment
    //   `ptr` is a pointer to the pointer we wish to update to point to the new location.
    //     it is always modified.
    //   `loc` the current location in the array as a multi-index. It is only updated if
    //     `UpdateLoc` is `true`.
    template <bool UpdateLoc>
    void increment_impl_(
        const ssize_t n,
        From** const ptr,
        std::conditional<UpdateLoc, ssize_t* const, const ssize_t* const>::type loc
    ) const {
        if (n == 0) return;  // no increments to apply, exit early

        assert(ndim_ > 0);  // negative ndim is not defined

        // working from right-to-left, figure out how many steps in each
        // axis. We handle axis 0 as a special case

        const ssize_t* shape = shape_();
        const ssize_t* strides = strides_();

        std::ptrdiff_t offset = 0;  // the number of bytes we need to move

        // We'll be using std::div() over ssize_t, so we'll store our
        // current location in the struct returned by it.
        // Unfortunately std::div() is not templated, but overloaded,
        // so we use decltype instead.
        decltype(std::div(ssize_t(), ssize_t())) qr;
        qr.quot = n;
        qr.rem = 0;

        for (ssize_t axis = ndim_ - 1; axis >= 1; --axis) {
            // An array that has a dimension of size 0 is one where begin == end.
            // Therefore incrementing by anything except 0 (already handled) is
            // undefined.
            assert(0 < shape[axis]);

            // A bit of sanity checking on our location
            // We can go "beyond" the relevant memory on the 0th axis, but
            // otherwise the location must be nonnegative and strictly less
            // than the size in that dimension.
            assert(0 <= loc[axis]);
            assert(loc[axis] < shape[axis]);

            // if we're partway through the axis, we shift to
            // the beginning by adding the number of steps to the total
            // that we want to go, and updating the offset accordingly
            if (loc[axis]) {
                qr.quot += loc[axis];
                offset -= loc[axis] * strides[axis];
                // loc[axis] = 0;  // overwritten later, so skip resetting the loc
            }

            // now, the number of steps might be more than our axis
            // can support, so we do a div
            qr = std::div(qr.quot, shape[axis]);

            // adjust so that the remainder is positive
            if (qr.rem < 0) {
                qr.quot -= 1;
                qr.rem += shape[axis];
            }

            // finally adjust our location and offset
            if constexpr (UpdateLoc) loc[axis] = qr.rem;
            offset += qr.rem * strides[axis];
            // qr.rem = 0;  // overwritten later, so skip resetting the .rem

            // if there's nothing left to do then exit early
            if (qr.quot == 0) break;
        }

        offset += qr.quot * strides[0];
        if constexpr (UpdateLoc) loc[0] += qr.quot;

        using ptr_type = std::conditional<std::is_const<From>::value, const char*, char*>::type;
        *ptr = reinterpret_cast<From*>(reinterpret_cast<ptr_type>(*ptr) + offset);
    }

    ssize_t* loc_() {
        if (ndim_ <= INLINE_NDIM_) {
            return shapeinfo_.inline_ + 2 * INLINE_NDIM_;
        } else {
            return shapeinfo_.heap_ + 2 * ndim_;
        }
    }
    const ssize_t* loc_() const {
        if (ndim_ <= INLINE_NDIM_) {
            return shapeinfo_.inline_ + 2 * INLINE_NDIM_;
        } else {
            return shapeinfo_.heap_ + 2 * ndim_;
        }
    }

    const ssize_t* shape_() const {
        if (ndim_ <= INLINE_NDIM_) {
            return shapeinfo_.inline_;
        } else {
            return shapeinfo_.heap_;
        }
    }

    const ssize_t* strides_() const {
        if (ndim_ <= INLINE_NDIM_) {
            return shapeinfo_.inline_ + INLINE_NDIM_;
        } else {
            return shapeinfo_.heap_ + ndim_;
        }
    }

    /// Return the current value at the pointer as a copy.
    value_type value_(From* ptr) const noexcept {
        if constexpr (DType<std::remove_const_t<From>>) {
            // In this case we know at compile-time what type we're converting from
            return *ptr;
        } else if constexpr (std::same_as<const From, const void>) {
            // In this case we need to do some switch behavior at runtime
            switch (format_) {
                case FormatCharacter::float_:
                    return *static_cast<const float*>(ptr);
                case FormatCharacter::double_:
                    return *static_cast<const double*>(ptr);
                case FormatCharacter::bool_:
                    return *static_cast<const bool*>(ptr);
                case FormatCharacter::signedchar_:
                    return *static_cast<const signed char*>(ptr);
                case FormatCharacter::int_:
                    return *static_cast<const int*>(ptr);
                case FormatCharacter::short_:
                    return *static_cast<const signed short*>(ptr);
                case FormatCharacter::long_:
                    return *static_cast<const signed long*>(ptr);
                case FormatCharacter::longlong_:
                    return *static_cast<const signed long long*>(ptr);
            }
            assert(false and "unexpected format character");
            std::unreachable();
        } else {
            static_assert(false, "unexpected buffer type");
        }
    }

    From* ptr_ = nullptr;

    // A format character indicating the type of the buffer we're iterating over.
    // We store this regardless of whether the format is known at compile-time or not.
    FormatCharacter format_ = FormatCharacter::double_;

    static constexpr ssize_t INLINE_NDIM_ = 2;
    ssize_t ndim_ = 1;  // default to an empty 1D iterator
    union {
        ssize_t inline_[INLINE_NDIM_ * 3];
        ssize_t* heap_;
    } shapeinfo_ = {.inline_{}};
};

}  // namespace dwave::optimization
