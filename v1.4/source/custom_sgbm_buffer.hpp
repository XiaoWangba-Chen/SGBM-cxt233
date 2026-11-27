#pragma once
#include "custom_sgbm_options.hpp"
#include <cstdlib>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>
namespace ace_unav::sensor::detail {
// Stateless allocator: alignment is an independent experiment, not a precondition
// of the unaligned AVX2 loads. Byte capacity accounting remains explicit.
template <class T> struct SgmAlignedAllocator {
        using value_type = T;
        using is_always_equal = std::true_type;
        SgmAlignedAllocator() noexcept = default;
        template <class U> SgmAlignedAllocator(const SgmAlignedAllocator<U> &) noexcept {}
        T *allocate(std::size_t n) {
            if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::bad_array_new_length();
            void *p = nullptr;
            if (posix_memalign(&p, 32, n * sizeof(T)))
                throw std::bad_alloc();
            return static_cast<T *>(p);
        }
        void deallocate(T *p, std::size_t) noexcept { std::free(p); }
};
template <class T, class U>
bool operator==(SgmAlignedAllocator<T>, SgmAlignedAllocator<U>) noexcept {
    return true;
}
template <class T, class U>
bool operator!=(SgmAlignedAllocator<T>, SgmAlignedAllocator<U>) noexcept {
    return false;
}
template <class T>
using StateBuffer =
    std::vector<T, std::conditional_t<SGM_AVX_ALIGNED, SgmAlignedAllocator<T>, std::allocator<T>>>;
}
