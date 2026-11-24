#pragma once

#include <cstdint>

namespace uav_nav {

// Sequence 是核心容器和唤醒元信息使用的通用单调序号，不代表任何具体领域对象。
using Sequence = std::uint64_t;

} // namespace uav_nav
