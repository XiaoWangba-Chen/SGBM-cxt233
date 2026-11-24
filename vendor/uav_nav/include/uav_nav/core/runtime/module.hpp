#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace uav_nav {

using ModuleId = std::uint32_t;

// Module 是有身份的逻辑对象；线程和调度资源由 Runtime 统一管理。
class Module {
public:
    Module(ModuleId id, std::string name) : id_(id), name_(std::move(name)) {}

    virtual ~Module() = default;

    // 不允许以下调用方式调用函数
    Module(const Module &) = delete;
    Module &operator=(const Module &) = delete;
    Module(Module &&) = delete;
    Module &operator=(Module &&) = delete;

    [[nodiscard]] ModuleId id() const noexcept { return id_; }

    [[nodiscard]] std::string_view name() const noexcept { return name_; }

private:
    ModuleId id_{0};
    std::string name_;
};

} // namespace uav_nav
