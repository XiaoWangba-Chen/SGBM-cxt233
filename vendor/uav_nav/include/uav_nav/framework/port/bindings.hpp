#pragma once

#include <cstddef>
#include <map>

#include "uav_nav/framework/port/port.hpp"

namespace uav_nav::framework {

[[nodiscard]] inline PortBindStatus
validate_channel_binding(const ChannelTypeInfo &expected,
                         const ChannelTypeInfo &actual) noexcept {
    if (expected.id != actual.id) {
        return PortBindStatus::ChannelMismatch;
    }
    if (expected.value_type != actual.value_type ||
        expected.container_type != actual.container_type) {
        return PortBindStatus::TypeMismatch;
    }
    if (expected.storage != actual.storage) {
        return PortBindStatus::StorageMismatch;
    }
    if (expected.access != actual.access) {
        return PortBindStatus::AccessMismatch;
    }
    return PortBindStatus::Bound;
}

// PortBindingTable 只在启动组装阶段使用；绑定成功后，Port 直接保存容器引用。
class PortBindingTable {
    public:
        PortBindingTable() = default;

        PortBindingTable(const PortBindingTable &) = delete;
        PortBindingTable &operator=(const PortBindingTable &) = delete;
        PortBindingTable(PortBindingTable &&) = delete;
        PortBindingTable &operator=(PortBindingTable &&) = delete;

        template <typename Channel>
        [[nodiscard]] PortBindResult
        register_channel(typename Channel::container_type &container) {
            const ChannelTypeInfo info = channel_type_info<Channel>();
            const bool inserted =
                channels_.emplace(info.id, Entry{info, &container, 0, 0}).second;

            return PortBindResult{inserted ? PortBindStatus::Bound
                                        : PortBindStatus::DuplicateChannel};
        }

        template <typename Channel>
        [[nodiscard]] PortBindResult bind(ReadPort<Channel> &port) {
            if (port.is_bound()) {
                return PortBindResult{PortBindStatus::AlreadyBound};
            }

            const ChannelTypeInfo expected = channel_type_info<Channel>();
            const auto found = channels_.find(expected.id);
            if (found == channels_.end()) {
                return PortBindResult{PortBindStatus::MissingChannel};
            }

            Entry &entry = found->second;
            const PortBindStatus compatibility =
                validate_channel_binding(expected, entry.info);
            if (compatibility != PortBindStatus::Bound) {
                return PortBindResult{compatibility};
            }
            if (!allows_multiple_readers(entry.info.access) &&
                entry.reader_count > 0) {
                return PortBindResult{PortBindStatus::DuplicateReader};
            }

            port.bind(
                *static_cast<typename Channel::container_type *>(entry.container));
            ++entry.reader_count;
            return PortBindResult{PortBindStatus::Bound};
        }

        template <typename Channel>
        [[nodiscard]] PortBindResult bind(WritePort<Channel> &port) {
            if (port.is_bound()) {
                return PortBindResult{PortBindStatus::AlreadyBound};
            }

            const ChannelTypeInfo expected = channel_type_info<Channel>();
            const auto found = channels_.find(expected.id);
            if (found == channels_.end()) {
                return PortBindResult{PortBindStatus::MissingChannel};
            }

            Entry &entry = found->second;
            const PortBindStatus compatibility =
                validate_channel_binding(expected, entry.info);
            if (compatibility != PortBindStatus::Bound) {
                return PortBindResult{compatibility};
            }
            if (entry.info.access == ChannelAccess::ReadOnlyMultipleReader) {
                return PortBindResult{PortBindStatus::AccessMismatch};
            }
            if (entry.writer_count > 0) {
                return PortBindResult{PortBindStatus::DuplicateWriter};
            }

            port.bind(
                *static_cast<typename Channel::container_type *>(entry.container));
            ++entry.writer_count;
            return PortBindResult{PortBindStatus::Bound};
        }

        [[nodiscard]] bool has_channel(ChannelId id) const noexcept {
            return channels_.find(id) != channels_.end();
        }

        [[nodiscard]] std::size_t channel_count() const noexcept {
            return channels_.size();
        }

    private:
        struct Entry {
            ChannelTypeInfo info;
            void *container{nullptr};
            std::size_t reader_count{0};
            std::size_t writer_count{0};
        };

        [[nodiscard]] static constexpr bool
        allows_multiple_readers(ChannelAccess access) noexcept {
            return access == ChannelAccess::SingleWriterMultipleReader ||
                   access == ChannelAccess::ReadOnlyMultipleReader;
        }

        std::map<ChannelId, Entry> channels_;
};

} // namespace uav_nav::framework
