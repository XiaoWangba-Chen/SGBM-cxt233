#include "uav_nav/framework/application/uav_application.hpp"

#include <utility>

namespace uav_nav::framework {

bool UavApplication::configure() {
    // Created 阶段，开始 configure
    if (status_ == UavApplicationStatus::Configured ||
        status_ == UavApplicationStatus::Running) {
        return true;
    }
    if (status_ != UavApplicationStatus::Created) {
        return false;
    }

    if (!system_data_.register_declared_channels(bindings_)) {
        status_ = UavApplicationStatus::Failed;
        return false;
    }

    for (const std::unique_ptr<Component> &component : components_) {
        ComponentContext context{component->describe(), bindings_};
        if (!component->configure(context) || !context.validate()) {
            status_ = UavApplicationStatus::Failed;
            return false;
        }
    }

    for (const std::unique_ptr<Component> &component : components_) {
        TaskRegistrar registrar{scheduler_, component->id(),
                                component->describe()};
        if (!component->register_tasks(registrar) || !registrar.finalize()) {
            status_ = UavApplicationStatus::Failed;
            return false;
        }
    }

    status_ = UavApplicationStatus::Configured;
    return true;
}

bool UavApplication::start() {
    // Configured 阶段，开始 start
    if (status_ == UavApplicationStatus::Created && !configure()) {
        return false;
    }
    if (status_ != UavApplicationStatus::Configured) {
        return false;
    }

    for (std::size_t index = 0; index < components_.size(); ++index) {
        if (!components_[index]->on_start()) {
            started_component_count_ = index;
            status_ = UavApplicationStatus::Failed;
            stop();
            return false;
        }
        started_component_count_ = index + 1;
    }

    if (!scheduler_.start()) {
        status_ = UavApplicationStatus::Failed;
        stop();
        return false;
    }

    status_ = UavApplicationStatus::Running;
    return true;
}

void UavApplication::stop() noexcept {
    // Running 阶段，开始 stop
    if (status_ == UavApplicationStatus::Stopped ||
        status_ == UavApplicationStatus::Created) {
        return;
    }

    // Scheduler.stop() 负责停止生产、唤醒并 join 固定 Worker；随后才释放
    // 用户组件的生命周期回调，保证回调不会再访问已经停止的任务资源。
    scheduler_.stop();
    for (std::size_t index = started_component_count_; index > 0; --index) {
        components_[index - 1]->on_stop();
    }
    started_component_count_ = 0;
    status_ = UavApplicationStatus::Stopped;
}

void UavApplication::join() noexcept { stop(); }

} // namespace uav_nav::framework
