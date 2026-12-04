#include "event_bus.hpp"

#include <algorithm>

namespace bus {

SubscriptionGuard::SubscriptionGuard(std::weak_ptr<EventBus> bus, std::type_index type, std::uint64_t id)
    : bus_(std::move(bus)), type_(type), id_(id) {}

SubscriptionGuard::~SubscriptionGuard() {
    release();
}

SubscriptionGuard::SubscriptionGuard(SubscriptionGuard&& other) noexcept
    : bus_(std::move(other.bus_)), type_(other.type_), id_(other.id_) {
    other.id_ = 0;
}

SubscriptionGuard& SubscriptionGuard::operator=(SubscriptionGuard&& other) noexcept {
    if (this != &other) {
        release();
        bus_ = std::move(other.bus_);
        type_ = other.type_;
        id_ = other.id_;
        other.id_ = 0;
    }
    return *this;
}

void SubscriptionGuard::release() {
    if (id_ != 0) {
        if (auto locked = bus_.lock()) {
            locked->unsubscribe(type_, id_);
        }
        id_ = 0;
    }
}

void EventBus::unsubscribe(std::type_index type, std::uint64_t id) {
    std::lock_guard lock(mu_);
    auto it = handlers_.find(type);
    if (it == handlers_.end()) return;
    auto& vec = it->second;
    vec.erase(
        std::remove_if(vec.begin(), vec.end(), [id](const Entry& e) { return e.id == id; }),
        vec.end());
}

}  // namespace bus
