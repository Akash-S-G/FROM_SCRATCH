#pragma once

#include <any>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <typeindex>
#include <unordered_map>
#include <vector>

namespace bus {

class EventBus;

class SubscriptionGuard {
public:
    SubscriptionGuard() = default;
    SubscriptionGuard(std::weak_ptr<EventBus> bus, std::type_index type, std::uint64_t id);
    ~SubscriptionGuard();

    SubscriptionGuard(const SubscriptionGuard&) = delete;
    SubscriptionGuard& operator=(const SubscriptionGuard&) = delete;
    SubscriptionGuard(SubscriptionGuard&& other) noexcept;
    SubscriptionGuard& operator=(SubscriptionGuard&& other) noexcept;

    void release();

private:
    std::weak_ptr<EventBus> bus_;
    std::type_index type_{typeid(void)};
    std::uint64_t id_ = 0;
};

class EventBus : public std::enable_shared_from_this<EventBus> {
public:
    template <typename EventT>
    SubscriptionGuard subscribe(std::function<void(const EventT&)> handler) {
        std::lock_guard lock(mu_);
        std::uint64_t id = ++next_id_;
        std::type_index ti(typeid(EventT));
        auto wrapper = [h = std::move(handler)](const std::any& payload) {
            h(std::any_cast<const EventT&>(payload));
        };
        handlers_[ti].push_back({id, std::move(wrapper)});
        return SubscriptionGuard(weak_from_this(), ti, id);
    }

    template <typename EventT>
    void publish(const EventT& event) const {
        std::vector<std::function<void(const std::any&)>> copy;
        {
            std::lock_guard lock(mu_);
            auto it = handlers_.find(std::type_index(typeid(EventT)));
            if (it == handlers_.end()) return;
            for (const auto& entry : it->second) copy.push_back(entry.fn);
        }
        std::any payload(event);
        for (const auto& fn : copy) fn(payload);
    }

    void unsubscribe(std::type_index type, std::uint64_t id);

private:
    struct Entry {
        std::uint64_t id;
        std::function<void(const std::any&)> fn;
    };
    mutable std::mutex mu_;
    std::uint64_t next_id_ = 0;
    std::unordered_map<std::type_index, std::vector<Entry>> handlers_;
};

}  // namespace bus
