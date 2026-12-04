#include "kv_store.hpp"

namespace kv {

ThreadSafeKvStore::ThreadSafeKvStore(std::size_t capacity, std::unique_ptr<IEvictionPolicy> policy)
    : capacity_(capacity), policy_(std::move(policy)) {}

void ThreadSafeKvStore::put(const std::string& key, const std::string& value) {
    std::lock_guard lock(mu_);
    if (capacity_ == 0) return;
    auto it = data_.find(key);
    if (it != data_.end()) {
        it->second = value;
        policy_->on_access(key);
        return;
    }
    if (data_.size() >= capacity_) {
        if (auto victim = policy_->evict_candidate()) {
            data_.erase(*victim);
        }
    }
    data_[key] = value;
    policy_->on_insert(key);
}

std::optional<std::string> ThreadSafeKvStore::get(const std::string& key) {
    std::lock_guard lock(mu_);
    auto it = data_.find(key);
    if (it == data_.end()) return std::nullopt;
    policy_->on_access(key);
    return it->second;
}

std::size_t ThreadSafeKvStore::size() const {
    std::lock_guard lock(mu_);
    return data_.size();
}

}  // namespace kv
