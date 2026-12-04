#include "kv_store.hpp"

namespace kv {

void LruEvictionPolicy::on_access(const std::string& key) {
    auto it = index_.find(key);
    if (it == index_.end()) return;
    order_.splice(order_.begin(), order_, it->second);
}

void LruEvictionPolicy::on_insert(const std::string& key) {
    auto it = index_.find(key);
    if (it != index_.end()) {
        order_.splice(order_.begin(), order_, it->second);
        return;
    }
    order_.push_front(key);
    index_[key] = order_.begin();
}

void LruEvictionPolicy::on_erase(const std::string& key) {
    auto it = index_.find(key);
    if (it == index_.end()) return;
    order_.erase(it->second);
    index_.erase(it);
}

std::optional<std::string> LruEvictionPolicy::evict_candidate() {
    if (order_.empty()) return std::nullopt;
    std::string victim = order_.back();
    order_.pop_back();
    index_.erase(victim);
    return victim;
}

}  // namespace kv
