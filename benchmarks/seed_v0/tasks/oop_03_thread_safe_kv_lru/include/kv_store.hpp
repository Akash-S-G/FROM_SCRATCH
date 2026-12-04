#pragma once

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace kv {

class IEvictionPolicy {
public:
    virtual ~IEvictionPolicy() = default;
    virtual void on_access(const std::string& key) = 0;
    virtual void on_insert(const std::string& key) = 0;
    virtual void on_erase(const std::string& key) = 0;
    virtual std::optional<std::string> evict_candidate() = 0;
};

class LruEvictionPolicy final : public IEvictionPolicy {
public:
    void on_access(const std::string& key) override;
    void on_insert(const std::string& key) override;
    void on_erase(const std::string& key) override;
    std::optional<std::string> evict_candidate() override;

private:
    std::list<std::string> order_;
    std::unordered_map<std::string, std::list<std::string>::iterator> index_;
};

class ThreadSafeKvStore {
public:
    ThreadSafeKvStore(std::size_t capacity, std::unique_ptr<IEvictionPolicy> policy);
    void put(const std::string& key, const std::string& value);
    std::optional<std::string> get(const std::string& key);
    std::size_t size() const;

private:
    std::size_t capacity_;
    std::unique_ptr<IEvictionPolicy> policy_;
    std::unordered_map<std::string, std::string> data_;
    mutable std::mutex mu_;
};

}  // namespace kv
