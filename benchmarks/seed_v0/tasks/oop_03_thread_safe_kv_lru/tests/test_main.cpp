#include "kv_store.hpp"

#include <cassert>
#include <thread>
#include <vector>

int main() {
    kv::ThreadSafeKvStore store(2, std::make_unique<kv::LruEvictionPolicy>());
    store.put("a", "1");
    store.put("b", "2");
    assert(store.get("a") == "1");
    store.put("c", "3");  // evicts "b"
    assert(!store.get("b").has_value());
    assert(store.get("c") == "3");

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&store, t]() {
            for (int i = 0; i < 50; ++i) {
                store.put("k" + std::to_string((t + i) % 3), "v");
                (void)store.get("k0");
            }
        });
    }
    for (auto& th : threads) th.join();
    assert(store.size() <= 2);
    return 0;
}
