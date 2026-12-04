#include "event_bus.hpp"

#include <cassert>
#include <string>

struct OrderCreated {
    int order_id;
    double total;
};

int main() {
    auto event_bus = std::make_shared<bus::EventBus>();
    int calls = 0;
    double last_total = 0.0;

    {
        auto guard = event_bus->subscribe<OrderCreated>([&](const OrderCreated& ev) {
            ++calls;
            last_total = ev.total;
        });
        event_bus->publish(OrderCreated{101, 49.5});
        assert(calls == 1);
        assert(last_total == 49.5);
    }  // guard destroyed -> auto-unsubscribes

    event_bus->publish(OrderCreated{102, 99.0});
    assert(calls == 1);
    return 0;
}
