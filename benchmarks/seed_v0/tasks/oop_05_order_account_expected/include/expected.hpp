#pragma once

#include <utility>
#include <variant>

namespace domain {

template <typename E>
struct Unexpected {
    E error;
};

template <typename E>
Unexpected<E> unexpected(E err) {
    return Unexpected<E>{std::move(err)};
}

template <typename T, typename E>
class Expected {
public:
    Expected(T val) : storage_(std::move(val)) {}
    Expected(Unexpected<E> err) : storage_(std::move(err.error)) {}

    bool has_value() const { return std::holds_alternative<T>(storage_); }
    explicit operator bool() const { return has_value(); }

    const T& value() const { return std::get<T>(storage_); }
    T& value() { return std::get<T>(storage_); }
    const E& error() const { return std::get<E>(storage_); }

private:
    std::variant<T, E> storage_;
};

}  // namespace domain
