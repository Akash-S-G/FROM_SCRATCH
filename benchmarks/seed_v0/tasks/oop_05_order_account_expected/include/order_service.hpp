#pragma once

#include "expected.hpp"

#include <memory>
#include <optional>
#include <string>

namespace domain {

enum class DomainError {
    InvalidAmount,
    AccountNotFound,
    InsufficientFunds,
};

struct Account {
    int id = 0;
    long long balance_cents = 0;
};

struct OrderReceipt {
    int order_id = 0;
    int account_id = 0;
    long long charged_cents = 0;
};

class IAccountRepository {
public:
    virtual ~IAccountRepository() = default;
    virtual std::optional<Account> load(int account_id) const = 0;
    virtual void save(const Account& acc) = 0;
};

class OrderService {
public:
    explicit OrderService(std::shared_ptr<IAccountRepository> repo);
    Expected<OrderReceipt, DomainError> place_order(int account_id, long long amount_cents);

private:
    std::shared_ptr<IAccountRepository> repo_;
    int next_order_id_ = 1;
};

}  // namespace domain
