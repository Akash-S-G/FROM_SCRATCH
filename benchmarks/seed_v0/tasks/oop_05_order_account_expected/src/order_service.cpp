#include "order_service.hpp"

namespace domain {

OrderService::OrderService(std::shared_ptr<IAccountRepository> repo) : repo_(std::move(repo)) {}

Expected<OrderReceipt, DomainError> OrderService::place_order(int account_id, long long amount_cents) {
    if (amount_cents <= 0) {
        return unexpected(DomainError::InvalidAmount);
    }
    auto acc = repo_->load(account_id);
    if (!acc) {
        return unexpected(DomainError::AccountNotFound);
    }
    if (acc->balance_cents < amount_cents) {
        return unexpected(DomainError::InsufficientFunds);
    }
    acc->balance_cents -= amount_cents;
    repo_->save(*acc);
    return OrderReceipt{next_order_id_++, account_id, amount_cents};
}

}  // namespace domain
