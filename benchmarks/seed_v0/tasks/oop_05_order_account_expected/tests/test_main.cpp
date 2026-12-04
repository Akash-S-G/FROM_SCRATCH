#include "order_service.hpp"

#include <cassert>
#include <unordered_map>

namespace {

class MockAccountRepo final : public domain::IAccountRepository {
public:
    std::unordered_map<int, domain::Account> accounts;
    int save_calls = 0;

    std::optional<domain::Account> load(int account_id) const override {
        auto it = accounts.find(account_id);
        if (it == accounts.end()) return std::nullopt;
        return it->second;
    }

    void save(const domain::Account& acc) override {
        ++save_calls;
        accounts[acc.id] = acc;
    }
};

}  // namespace

int main() {
    auto repo = std::make_shared<MockAccountRepo>();
    repo->accounts[7] = domain::Account{7, 5000};
    domain::OrderService svc(repo);

    auto bad_amt = svc.place_order(7, 0);
    assert(!bad_amt && bad_amt.error() == domain::DomainError::InvalidAmount);

    auto missing = svc.place_order(99, 100);
    assert(!missing && missing.error() == domain::DomainError::AccountNotFound);

    auto low = svc.place_order(7, 9000);
    assert(!low && low.error() == domain::DomainError::InsufficientFunds);

    auto ok = svc.place_order(7, 1500);
    assert(ok && ok.value().charged_cents == 1500);
    assert(repo->save_calls == 1);
    assert(repo->accounts[7].balance_cents == 3500);
    return 0;
}
