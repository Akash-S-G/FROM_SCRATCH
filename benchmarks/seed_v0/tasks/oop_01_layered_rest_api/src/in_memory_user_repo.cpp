#include "repository.hpp"

#include <memory>
#include <unordered_map>

namespace api {

class InMemoryUserRepository final : public IUserRepository {
public:
    int create(const std::string& name) override {
        int id = next_id_++;
        users_[id] = UserDto{id, name};
        return id;
    }

    std::optional<UserDto> find_by_id(int id) const override {
        auto it = users_.find(id);
        if (it == users_.end()) return std::nullopt;
        return it->second;
    }

private:
    int next_id_ = 1;
    std::unordered_map<int, UserDto> users_;
};

std::shared_ptr<IUserRepository> make_in_memory_user_repo() {
    return std::make_shared<InMemoryUserRepository>();
}

}  // namespace api
