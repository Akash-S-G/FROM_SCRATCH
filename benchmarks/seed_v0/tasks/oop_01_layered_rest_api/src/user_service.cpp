#include "layers.hpp"

namespace api {

UserService::UserService(std::shared_ptr<IUserRepository> repo) : repo_(std::move(repo)) {}

std::optional<UserDto> UserService::register_user(const std::string& name) {
    if (name.empty()) return std::nullopt;
    int id = repo_->create(name);
    return repo_->find_by_id(id);
}

std::optional<UserDto> UserService::get_user(int id) const {
    if (id <= 0) return std::nullopt;
    return repo_->find_by_id(id);
}

}  // namespace api
