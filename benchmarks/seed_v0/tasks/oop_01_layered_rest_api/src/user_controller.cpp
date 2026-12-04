#include "layers.hpp"

#include <nlohmann/json.hpp>

namespace api {

UserController::UserController(std::shared_ptr<UserService> service) : service_(std::move(service)) {}

HttpResponse UserController::post_user(const HttpRequest& req) {
    auto j = nlohmann::json::parse(req.body, nullptr, false);
    if (j.is_discarded() || !j.contains("name") || !j["name"].is_string()) {
        return {400, nlohmann::json{{"error", "invalid_body"}}.dump()};
    }
    auto created = service_->register_user(j["name"].get<std::string>());
    if (!created) {
        return {422, nlohmann::json{{"error", "empty_name"}}.dump()};
    }
    return {201, nlohmann::json{{"id", created->id}, {"name", created->name}}.dump()};
}

HttpResponse UserController::get_user(int id) const {
    auto user = service_->get_user(id);
    if (!user) {
        return {404, nlohmann::json{{"error", "not_found"}}.dump()};
    }
    return {200, nlohmann::json{{"id", user->id}, {"name", user->name}}.dump()};
}

}  // namespace api
