#pragma once

#include "repository.hpp"

#include <memory>
#include <optional>
#include <string>

namespace api {

class UserService {
public:
    explicit UserService(std::shared_ptr<IUserRepository> repo);
    std::optional<UserDto> register_user(const std::string& name);
    std::optional<UserDto> get_user(int id) const;

private:
    std::shared_ptr<IUserRepository> repo_;
};

class UserController {
public:
    explicit UserController(std::shared_ptr<UserService> service);
    HttpResponse post_user(const HttpRequest& req);
    HttpResponse get_user(int id) const;

private:
    std::shared_ptr<UserService> service_;
};

class Router {
public:
    explicit Router(std::shared_ptr<UserController> controller);
    HttpResponse dispatch(const HttpRequest& req);

private:
    std::shared_ptr<UserController> controller_;
};

}  // namespace api
