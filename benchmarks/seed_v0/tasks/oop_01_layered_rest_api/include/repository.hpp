#pragma once

#include <optional>
#include <string>

namespace api {

struct UserDto {
    int id = 0;
    std::string name;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

struct HttpResponse {
    int status_code = 200;
    std::string body;
};

class IUserRepository {
public:
    virtual ~IUserRepository() = default;
    virtual int create(const std::string& name) = 0;
    virtual std::optional<UserDto> find_by_id(int id) const = 0;
};

}  // namespace api
