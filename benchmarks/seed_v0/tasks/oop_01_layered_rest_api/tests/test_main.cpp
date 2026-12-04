#include "layers.hpp"

#include <cassert>
#include <nlohmann/json.hpp>

namespace api {
std::shared_ptr<IUserRepository> make_in_memory_user_repo();
}

int main() {
    auto repo = api::make_in_memory_user_repo();
    auto svc = std::make_shared<api::UserService>(repo);
    auto ctrl = std::make_shared<api::UserController>(svc);
    api::Router router(ctrl);

    auto bad = router.dispatch({"POST", "/users", "{bad"});
    assert(bad.status_code == 400);

    auto created = router.dispatch({"POST", "/users", R"({"name":"alice"})"});
    assert(created.status_code == 201);
    int id = nlohmann::json::parse(created.body)["id"].get<int>();

    auto fetched = router.dispatch({"GET", "/users/" + std::to_string(id), ""});
    assert(fetched.status_code == 200);
    assert(nlohmann::json::parse(fetched.body)["name"] == "alice");

    auto missing = router.dispatch({"GET", "/users/999", ""});
    assert(missing.status_code == 404);
    return 0;
}
