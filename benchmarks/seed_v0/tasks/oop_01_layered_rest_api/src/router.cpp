#include "layers.hpp"

#include <charconv>

namespace api {

Router::Router(std::shared_ptr<UserController> controller) : controller_(std::move(controller)) {}

HttpResponse Router::dispatch(const HttpRequest& req) {
    if (req.method == "POST" && req.path == "/users") {
        return controller_->post_user(req);
    }
    constexpr std::string_view kPrefix = "/users/";
    if (req.method == "GET" && req.path.starts_with(kPrefix)) {
        auto sv = std::string_view(req.path).substr(kPrefix.size());
        int id = 0;
        auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), id);
        if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
            return controller_->get_user(id);
        }
        return {400, R"({"error":"invalid_id"})"};
    }
    return {404, R"({"error":"route_not_found"})"};
}

}  // namespace api
