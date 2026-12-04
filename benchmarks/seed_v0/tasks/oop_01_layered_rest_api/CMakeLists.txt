cmake_minimum_required(VERSION 3.20)
project(oop_01_layered_rest_api LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
    add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
    set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${NLOHMANN_JSON_INCLUDE_DIR}"
    )
endif()

add_library(layered_api STATIC
    src/in_memory_user_repo.cpp
    src/user_service.cpp
    src/user_controller.cpp
    src/router.cpp
)
target_include_directories(layered_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(layered_api PUBLIC nlohmann_json::nlohmann_json)

add_executable(test_runner tests/test_main.cpp)
target_link_libraries(test_runner PRIVATE layered_api)
enable_testing()
add_test(NAME oop_01_test COMMAND test_runner)
