cmake_minimum_required(VERSION 3.20)
project(oop_05_order_account_expected LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(order_domain STATIC src/order_service.cpp)
target_include_directories(order_domain PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_runner tests/test_main.cpp)
target_link_libraries(test_runner PRIVATE order_domain)
enable_testing()
add_test(NAME oop_05_test COMMAND test_runner)
