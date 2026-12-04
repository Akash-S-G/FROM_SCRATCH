cmake_minimum_required(VERSION 3.20)
project(oop_03_thread_safe_kv_lru LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(kv_store STATIC src/lru_policy.cpp src/kv_store.cpp)
target_include_directories(kv_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_store PUBLIC Threads::Threads)

add_executable(test_runner tests/test_main.cpp)
target_link_libraries(test_runner PRIVATE kv_store)
enable_testing()
add_test(NAME oop_03_test COMMAND test_runner)
