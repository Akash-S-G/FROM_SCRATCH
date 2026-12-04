cmake_minimum_required(VERSION 3.20)
project(oop_04_pubsub_event_bus LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(event_bus STATIC src/event_bus.cpp)
target_include_directories(event_bus PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_runner tests/test_main.cpp)
target_link_libraries(test_runner PRIVATE event_bus)
enable_testing()
add_test(NAME oop_04_test COMMAND test_runner)
