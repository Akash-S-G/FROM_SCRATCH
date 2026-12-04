cmake_minimum_required(VERSION 3.20)
project(oop_02_plugin_pipeline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(plugin_pipeline STATIC src/pipeline.cpp)
target_include_directories(plugin_pipeline PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_runner tests/test_main.cpp)
target_link_libraries(test_runner PRIVATE plugin_pipeline)
enable_testing()
add_test(NAME oop_02_test COMMAND test_runner)
