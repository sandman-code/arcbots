cmake_minimum_required(VERSION 3.16)
project(arcbots LANGUAGES CXX)

# <concepts> needs GCC 10 or newer
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(arcbots STATIC
    robot/omni.cpp
)

target_include_directories(arcbots PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Bundled, header-only. SYSTEM silences warnings from Eigen's own headers.
target_include_directories(arcbots SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/eigen-5.0.0
)

target_compile_options(arcbots PRIVATE -Wall -Wextra)
