cmake_minimum_required(VERSION 3.18)
project(HestonQMCRiskEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_PYTHON_BINDINGS "Build pybind11 Python module" ON)

add_library(heston_engine STATIC
    src/heston.cpp
)

target_include_directories(heston_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(heston_engine PUBLIC OpenMP::OpenMP_CXX)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)

    add_library(heston_cuda STATIC src/heston_cuda.cu)
    target_include_directories(heston_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(heston_engine PUBLIC heston_cuda)
    target_compile_definitions(heston_engine PUBLIC HESTON_HAS_CUDA=1)
endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(heston_qmc src/bindings.cpp)
    target_link_libraries(heston_qmc PRIVATE heston_engine)
endif()

add_executable(heston_cli src/main.cpp)
target_link_libraries(heston_cli PRIVATE heston_engine)
