cmake_minimum_required(VERSION 3.14)
project(ras_sdk CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MNN_ROOT "${MNN_ROOT}" CACHE PATH "MNN 源码/构建目录")
if(NOT MNN_ROOT)
    set(MNN_ROOT "/home/leixian/workspaces/projects/AIInfer/MNN")
endif()

if(MNN_LIB)
    set(MNN_LIB_PATH "${MNN_LIB}")
else()
    find_library(MNN_LIB_PATH MNN PATHS "${MNN_ROOT}/build" NO_DEFAULT_PATH)
endif()

add_library(ras_sdk STATIC
    sdk/src/asr_sdk.cpp
    sdk/src/fbank.cpp
)
target_include_directories(ras_sdk PUBLIC sdk/include)
target_include_directories(ras_sdk PRIVATE "${MNN_ROOT}/include")
target_link_libraries(ras_sdk PUBLIC ${MNN_LIB_PATH})
target_compile_options(ras_sdk PRIVATE -O2)

add_executable(asr_cli tools/asr_cli.cpp)
target_link_libraries(asr_cli PRIVATE ras_sdk)
