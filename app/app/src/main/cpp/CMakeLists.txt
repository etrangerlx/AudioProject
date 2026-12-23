cmake_minimum_required(VERSION 3.22)
project(asr_jni CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MNN_SRC_DIR "${MNN_SRC_DIR}" CACHE PATH "MNN 源码目录（提供头文件）")
set(MNN_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(MNN SHARED IMPORTED)
set_target_properties(MNN PROPERTIES IMPORTED_LOCATION "${MNN_LIB_DIR}/libMNN.so")

set(SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../sdk")
add_library(asr_jni SHARED jni_asr.cpp
    ${SDK_DIR}/src/asr_sdk.cpp
    ${SDK_DIR}/src/fbank.cpp)
target_include_directories(asr_jni PRIVATE
    ${SDK_DIR}/include
    ${MNN_SRC_DIR}/include)
target_link_libraries(asr_jni PRIVATE MNN android log)
