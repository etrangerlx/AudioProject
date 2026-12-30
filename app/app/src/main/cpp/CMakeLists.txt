cmake_minimum_required(VERSION 3.22)
project(asr_jni CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MNN_SRC_DIR "${MNN_SRC_DIR}" CACHE PATH "MNN 源码目录（提供头文件）")
set(MNN_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(MNN SHARED IMPORTED)
set_target_properties(MNN PROPERTIES IMPORTED_LOCATION "${MNN_LIB_DIR}/libMNN.so")

# SpeexDSP：源码编译为静态库链入 asr_jni（语音信号处理：降噪等）
# 源码目录可用 -DSPEEXDSP_DIR 覆盖，默认工程根下 third_party/speexdsp
# （缺失时先执行 scripts/build_speexdsp_android.sh 自动 clone）
if(NOT SPEEXDSP_DIR)
    set(SPEEXDSP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/speexdsp")
endif()
add_subdirectory("${SPEEXDSP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/speexdsp" EXCLUDE_FROM_ALL)
set_target_properties(speexdsp PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../sdk")
add_library(asr_jni SHARED jni_asr.cpp jni_dsp.cpp jni_vad.cpp jni_whisper.cpp
    ${SDK_DIR}/src/asr_sdk.cpp
    ${SDK_DIR}/src/fbank.cpp
    ${SDK_DIR}/src/whisper_sdk.cpp)
target_include_directories(asr_jni PRIVATE
    ${SDK_DIR}/include
    ${MNN_SRC_DIR}/include)
target_link_libraries(asr_jni PRIVATE MNN speexdsp android log)
