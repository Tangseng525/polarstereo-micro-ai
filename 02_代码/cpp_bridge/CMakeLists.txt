cmake_minimum_required(VERSION 3.16)
project(PolarStereoMicroBridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
# 需在实验室上位机环境中配置 ONNXRUNTIME_ROOT 指向 onnxruntime 解压目录
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime C++ SDK")

add_library(polarstereo_bridge STATIC
    OnnxStereoMatcher.cpp
    OnnxStereoMatcher.h
)

target_include_directories(polarstereo_bridge PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_ROOT}/include
)

target_link_libraries(polarstereo_bridge PUBLIC
    ${OpenCV_LIBS}
    onnxruntime
)
