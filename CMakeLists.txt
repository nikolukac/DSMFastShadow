cmake_minimum_required(VERSION 3.24)

# Build for the GPU in this machine unless told otherwise (e.g. -DCMAKE_CUDA_ARCHITECTURES=86).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(FastShadowGPU VERSION 1.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(TIFF)
find_package(ZLIB)
find_package(Threads REQUIRED)

# The core (GPU part and sun positions), shared by the program and the library.
add_library(fastshadow_core OBJECT src/shadow.cu src/sun.cpp)
set_target_properties(fastshadow_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The command-line program, with the GeoTIFF I/O (needs libtiff and zlib).
if(TIFF_FOUND AND ZLIB_FOUND)
  add_executable(FastShadowGPU src/main.cpp)
  target_link_libraries(FastShadowGPU PRIVATE fastshadow_core TIFF::TIFF ZLIB::ZLIB Threads::Threads)
  target_compile_definitions(FastShadowGPU PRIVATE FSG_VERSION="${PROJECT_VERSION}")
else()
  message(STATUS "libtiff or zlib not found: building only the library (fastshadow) for Python")
endif()

# The library for Python (ctypes): fastshadow.dll on Windows, libfastshadow.so on Linux.
add_library(fastshadow SHARED src/capi.cpp)
target_link_libraries(fastshadow PRIVATE fastshadow_core)
