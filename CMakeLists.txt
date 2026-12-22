cmake_minimum_required(VERSION 3.5)

# Set extension name here
set(TARGET_NAME hdbscan)

set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

set(CMAKE_CXX_STANDARD "17" CACHE STRING "C++ standard to enforce")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(src)
include_directories(src/include)

set(EXTENSION_SOURCES
    src/hdbscan_extension.cpp
    src/cluster_engine.cpp
    src/hdbscan_aggregate.cpp
    src/relative_validity.cpp
    src/hdbscan_table_function.cpp
    src/vector_ingest.cpp
    src/distance.cpp
    src/cpu_hdbscan.cpp
    src/parallel.cpp
    src/postprocess.cpp
    src/l2_normalize.cpp
    src/vulkan_sql.cpp
    src/platform/dynload.cpp
)

# Community builds get the headers from vcpkg. The loader is resolved at
# runtime, and the checked-in SPIR-V needs no shader compiler on the builder.
option(HDBSCAN_ENABLE_VULKAN "Build the Vulkan compute backend when available" ON)
set(HDBSCAN_HAVE_VULKAN OFF)
if(HDBSCAN_ENABLE_VULKAN AND NOT EMSCRIPTEN AND NOT WASM_LOADABLE_EXTENSIONS
   AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    find_path(HDBSCAN_VULKAN_INCLUDE_DIR vulkan/vulkan.h)
    if(HDBSCAN_VULKAN_INCLUDE_DIR)
        # The optional FP16 kernels use types missing from older SDKs.
        file(STRINGS "${HDBSCAN_VULKAN_INCLUDE_DIR}/vulkan/vulkan_core.h"
             HDBSCAN_HAS_COOPMAT_HEADERS REGEX "^#define VK_KHR_cooperative_matrix " LIMIT_COUNT 1)
    endif()

    if(HDBSCAN_HAS_COOPMAT_HEADERS)
        include(src/vulkan/shaders/shaders.cmake)
        set(HDBSCAN_HAVE_VULKAN ON)
        list(APPEND EXTENSION_SOURCES src/vulkan/context.cpp src/vulkan/vk_hdbscan.cpp)
        message(STATUS "hdbscan: Vulkan backend enabled (bundled SPIR-V)")
    elseif(VCPKG_BUILD)
        message(FATAL_ERROR "hdbscan: expected Vulkan headers with VK_KHR_cooperative_matrix from vcpkg")
    else()
        message(STATUS "hdbscan: CPU-only build (missing Vulkan headers with VK_KHR_cooperative_matrix)")
    endif()
else()
    message(STATUS "hdbscan: CPU-only build")
endif()

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

if(HDBSCAN_HAVE_VULKAN)
    foreach(target ${EXTENSION_NAME} ${LOADABLE_EXTENSION_NAME})
        target_include_directories(${target} PRIVATE ${HDBSCAN_VULKAN_INCLUDE_DIR})
        target_compile_definitions(${target} PRIVATE HDBSCAN_HAVE_VULKAN)
    endforeach()
endif()

# The SIMD kernels must not have mul+add contracted into FMA: target("avx512f")
# implies FMA while the AVX2/SSE2/scalar kernels do not, so contraction would
# make a fit's answer depend on the host's SIMD level.  See the matching pragma
# in src/distance.cpp.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/distance.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# The CPU backend runs its own worker pool (src/parallel.cpp).
find_package(Threads REQUIRED)
target_link_libraries(${EXTENSION_NAME} Threads::Threads)
target_link_libraries(${LOADABLE_EXTENSION_NAME} Threads::Threads)

# On Linux, link with dl for dlopen/dlsym/dlclose
if(NOT WIN32)
    target_compile_definitions(${EXTENSION_NAME} PRIVATE HAVE_DLOPEN)
    target_compile_definitions(${LOADABLE_EXTENSION_NAME} PRIVATE HAVE_DLOPEN)
    target_link_libraries(${EXTENSION_NAME} ${CMAKE_DL_LIBS})
    target_link_libraries(${LOADABLE_EXTENSION_NAME} ${CMAKE_DL_LIBS})
endif()

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
