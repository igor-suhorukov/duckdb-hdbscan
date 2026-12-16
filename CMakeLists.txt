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

# ---------------------------------------------------------------------------
# Vulkan compute backend (doc/vulkan_backend_plan.md).
#
# Compile-time only: the shaders become SPIR-V via glslc and are embedded as
# uint32_t arrays, and the loader is dlopen'd at run time (§3.6), so nothing
# here adds a link-time dependency and the extension still loads on a machine
# with no Vulkan at all.  Both the headers and glslc are needed to *build* it;
# without either, the backend is compiled out and every fit takes the CPU path.
# ---------------------------------------------------------------------------
option(HDBSCAN_ENABLE_VULKAN "Build the Vulkan compute backend when its tools are available" ON)
if(HDBSCAN_ENABLE_VULKAN)
    find_path(HDBSCAN_VULKAN_INCLUDE_DIR vulkan/vulkan.h)
    find_program(HDBSCAN_GLSLC NAMES glslc)
endif()

if(HDBSCAN_ENABLE_VULKAN AND HDBSCAN_VULKAN_INCLUDE_DIR AND HDBSCAN_GLSLC)
    set(HDBSCAN_HAVE_VULKAN ON)
    set(HDBSCAN_SHADER_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan)
    file(MAKE_DIRECTORY ${HDBSCAN_SHADER_GEN_DIR})

    # -mfmt=num emits bare comma-separated words, so the output is directly
    # #include-able inside a uint32_t[] initialiser.
    set(HDBSCAN_SHADERS knn_tile boruvka_minedge medoid_sum knn_tile_cm boruvka_minedge_cm subgroup_probe)
    set(HDBSCAN_SHADER_OUTPUTS "")
    foreach(shader ${HDBSCAN_SHADERS})
        set(shader_src ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/${shader}.comp)
        set(shader_out ${HDBSCAN_SHADER_GEN_DIR}/${shader}.spv.inc)
        add_custom_command(
            OUTPUT ${shader_out}
            COMMAND ${HDBSCAN_GLSLC} --target-env=vulkan1.2 -O -mfmt=num
                    -o ${shader_out} ${shader_src}
            DEPENDS ${shader_src}
            COMMENT "glslc ${shader}.comp -> SPIR-V"
            VERBATIM)
        list(APPEND HDBSCAN_SHADER_OUTPUTS ${shader_out})
    endforeach()
    add_custom_target(hdbscan_shaders DEPENDS ${HDBSCAN_SHADER_OUTPUTS})

    list(APPEND EXTENSION_SOURCES src/vulkan/context.cpp src/vulkan/vk_hdbscan.cpp)
    message(STATUS "hdbscan: Vulkan backend enabled (glslc: ${HDBSCAN_GLSLC})")
elseif(HDBSCAN_ENABLE_VULKAN)
    message(STATUS "hdbscan: Vulkan backend DISABLED "
                   "(vulkan/vulkan.h: ${HDBSCAN_VULKAN_INCLUDE_DIR}, glslc: ${HDBSCAN_GLSLC})")
else()
    message(STATUS "hdbscan: CPU-only build")
endif()

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

if(HDBSCAN_HAVE_VULKAN)
    foreach(target ${EXTENSION_NAME} ${LOADABLE_EXTENSION_NAME})
        add_dependencies(${target} hdbscan_shaders)
        target_include_directories(${target} PRIVATE
            ${HDBSCAN_VULKAN_INCLUDE_DIR} ${HDBSCAN_SHADER_GEN_DIR})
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
