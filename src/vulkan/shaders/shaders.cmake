# Run with cmake -P to regenerate. Normal builds only check that the bundled
# words match the current shader sources, even on machines without glslc.
if(CMAKE_SCRIPT_MODE_FILE)
    find_program(HDBSCAN_GLSLC glslc REQUIRED)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/compiled")
endif()

foreach(shader knn_tile boruvka_minedge medoid_sum knn_tile_cm boruvka_minedge_cm subgroup_probe)
    set(source "${CMAKE_CURRENT_LIST_DIR}/${shader}.comp")
    set(output "${CMAKE_CURRENT_LIST_DIR}/compiled/${shader}.spv.inc")
    # Normalize line endings so a Windows checkout uses the same digest.
    file(READ "${source}" glsl)
    string(REPLACE "\r\n" "\n" glsl "${glsl}")
    string(SHA256 digest "${glsl}")
    set(header "// Generated from ${shader}.comp (SHA256 ${digest})")

    if(CMAKE_SCRIPT_MODE_FILE)
        execute_process(
            COMMAND "${HDBSCAN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=num "${source}" -o -
            RESULT_VARIABLE status OUTPUT_VARIABLE words)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "Could not compile ${shader}.comp")
        endif()
        file(WRITE "${output}" "${header}\n${words}")
    else()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}" "${output}")
        file(STRINGS "${output}" first_line LIMIT_COUNT 1)
        if(NOT first_line STREQUAL header)
            message(FATAL_ERROR "Stale ${shader}.spv.inc. Run cmake -P ${CMAKE_CURRENT_LIST_FILE}")
        endif()
    endif()
endforeach()
