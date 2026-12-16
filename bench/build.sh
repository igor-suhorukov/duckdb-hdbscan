#!/usr/bin/env bash
# Build the Phase 0 benchmark harnesses (vulkan_backend_plan.md §5).
#
# Both link against the DuckDB that `make release` already produced in
# build/release, so run that first.  Nothing here is part of the extension
# build; these are standalone measurement tools.
#
#   export_vectors  — dump a FLOAT[] embedding column to a flat float32 file
#   stage_timing    — time a CPU fit one HDBSCAN stage at a time
#   vk_probe        — report the Vulkan device facts the plan depends on
#
# vk_probe needs Vulkan headers to compile but nothing to link (it dlopens the
# loader, as §3.6 requires the extension to).  Install libvulkan-dev, or point
# VULKAN_INCLUDE at an unpacked copy; it is skipped if neither is present.
#
# stage_timing #includes src/cpu_hdbscan.cpp (its stages are static), so it also
# needs distance.cpp and parallel.cpp.  The flags mirror the extension's release
# build — -O3 -DNDEBUG everywhere, and -ffp-contract=off on distance.cpp ONLY,
# exactly as CMakeLists.txt sets it.  Compiling the whole harness with
# contraction off would be just as wrong as compiling all of it with contraction
# on: the point is to measure the kernels the extension actually runs.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
out="$here/build"
obj="$out/obj"
mkdir -p "$obj"

duckdb_lib="$root/build/release/src"
duckdb_inc="$root/duckdb/src/include"
if [[ ! -f "$duckdb_lib/libduckdb.so" ]]; then
    echo "build.sh: $duckdb_lib/libduckdb.so is missing — run 'make release' first" >&2
    exit 1
fi

CFLAGS=(-O3 -DNDEBUG -Wall -Wextra)
CXXFLAGS=(-O3 -DNDEBUG -std=c++17 -Wall -Wextra -I"$root/src")

echo "==> export_vectors"
cc "${CFLAGS[@]}" -o "$out/export_vectors" "$here/export_vectors.c" \
    -I"$duckdb_inc" -L"$duckdb_lib" -lduckdb -Wl,-rpath,'$ORIGIN/../../build/release/src'

echo "==> concurrent_check"
cc "${CFLAGS[@]}" -o "$out/concurrent_check" "$here/concurrent_check.c" \
    -I"$duckdb_inc" -L"$duckdb_lib" -lduckdb -pthread \
    -Wl,-rpath,'$ORIGIN/../../build/release/src'

# The Vulkan backend is a compile-time option here for the same reason it is in
# CMakeLists.txt: headers and glslc to build, nothing to link.
vk_inc="${VULKAN_INCLUDE:-/usr/include}"
vk_objs=()
if [[ -f "$vk_inc/vulkan/vulkan.h" ]] && command -v glslc >/dev/null 2>&1; then
    echo "==> shaders (glslc)"
    for shader in knn_tile boruvka_minedge medoid_sum knn_tile_cm boruvka_minedge_cm subgroup_probe; do
        glslc --target-env=vulkan1.2 -O -mfmt=num \
            -o "$obj/$shader.spv.inc" "$root/src/vulkan/shaders/$shader.comp"
    done
    CXXFLAGS+=(-DHDBSCAN_HAVE_VULKAN -I"$vk_inc" -I"$obj")
    c++ "${CXXFLAGS[@]}" -c -o "$obj/vk_context.o" "$root/src/vulkan/context.cpp"
    c++ "${CXXFLAGS[@]}" -c -o "$obj/vk_hdbscan.o" "$root/src/vulkan/vk_hdbscan.cpp"
    c++ "${CXXFLAGS[@]}" -c -o "$obj/dynload.o" "$root/src/platform/dynload.cpp"
    vk_objs=("$obj/vk_context.o" "$obj/vk_hdbscan.o" "$obj/dynload.o" -ldl)
    echo "==> vk_probe"
    cc "${CFLAGS[@]}" -o "$out/vk_probe" "$here/vk_probe.c" -I"$vk_inc" -ldl
else
    echo "==> Vulkan SKIPPED — need vulkan/vulkan.h under $vk_inc and glslc on PATH"
    echo "    sudo apt install libvulkan-dev glslc"
fi

echo "==> stage_timing"
c++ "${CXXFLAGS[@]}" -ffp-contract=off -c -o "$obj/distance.o" "$root/src/distance.cpp"
c++ "${CXXFLAGS[@]}" -ffp-contract=off -c -o "$obj/drift_kernels.o" "$here/drift_kernels.cpp"
c++ "${CXXFLAGS[@]}" -c -o "$obj/parallel.o" "$root/src/parallel.cpp"
c++ "${CXXFLAGS[@]}" -c -o "$obj/postprocess.o" "$root/src/postprocess.cpp"
c++ "${CXXFLAGS[@]}" -c -o "$obj/stage_timing.o" "$here/stage_timing.cpp"
c++ -o "$out/stage_timing" "$obj/stage_timing.o" "$obj/distance.o" "$obj/drift_kernels.o" \
    "$obj/parallel.o" "$obj/postprocess.o" "${vk_objs[@]}" -pthread

echo "==> done: $out"
