# This file is included by DuckDB's build system. It specifies which extension to load

# Extension from this repo
duckdb_extension_load(hdbscan
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}
)

# Make the extension available in the locally built CLI and SQL test runner.
duckdb_extension_statically_link(hdbscan)
