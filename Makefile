PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=hdbscan
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# Match the ABI version of the DuckDB release pinned by the submodule.
OVERRIDE_GIT_DESCRIBE ?= v2.0.1

# Include the Makefile from extension-ci-tools
include extension-ci-tools/makefiles/duckdb_extension.Makefile
