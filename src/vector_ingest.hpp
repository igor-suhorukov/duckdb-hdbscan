#pragma once
#include <vector>
#include <cstdint>
#include "duckdb.hpp"

namespace duckdb_hdbscan {

// Ingest a single FLOAT[]/ARRAY(FLOAT,N) value from a DuckDB Vector at position idx.
// Appends n floats to X_buf, validates dimension matches expected_n (0 = first call sets it).
// Returns false if the value is NULL.
bool IngestRow(duckdb::Vector& vec, duckdb::idx_t idx, std::vector<float>& X_buf,
               duckdb::idx_t& expected_n);

} // namespace duckdb_hdbscan
