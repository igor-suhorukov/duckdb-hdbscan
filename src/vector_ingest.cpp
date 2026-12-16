#include "vector_ingest.hpp"
#include "distance.hpp"

#include "duckdb.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/types/list_segment.hpp"
#include "duckdb/common/exception/binder_exception.hpp"

#include <stdexcept>
#include <string>

namespace duckdb_hdbscan {

bool IngestRow(duckdb::Vector& vec, duckdb::idx_t idx, std::vector<float>& X_buf,
               duckdb::idx_t& expected_n) {

    using namespace duckdb;

    const LogicalTypeId type_id = vec.GetType().id();

    if (type_id == LogicalTypeId::LIST) {
        // Flatten the outer list vector so validity/data are in flat layout.
        vec.Flatten();

        // Check for NULL at this row.
        if (FlatVector::IsNull(vec, idx)) {
            return false;
        }

        // The list entries give offset/length into the child vector.
        const list_entry_t* entries = FlatVector::GetData<list_entry_t>(vec);
        const list_entry_t& entry   = entries[idx];
        const idx_t row_len         = entry.length;

        // Validate/set expected dimension.
        if (expected_n == 0) {
            if (row_len == 0) {
                throw BinderException("HDBSCAN: cannot cluster zero-length vectors");
            }
            expected_n = row_len;
        } else if (row_len != expected_n) {
            throw BinderException(
                "HDBSCAN: inconsistent vector dimensions: expected " +
                std::to_string(expected_n) + " but got " + std::to_string(row_len));
        }

        // Access child (flat float data).
        Vector& child = ListVector::GetChildMutable(vec);
        child.Flatten();
        const float* child_data = FlatVector::GetData<float>(child);
        const ValidityMask& child_validity = FlatVector::Validity(child);

        // Copy floats, checking child validity.
        const idx_t base = static_cast<idx_t>(entry.offset);
        for (idx_t i = 0; i < row_len; ++i) {
            if (!child_validity.RowIsValid(base + i)) {
                throw BinderException("HDBSCAN: NULL element inside vector at row " +
                                      std::to_string(idx));
            }
            X_buf.push_back(child_data[base + i]);
        }
        return true;

    } else if (type_id == LogicalTypeId::ARRAY) {
        const idx_t array_size = ArrayType::GetSize(vec.GetType());

        // Flatten so we can use FlatVector accessors.
        vec.Flatten();

        // Check for NULL at this row.
        if (FlatVector::IsNull(vec, idx)) {
            return false;
        }

        // Validate/set expected dimension.
        if (expected_n == 0) {
            if (array_size == 0) {
                throw BinderException("HDBSCAN: cannot cluster zero-length vectors");
            }
            expected_n = array_size;
        } else if (array_size != expected_n) {
            throw BinderException(
                "HDBSCAN: inconsistent vector dimensions: expected " +
                std::to_string(expected_n) + " but got " + std::to_string(array_size));
        }

        // The child vector holds all elements in row-major order: row i occupies
        // [i * array_size, (i+1) * array_size).
        Vector& child = ArrayVector::GetChildMutable(vec);
        child.Flatten();
        const float* child_data = FlatVector::GetData<float>(child);
        const ValidityMask& child_validity = FlatVector::Validity(child);

        const idx_t base = idx * array_size;
        for (idx_t i = 0; i < array_size; ++i) {
            if (!child_validity.RowIsValid(base + i)) {
                throw BinderException("HDBSCAN: NULL element inside vector at row " +
                                      std::to_string(idx));
            }
            X_buf.push_back(child_data[base + i]);
        }
        return true;

    } else {
        throw BinderException(
            "HDBSCAN: unsupported column type; expected FLOAT[] (LIST) or FLOAT[N] (ARRAY), got " +
            vec.GetType().ToString());
    }
}

} // namespace duckdb_hdbscan
