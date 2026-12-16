#include "duckdb.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "distance.hpp"
#include "parallel.hpp"
#include "vulkan_sql.hpp"
#ifdef HDBSCAN_HAVE_VULKAN
#include "vulkan/vk_hdbscan.hpp"
#endif

#include <cmath>
#include <string>

namespace duckdb_hdbscan {

// ---------------------------------------------------------------------------
// l2_normalize
// ---------------------------------------------------------------------------

static void L2NormalizeExecute(duckdb::DataChunk &args, duckdb::ExpressionState &,
                               duckdb::Vector &result) {
    using namespace duckdb;

    auto &input = args.data[0];
    idx_t count = args.size();

    const LogicalTypeId type_id = input.GetType().id();

    if (type_id == LogicalTypeId::LIST) {
        // Work on flattened input
        UnifiedVectorFormat input_data;
        input.ToUnifiedFormat(input_data);

        auto list_entries = UnifiedVectorFormat::GetData<list_entry_t>(input_data);
        auto &child_in   = ListVector::GetChildMutable(input);

        // Flatten child to read floats
        child_in.Flatten();
        auto child_vals = FlatVector::GetData<float>(child_in);
        auto &child_validity = FlatVector::Validity(child_in);

        // Prepare result list vector
        result.SetVectorType(VectorType::FLAT_VECTOR);
        auto result_entries = FlatVector::GetDataMutable<list_entry_t>(result);
        auto &result_validity = FlatVector::ValidityMutable(result);

        // Total child elements needed
        idx_t total_child = 0;
        for (idx_t i = 0; i < count; i++) {
            auto idx = input_data.sel->get_index(i);
            if (!input_data.validity.RowIsValid(idx)) {
                result_validity.SetInvalid(i);
                result_entries[i] = {0, 0};
            } else {
                result_entries[i] = {total_child, list_entries[idx].length};
                total_child += list_entries[idx].length;
            }
        }

        ListVector::Reserve(result, total_child);
        auto &child_out = ListVector::GetChildMutable(result);
        child_out.Flatten();
        auto out_vals = FlatVector::GetDataMutable<float>(child_out);
        auto &out_validity = FlatVector::ValidityMutable(child_out);

        idx_t write_offset = 0;
        for (idx_t i = 0; i < count; i++) {
            auto idx = input_data.sel->get_index(i);
            if (!input_data.validity.RowIsValid(idx)) continue;

            auto src_off = list_entries[idx].offset;
            auto len     = list_entries[idx].length;

            // Check for any NULL element → output NULL
            bool has_null = false;
            for (idx_t j = 0; j < len; j++) {
                if (!child_validity.RowIsValid(src_off + j)) { has_null = true; break; }
            }
            if (has_null) {
                result_validity.SetInvalid(i);
                result_entries[i] = {0, 0};
                // write_offset unchanged
                continue;
            }

            // Compute L2 norm
            float norm = NormL2(child_vals + src_off, len);
            if (norm > 0.0f) {
                for (idx_t j = 0; j < len; j++) {
                    out_vals[write_offset + j] = child_vals[src_off + j] / norm;
                    out_validity.SetValid(write_offset + j);
                }
            } else {
                // zero vector: copy unchanged
                for (idx_t j = 0; j < len; j++) {
                    out_vals[write_offset + j] = child_vals[src_off + j];
                    out_validity.SetValid(write_offset + j);
                }
            }
            result_entries[i].offset = write_offset;
            write_offset += len;
        }
        ListVector::SetListSize(result, write_offset);

    } else if (type_id == LogicalTypeId::ARRAY) {
        auto array_size = ArrayType::GetSize(input.GetType());

        UnifiedVectorFormat input_data;
        input.ToUnifiedFormat(input_data);

        auto &child_in = ArrayVector::GetChildMutable(input);
        child_in.Flatten();
        auto child_vals = FlatVector::GetData<float>(child_in);
        auto &child_validity = FlatVector::Validity(child_in);

        result.SetVectorType(VectorType::FLAT_VECTOR);
        auto &result_validity = FlatVector::ValidityMutable(result);
        auto &child_out = ArrayVector::GetChildMutable(result);
        child_out.Flatten();
        auto out_vals = FlatVector::GetDataMutable<float>(child_out);
        auto &out_validity = FlatVector::ValidityMutable(child_out);

        for (idx_t i = 0; i < count; i++) {
            auto idx = input_data.sel->get_index(i);
            if (!input_data.validity.RowIsValid(idx)) {
                result_validity.SetInvalid(i);
                for (idx_t j = 0; j < array_size; j++) {
                    out_validity.SetInvalid(i * array_size + j);
                }
                continue;
            }

            auto src_off = idx * array_size;
            bool has_null = false;
            for (idx_t j = 0; j < array_size; j++) {
                if (!child_validity.RowIsValid(src_off + j)) { has_null = true; break; }
            }
            if (has_null) {
                result_validity.SetInvalid(i);
                for (idx_t j = 0; j < array_size; j++) out_validity.SetInvalid(i * array_size + j);
                continue;
            }

            float norm = NormL2(child_vals + src_off, array_size);
            auto dst_off = i * array_size;
            if (norm > 0.0f) {
                for (idx_t j = 0; j < array_size; j++) {
                    out_vals[dst_off + j] = child_vals[src_off + j] / norm;
                    out_validity.SetValid(dst_off + j);
                }
            } else {
                for (idx_t j = 0; j < array_size; j++) {
                    out_vals[dst_off + j] = child_vals[src_off + j];
                    out_validity.SetValid(dst_off + j);
                }
            }
        }
    } else {
        throw duckdb::InvalidInputException("l2_normalize: expected FLOAT[] or FLOAT[N] input");
    }
}

static duckdb::unique_ptr<duckdb::FunctionData> L2NormalizeBind(duckdb::BindScalarFunctionInput &input) {
    input.GetBoundFunction().SetReturnType(input.GetArguments()[0]->GetReturnType());
    return nullptr;
}

void RegisterL2Normalize(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;

    ScalarFunction fn("l2_normalize",
                      {LogicalType::ANY},
                      LogicalType::ANY,
                      L2NormalizeExecute,
                      L2NormalizeBind);
    fn.SetFallible();
    loader.RegisterFunction(fn);
}

// ---------------------------------------------------------------------------
// hdbscan_backend
// ---------------------------------------------------------------------------

// What `backend := 'auto'` would resolve to on an input large enough to be
// worth moving -- the resolution order of §3.7, minus the per-fit size gate
// this function has no shape to evaluate (see VulkanProfitable).
//
// 'vulkan' therefore means "auto would use it", not merely "a device exists":
// on a machine whose only device is integrated or software, auto stays on the
// CPU (§5.6a) and so does this answer, while `backend := 'vulkan'` would still
// run there.  hdbscan_vulkan_devices() is the function that lists what exists.
static void HdbscanBackendExecute(duckdb::DataChunk &, duckdb::ExpressionState &state,
                                  duckdb::Vector &result) {
    using namespace duckdb;

    // A named device makes auto willing to use it whatever its class, so the
    // answer depends on the session's setting.
    ApplyVulkanDeviceSetting(state.GetContext());

    const char *backend = "cpu";
#ifdef HDBSCAN_HAVE_VULKAN
    if (vk::AutoEligible()) {
        backend = "vulkan";
    }
#endif

    result.SetVectorType(VectorType::CONSTANT_VECTOR);
    auto result_data = ConstantVector::GetData<duckdb::string_t>(result);
    *result_data = StringVector::AddString(result, backend);
}

// ---------------------------------------------------------------------------
// hdbscan_cpu_info -- "<simd kernel>/<default threads>", e.g. "avx2/32".
// Diagnostics only: every kernel family computes the same answer.
// ---------------------------------------------------------------------------

static void HdbscanCpuInfoExecute(duckdb::DataChunk &, duckdb::ExpressionState &,
                                  duckdb::Vector &result) {
    using namespace duckdb;

    const std::string info =
        std::string(SimdKernelName()) + "/" + std::to_string(DefaultThreadCount());

    result.SetVectorType(VectorType::CONSTANT_VECTOR);
    auto result_data = ConstantVector::GetData<duckdb::string_t>(result);
    *result_data = StringVector::AddString(result, info);
}

void RegisterHdbscanBackend(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;
    ScalarFunction fn("hdbscan_backend", {}, LogicalType::VARCHAR, HdbscanBackendExecute);
    fn.SetStability(FunctionStability::VOLATILE);
    loader.RegisterFunction(fn);

    ScalarFunction info("hdbscan_cpu_info", {}, LogicalType::VARCHAR, HdbscanCpuInfoExecute);
    info.SetStability(FunctionStability::VOLATILE);
    loader.RegisterFunction(info);
}

} // namespace duckdb_hdbscan
