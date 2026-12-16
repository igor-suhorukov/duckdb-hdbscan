#include "duckdb.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "cluster_engine.hpp"
#include "vector_ingest.hpp"
#include "vulkan_sql.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace duckdb_hdbscan {

// ---------------------------------------------------------------------------
// Bind data (stores parsed params + result schema info)
// ---------------------------------------------------------------------------

struct HdbscanBindData : public duckdb::FunctionData {
    HdbscanParams params;
    duckdb::LogicalType key_type;

    duckdb::unique_ptr<duckdb::FunctionData> Copy() const override {
        auto copy = duckdb::make_uniq<HdbscanBindData>();
        copy->params    = params;
        copy->key_type  = key_type;
        return copy;
    }
    bool Equals(const duckdb::FunctionData &other_p) const override {
        return true; // params are constant
    }
};

// ---------------------------------------------------------------------------
// Aggregate state
// ---------------------------------------------------------------------------

struct HdbscanAggState {
    std::vector<float>        *X;         // row-major embeddings (non-NULL rows only)
    std::vector<duckdb::Value>*keys;      // one per total row (including NULL-vec rows)
    std::vector<bool>         *null_vec;  // true = embedding was NULL
    duckdb::idx_t              n;         // embedding dimension
};

struct HdbscanAggOp {
    static void Initialize(HdbscanAggState &state) {
        state.X        = new std::vector<float>();
        state.keys     = new std::vector<duckdb::Value>();
        state.null_vec = new std::vector<bool>();
        state.n        = 0;
    }
    static bool IgnoreNull() { return false; }
};

static void HdbscanAggDestroy(duckdb::Vector &state_vector,
                               duckdb::AggregateInputData &,
                               duckdb::idx_t count) {
    using namespace duckdb;
    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<HdbscanAggState*>(state_data);
    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];
        delete state.X;
        delete state.keys;
        delete state.null_vec;
        state.X        = nullptr;
        state.keys     = nullptr;
        state.null_vec = nullptr;
    }
}

// ---------------------------------------------------------------------------
// Update
// ---------------------------------------------------------------------------

static void HdbscanAggUpdate(duckdb::Vector inputs[],
                              duckdb::AggregateInputData &,
                              duckdb::idx_t input_count,
                              duckdb::Vector &state_vector,
                              duckdb::idx_t count) {
    using namespace duckdb;

    // Get state pointers
    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<HdbscanAggState*>(state_data);

    // inputs[0] = key, inputs[1] = embedding
    // (inputs[2..] are constant named params, ignored here)
    auto &key_vec = inputs[0];
    auto &emb_vec = inputs[1];

    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];

        // Key value (always captured, even for NULL-embedding rows)
        Value key_val = key_vec.GetValue(i);
        state.keys->push_back(key_val);

        // Try to ingest embedding
        bool ok = IngestRow(emb_vec, i, *state.X, state.n);
        state.null_vec->push_back(!ok);
    }
}

// ---------------------------------------------------------------------------
// Combine
// ---------------------------------------------------------------------------

static void HdbscanAggCombine(duckdb::Vector &state_vector,
                               duckdb::Vector &combined,
                               duckdb::AggregateInputData &,
                               duckdb::idx_t count) {
    using namespace duckdb;

    auto src_ptr = FlatVector::GetData<HdbscanAggState*>(state_vector);
    auto dst_ptr = FlatVector::GetData<HdbscanAggState*>(combined);

    for (idx_t i = 0; i < count; i++) {
        auto &src = *src_ptr[i];
        auto &dst = *dst_ptr[i];

        if (!src.keys || src.keys->empty()) continue;

        // Merge dimension
        if (dst.n == 0) dst.n = src.n;

        dst.X->insert(dst.X->end(), src.X->begin(), src.X->end());
        dst.keys->insert(dst.keys->end(), src.keys->begin(), src.keys->end());
        dst.null_vec->insert(dst.null_vec->end(), src.null_vec->begin(), src.null_vec->end());
    }
}

// ---------------------------------------------------------------------------
// Finalize
// ---------------------------------------------------------------------------

static void HdbscanAggFinalize(duckdb::Vector &state_vector,
                                duckdb::AggregateFinalizeInputData &aggr_input_data,
                                duckdb::Vector &result,
                                duckdb::idx_t count,
                                duckdb::idx_t offset) {
    using namespace duckdb;

    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<HdbscanAggState*>(state_data);

    auto &bind_data = aggr_input_data.bind_data->Cast<HdbscanBindData>();
    const bool calc_medoid = bind_data.params.calculate_medoid;

    auto result_entries = FlatVector::GetDataMutable<list_entry_t>(result);
    auto &result_validity = FlatVector::ValidityMutable(result);

    // First pass: calculate total output rows
    idx_t total_rows = 0;
    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];
        total_rows += state.keys ? state.keys->size() : 0;
    }

    idx_t row_offset = ListVector::GetListSize(result);
    ListVector::Reserve(result, row_offset + total_rows);
    auto &child_vec = ListVector::GetChildMutable(result);

    // child_vec is a STRUCT; get its field vectors
    auto &struct_entries = StructVector::GetEntries(child_vec);
    // fields: key, label, probability, [is_medoid]
    auto &key_col   = struct_entries[0];
    auto &label_col = struct_entries[1];
    auto &prob_col  = struct_entries[2];

    auto label_data = FlatVector::GetDataMutable<int64_t>(label_col);
    auto prob_data  = FlatVector::GetDataMutable<float>(prob_col);
    auto &label_validity = FlatVector::ValidityMutable(label_col);
    auto &prob_validity  = FlatVector::ValidityMutable(prob_col);

    uint8_t *medoid_data = nullptr;
    ValidityMask *medoid_validity = nullptr;
    if (calc_medoid && struct_entries.size() > 3) {
        medoid_data     = FlatVector::GetDataMutable<uint8_t>(struct_entries[3]);
        medoid_validity = &FlatVector::ValidityMutable(struct_entries[3]);
    }

    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];
        const auto rid = i + offset;

        if (!state.keys || state.keys->empty()) {
            result_validity.SetInvalid(rid);
            result_entries[rid] = {0, 0};
            continue;
        }

        size_t total_rows_in_state = state.keys->size();
        size_t m = state.X->size() / (state.n > 0 ? state.n : 1); // non-NULL rows
        size_t n = state.n;

        result_entries[rid].offset = row_offset;
        result_entries[rid].length = total_rows_in_state;

        if (m == 0 || n == 0) {
            // All NULL embeddings: emit NULL label/prob for each row
            for (size_t r = 0; r < total_rows_in_state; r++) {
                key_col.SetValue(row_offset + r, (*state.keys)[r]);
                label_validity.SetInvalid(row_offset + r);
                prob_validity.SetInvalid(row_offset + r);
                if (medoid_data) {
                    medoid_data[row_offset + r] = 0;
                    medoid_validity->SetValid(row_offset + r);
                }
            }
            row_offset += total_rows_in_state;
            continue;
        }

        // Run clustering
        std::vector<int64_t> labels(m);
        std::vector<float>   probs(m);
        std::vector<char>    is_medoid_buf;
        char *is_medoid_ptr = nullptr;
        if (calc_medoid) {
            is_medoid_buf.assign(m, 0);
            is_medoid_ptr = is_medoid_buf.data();
        }

        std::string err = ClusterRun(state.X->data(), m, n, total_rows_in_state,
                                     bind_data.params, labels.data(), probs.data(),
                                     is_medoid_ptr);
        if (!err.empty()) {
            throw duckdb::IOException("HDBSCAN clustering failed: " + err);
        }

        // Emit results
        size_t clustered_idx = 0;
        for (size_t r = 0; r < total_rows_in_state; r++) {
            key_col.SetValue(row_offset + r, (*state.keys)[r]);
            if ((*state.null_vec)[r]) {
                // NULL embedding → NULL label and prob
                label_validity.SetInvalid(row_offset + r);
                prob_validity.SetInvalid(row_offset + r);
                if (medoid_data) {
                    medoid_data[row_offset + r] = 0;
                    medoid_validity->SetValid(row_offset + r);
                }
            } else {
                label_data[row_offset + r] = labels[clustered_idx];
                label_validity.SetValid(row_offset + r);
                prob_data[row_offset + r] = probs[clustered_idx];
                prob_validity.SetValid(row_offset + r);
                if (medoid_data) {
                    medoid_data[row_offset + r] = static_cast<uint8_t>(
                        is_medoid_buf[clustered_idx] ? 1 : 0);
                    medoid_validity->SetValid(row_offset + r);
                }
                clustered_idx++;
            }
        }
        row_offset += total_rows_in_state;
    }

    ListVector::SetListSize(result, row_offset);
}

// ---------------------------------------------------------------------------
// Bind
// ---------------------------------------------------------------------------

static duckdb::unique_ptr<duckdb::FunctionData> HdbscanAggBind(duckdb::BindAggregateFunctionInput &input) {
    using namespace duckdb;

    auto &arguments = input.GetArguments();
    const auto argument_names = input.GetArgumentNames();
    auto bind_data = make_uniq<HdbscanBindData>();
    bind_data->key_type = arguments[0]->GetReturnType();
    // A session setting, so it belongs to the statement rather than to the fit
    // -- read here, carried in the bind data, applied when the fit runs.
    bind_data->params.vulkan_device = VulkanDeviceSetting(input.GetClientContext());

    // Parse named params from aliased constant arguments (index >= 2)
    for (idx_t i = 2; i < arguments.size(); i++) {
        auto &arg = *arguments[i];
        const auto &alias = argument_names ? (*argument_names)[i] : arg.GetAlias();
        if (alias.empty()) continue;

        if (arg.IsFoldable()) {
            auto val = ExpressionExecutor::EvaluateScalar(input.GetClientContext(), arg);

            if (alias == "min_cluster_size") {
                bind_data->params.min_cluster_size = val.GetValue<int32_t>();
            } else if (alias == "min_samples") {
                bind_data->params.min_samples = val.GetValue<int32_t>();
            } else if (alias == "metric") {
                bind_data->params.metric = val.GetValue<std::string>();
            } else if (alias == "cluster_selection_epsilon") {
                bind_data->params.cluster_selection_epsilon = val.GetValue<double>();
            } else if (alias == "cluster_selection_method") {
                bind_data->params.cluster_selection_method = val.GetValue<std::string>();
            } else if (alias == "allow_single_cluster") {
                bind_data->params.allow_single_cluster = val.GetValue<bool>();
            } else if (alias == "alpha") {
                bind_data->params.alpha = val.GetValue<double>();
            } else if (alias == "backend") {
                bind_data->params.backend = ParseBackend(val.GetValue<std::string>());
            } else if (alias == "max_cluster_size_fraction") {
                double frac = val.GetValue<double>();
                if (frac != 0.0 && (frac <= 0.0 || frac >= 1.0)) {
                    throw BinderException("max_cluster_size_fraction must be in (0,1) or 0 to disable");
                }
                bind_data->params.max_cluster_size_fraction = frac;
            } else if (alias == "calculate_medoid") {
                bind_data->params.calculate_medoid = val.GetValue<bool>();
            }
        }
    }

    // Build the return struct type: (key KEY_TYPE, label BIGINT, probability FLOAT, [is_medoid BOOL])
    child_list_t<LogicalType> struct_fields;
    struct_fields.emplace_back("key", bind_data->key_type);
    struct_fields.emplace_back("label", LogicalType::BIGINT);
    struct_fields.emplace_back("probability", LogicalType::FLOAT);
    if (bind_data->params.calculate_medoid) {
        struct_fields.emplace_back("is_medoid", LogicalType::BOOLEAN);
    }

    auto struct_type = LogicalType::STRUCT(struct_fields);
    input.GetBoundFunction().SetReturnType(LogicalType::LIST(struct_type));

    return bind_data;
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void RegisterHdbscanAggregate(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;

    AggregateFunction func(
        "hdbscan",
        {LogicalType::ANY, LogicalType::ANY},  // key, embedding
        LogicalType::LIST(LogicalType::ANY),   // overridden in bind
        AggregateFunction::StateSize<HdbscanAggState>,
        AggregateFunction::StateInitialize<HdbscanAggState, HdbscanAggOp>,
        HdbscanAggUpdate,
        HdbscanAggCombine,
        HdbscanAggFinalize,
        FunctionNullHandling::SPECIAL_HANDLING,
        nullptr,           // simple_update
        HdbscanAggBind,    // bind
        HdbscanAggDestroy); // destructor

    func.GetSignature().AddArgs("args", LogicalType::ANY).AddKwargs("options", LogicalType::ANY);

    loader.RegisterFunction(func);
}

} // namespace duckdb_hdbscan
