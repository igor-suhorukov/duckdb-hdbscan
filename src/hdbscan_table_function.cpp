#include "duckdb.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/common/types/vector.hpp"
#include "cluster_engine.hpp"
#include "vector_ingest.hpp"
#include "vulkan_sql.hpp"

#include <string>
#include <vector>
#include <cstring>

namespace duckdb_hdbscan {

// ---------------------------------------------------------------------------
// Bind data: stores all pre-computed results
// ---------------------------------------------------------------------------

struct HdbscanTVFData : public duckdb::TableFunctionData {
    duckdb::vector<duckdb::Value> keys;
    duckdb::vector<int64_t>       labels;
    duckdb::vector<float>         probs;
    duckdb::vector<char>          is_medoid;  // empty if not requested
    bool                          calculate_medoid = false;
    duckdb::LogicalType           key_type;
};

// ---------------------------------------------------------------------------
// Global state: tracks scan position
// ---------------------------------------------------------------------------

struct HdbscanTVFState : public duckdb::GlobalTableFunctionState {
    duckdb::idx_t offset = 0;
};

// ---------------------------------------------------------------------------
// Helper: parse named params from TableFunctionBindInput
// ---------------------------------------------------------------------------

static HdbscanParams ParseTVFParams(duckdb::TableFunctionBindInput &input) {
    HdbscanParams params;
    for (auto &kv : input.named_parameters) {
        const auto &key = kv.first;
        const auto &val = kv.second;
        if (val.IsNull()) continue;

        if (key == "min_cluster_size") {
            params.min_cluster_size = duckdb::IntegerValue::Get(val);
        } else if (key == "min_samples") {
            params.min_samples = duckdb::IntegerValue::Get(val);
        } else if (key == "metric") {
            params.metric = duckdb::StringValue::Get(val);
        } else if (key == "cluster_selection_epsilon") {
            params.cluster_selection_epsilon = duckdb::DoubleValue::Get(val);
        } else if (key == "cluster_selection_method") {
            params.cluster_selection_method = duckdb::StringValue::Get(val);
        } else if (key == "allow_single_cluster") {
            params.allow_single_cluster = duckdb::BooleanValue::Get(val);
        } else if (key == "alpha") {
            params.alpha = duckdb::DoubleValue::Get(val);
        } else if (key == "backend") {
            params.backend = ParseBackend(duckdb::StringValue::Get(val));
        } else if (key == "max_cluster_size_fraction") {
            double frac = duckdb::DoubleValue::Get(val);
            if (frac != 0.0 && (frac <= 0.0 || frac >= 1.0)) {
                throw duckdb::BinderException(
                    "max_cluster_size_fraction must be in (0,1) or 0 to disable");
            }
            params.max_cluster_size_fraction = frac;
        } else if (key == "calculate_medoid") {
            params.calculate_medoid = duckdb::BooleanValue::Get(val);
        }
    }
    return params;
}

// ---------------------------------------------------------------------------
// Bind
// ---------------------------------------------------------------------------

static duckdb::unique_ptr<duckdb::FunctionData> HdbscanTVFBind(
    duckdb::ClientContext &context,
    duckdb::TableFunctionBindInput &input,
    duckdb::vector<duckdb::LogicalType> &return_types,
    duckdb::vector<duckdb::Identifier> &names) {
    using namespace duckdb;

    auto bind_data = make_uniq<HdbscanTVFData>();

    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("hdbscan: query string must not be NULL");
    }
    std::string query_str = StringValue::Get(input.inputs[0]);

    HdbscanParams params = ParseTVFParams(input);
    params.vulkan_device = VulkanDeviceSetting(context);
    bind_data->calculate_medoid = params.calculate_medoid;

    // Execute the query
    auto &db_inst = DatabaseInstance::GetDatabase(context);
    Connection con(db_inst);
    auto result = con.Query(query_str);
    if (result->HasError()) {
        throw IOException("hdbscan TVF: query failed: " + result->GetError());
    }

    // Validate schema: exactly 2 columns
    if (result->GetTypes().size() < 2) {
        throw BinderException("hdbscan TVF: query must return at least 2 columns (key, embedding)");
    }

    bind_data->key_type = result->GetTypes()[0];

    // Materialize: collect key values and float embeddings
    std::vector<float> X_buf;
    idx_t n = 0;
    std::vector<bool> null_vec;

    for (;;) {
        auto chunk = result->Fetch();
        if (!chunk || chunk->size() == 0) break;

        auto &key_col = chunk->data[0];
        auto &emb_col = chunk->data[1];
        idx_t chunk_count = chunk->size();

        for (idx_t i = 0; i < chunk_count; i++) {
            bind_data->keys.push_back(key_col.GetValue(i));
            bool ok = IngestRow(emb_col, i, X_buf, n);
            null_vec.push_back(!ok);
        }
    }

    size_t total_rows = bind_data->keys.size();
    size_t m = X_buf.size() / (n > 0 ? n : 1);

    // Run clustering
    std::vector<int64_t> labels(m, -1);
    std::vector<float>   probs(m, 0.0f);
    std::vector<char>    is_medoid_buf;
    char *is_medoid_ptr = nullptr;
    if (params.calculate_medoid) {
        is_medoid_buf.assign(m, 0);
        is_medoid_ptr = is_medoid_buf.data();
    }

    if (m > 0 && n > 0) {
        std::string err = ClusterRun(X_buf.data(), m, n, total_rows,
                                     params, labels.data(), probs.data(), is_medoid_ptr);
        if (!err.empty()) {
            throw IOException("hdbscan TVF: clustering failed: " + err);
        }
    }

    // Fan out results (including NULL-embedding rows)
    bind_data->labels.resize(total_rows, -1);
    bind_data->probs.resize(total_rows, 0.0f);
    if (params.calculate_medoid) {
        bind_data->is_medoid.resize(total_rows, 0);
    }

    size_t clustered_idx = 0;
    for (size_t r = 0; r < total_rows; r++) {
        if (!null_vec[r]) {
            bind_data->labels[r] = labels[clustered_idx];
            bind_data->probs[r]  = probs[clustered_idx];
            if (params.calculate_medoid) {
                bind_data->is_medoid[r] = is_medoid_buf[clustered_idx];
            }
            clustered_idx++;
        }
        // NULL-vec rows keep label=-1, prob=0, is_medoid=0
    }

    // Set return types
    return_types.push_back(bind_data->key_type);
    names.push_back("key");
    return_types.push_back(LogicalType::BIGINT);
    names.push_back("label");
    return_types.push_back(LogicalType::FLOAT);
    names.push_back("probability");
    if (params.calculate_medoid) {
        return_types.push_back(LogicalType::BOOLEAN);
        names.push_back("is_medoid");
    }

    return bind_data;
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

static duckdb::unique_ptr<duckdb::GlobalTableFunctionState> HdbscanTVFInit(
    duckdb::ClientContext &,
    duckdb::TableFunctionInitInput &) {
    return duckdb::make_uniq<HdbscanTVFState>();
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

static void HdbscanTVFScan(duckdb::ClientContext &,
                            duckdb::TableFunctionInput &data_p,
                            duckdb::DataChunk &output) {
    using namespace duckdb;

    auto &bind_data  = data_p.bind_data->CastNoConst<HdbscanTVFData>();
    auto &state      = data_p.global_state->Cast<HdbscanTVFState>();

    idx_t total_rows = bind_data.keys.size();
    if (state.offset >= total_rows) {
        output.SetChildCardinality(0);
        return;
    }

    idx_t chunk_size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, total_rows - state.offset);
    output.SetChildCardinality(chunk_size);

    auto &key_col   = output.data[0];
    auto &label_col = output.data[1];
    auto &prob_col  = output.data[2];

    auto label_data = FlatVector::GetDataMutable<int64_t>(label_col);
    auto prob_data  = FlatVector::GetDataMutable<float>(prob_col);
    auto &label_validity = FlatVector::ValidityMutable(label_col);
    auto &prob_validity  = FlatVector::ValidityMutable(prob_col);

    uint8_t *medoid_data = nullptr;
    if (bind_data.calculate_medoid && output.ColumnCount() > 3) {
        medoid_data = FlatVector::GetDataMutable<uint8_t>(output.data[3]);
    }

    for (idx_t i = 0; i < chunk_size; i++) {
        idx_t r = state.offset + i;
        key_col.SetValue(i, bind_data.keys[r]);

        if (bind_data.labels[r] == -1 && bind_data.probs[r] == 0.0f &&
            !bind_data.is_medoid.empty() && bind_data.is_medoid[r] == 0 &&
            /* check if it was a null-embedding row - we can't distinguish from noise here,
               so always emit valid label=-1 */ true) {
            label_data[i]     = bind_data.labels[r];
            label_validity.SetValid(i);
            prob_data[i]      = bind_data.probs[r];
            prob_validity.SetValid(i);
        } else {
            label_data[i] = bind_data.labels[r];
            label_validity.SetValid(i);
            prob_data[i] = bind_data.probs[r];
            prob_validity.SetValid(i);
        }

        if (medoid_data) {
            medoid_data[i] = bind_data.is_medoid.empty() ? 0 : bind_data.is_medoid[r];
        }
    }

    state.offset += chunk_size;
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void RegisterHdbscanTableFunction(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;

    TableFunction func("hdbscan",
                       {LogicalType::VARCHAR},
                       HdbscanTVFScan,
                       HdbscanTVFBind,
                       HdbscanTVFInit);

    // Named parameters (same set as aggregate)
    func.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
        options.Add("min_cluster_size", LogicalType::INTEGER)
               .Add("min_samples", LogicalType::INTEGER)
               .Add("metric", LogicalType::VARCHAR)
               .Add("cluster_selection_epsilon", LogicalType::DOUBLE)
               .Add("cluster_selection_method", LogicalType::VARCHAR)
               .Add("allow_single_cluster", LogicalType::BOOLEAN)
               .Add("alpha", LogicalType::DOUBLE)
               .Add("backend", LogicalType::VARCHAR)
               .Add("max_cluster_size_fraction", LogicalType::DOUBLE)
               .Add("calculate_medoid", LogicalType::BOOLEAN);
    });

    loader.RegisterFunction(func);
}

} // namespace duckdb_hdbscan
