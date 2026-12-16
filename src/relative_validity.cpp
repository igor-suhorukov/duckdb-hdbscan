// relative_validity.cpp
// The SQL surface of the fast DBCV approximation: an aggregate that scores a
// labelling already in a table against the mutual-reachability MST of the same
// points.
//
//   SELECT hdbscan_relative_validity(cluster_id, l2_normalize(embedding_vector),
//                                    min_samples := 1, backend := 'auto')
//   FROM   embeddings_cluster_x c JOIN embeddings_x e ON ...
//
// Deliberately separate from the `hdbscan` aggregate rather than another field
// of its result: the labelling worth scoring is the one a whole fit finally
// wrote -- many hdbscan() calls, the acceptance gate, attach-or-noise and the
// residue sweep -- and no single call has ever seen it.  The MST does not care:
// it is a property of the points, min_samples and the metric alone.

#include "duckdb.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "cluster_engine.hpp"
#include "vector_ingest.hpp"
#include "vulkan_sql.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace duckdb_hdbscan {

struct ValidityBindData : public duckdb::FunctionData {
    HdbscanParams params;

    duckdb::unique_ptr<duckdb::FunctionData> Copy() const override {
        auto copy = duckdb::make_uniq<ValidityBindData>();
        copy->params = params;
        return copy;
    }
    bool Equals(const duckdb::FunctionData &) const override {
        return true; // params are constant
    }
};

struct ValidityAggState {
    std::vector<float>   *X;       // row-major embeddings, non-NULL rows only
    std::vector<int64_t> *labels;  // one per ingested row; NULL label reads as noise
    duckdb::idx_t         n;       // embedding dimension
};

struct ValidityAggOp {
    static void Initialize(ValidityAggState &state) {
        state.X      = new std::vector<float>();
        state.labels = new std::vector<int64_t>();
        state.n      = 0;
    }
    static bool IgnoreNull() { return false; }
};

static void ValidityAggDestroy(duckdb::Vector &state_vector,
                               duckdb::AggregateInputData &,
                               duckdb::idx_t count) {
    using namespace duckdb;
    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<ValidityAggState*>(state_data);
    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];
        delete state.X;
        delete state.labels;
        state.X      = nullptr;
        state.labels = nullptr;
    }
}

static void ValidityAggUpdate(duckdb::Vector inputs[],
                              duckdb::AggregateInputData &,
                              duckdb::idx_t,
                              duckdb::Vector &state_vector,
                              duckdb::idx_t count) {
    using namespace duckdb;

    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<ValidityAggState*>(state_data);

    auto &label_vec = inputs[0];
    auto &emb_vec   = inputs[1];

    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];

        // A row with no vector is not a point of the space and cannot be an end
        // of an MST edge, so it is dropped rather than counted as noise: it
        // would otherwise dilute the score with rows the fit never saw.
        const idx_t before = state.X->size();
        if (!IngestRow(emb_vec, i, *state.X, state.n)) {
            continue;
        }
        if (state.X->size() == before) {
            continue;
        }
        Value label_val = label_vec.GetValue(i);
        state.labels->push_back(label_val.IsNull() ? -1 : label_val.GetValue<int64_t>());
    }
}

static void ValidityAggCombine(duckdb::Vector &state_vector,
                               duckdb::Vector &combined,
                               duckdb::AggregateInputData &,
                               duckdb::idx_t count) {
    using namespace duckdb;

    auto src_ptr = FlatVector::GetData<ValidityAggState*>(state_vector);
    auto dst_ptr = FlatVector::GetData<ValidityAggState*>(combined);

    for (idx_t i = 0; i < count; i++) {
        auto &src = *src_ptr[i];
        auto &dst = *dst_ptr[i];
        if (!src.labels || src.labels->empty()) continue;
        if (dst.n == 0) dst.n = src.n;
        dst.X->insert(dst.X->end(), src.X->begin(), src.X->end());
        dst.labels->insert(dst.labels->end(), src.labels->begin(), src.labels->end());
    }
}

static void ValidityAggFinalize(duckdb::Vector &state_vector,
                                duckdb::AggregateFinalizeInputData &aggr_input_data,
                                duckdb::Vector &result,
                                duckdb::idx_t count,
                                duckdb::idx_t offset) {
    using namespace duckdb;

    UnifiedVectorFormat state_data;
    state_vector.ToUnifiedFormat(state_data);
    auto states = UnifiedVectorFormat::GetData<ValidityAggState*>(state_data);
    auto &bind_data = aggr_input_data.bind_data->Cast<ValidityBindData>();

    auto result_data     = FlatVector::GetDataMutable<double>(result);
    auto &result_validity = FlatVector::ValidityMutable(result);

    for (idx_t i = 0; i < count; i++) {
        auto &state = *states[state_data.sel->get_index(i)];
        const auto rid = i + offset;

        const size_t n = state.n;
        const size_t m = state.labels ? state.labels->size() : 0;
        if (m < 2 || n == 0) {
            // Under two points there is no spanning tree and nothing to say.
            result_validity.SetInvalid(rid);
            continue;
        }

        double score = std::nan("");
        std::string err = RelativeValidityRun(state.X->data(), m, n, state.labels->data(),
                                              bind_data.params, &score);
        if (!err.empty()) {
            throw duckdb::IOException("HDBSCAN relative validity failed: " + err);
        }
        if (std::isnan(score)) {
            // Every point noise, or no MST: honestly nothing, never a zero that
            // would read as a measured score of exactly no separation.
            result_validity.SetInvalid(rid);
            continue;
        }
        result_data[rid] = score;
        result_validity.SetValid(rid);
    }
}

static duckdb::unique_ptr<duckdb::FunctionData> ValidityAggBind(duckdb::BindAggregateFunctionInput &input) {
    using namespace duckdb;

    auto &arguments = input.GetArguments();
    const auto argument_names = input.GetArgumentNames();
    auto bind_data = make_uniq<ValidityBindData>();
    bind_data->params.vulkan_device = VulkanDeviceSetting(input.GetClientContext());
    // The MST is built at min_samples, and min_cluster_size only ever stands in
    // for it when it was not named (effective_min_samples).  Nothing here
    // selects clusters, so it has no other meaning in this function.
    bind_data->params.min_cluster_size = 1;

    for (idx_t i = 2; i < arguments.size(); i++) {
        auto &arg = *arguments[i];
        const auto &alias = argument_names ? (*argument_names)[i] : arg.GetAlias();
        if (alias.empty() || !arg.IsFoldable()) continue;
        auto val = ExpressionExecutor::EvaluateScalar(input.GetClientContext(), arg);

        if (alias == "min_samples") {
            bind_data->params.min_samples = val.GetValue<int32_t>();
        } else if (alias == "metric") {
            bind_data->params.metric = val.GetValue<std::string>();
        } else if (alias == "alpha") {
            bind_data->params.alpha = val.GetValue<double>();
        } else if (alias == "backend") {
            bind_data->params.backend = ParseBackend(val.GetValue<std::string>());
        } else {
            throw BinderException("hdbscan_relative_validity: unknown parameter '" + alias.GetIdentifierName() +
                                  "'; expected min_samples, metric, alpha or backend");
        }
    }
    return bind_data;
}

void RegisterRelativeValidity(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;

    AggregateFunction func(
        "hdbscan_relative_validity",
        {LogicalType::BIGINT, LogicalType::ANY},   // label, embedding
        LogicalType::DOUBLE,
        AggregateFunction::StateSize<ValidityAggState>,
        AggregateFunction::StateInitialize<ValidityAggState, ValidityAggOp>,
        ValidityAggUpdate,
        ValidityAggCombine,
        ValidityAggFinalize,
        FunctionNullHandling::SPECIAL_HANDLING,
        nullptr,              // simple_update
        ValidityAggBind,      // bind
        ValidityAggDestroy);  // destructor

    func.GetSignature().AddArgs("args", LogicalType::ANY).AddKwargs("options", LogicalType::ANY);

    loader.RegisterFunction(func);
}

} // namespace duckdb_hdbscan
