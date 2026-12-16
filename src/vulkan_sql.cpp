#include "vulkan_sql.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#ifdef HDBSCAN_HAVE_VULKAN
#include "vulkan/context.hpp"
#include "vulkan/vk_hdbscan.hpp"
#endif

#include <string>
#include <vector>

namespace duckdb_hdbscan {

namespace {

constexpr const char *kDeviceSetting = "hdbscan_vulkan_device";

// ---------------------------------------------------------------------------
// hdbscan_vulkan_devices() -- one row per device the backend would consider
// ---------------------------------------------------------------------------
//
// Enumeration only: this creates a Vulkan instance, asks it what is present and
// tears it down again, so listing devices never pays the 50-200 ms of device
// and pipeline creation a fit does (2.7).  A device that speaks less than
// Vulkan 1.2 or offers no compute queue is not listed at all -- it is not
// selectable, and `index` counts only the ones that are.

struct DeviceRow {
    int32_t index = 0;
    std::string name;
    std::string driver;
    std::string device_type;
    int32_t subgroup_size = 0;
    int64_t max_shared_memory = 0;
    int64_t max_storage_buffer = 0;
    bool int64_atomics = false;
    bool coopmat = false;
    bool selected = false;
};

struct VulkanDevicesData : public duckdb::TableFunctionData {
    std::vector<DeviceRow> rows;
};

struct VulkanDevicesState : public duckdb::GlobalTableFunctionState {
    duckdb::idx_t offset = 0;
};

std::vector<DeviceRow> CollectDeviceRows() {
    std::vector<DeviceRow> rows;
#ifdef HDBSCAN_HAVE_VULKAN
    std::string error;
    for (const vk::DeviceListEntry &entry : vk::EnumerateDevices(error)) {
        DeviceRow row;
        row.index = static_cast<int32_t>(entry.index);
        row.name = entry.info.name;
        row.driver = entry.info.driver;
        row.device_type = entry.info.device_type;
        row.subgroup_size = static_cast<int32_t>(entry.info.subgroup_size);
        row.max_shared_memory = static_cast<int64_t>(entry.info.max_shared_memory);
        row.max_storage_buffer = static_cast<int64_t>(entry.info.max_storage_buffer_range);
        // What §3.3's packed argmin needs, i.e. whether this device can run K2
        // rather than only K1 (2.4 guarantees the atomics in 1.2; shaderInt64
        // is a separate, core-1.0 feature and neither implies the other).
        row.int64_atomics = entry.info.has_shader_int64 && entry.info.has_buffer_int64_atomics;
        row.coopmat = entry.info.has_coopmat_f16_f32;
        row.selected = entry.selected;
        rows.push_back(std::move(row));
    }
#endif
    return rows;
}

duckdb::unique_ptr<duckdb::FunctionData> VulkanDevicesBind(
    duckdb::ClientContext &context, duckdb::TableFunctionBindInput &,
    duckdb::vector<duckdb::LogicalType> &return_types,
    duckdb::vector<duckdb::Identifier> &names) {
    using namespace duckdb;

    auto bind_data = make_uniq<VulkanDevicesData>();
    // The session's setting decides which row comes back `selected`, and a fit
    // in this session would push the same value, so push it here too rather
    // than describe a device the next fit will not use.
    ApplyVulkanDeviceSetting(context);
    bind_data->rows = CollectDeviceRows();

    names.emplace_back("index");              return_types.emplace_back(LogicalType::INTEGER);
    names.emplace_back("name");               return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("driver");             return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("device_type");        return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("subgroup_size");      return_types.emplace_back(LogicalType::INTEGER);
    names.emplace_back("max_shared_memory");  return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("max_storage_buffer"); return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("int64_atomics");      return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("coopmat");            return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("selected");           return_types.emplace_back(LogicalType::BOOLEAN);

    return std::move(bind_data);
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> VulkanDevicesInit(
    duckdb::ClientContext &, duckdb::TableFunctionInitInput &) {
    return duckdb::make_uniq<VulkanDevicesState>();
}

void VulkanDevicesScan(duckdb::ClientContext &, duckdb::TableFunctionInput &input,
                       duckdb::DataChunk &output) {
    using namespace duckdb;

    auto &data = input.bind_data->Cast<VulkanDevicesData>();
    auto &state = input.global_state->Cast<VulkanDevicesState>();

    idx_t count = 0;
    while (state.offset < data.rows.size() && count < STANDARD_VECTOR_SIZE) {
        const DeviceRow &row = data.rows[state.offset++];
        output.data[0].Append(Value::INTEGER(row.index));
        output.data[1].Append(Value(row.name));
        output.data[2].Append(Value(row.driver));
        output.data[3].Append(Value(row.device_type));
        output.data[4].Append(Value::INTEGER(row.subgroup_size));
        output.data[5].Append(Value::BIGINT(row.max_shared_memory));
        output.data[6].Append(Value::BIGINT(row.max_storage_buffer));
        output.data[7].Append(Value::BOOLEAN(row.int64_atomics));
        output.data[8].Append(Value::BOOLEAN(row.coopmat));
        output.data[9].Append(Value::BOOLEAN(row.selected));
        count++;
    }
    output.CheckCardinality(count);
}

// ---------------------------------------------------------------------------
// hdbscan_gpu_info() -- what a GPU fit would use, and why not when it would not
// ---------------------------------------------------------------------------
//
// Unlike the listing, this describes the *live* device, so it creates one
// (2.7's process-global context) exactly as a fit would.  The subgroup width it
// reports is the measured one -- read from inside a kernel, not off a property,
// for the reason §7.5 gives.
void HdbscanGpuInfoExecute(duckdb::DataChunk &, duckdb::ExpressionState &state,
                           duckdb::Vector &result) {
    using namespace duckdb;

    ApplyVulkanDeviceSetting(state.GetContext());

    std::string info = "vulkan=";
#ifdef HDBSCAN_HAVE_VULKAN
    info += vk::DeviceDescription();
    if (!vk::DeviceSelector().empty()) {
        info += " [selector '" + vk::DeviceSelector() + "']";
    }
#else
    info += "not built (needs vulkan/vulkan.h and glslc at build time)";
#endif

    result.SetVectorType(VectorType::CONSTANT_VECTOR);
    auto result_data = ConstantVector::GetData<duckdb::string_t>(result);
    *result_data = StringVector::AddString(result, info);
}

} // namespace

std::string VulkanDeviceSetting(duckdb::ClientContext &context) {
    duckdb::Value value;
    if (context.TryGetCurrentSetting(kDeviceSetting, value) && !value.IsNull()) {
        return value.ToString();
    }
    return std::string();
}

void ApplyVulkanDeviceSetting(duckdb::ClientContext &context) {
#ifdef HDBSCAN_HAVE_VULKAN
    vk::SelectDevice(VulkanDeviceSetting(context));
#else
    (void)context;
#endif
}

void RegisterVulkanSql(duckdb::ExtensionLoader &loader) {
    using namespace duckdb;

    TableFunction devices("hdbscan_vulkan_devices", {}, VulkanDevicesScan, VulkanDevicesBind,
                          VulkanDevicesInit);
    loader.RegisterFunction(devices);

    ScalarFunction gpu_info("hdbscan_gpu_info", {}, LogicalType::VARCHAR, HdbscanGpuInfoExecute);
    gpu_info.SetStability(FunctionStability::VOLATILE);
    loader.RegisterFunction(gpu_info);

    // Registered whether or not Vulkan is compiled in, so that a script written
    // against a GPU build still parses on a CPU-only one; there it names a
    // device nothing will ever look for.
    DBConfig::GetConfig(loader.GetDatabaseInstance())
        .AddExtensionOption(kDeviceSetting,
                            "Vulkan device for the hdbscan backend: an index from "
                            "hdbscan_vulkan_devices(), a case-sensitive substring of a device "
                            "name, or '' to fall back to DUCKDB_HDBSCAN_VULKAN_DEVICE and then "
                            "to the automatic ranking",
                            LogicalType::VARCHAR, Value(""));
}

} // namespace duckdb_hdbscan
