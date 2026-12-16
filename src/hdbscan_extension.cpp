#define DUCKDB_EXTENSION_MAIN

#include "hdbscan_extension.hpp"
#include "duckdb.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb_hdbscan {
void RegisterHdbscanAggregate(duckdb::ExtensionLoader &loader);
void RegisterRelativeValidity(duckdb::ExtensionLoader &loader);
void RegisterHdbscanTableFunction(duckdb::ExtensionLoader &loader);
void RegisterL2Normalize(duckdb::ExtensionLoader &loader);
void RegisterHdbscanBackend(duckdb::ExtensionLoader &loader);
void RegisterVulkanSql(duckdb::ExtensionLoader &loader);
} // namespace duckdb_hdbscan

namespace duckdb {

static void LoadInternal(ExtensionLoader &loader) {
    duckdb_hdbscan::RegisterHdbscanAggregate(loader);
    duckdb_hdbscan::RegisterRelativeValidity(loader);
    duckdb_hdbscan::RegisterHdbscanTableFunction(loader);
    duckdb_hdbscan::RegisterL2Normalize(loader);
    duckdb_hdbscan::RegisterHdbscanBackend(loader);
    duckdb_hdbscan::RegisterVulkanSql(loader);
}

void HdbscanExtension::Load(ExtensionLoader &loader) {
    LoadInternal(loader);
}

std::string HdbscanExtension::Name() {
    return "hdbscan";
}

std::string HdbscanExtension::Version() const {
#ifdef EXT_VERSION_HDBSCAN
    return EXT_VERSION_HDBSCAN;
#else
    return "";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(hdbscan, loader) {
    duckdb::LoadInternal(loader);
}

}
