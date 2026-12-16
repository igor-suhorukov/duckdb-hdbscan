#pragma once
// The SQL surface of the Vulkan backend (Phase 4 of doc/vulkan_backend_plan.md):
// which devices exist, which one is in use, and how to choose.
//
// Everything here works in a build with no Vulkan compiled in -- the listing is
// empty and hdbscan_gpu_info() says why -- so the surface does not change shape
// between builds.

#include "duckdb.hpp"

#include <string>

namespace duckdb {
class ExtensionLoader;
}

namespace duckdb_hdbscan {

// hdbscan_vulkan_devices(), hdbscan_gpu_info(), and the hdbscan_vulkan_device
// setting they document.
void RegisterVulkanSql(duckdb::ExtensionLoader &loader);

// The hdbscan_vulkan_device setting in force on this connection, or "" when it
// is unset -- in which case DUCKDB_HDBSCAN_VULKAN_DEVICE, and then the
// automatic ranking, decide.
//
// Read at bind time by both parameter sites: the setting is per-session and
// per-statement, while the device it names is process-global (2.7), so the
// value has to travel with the fit rather than be looked up inside it.
std::string VulkanDeviceSetting(duckdb::ClientContext &context);

// Push that setting at the backend, so a SET is visible to the functions that
// *report* on the device rather than only to the next fit.  A no-op in a build
// without Vulkan.
void ApplyVulkanDeviceSetting(duckdb::ClientContext &context);

} // namespace duckdb_hdbscan
