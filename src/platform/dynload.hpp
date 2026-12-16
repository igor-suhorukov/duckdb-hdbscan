#pragma once
#include <string>
namespace duckdb_hdbscan {
void* OpenLibrary(const std::string& path);
void* GetSymbol(void* handle, const std::string& name);
void CloseLibrary(void* handle);
} // namespace duckdb_hdbscan
