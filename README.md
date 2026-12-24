# DuckDB `hdbscan` extension

Group embedding vectors stored in a `FLOAT[]` or `FLOAT[N]` column by density
without specifying the number of clusters. The extension automatically uses
Vulkan for eligible workloads and runs on the CPU otherwise.

## Installation

Install `hdbscan` once from the [DuckDB Community Extensions repository](https://github.com/duckdb/community-extensions/tree/main/extensions/hdbscan)
and load it in each DuckDB session.

```sql
INSTALL hdbscan FROM community;
LOAD hdbscan;
```

## Quick start

Generate two groups of points and count how many points HDBSCAN assigns to each
cluster. This query returns two clusters of 10 points each.

```sql
SELECT label, count(*) AS points
FROM hdbscan(
    'SELECT i AS id, [i % 2 * 10, i * 0.01]::FLOAT[] AS embedding FROM range(20) t(i)',
    min_cluster_size => 3
)
GROUP BY label
ORDER BY label;
```

## SQL interfaces

```sql
-- Records in / records out (aggregate):
SELECT UNNEST(hdbscan(id, embedding, min_cluster_size := 15), recursive := true) FROM users;

-- Convenience table function (query as a string literal):
SELECT * FROM hdbscan('SELECT id, embedding FROM users', min_cluster_size => 15);

-- Optional per-cluster medoid flag (adds an is_medoid column):
SELECT * FROM hdbscan('SELECT id, embedding FROM users',
                      min_cluster_size => 15, calculate_medoid => true);
```

Per-point output: the **key** (passed through), `label BIGINT` (`-1` = noise),
`probability FLOAT`, and — when `calculate_medoid` is set — `is_medoid BOOLEAN`.

Also provided:
- `l2_normalize(FLOAT[]) -> FLOAT[]` — unit-normalize a vector (zero-norm returned
  unchanged; NULL input / NULL element → NULL).
- `hdbscan_backend() -> 'vulkan' | 'cpu'` — which backend `'auto'` would
  use on an input large enough to be worth moving.
- `hdbscan_cpu_info() -> VARCHAR` — `'<simd kernel>/<threads>'`, e.g. `'avx2/16'`.
- `hdbscan_gpu_info() -> VARCHAR` — the live Vulkan device, e.g. `vulkan=NVIDIA
  GeForce RTX 5080 Laptop GPU (NVIDIA 570.195.03, subgroup 32, shared 49152B)`, or
  why there is none.
- `hdbscan_vulkan_devices()` — a table of the selectable Vulkan devices.

### Named parameters

`min_cluster_size`(5), `min_samples`(=min_cluster_size), `metric`('euclidean'),
`cluster_selection_epsilon`(0.0), `cluster_selection_method`('eom'|'leaf'),
`allow_single_cluster`(false), `alpha`(1.0),
`backend`('auto'|'vulkan'|'cpu'),
`max_cluster_size_fraction`(0.0 = off; valid in (0,1)), `calculate_medoid`(false).

## Backends

| `backend` | What runs | Where |
|---|---|---|
| `'vulkan'` | the extension's own compute backend | any GPU with a Vulkan 1.2 driver; Linux and Windows, nothing to install |
| `'cpu'` | the portable C++ engine | everywhere |
| `'auto'` | Vulkan when the device and workload are eligible, otherwise CPU | — |

The Vulkan backend runs the core distances and the MST on the GPU — and the
medoid pass too, when one is asked for — while the cluster-selection tail stays
on the CPU. It therefore returns **the same partition as `'cpu'`**, up to
renumbering cluster IDs. `probability` can move
in its last few ULP.

`'auto'` reaches for Vulkan only on a **discrete** GPU, and only above a size
gate: measured, an integrated Radeon and a software device both lose to 16 CPU
cores at every size tried (plan §5.6a). Naming `backend := 'vulkan'` uses
whatever device is selected regardless — no gates — and errors rather than
falling back if there is none.

### Choosing a device

```sql
SELECT index, name, device_type, subgroup_size, selected FROM hdbscan_vulkan_devices();
-- 0 │ AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) │ integrated │ 64 │ false
-- 1 │ NVIDIA GeForce RTX 5080 Laptop GPU           │ discrete   │ 32 │ true
-- 2 │ llvmpipe (LLVM 20.1.2, 256 bits)             │ cpu        │  8 │ false

SET hdbscan_vulkan_device = '0';          -- by index, as listed above
SET hdbscan_vulkan_device = 'llvmpipe';   -- or by a case-sensitive substring of the name
RESET hdbscan_vulkan_device;              -- back to automatic selection
```

The setting is per session; the device it names is per **process**, because the
Vulkan context is created once and reused (plan 2.7). Two sessions asking for
different devices make each fit rebuild that context — correct, but 50–200 ms a
switch. `DUCKDB_HDBSCAN_VULKAN_DEVICE` takes the same grammar and applies
whenever the setting is empty.

### Environment overrides (diagnostics)

| Variable | Effect |
|---|---|
| `DUCKDB_HDBSCAN_VULKAN=1` | force the Vulkan path wherever a kernel accepts the shape, skipping every profitability gate |
| `DUCKDB_HDBSCAN_VULKAN_DEVICE` | device index or name substring, when the SQL setting is empty |
| `DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE=1` | run the medoid kernel even where it is measured to lose |
| `DUCKDB_HDBSCAN_VULKAN_TRACE=1` | per-round Borůvka progress on stderr |
| `DUCKDB_HDBSCAN_VULKAN_EXPANDED=1` | expanded-form distances (`‖a‖²+‖b‖²−2a·b`), a precision experiment — plan §8 |
| `DUCKDB_HDBSCAN_VULKAN_COOPMAT=1` | fp16 cooperative-matrix kernels, an experiment arm that reclusters real points — plan §5.4 |

## Build from source

The build needs a C++17 toolchain, CMake, and the pinned Git submodules.
The DuckDB submodule pins version **2.0.1**.
Native 64-bit community builds get `vulkan-headers` through vcpkg and embed
the precompiled SPIR-V shaders in the extension. The driver loads at runtime,
so a machine without Vulkan can still run CPU queries.

For a local build without vcpkg, install Vulkan headers that define
`VK_KHR_cooperative_matrix` (for example, a recent `libvulkan-dev` on Debian
or Ubuntu). Without suitable headers, CMake builds the CPU backend alone.
WebAssembly builds are CPU-only.

```bash
git submodule update --init --recursive
GEN=ninja make
make test
```

The extension is built at `build/release/extension/hdbscan/hdbscan.duckdb_extension`.
Use `GEN=ninja make EXT_FLAGS=-DHDBSCAN_ENABLE_VULKAN=OFF` for an explicit
CPU-only build. With Vulkan enabled, `HDBSCAN_TEST_VULKAN=1 make test` also runs
the Vulkan tests. To exercise Vulkan through Mesa's software driver on Linux,
point `VK_ICD_FILENAMES` at its `lvp_icd` manifest.

To check cold and cached FP16 cooperative matrix pipelines on Linux, run
`bench/build.sh` and then `bench/vk_coopmat_check.sh NVIDIA`. The optional
argument selects a device. This check uses Python 3 and GNU `timeout`.
It exits with status 77 for unsupported hardware and 124 for a 30-second timeout.

### Updating the Vulkan shaders

Only shader authors need `glslc`. After editing a `.comp` file, regenerate
the bundled shaders from the repository root and commit the changed
`.spv.inc` files with the source. The bundled shaders were generated with
shaderc 2024.4. CMake checks the source hashes when configuring a Vulkan build.

```bash
cmake -P src/vulkan/shaders/shaders.cmake
```

## Verification

```sql
SELECT hdbscan_backend();                  -- vulkan | cpu
SELECT hdbscan_gpu_info();                 -- which device, or why there is none
SELECT * FROM hdbscan_vulkan_devices();    -- everything selectable
```

Force a backend with `backend := 'cpu' | 'vulkan'`.

- **cpu vs vulkan** is an exact claim: the same partition, point for point, up to
  cluster numbering. `make test` covers the SQL surface; `HDBSCAN_TEST_VULKAN=1
  make test` adds `test/sql/hdbscan_vulkan.test`, which asserts the agreement and
  runs with no GPU at all under
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`. `bench/` holds
  the rest: `vulkan_sql_check.sh` (real collection, checksummed),
  `vk_device_matrix.sh` (every device × metric), `vk_shape_sweep.sh`,
  `concurrent_check`.
