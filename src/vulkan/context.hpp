#pragma once
// A minimal Vulkan 1.2 compute harness for the HDBSCAN backend.
//
// Everything here exists to satisfy three constraints from doc/vulkan_backend_plan.md:
//
//   §3.6  The extension must still load on a machine with no Vulkan at all, so
//         the loader is dlopen'd through platform/dynload and every entry point
//         is fetched through vkGetInstanceProcAddr.  Nothing links against
//         libvulkan.
//   2.7  Vulkan device and pipeline creation takes 50-200 ms, so this context is
//         process-global, created once, and torn down explicitly.
//   2.6   Vulkan command pools are not thread-safe and DuckDB can run several
//         hdbscan() aggregates at once, so submission is serialised by a mutex.
//
// Only what the compute path needs is wrapped: storage buffers, one compute
// pipeline per shader, and a synchronous dispatch.  No swapchain, no images, no
// render pass, no descriptor-set caching.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb_hdbscan {
namespace vk {

// Everything with a Vulkan lifetime -- loader handle, instance, device, queue,
// command pool, submission mutex -- lives in one opaque type defined in
// context.cpp, so no translation unit but that one needs vulkan.h.  Buffer and
// Pipeline borrow a pointer to it; the Context outlives both.
struct ContextOwner;

// What the caller may want to report or gate on.  Mirrors what vk_probe prints.
struct DeviceInfo {
    std::string name;             // VkPhysicalDeviceProperties::deviceName
    std::string driver;           // driverName + driverInfo
    std::string device_type;      // "discrete" | "integrated" | "virtual" | "cpu" | "other"
    uint32_t subgroup_size = 0;   // §3.2 / §7.5 — 8 on lavapipe, 32 NVIDIA, 64 AMD
    uint32_t max_shared_memory = 0;
    uint64_t max_storage_buffer_range = 0; // hard cap on one binding; 128 MB on lavapipe
    uint64_t max_workgroup_count_x = 0;
    uint32_t max_workgroup_invocations = 0;
    bool discrete = false;
    // VK_PHYSICAL_DEVICE_TYPE_CPU — lavapipe and friends.  Correct, and the one
    // class of device `backend := 'auto'` must never pick on its own: it is the
    // same CPU the CPU backend already uses, plus a copy in each direction
    // (§5.2d measured 0.1× at m = 2 000).  Reachable only by asking for it.
    bool software = false;
    bool has_buffer_int64_atomics = false; // 2.4 — §3.3's packed argmin needs this
    bool has_shader_int64 = false;         // uint64_t in a shader at all; the atomics imply nothing without it
    // §7.7's experimental arm: VK_KHR_cooperative_matrix advertising the
    // 16x16x16 f16/f16 → f32 subgroup shape, plus the shaderFloat16 and
    // vulkanMemoryModel features its SPIR-V declares.  True only when ALL of
    // that holds — one flag, because the kernel needs the conjunction.
    bool has_coopmat_f16_f32 = false;
};

// What a buffer is for.  The distinction is not cosmetic: a storage buffer the
// shader reads m times per fit must live in device memory, and on a card without
// ReBAR that memory is not host-visible at all, so the upload has to go through
// a staging buffer.  §3.6 notes ReBAR removes the staging copy; it does not
// remove the need for the path, because ReBAR is not universal.
enum class BufferKind {
    Device,   // device-local, shader-visible, not mappable
    Upload,   // host-visible, mapped, copied *to* a Device buffer
    Download, // host-visible, mapped, copied *from* a Device buffer
};

// A storage buffer plus its memory.  Move-only; the Context outlives it.
class Buffer {
public:
    Buffer() = default;
    ~Buffer();
    Buffer(Buffer &&other) noexcept;
    Buffer &operator=(Buffer &&other) noexcept;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    bool Valid() const { return handle_ != nullptr; }
    uint64_t Size() const { return size_; }
    // Non-null only for host-visible buffers.
    void *Mapped() const { return mapped_; }

private:
    friend class Context;
    ContextOwner *owner_ = nullptr; // borrowed; the Context outlives every Buffer
    void *handle_ = nullptr;        // VkBuffer
    void *memory_ = nullptr; // VkDeviceMemory
    void *mapped_ = nullptr;
    uint64_t size_ = 0;
    void Reset();
};

// One compute pipeline: shader module + layout + descriptor set.
class Pipeline {
public:
    Pipeline() = default;
    ~Pipeline();
    Pipeline(Pipeline &&other) noexcept;
    Pipeline &operator=(Pipeline &&other) noexcept;
    Pipeline(const Pipeline &) = delete;
    Pipeline &operator=(const Pipeline &) = delete;

    bool Valid() const { return pipeline_ != nullptr; }

private:
    friend class Context;
    ContextOwner *owner_ = nullptr;
    void *pipeline_ = nullptr;        // VkPipeline
    void *layout_ = nullptr;          // VkPipelineLayout
    void *set_layout_ = nullptr;      // VkDescriptorSetLayout
    void *descriptor_pool_ = nullptr; // VkDescriptorPool
    void *descriptor_set_ = nullptr;  // VkDescriptorSet
    uint32_t binding_count_ = 0;
    void Reset();
};

// A specialization constant, always a 32-bit scalar here.
struct SpecConstant {
    uint32_t id;
    uint32_t value;
};

class Context {
public:
    ~Context();
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    const DeviceInfo &Info() const { return info_; }

    // Upload/Download buffers come back mapped; Device buffers never do.
    // Returns an invalid Buffer if allocation fails -- callers must fall back to
    // the CPU rather than treat this as fatal (§8, VRAM).
    Buffer CreateBuffer(uint64_t size, BufferKind kind);

    // Submits a whole-buffer copy and waits for it.  Both buffers must be at
    // least `size` bytes.
    bool CopyBuffer(Buffer &dst, const Buffer &src, uint64_t size);

    // Fills the whole buffer with a repeated 32-bit word and waits.  What K2
    // uses to reset point_best[] to its all-ones sentinel each Borůvka round —
    // 0xFFFFFFFF repeated is also the largest packed uint64, so one fill value
    // serves both word sizes.  Device buffers only.
    bool FillBuffer(Buffer &dst, uint32_t value);

    // Builds a compute pipeline from SPIR-V words.  `binding_count` storage
    // buffers are bound at set 0, bindings 0..n-1.
    Pipeline CreatePipeline(const uint32_t *spirv, size_t word_count, uint32_t binding_count,
                            uint32_t push_constant_bytes, const std::vector<SpecConstant> &spec);

    // Points the pipeline's descriptor set at these buffers.  Call before
    // Dispatch; the binding survives until changed.
    void BindBuffers(Pipeline &pipeline, const std::vector<const Buffer *> &buffers);

    // Records and submits one dispatch, then waits for it.  Synchronous on
    // purpose: the caller is a DuckDB aggregate that has nothing else to do, and
    // §8's watchdog note wants each submission bounded anyway -- callers split
    // their work into several Dispatch calls rather than one long one.
    // Returns false on any Vulkan error, which is always a fall-back-to-CPU.
    bool Dispatch(Pipeline &pipeline, const void *push_constants, size_t push_size,
                  uint32_t groups_x, uint32_t groups_y, uint32_t groups_z);

    // Why no device was usable, for diagnostics.  Empty when one was.
    static const std::string &LastError();

private:
    Context() = default;
    friend Context *Acquire();
    friend void Shutdown();
    std::unique_ptr<ContextOwner> owner_;
    DeviceInfo info_;
};

// One row of hdbscan_vulkan_devices(): a device this build would consider,
// plus whether the current selector points at it.
struct DeviceListEntry {
    // What the selector accepts as a number.  An index into the *usable*
    // devices, not into vkEnumeratePhysicalDevices — a device that speaks less
    // than Vulkan 1.2 or has no compute queue never gets one.
    uint32_t index = 0;
    DeviceInfo info;
    bool selected = false; // the device the next fit will use
};

// Every usable device, without creating one: this builds an instance, asks it
// what is there, and tears the instance down again (or borrows the live
// context's instance when there is one).  Cheap enough for a SELECT and free of
// the 50-200 ms device+pipeline cost Acquire() pays.
//
// Returns an empty vector and sets `error` when there is no loader, no device,
// or none usable -- the same conditions that make Acquire() return nullptr.
std::vector<DeviceListEntry> EnumerateDevices(std::string &error);

// Which device Acquire() should build.  Empty means "fall back to
// DUCKDB_HDBSCAN_VULKAN_DEVICE, and to the automatic ranking if that is unset
// too"; otherwise an index or a case-sensitive substring of the device name,
// the same grammar the environment variable has always accepted.
//
// Setting this does NOT touch a live context: the device is process-global and
// a fit may be running on it.  It takes effect at the next rebuild, which
// vk_hdbscan.cpp performs between fits -- see DeviceSelectorPending().
void SetDeviceSelector(const std::string &selector);

// The selector in force, after the environment fallback.
std::string DeviceSelector();

// True when a live context was built for a different device than the selector
// now names, i.e. the context has to be torn down before the next fit.  False
// when there is no context: Acquire() will use the current selector anyway.
bool DeviceSelectorPending();

// The process-global context (2.7).  Created on first call; returns nullptr if
// Vulkan is absent, no device is usable, or initialisation failed -- all of
// which are ordinary "run on the CPU instead" outcomes, never errors.
// Thread-safe.
Context *Acquire();

// Is a context already built?  Unlike Acquire() this creates nothing, which is
// what makes it usable inside a profitability gate: it answers "has the 50-200
// ms of 2.7 already been paid" without paying it.
bool ContextLive();

// Explicit teardown.  Not called by anything in a normal run: the context is
// meant to outlive individual fits.  Exists so tests can prove the harness
// releases its device, and so a host that unloads the extension can be tidy.
void Shutdown();

} // namespace vk
} // namespace duckdb_hdbscan
