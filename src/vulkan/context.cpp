#include "vulkan/context.hpp"

#include "platform/dynload.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>
#include <mutex>

namespace duckdb_hdbscan {
namespace vk {

namespace {

#if defined(_WIN32)
constexpr const char *kLoaderName = "vulkan-1.dll";
#elif defined(__APPLE__)
constexpr const char *kLoaderName = "libvulkan.1.dylib";
#else
constexpr const char *kLoaderName = "libvulkan.so.1";
#endif

std::mutex g_init_mutex;
std::string g_last_error;

void SetError(const std::string &what) {
    g_last_error = what;
}

// Every entry point this harness uses.  Fetched through vkGetInstanceProcAddr /
// vkGetDeviceProcAddr rather than linked, so the extension loads on machines
// with no Vulkan (§3.6).
struct Api {
#define VK_FN(name) PFN_##name name = nullptr
    // Loader / instance
    VK_FN(vkGetInstanceProcAddr);
    VK_FN(vkEnumerateInstanceVersion);
    VK_FN(vkCreateInstance);
    VK_FN(vkDestroyInstance);
    VK_FN(vkEnumeratePhysicalDevices);
    VK_FN(vkGetPhysicalDeviceProperties2);
    VK_FN(vkGetPhysicalDeviceFeatures2);
    VK_FN(vkGetPhysicalDeviceMemoryProperties);
    VK_FN(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_FN(vkEnumerateDeviceExtensionProperties);
    VK_FN(vkCreateDevice);
    VK_FN(vkGetDeviceProcAddr);
    // From VK_KHR_cooperative_matrix, so unlike everything above it may be
    // absent; loaded leniently and null means "no coopmat" (§7.7).
    VK_FN(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    // Device
    VK_FN(vkDestroyDevice);
    VK_FN(vkGetDeviceQueue);
    VK_FN(vkDeviceWaitIdle);
    VK_FN(vkCreateBuffer);
    VK_FN(vkDestroyBuffer);
    VK_FN(vkGetBufferMemoryRequirements);
    VK_FN(vkAllocateMemory);
    VK_FN(vkFreeMemory);
    VK_FN(vkBindBufferMemory);
    VK_FN(vkMapMemory);
    VK_FN(vkUnmapMemory);
    VK_FN(vkCreateShaderModule);
    VK_FN(vkDestroyShaderModule);
    VK_FN(vkCreateDescriptorSetLayout);
    VK_FN(vkDestroyDescriptorSetLayout);
    VK_FN(vkCreatePipelineLayout);
    VK_FN(vkDestroyPipelineLayout);
    VK_FN(vkCreateComputePipelines);
    VK_FN(vkDestroyPipeline);
    VK_FN(vkCreateDescriptorPool);
    VK_FN(vkDestroyDescriptorPool);
    VK_FN(vkAllocateDescriptorSets);
    VK_FN(vkUpdateDescriptorSets);
    VK_FN(vkCreateCommandPool);
    VK_FN(vkDestroyCommandPool);
    VK_FN(vkAllocateCommandBuffers);
    VK_FN(vkBeginCommandBuffer);
    VK_FN(vkEndCommandBuffer);
    VK_FN(vkResetCommandBuffer);
    VK_FN(vkCmdBindPipeline);
    VK_FN(vkCmdBindDescriptorSets);
    VK_FN(vkCmdPushConstants);
    VK_FN(vkCmdDispatch);
    VK_FN(vkCmdCopyBuffer);
    VK_FN(vkCmdFillBuffer);
    VK_FN(vkCmdPipelineBarrier);
    VK_FN(vkQueueSubmit);
    VK_FN(vkCreateFence);
    VK_FN(vkDestroyFence);
    VK_FN(vkWaitForFences);
    VK_FN(vkResetFences);
#undef VK_FN
};

} // namespace

// ---------------------------------------------------------------------------
//  Owner — everything with a Vulkan lifetime, in one place
// ---------------------------------------------------------------------------

struct ContextOwner {
    void *loader = nullptr;
    Api api;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_properties{};

    // 2.6: command pools are not thread-safe and DuckDB can run several
    // aggregates at once.  One pool, one mutex, rather than a pool per thread:
    // a fit is seconds of GPU work, so serialising submission costs nothing that
    // matters and removes a whole class of lifetime bug.
    std::mutex submit_mutex;

    template <typename Record>
    bool SubmitAndWait(Record record);

    ~ContextOwner() {
        if (device != VK_NULL_HANDLE) {
            if (api.vkDeviceWaitIdle) api.vkDeviceWaitIdle(device);
            if (fence != VK_NULL_HANDLE) api.vkDestroyFence(device, fence, nullptr);
            if (command_pool != VK_NULL_HANDLE) {
                api.vkDestroyCommandPool(device, command_pool, nullptr);
            }
            api.vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE && api.vkDestroyInstance) {
            api.vkDestroyInstance(instance, nullptr);
        }
        if (loader) CloseLibrary(loader);
    }
};

// ---------------------------------------------------------------------------
//  Buffer
// ---------------------------------------------------------------------------

void Buffer::Reset() {
    if (!owner_) return;
    ContextOwner *c = owner_;
    if (mapped_) {
        c->api.vkUnmapMemory(c->device, static_cast<VkDeviceMemory>(memory_));
        mapped_ = nullptr;
    }
    if (handle_) {
        c->api.vkDestroyBuffer(c->device, static_cast<VkBuffer>(handle_), nullptr);
        handle_ = nullptr;
    }
    if (memory_) {
        c->api.vkFreeMemory(c->device, static_cast<VkDeviceMemory>(memory_), nullptr);
        memory_ = nullptr;
    }
    owner_ = nullptr;
    size_ = 0;
}

Buffer::~Buffer() { Reset(); }

Buffer::Buffer(Buffer &&other) noexcept
    : owner_(other.owner_), handle_(other.handle_), memory_(other.memory_),
      mapped_(other.mapped_), size_(other.size_) {
    other.owner_ = nullptr;
    other.handle_ = nullptr;
    other.memory_ = nullptr;
    other.mapped_ = nullptr;
    other.size_ = 0;
}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
    if (this != &other) {
        Reset();
        owner_ = other.owner_;
        handle_ = other.handle_;
        memory_ = other.memory_;
        mapped_ = other.mapped_;
        size_ = other.size_;
        other.owner_ = nullptr;
        other.handle_ = nullptr;
        other.memory_ = nullptr;
        other.mapped_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

// ---------------------------------------------------------------------------
//  Pipeline
// ---------------------------------------------------------------------------

void Pipeline::Reset() {
    if (!owner_) return;
    ContextOwner *c = owner_;
    if (pipeline_) c->api.vkDestroyPipeline(c->device, static_cast<VkPipeline>(pipeline_), nullptr);
    if (layout_) {
        c->api.vkDestroyPipelineLayout(c->device, static_cast<VkPipelineLayout>(layout_), nullptr);
    }
    if (descriptor_pool_) {
        // Frees the set with it.
        c->api.vkDestroyDescriptorPool(c->device, static_cast<VkDescriptorPool>(descriptor_pool_),
                                       nullptr);
    }
    if (set_layout_) {
        c->api.vkDestroyDescriptorSetLayout(
            c->device, static_cast<VkDescriptorSetLayout>(set_layout_), nullptr);
    }
    pipeline_ = layout_ = set_layout_ = descriptor_pool_ = descriptor_set_ = nullptr;
    owner_ = nullptr;
}

Pipeline::~Pipeline() { Reset(); }

Pipeline::Pipeline(Pipeline &&other) noexcept
    : owner_(other.owner_), pipeline_(other.pipeline_), layout_(other.layout_),
      set_layout_(other.set_layout_), descriptor_pool_(other.descriptor_pool_),
      descriptor_set_(other.descriptor_set_), binding_count_(other.binding_count_) {
    other.owner_ = nullptr;
    other.pipeline_ = other.layout_ = other.set_layout_ = nullptr;
    other.descriptor_pool_ = other.descriptor_set_ = nullptr;
}

Pipeline &Pipeline::operator=(Pipeline &&other) noexcept {
    if (this != &other) {
        Reset();
        owner_ = other.owner_;
        pipeline_ = other.pipeline_;
        layout_ = other.layout_;
        set_layout_ = other.set_layout_;
        descriptor_pool_ = other.descriptor_pool_;
        descriptor_set_ = other.descriptor_set_;
        binding_count_ = other.binding_count_;
        other.owner_ = nullptr;
        other.pipeline_ = other.layout_ = other.set_layout_ = nullptr;
        other.descriptor_pool_ = other.descriptor_set_ = nullptr;
    }
    return *this;
}

// ---------------------------------------------------------------------------
//  Initialisation
// ---------------------------------------------------------------------------

namespace {

bool LoadInstanceApi(Api &api, VkInstance instance) {
#define LOAD(name)                                                                                 \
    api.name = reinterpret_cast<PFN_##name>(api.vkGetInstanceProcAddr(instance, #name));           \
    if (!api.name) {                                                                               \
        SetError("missing Vulkan entry point " #name);                                             \
        return false;                                                                              \
    }
    LOAD(vkDestroyInstance)
    LOAD(vkEnumeratePhysicalDevices)
    LOAD(vkGetPhysicalDeviceProperties2)
    LOAD(vkGetPhysicalDeviceFeatures2)
    LOAD(vkGetPhysicalDeviceMemoryProperties)
    LOAD(vkGetPhysicalDeviceQueueFamilyProperties)
    LOAD(vkEnumerateDeviceExtensionProperties)
    LOAD(vkCreateDevice)
    LOAD(vkGetDeviceProcAddr)
#undef LOAD
    api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            api.vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    return true;
}

bool LoadDeviceApi(Api &api, VkDevice device) {
#define LOAD(name)                                                                                 \
    api.name = reinterpret_cast<PFN_##name>(api.vkGetDeviceProcAddr(device, #name));               \
    if (!api.name) {                                                                               \
        SetError("missing Vulkan device entry point " #name);                                      \
        return false;                                                                              \
    }
    LOAD(vkDestroyDevice)
    LOAD(vkGetDeviceQueue)
    LOAD(vkDeviceWaitIdle)
    LOAD(vkCreateBuffer)
    LOAD(vkDestroyBuffer)
    LOAD(vkGetBufferMemoryRequirements)
    LOAD(vkAllocateMemory)
    LOAD(vkFreeMemory)
    LOAD(vkBindBufferMemory)
    LOAD(vkMapMemory)
    LOAD(vkUnmapMemory)
    LOAD(vkCreateShaderModule)
    LOAD(vkDestroyShaderModule)
    LOAD(vkCreateDescriptorSetLayout)
    LOAD(vkDestroyDescriptorSetLayout)
    LOAD(vkCreatePipelineLayout)
    LOAD(vkDestroyPipelineLayout)
    LOAD(vkCreateComputePipelines)
    LOAD(vkDestroyPipeline)
    LOAD(vkCreateDescriptorPool)
    LOAD(vkDestroyDescriptorPool)
    LOAD(vkAllocateDescriptorSets)
    LOAD(vkUpdateDescriptorSets)
    LOAD(vkCreateCommandPool)
    LOAD(vkDestroyCommandPool)
    LOAD(vkAllocateCommandBuffers)
    LOAD(vkBeginCommandBuffer)
    LOAD(vkEndCommandBuffer)
    LOAD(vkResetCommandBuffer)
    LOAD(vkCmdBindPipeline)
    LOAD(vkCmdBindDescriptorSets)
    LOAD(vkCmdPushConstants)
    LOAD(vkCmdDispatch)
    LOAD(vkCmdCopyBuffer)
    LOAD(vkCmdFillBuffer)
    LOAD(vkCmdPipelineBarrier)
    LOAD(vkQueueSubmit)
    LOAD(vkCreateFence)
    LOAD(vkDestroyFence)
    LOAD(vkWaitForFences)
    LOAD(vkResetFences)
#undef LOAD
    return true;
}

// §3.6: prefer a compute queue family without VK_QUEUE_GRAPHICS_BIT — on both
// local GPUs one exists, and an async-compute family avoids queueing behind the
// desktop's own rendering.  Falls back to any compute-capable family.
bool PickQueueFamily(const Api &api, VkPhysicalDevice dev, uint32_t &out) {
    uint32_t count = 0;
    api.vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
    if (count == 0) return false;
    std::vector<VkQueueFamilyProperties> families(count);
    api.vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, families.data());

    int fallback = -1;
    for (uint32_t i = 0; i < count; ++i) {
        if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
        if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            out = i;
            return true;
        }
        if (fallback < 0) fallback = static_cast<int>(i);
    }
    if (fallback < 0) return false;
    out = static_cast<uint32_t>(fallback);
    return true;
}

struct Candidate {
    VkPhysicalDevice device;
    DeviceInfo info;
    uint32_t queue_family;
    int score;
};

// A device is usable if it speaks Vulkan 1.2 and has a compute queue.  Ranking
// prefers discrete over integrated over software: the CPU backend already beats
// lavapipe, so picking it by accident would be a silent pessimisation.
bool Describe(const Api &api, VkPhysicalDevice dev, Candidate &out) {
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    driver.pNext = &subgroup;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &driver;
    api.vkGetPhysicalDeviceProperties2(dev, &props);

    if (VK_API_VERSION_MAJOR(props.properties.apiVersion) < 1 ||
        (VK_API_VERSION_MAJOR(props.properties.apiVersion) == 1 &&
         VK_API_VERSION_MINOR(props.properties.apiVersion) < 2)) {
        return false;
    }
    if (!PickQueueFamily(api, dev, out.queue_family)) return false;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.pNext = &cm_feats;
    VkPhysicalDeviceFeatures2 feats{};
    feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats.pNext = &v12;
    api.vkGetPhysicalDeviceFeatures2(dev, &feats);

    const VkPhysicalDeviceLimits &lim = props.properties.limits;
    out.device = dev;
    out.info.name = props.properties.deviceName;
    out.info.driver = std::string(driver.driverName) + " " + driver.driverInfo;
    out.info.subgroup_size = subgroup.subgroupSize;
    out.info.max_shared_memory = lim.maxComputeSharedMemorySize;
    out.info.max_storage_buffer_range = lim.maxStorageBufferRange;
    out.info.max_workgroup_count_x = lim.maxComputeWorkGroupCount[0];
    out.info.max_workgroup_invocations = lim.maxComputeWorkGroupInvocations;
    out.info.discrete = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    out.info.has_buffer_int64_atomics = v12.shaderBufferInt64Atomics != VK_FALSE;
    out.info.has_shader_int64 = feats.features.shaderInt64 != VK_FALSE;

    // §7.7: usable only as the whole conjunction — the extension, its feature
    // bit, the shaderFloat16 and vulkanMemoryModel features the kernels'
    // SPIR-V declares, and the exact 16x16x16 f16/f16 -> f32 subgroup shape
    // knn_tile_cm.comp is written against (§5.1b measured the RTX 5080 offers
    // no fp32-input shape, so f16 inputs are the entry price, not a choice).
    //
    // vulkanMemoryModelDeviceScope is in the conjunction for a reason that has
    // nothing to do with the coopmat kernels: enabling vulkanMemoryModel is a
    // property of the DEVICE, so every shader module created on it is then
    // validated against that model — including boruvka_minedge.comp, whose
    // OpAtomicUMin uses Device scope.  Without the device-scope feature that is
    // VUID-RuntimeSpirv-vulkanMemoryModel-06265, i.e. turning the coopmat arm
    // on would quietly make K2 illegal.  All three local devices offer it.
    out.info.has_coopmat_f16_f32 = false;
    if (cm_feats.cooperativeMatrix && v12.shaderFloat16 && v12.vulkanMemoryModel &&
        v12.vulkanMemoryModelDeviceScope && api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        uint32_t ext_count = 0;
        api.vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        api.vkEnumerateDeviceExtensionProperties(dev, nullptr, &ext_count, exts.data());
        bool has_ext = false;
        for (const VkExtensionProperties &e : exts) {
            if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                has_ext = true;
                break;
            }
        }
        if (has_ext) {
            uint32_t shape_count = 0;
            api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev, &shape_count, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> shapes(shape_count);
            for (VkCooperativeMatrixPropertiesKHR &s : shapes) {
                s.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev, &shape_count, shapes.data());
            for (const VkCooperativeMatrixPropertiesKHR &s : shapes) {
                if (s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                    s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    s.scope == VK_SCOPE_SUBGROUP_KHR && !s.saturatingAccumulation) {
                    out.info.has_coopmat_f16_f32 = true;
                    break;
                }
            }
        }
    }

    switch (props.properties.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        out.score = 400; out.info.device_type = "discrete"; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        out.score = 300; out.info.device_type = "integrated"; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        out.score = 200; out.info.device_type = "virtual"; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        out.score = 100; out.info.device_type = "cpu"; out.info.software = true; break;
    default:
        out.score = 50;  out.info.device_type = "other"; break;
    }
    return true;
}

// Overrides device selection.  §7.5's width-independence test has to run the
// same input on the 8-, 32- and 64-wide devices, and a test that cannot choose
// its device cannot do that.  Accepts an index ("1") or a case-sensitive
// substring of the device name ("llvmpipe").
//
// Phase 4 put the same grammar behind `SET hdbscan_vulkan_device`, which takes
// precedence when it is set to anything: the environment variable is the
// fallback, so the harnesses that predate the setting keep working and a
// session can still override them.
std::string g_requested_selector;

std::string EffectiveSelector() { // g_init_mutex held, or before any thread exists
    if (!g_requested_selector.empty()) return g_requested_selector;
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN_DEVICE");
    return (env && env[0] != '\0') ? std::string(env) : std::string();
}

bool MatchesSelector(const Candidate &c, size_t index, const std::string &want) {
    bool numeric = !want.empty();
    for (char ch : want) {
        if (ch < '0' || ch > '9') { numeric = false; break; }
    }
    if (numeric) return index == static_cast<size_t>(std::strtoul(want.c_str(), nullptr, 10));
    return c.info.name.find(want) != std::string::npos;
}

// The device Acquire() would build from this candidate list, or npos when the
// selector names nothing.  Empty selector = the score ranking of Describe().
size_t PickCandidate(const std::vector<Candidate> &usable, const std::string &want) {
    if (usable.empty()) return static_cast<size_t>(-1);
    if (!want.empty()) {
        for (size_t i = 0; i < usable.size(); ++i) {
            if (MatchesSelector(usable[i], i, want)) return i;
        }
        return static_cast<size_t>(-1);
    }
    size_t best = 0;
    for (size_t i = 1; i < usable.size(); ++i) {
        if (usable[i].score > usable[best].score) best = i;
    }
    return best;
}

Context *g_context = nullptr;
bool g_tried = false;
// Borrowed from g_context, so EnumerateDevices() can reuse the live instance
// without reaching into Context's privates.  Null whenever g_context is.
ContextOwner *g_owner = nullptr;
// What EffectiveSelector() said when the last Acquire() ran -- set even when
// that attempt failed, so a repeated failure is not retried once per fit.
std::string g_active_selector;

} // namespace

const std::string &Context::LastError() { return g_last_error; }

Context::~Context() = default;

namespace {

// The half of start-up that needs no device: loader, version check, instance,
// instance-level entry points.  Shared by Acquire() and EnumerateDevices() so a
// listing cannot drift from what a fit would actually see.  On failure it sets
// g_last_error and leaves whatever it opened for the caller to release.
bool OpenInstance(Api &api, void *&loader, VkInstance &instance) {
    loader = OpenLibrary(kLoaderName);
    if (!loader) {
        SetError(std::string("no Vulkan loader (") + kLoaderName + ")");
        return false;
    }
    api.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        GetSymbol(loader, "vkGetInstanceProcAddr"));
    if (!api.vkGetInstanceProcAddr) {
        SetError("loader has no vkGetInstanceProcAddr");
        return false;
    }
    api.vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        api.vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    api.vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        api.vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!api.vkCreateInstance) {
        SetError("loader has no vkCreateInstance");
        return false;
    }

    // vkEnumerateInstanceVersion is itself a 1.1 entry point: its absence means
    // a 1.0 loader, which cannot give us the 1.2 device 2.4 relies on.
    uint32_t loader_version = VK_API_VERSION_1_0;
    if (api.vkEnumerateInstanceVersion) api.vkEnumerateInstanceVersion(&loader_version);
    if (VK_API_VERSION_MAJOR(loader_version) < 1 || VK_API_VERSION_MINOR(loader_version) < 2) {
        SetError("Vulkan loader is older than 1.2");
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "duckdb_hdbscan";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (api.vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        SetError("vkCreateInstance failed");
        return false;
    }
    return LoadInstanceApi(api, instance);
}

// Every device that speaks Vulkan 1.2 and has a compute queue, in the order the
// selector numbers them.  Sets g_last_error and returns false when there are
// none.
bool CollectCandidates(const Api &api, VkInstance instance, std::vector<Candidate> &usable) {
    uint32_t device_count = 0;
    api.vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
    if (device_count == 0) {
        SetError("no Vulkan physical devices");
        return false;
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    api.vkEnumeratePhysicalDevices(instance, &device_count, devices.data());

    for (VkPhysicalDevice d : devices) {
        Candidate c{};
        if (Describe(api, d, c)) usable.push_back(c);
    }
    if (usable.empty()) {
        SetError("no Vulkan 1.2 device with a compute queue");
        return false;
    }
    return true;
}

} // namespace

Context *Acquire() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_tried) return g_context;
    g_tried = true;
    // Recorded before anything can fail: DeviceSelectorPending() compares
    // against it, and a selector that failed must not be retried every fit.
    g_active_selector = EffectiveSelector();

    std::unique_ptr<Context> ctx(new Context());
    ctx->owner_.reset(new ContextOwner());
    ContextOwner &own = *ctx->owner_;
    Api &api = own.api;

    if (!OpenInstance(api, own.loader, own.instance)) return nullptr;

    std::vector<Candidate> usable;
    if (!CollectCandidates(api, own.instance, usable)) return nullptr;

    const size_t picked = PickCandidate(usable, g_active_selector);
    if (picked == static_cast<size_t>(-1)) {
        SetError("device selector '" + g_active_selector + "' matched no device");
        return nullptr;
    }
    const Candidate *chosen = &usable[picked];

    own.physical = chosen->device;
    own.queue_family = chosen->queue_family;
    ctx->info_ = chosen->info;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = own.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    // Enabled whenever supported: §3.3's packed argmin (Phase 2a) needs both
    // 64-bit integers in shaders (shaderInt64, a core-1.0 feature that is
    // common but not guaranteed) and 64-bit buffer atomics (core in 1.2 and
    // guaranteed there per 2.4).  All three local devices have both; a device
    // without either still gets K1, and MstSupported refuses K2 there.
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.shaderBufferInt64Atomics = ctx->info_.has_buffer_int64_atomics ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures enabled{};
    enabled.shaderInt64 = ctx->info_.has_shader_int64 ? VK_TRUE : VK_FALSE;

    // §7.7's experimental arm.  Describe() set has_coopmat_f16_f32 only when
    // the whole conjunction holds, so this either enables everything the
    // *_cm.comp SPIR-V declares (the extension, its feature, Float16, and the
    // Vulkan memory model) or none of it.
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    const char *cm_ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &v12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled;
    if (ctx->info_.has_coopmat_f16_f32) {
        cm_feats.cooperativeMatrix = VK_TRUE;
        v12.shaderFloat16 = VK_TRUE;
        v12.vulkanMemoryModel = VK_TRUE;
        // ...and its device scope, or K2's Device-scope atomicMin becomes
        // illegal on this device the moment the memory model is on.  See the
        // conjunction in Describe().
        v12.vulkanMemoryModelDeviceScope = VK_TRUE;
        v12.pNext = &cm_feats;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &cm_ext;
    }
    if (api.vkCreateDevice(own.physical, &dci, nullptr, &own.device) != VK_SUCCESS) {
        SetError("vkCreateDevice failed on " + ctx->info_.name);
        return nullptr;
    }
    if (!LoadDeviceApi(api, own.device)) return nullptr;

    api.vkGetDeviceQueue(own.device, own.queue_family, 0, &own.queue);
    api.vkGetPhysicalDeviceMemoryProperties(own.physical, &own.memory_properties);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = own.queue_family;
    if (api.vkCreateCommandPool(own.device, &cpci, nullptr, &own.command_pool) != VK_SUCCESS) {
        SetError("vkCreateCommandPool failed");
        return nullptr;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = own.command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (api.vkAllocateCommandBuffers(own.device, &cbai, &own.command_buffer) != VK_SUCCESS) {
        SetError("vkAllocateCommandBuffers failed");
        return nullptr;
    }
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api.vkCreateFence(own.device, &fci, nullptr, &own.fence) != VK_SUCCESS) {
        SetError("vkCreateFence failed");
        return nullptr;
    }

    g_last_error.clear();
    g_owner = &own;
    g_context = ctx.release();
    return g_context;
}

void Shutdown() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    delete g_context;
    g_context = nullptr;
    g_owner = nullptr;
    g_tried = false;
    g_active_selector.clear();
}

std::vector<DeviceListEntry> EnumerateDevices(std::string &error) {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    std::vector<DeviceListEntry> out;

    // Borrow the live context's instance when there is one -- creating a second
    // instance beside it works, but it re-runs ICD discovery for a question the
    // first instance can already answer.
    Api local_api;
    void *local_loader = nullptr;
    VkInstance local_instance = VK_NULL_HANDLE;
    const bool borrowed = g_owner != nullptr && g_owner->instance != VK_NULL_HANDLE;

    const Api *api = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    if (borrowed) {
        api = &g_owner->api;
        instance = g_owner->instance;
    } else {
        const std::string saved_error = g_last_error;
        if (!OpenInstance(local_api, local_loader, local_instance)) {
            error = g_last_error;
            g_last_error = saved_error; // a listing must not overwrite a fit's diagnosis
            if (local_instance != VK_NULL_HANDLE && local_api.vkDestroyInstance) {
                local_api.vkDestroyInstance(local_instance, nullptr);
            }
            if (local_loader) CloseLibrary(local_loader);
            return out;
        }
        api = &local_api;
        instance = local_instance;
    }

    std::vector<Candidate> usable;
    const std::string saved_error = g_last_error;
    if (CollectCandidates(*api, instance, usable)) {
        const size_t picked = PickCandidate(usable, EffectiveSelector());
        out.reserve(usable.size());
        for (size_t i = 0; i < usable.size(); ++i) {
            DeviceListEntry entry;
            entry.index = static_cast<uint32_t>(i);
            entry.info = usable[i].info;
            entry.selected = (i == picked);
            out.push_back(std::move(entry));
        }
    } else {
        error = g_last_error;
    }
    g_last_error = saved_error;

    if (!borrowed) {
        if (local_instance != VK_NULL_HANDLE) local_api.vkDestroyInstance(local_instance, nullptr);
        if (local_loader) CloseLibrary(local_loader);
    }
    return out;
}

bool ContextLive() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    return g_context != nullptr;
}

void SetDeviceSelector(const std::string &selector) {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    g_requested_selector = selector;
}

std::string DeviceSelector() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    return EffectiveSelector();
}

bool DeviceSelectorPending() {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    // Only a *live* context can be stale.  g_tried without a context means the
    // last attempt failed; retrying it under a new selector is the point, so
    // that counts as pending too.
    if (!g_tried) return false;
    return EffectiveSelector() != g_active_selector;
}

// ---------------------------------------------------------------------------
//  Resources
// ---------------------------------------------------------------------------

Buffer Context::CreateBuffer(uint64_t size, BufferKind kind) {
    Buffer out;
    if (size == 0) return out;
    ContextOwner &own = *owner_;
    Api &api = own.api;
    const bool host_visible = kind != BufferKind::Device;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    switch (kind) {
    case BufferKind::Device:
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        break;
    case BufferKind::Upload:   bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; break;
    case BufferKind::Download: bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; break;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    if (api.vkCreateBuffer(own.device, &bci, nullptr, &buffer) != VK_SUCCESS) {
        SetError("vkCreateBuffer failed");
        return out;
    }

    VkMemoryRequirements req{};
    api.vkGetBufferMemoryRequirements(own.device, buffer, &req);

    // Host-visible allocations demand HOST_COHERENT so nothing has to flush or
    // invalidate ranges by hand.  Device-local-and-host-visible (ReBAR) is
    // preferred when it exists, which removes the staging copy §3.6 wants gone.
    const VkMemoryPropertyFlags required =
        host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                     : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags preferred =
        host_visible ? (required | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : required;

    uint32_t chosen = UINT32_MAX;
    for (int pass = 0; pass < 2 && chosen == UINT32_MAX; ++pass) {
        const VkMemoryPropertyFlags want = (pass == 0) ? preferred : required;
        for (uint32_t i = 0; i < own.memory_properties.memoryTypeCount; ++i) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if ((own.memory_properties.memoryTypes[i].propertyFlags & want) != want) continue;
            chosen = i;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        api.vkDestroyBuffer(own.device, buffer, nullptr);
        SetError("no memory type satisfies the request");
        return out;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = chosen;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (api.vkAllocateMemory(own.device, &mai, nullptr, &memory) != VK_SUCCESS) {
        api.vkDestroyBuffer(own.device, buffer, nullptr);
        SetError("vkAllocateMemory failed (out of device memory?)");
        return out;
    }
    if (api.vkBindBufferMemory(own.device, buffer, memory, 0) != VK_SUCCESS) {
        api.vkFreeMemory(own.device, memory, nullptr);
        api.vkDestroyBuffer(own.device, buffer, nullptr);
        SetError("vkBindBufferMemory failed");
        return out;
    }

    void *mapped = nullptr;
    if (host_visible &&
        api.vkMapMemory(own.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        api.vkFreeMemory(own.device, memory, nullptr);
        api.vkDestroyBuffer(own.device, buffer, nullptr);
        SetError("vkMapMemory failed");
        return out;
    }

    out.owner_ = &own;
    out.handle_ = buffer;
    out.memory_ = memory;
    out.mapped_ = mapped;
    out.size_ = size;
    return out;
}

Pipeline Context::CreatePipeline(const uint32_t *spirv, size_t word_count, uint32_t binding_count,
                                 uint32_t push_constant_bytes,
                                 const std::vector<SpecConstant> &spec) {
    Pipeline out;
    ContextOwner &own = *owner_;
    Api &api = own.api;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode = spirv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (api.vkCreateShaderModule(own.device, &smci, nullptr, &module) != VK_SUCCESS) {
        SetError("vkCreateShaderModule failed");
        return out;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings.data();
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    if (api.vkCreateDescriptorSetLayout(own.device, &dslci, nullptr, &set_layout) != VK_SUCCESS) {
        api.vkDestroyShaderModule(own.device, module, nullptr);
        SetError("vkCreateDescriptorSetLayout failed");
        return out;
    }

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = push_constant_bytes;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    plci.pushConstantRangeCount = push_constant_bytes ? 1 : 0;
    plci.pPushConstantRanges = push_constant_bytes ? &range : nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (api.vkCreatePipelineLayout(own.device, &plci, nullptr, &layout) != VK_SUCCESS) {
        api.vkDestroyDescriptorSetLayout(own.device, set_layout, nullptr);
        api.vkDestroyShaderModule(own.device, module, nullptr);
        SetError("vkCreatePipelineLayout failed");
        return out;
    }

    std::vector<VkSpecializationMapEntry> entries(spec.size());
    std::vector<uint32_t> values(spec.size());
    for (size_t i = 0; i < spec.size(); ++i) {
        entries[i].constantID = spec[i].id;
        entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
        entries[i].size = sizeof(uint32_t);
        values[i] = spec[i].value;
    }
    VkSpecializationInfo sinfo{};
    sinfo.mapEntryCount = static_cast<uint32_t>(entries.size());
    sinfo.pMapEntries = entries.data();
    sinfo.dataSize = values.size() * sizeof(uint32_t);
    sinfo.pData = values.data();

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = spec.empty() ? nullptr : &sinfo;
    cpci.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult rc =
        api.vkCreateComputePipelines(own.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline);
    // The module is only needed while the pipeline is being compiled.
    api.vkDestroyShaderModule(own.device, module, nullptr);
    if (rc != VK_SUCCESS) {
        api.vkDestroyPipelineLayout(own.device, layout, nullptr);
        api.vkDestroyDescriptorSetLayout(own.device, set_layout, nullptr);
        // The usual cause is a workgroup or shared-memory size the device will
        // not accept -- lavapipe's 32 KB is the tight one (§5.1b).
        SetError("vkCreateComputePipelines failed (workgroup or shared memory too large?)");
        return out;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = binding_count;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (api.vkCreateDescriptorPool(own.device, &dpci, nullptr, &pool) != VK_SUCCESS) {
        api.vkDestroyPipeline(own.device, pipeline, nullptr);
        api.vkDestroyPipelineLayout(own.device, layout, nullptr);
        api.vkDestroyDescriptorSetLayout(own.device, set_layout, nullptr);
        SetError("vkCreateDescriptorPool failed");
        return out;
    }
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (api.vkAllocateDescriptorSets(own.device, &dsai, &set) != VK_SUCCESS) {
        api.vkDestroyDescriptorPool(own.device, pool, nullptr);
        api.vkDestroyPipeline(own.device, pipeline, nullptr);
        api.vkDestroyPipelineLayout(own.device, layout, nullptr);
        api.vkDestroyDescriptorSetLayout(own.device, set_layout, nullptr);
        SetError("vkAllocateDescriptorSets failed");
        return out;
    }

    out.owner_ = &own;
    out.pipeline_ = pipeline;
    out.layout_ = layout;
    out.set_layout_ = set_layout;
    out.descriptor_pool_ = pool;
    out.descriptor_set_ = set;
    out.binding_count_ = binding_count;
    return out;
}

void Context::BindBuffers(Pipeline &pipeline, const std::vector<const Buffer *> &buffers) {
    if (!pipeline.Valid()) return;
    ContextOwner &own = *owner_;
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i].buffer = static_cast<VkBuffer>(buffers[i]->handle_);
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = static_cast<VkDescriptorSet>(pipeline.descriptor_set_);
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    own.api.vkUpdateDescriptorSets(own.device, static_cast<uint32_t>(writes.size()), writes.data(),
                                   0, nullptr);
}

// Records whatever `record` puts in the command buffer, submits it, and waits.
// The submission mutex (2.6) is held across the whole thing, which also makes
// the single shared command buffer and fence safe to reuse.
template <typename Record>
bool ContextOwner::SubmitAndWait(Record record) {
    ContextOwner &own = *this;
    Api &api = own.api;
    std::lock_guard<std::mutex> lock(own.submit_mutex);

    if (api.vkResetCommandBuffer(own.command_buffer, 0) != VK_SUCCESS) {
        SetError("vkResetCommandBuffer failed");
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (api.vkBeginCommandBuffer(own.command_buffer, &bi) != VK_SUCCESS) {
        SetError("vkBeginCommandBuffer failed");
        return false;
    }
    record(own.command_buffer);
    if (api.vkEndCommandBuffer(own.command_buffer) != VK_SUCCESS) {
        SetError("vkEndCommandBuffer failed");
        return false;
    }

    if (api.vkResetFences(own.device, 1, &own.fence) != VK_SUCCESS) {
        SetError("vkResetFences failed");
        return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &own.command_buffer;
    if (api.vkQueueSubmit(own.queue, 1, &si, own.fence) != VK_SUCCESS) {
        SetError("vkQueueSubmit failed");
        return false;
    }

    // 60 s is not a performance budget, it is a deadlock guard: work that has
    // not finished by then has hung, and blocking a DuckDB worker forever is
    // worse than falling back to the CPU.  Individual dispatches are kept far
    // below this by the caller's tiling (§8, watchdog).
    const uint64_t timeout_ns = 60ull * 1000 * 1000 * 1000;
    const VkResult rc = api.vkWaitForFences(own.device, 1, &own.fence, VK_TRUE, timeout_ns);
    if (rc != VK_SUCCESS) {
        SetError(rc == VK_TIMEOUT ? "GPU work timed out after 60 s"
                                  : "vkWaitForFences failed (device lost?)");
        return false;
    }
    return true;
}

namespace {

// A whole-queue memory barrier recorded at the end of a command buffer.
//
// The copy that uploads X and the dispatch that reads it are separate
// submissions, and separate submissions do NOT give a transfer-write ->
// shader-read *visibility* guarantee on their own: a fence makes the writes
// available, not visible.  A barrier recorded at the end of the writing command
// buffer applies to everything submitted after it in submission order, which is
// exactly the dependency needed.  Omitting it happens to work on the three local
// drivers and is the kind of thing that fails on the fourth.
void RecordFullBarrier(const Api &api, VkCommandBuffer cmd, VkPipelineStageFlags src_stage,
                       VkAccessFlags src_access, VkPipelineStageFlags dst_stage,
                       VkAccessFlags dst_access) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    api.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

} // namespace

bool Context::Dispatch(Pipeline &pipeline, const void *push_constants, size_t push_size,
                       uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    if (!pipeline.Valid()) return false;
    if (groups_x == 0 || groups_y == 0 || groups_z == 0) return true; // nothing to do
    ContextOwner &own = *owner_;
    Api &api = own.api;

    return own.SubmitAndWait([&](VkCommandBuffer cmd) {
        VkDescriptorSet set = static_cast<VkDescriptorSet>(pipeline.descriptor_set_);
        api.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              static_cast<VkPipeline>(pipeline.pipeline_));
        api.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    static_cast<VkPipelineLayout>(pipeline.layout_), 0, 1, &set, 0,
                                    nullptr);
        if (push_constants && push_size) {
            api.vkCmdPushConstants(cmd, static_cast<VkPipelineLayout>(pipeline.layout_),
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<uint32_t>(push_size),
                                   push_constants);
        }
        api.vkCmdDispatch(cmd, groups_x, groups_y, groups_z);
        // core[] is read back by a later transfer submission, and successive
        // row-block dispatches are independent only because they write disjoint
        // rows -- state the dependency rather than rely on that staying true.
        RecordFullBarrier(api, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    });
}

bool Context::FillBuffer(Buffer &dst, uint32_t value) {
    if (!dst.Valid()) return false;
    ContextOwner &own = *owner_;
    Api &api = own.api;
    return own.SubmitAndWait([&](VkCommandBuffer cmd) {
        // vkCmdFillBuffer is a transfer command that every compute queue must
        // support.  VK_WHOLE_SIZE keeps the multiple-of-4 rule satisfied for
        // any buffer this harness creates (all element sizes are 4 or 8).
        api.vkCmdFillBuffer(cmd, static_cast<VkBuffer>(dst.handle_), 0, VK_WHOLE_SIZE, value);
        RecordFullBarrier(api, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                              VK_ACCESS_TRANSFER_READ_BIT);
    });
}

bool Context::CopyBuffer(Buffer &dst, const Buffer &src, uint64_t size) {
    if (!dst.Valid() || !src.Valid()) return false;
    if (size > dst.Size() || size > src.Size()) {
        SetError("CopyBuffer: size exceeds one of the buffers");
        return false;
    }
    ContextOwner &own = *owner_;
    Api &api = own.api;
    return own.SubmitAndWait([&](VkCommandBuffer cmd) {
        VkBufferCopy region{};
        region.size = size;
        api.vkCmdCopyBuffer(cmd, static_cast<VkBuffer>(src.handle_),
                            static_cast<VkBuffer>(dst.handle_), 1, &region);
        // VK_PIPELINE_STAGE_HOST_BIT is not decoration: VK_ACCESS_HOST_READ_BIT
        // is only *supported* by the host stage (the access/stage table behind
        // VUID-vkCmdPipelineBarrier-dstAccessMask-02816), so naming it without
        // the stage made the whole barrier invalid -- and this is the barrier a
        // download depends on, since a fence makes writes available but not
        // host-visible.  Caught the first time the validation layers were
        // actually installed and run (§5.5f); every driver here had accepted it.
        RecordFullBarrier(api, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                              VK_PIPELINE_STAGE_HOST_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                              VK_ACCESS_HOST_READ_BIT);
    });
}

} // namespace vk
} // namespace duckdb_hdbscan
