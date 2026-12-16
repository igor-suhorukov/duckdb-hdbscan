/*
 * vk_probe — report the Vulkan device facts vulkan_backend_plan.md depends on.
 *
 * Phase 0 asks for "device limits, subgroup size (§3.2), coopmat support".
 * vulkaninfo answers most of that, but not the cooperative-matrix *shapes*
 * (which need vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) and not the
 * ReBAR question of §3.6, so this asks directly.
 *
 * It is also a deliberate rehearsal of §3.6's loader decision: the extension
 * must still load on a machine with no Vulkan at all, so it may not link
 * against libvulkan.  This probe therefore uses VK_NO_PROTOTYPES and dlopen's
 * libvulkan.so.1 / vulkan-1.dll, bootstrapping everything from
 * vkGetInstanceProcAddr — exactly the shape src/vulkan/context.cpp will use.
 * Vulkan headers are needed to *compile* it; nothing is needed to *run* it.
 *
 * No device is created and no memory is allocated: every query here is on a
 * VkPhysicalDevice, so the probe is safe to run on a machine whose GPU is busy.
 *
 * Build: see bench/build.sh
 */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#define VK_LIB_NAME "vulkan-1.dll"
#else
#include <dlfcn.h>
#if defined(__APPLE__)
#define VK_LIB_NAME "libvulkan.1.dylib"
#else
#define VK_LIB_NAME "libvulkan.so.1"
#endif
#endif

static PFN_vkGetInstanceProcAddr g_gipa;

static void *LoadVulkan(void) {
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA(VK_LIB_NAME);
    if (!lib) return NULL;
    g_gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
#else
    void *lib = dlopen(VK_LIB_NAME, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return NULL;
    g_gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#endif
    return g_gipa ? (void *)lib : NULL;
}

#define GIPA(inst, name) ((PFN_##name)g_gipa((inst), #name))

static const char *DeviceTypeName(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "cpu (software)";
    default:                                     return "other";
    }
}

static const char *ComponentTypeName(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "fp16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "fp32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "fp64";
    case VK_COMPONENT_TYPE_SINT8_KHR:   return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR:  return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR:  return "s32";
    case VK_COMPONENT_TYPE_SINT64_KHR:  return "s64";
    case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR:  return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
    case VK_COMPONENT_TYPE_UINT64_KHR:  return "u64";
    default:                            return "?";
    }
}

static void PrintSubgroupOps(VkSubgroupFeatureFlags f) {
    static const struct { VkSubgroupFeatureFlagBits bit; const char *name; } kOps[] = {
        {VK_SUBGROUP_FEATURE_BASIC_BIT, "basic"},
        {VK_SUBGROUP_FEATURE_VOTE_BIT, "vote"},
        {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, "arithmetic"},
        {VK_SUBGROUP_FEATURE_BALLOT_BIT, "ballot"},
        {VK_SUBGROUP_FEATURE_SHUFFLE_BIT, "shuffle"},
        {VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, "shuffle_relative"},
        {VK_SUBGROUP_FEATURE_CLUSTERED_BIT, "clustered"},
        {VK_SUBGROUP_FEATURE_QUAD_BIT, "quad"},
    };
    for (size_t i = 0; i < sizeof(kOps) / sizeof(kOps[0]); ++i) {
        if (f & kOps[i].bit) printf(" %s", kOps[i].name);
    }
}

static int HasExtension(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    }
    return 0;
}

int main(void) {
    if (!LoadVulkan()) {
        fprintf(stderr, "vk_probe: cannot dlopen %s — no Vulkan loader on this machine\n",
                VK_LIB_NAME);
        return 1;
    }

    uint32_t loader_version = VK_API_VERSION_1_0;
    PFN_vkEnumerateInstanceVersion enumerate_version = GIPA(VK_NULL_HANDLE, vkEnumerateInstanceVersion);
    if (enumerate_version) enumerate_version(&loader_version);
    printf("loader           : %s, instance API %u.%u.%u\n", VK_LIB_NAME,
           VK_API_VERSION_MAJOR(loader_version), VK_API_VERSION_MINOR(loader_version),
           VK_API_VERSION_PATCH(loader_version));

    if (VK_API_VERSION_MINOR(loader_version) < 2 || VK_API_VERSION_MAJOR(loader_version) < 1) {
        fprintf(stderr, "vk_probe: the plan targets Vulkan 1.2 (2.4's int64 atomics guarantee); "
                        "this loader is older\n");
        return 1;
    }

    /* Ask for 1.2 rather than the loader's maximum: 1.2 is what §3.6 commits to,
     * and requesting more than we need would hide a device that only has 1.2. */
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vk_probe";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    PFN_vkCreateInstance create_instance = GIPA(VK_NULL_HANDLE, vkCreateInstance);
    VkInstance instance = VK_NULL_HANDLE;
    VkResult rc = create_instance(&ici, NULL, &instance);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "vk_probe: vkCreateInstance failed (%d)\n", (int)rc);
        return 1;
    }

    PFN_vkEnumeratePhysicalDevices enumerate_devices = GIPA(instance, vkEnumeratePhysicalDevices);
    PFN_vkGetPhysicalDeviceProperties2 get_props2 = GIPA(instance, vkGetPhysicalDeviceProperties2);
    PFN_vkGetPhysicalDeviceFeatures2 get_features2 = GIPA(instance, vkGetPhysicalDeviceFeatures2);
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem = GIPA(instance, vkGetPhysicalDeviceMemoryProperties);
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queues =
        GIPA(instance, vkGetPhysicalDeviceQueueFamilyProperties);
    PFN_vkEnumerateDeviceExtensionProperties get_exts =
        GIPA(instance, vkEnumerateDeviceExtensionProperties);
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get_coopmat =
        GIPA(instance, vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    PFN_vkDestroyInstance destroy_instance = GIPA(instance, vkDestroyInstance);

    uint32_t device_count = 0;
    enumerate_devices(instance, &device_count, NULL);
    if (device_count == 0) {
        printf("\nno Vulkan physical devices — the extension would fall back to CPU\n");
        destroy_instance(instance, NULL);
        return 0;
    }
    VkPhysicalDevice *devices = calloc(device_count, sizeof(*devices));
    enumerate_devices(instance, &device_count, devices);
    printf("physical devices : %u\n", device_count);

    for (uint32_t d = 0; d < device_count; ++d) {
        VkPhysicalDeviceSubgroupSizeControlProperties size_ctl = {0};
        size_ctl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;

        VkPhysicalDeviceSubgroupProperties subgroup = {0};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        subgroup.pNext = &size_ctl;

        VkPhysicalDeviceDriverProperties driver = {0};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        driver.pNext = &subgroup;

        VkPhysicalDeviceProperties2 props = {0};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &driver;
        get_props2(devices[d], &props);

        const VkPhysicalDeviceLimits *lim = &props.properties.limits;
        printf("\n=== device %u: %s (%s) ===\n", d, props.properties.deviceName,
               DeviceTypeName(props.properties.deviceType));
        printf("  driver          : %s %s, API %u.%u.%u\n", driver.driverName, driver.driverInfo,
               VK_API_VERSION_MAJOR(props.properties.apiVersion),
               VK_API_VERSION_MINOR(props.properties.apiVersion),
               VK_API_VERSION_PATCH(props.properties.apiVersion));

        /* §3.2: the bitonic selection network is written against this, and it is
         * the one kernel whose result could depend on it (§7.5). */
        printf("  subgroup        : size %u (control range %u..%u), ops:", subgroup.subgroupSize,
               size_ctl.minSubgroupSize, size_ctl.maxSubgroupSize);
        PrintSubgroupOps(subgroup.supportedOperations);
        printf("\n");

        printf("  compute limits  : shared %u B, invocations %u, workgroup %ux%ux%u, "
               "dispatch %ux%ux%u\n",
               lim->maxComputeSharedMemorySize, lim->maxComputeWorkGroupInvocations,
               lim->maxComputeWorkGroupSize[0], lim->maxComputeWorkGroupSize[1],
               lim->maxComputeWorkGroupSize[2], lim->maxComputeWorkGroupCount[0],
               lim->maxComputeWorkGroupCount[1], lim->maxComputeWorkGroupCount[2]);

        /* §8's VRAM note plus the buffer-size ceiling: X is m*n*4 bytes and has to
         * fit in ONE storage buffer binding, so maxStorageBufferRange is a hard
         * cap on m*n regardless of how much memory the device has. */
        VkPhysicalDeviceMaintenance3Properties maint3 = {0};
        maint3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        VkPhysicalDeviceProperties2 props3 = {0};
        props3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props3.pNext = &maint3;
        get_props2(devices[d], &props3);
        printf("  buffer limits   : maxStorageBufferRange %.0f MB, maxMemoryAllocationSize %.0f MB "
               "-> m*n <= %.3g floats in one binding\n",
               (double)lim->maxStorageBufferRange / 1048576.0,
               (double)maint3.maxMemoryAllocationSize / 1048576.0,
               (double)lim->maxStorageBufferRange / 4.0);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat = {0};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

        VkPhysicalDeviceVulkan12Features v12 = {0};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.pNext = &coop_feat;

        VkPhysicalDeviceFeatures2 feats = {0};
        feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats.pNext = &v12;

        uint32_t ext_count = 0;
        get_exts(devices[d], NULL, &ext_count, NULL);
        VkExtensionProperties *exts = calloc(ext_count ? ext_count : 1, sizeof(*exts));
        get_exts(devices[d], NULL, &ext_count, exts);
        const int has_coopmat_ext = HasExtension(exts, ext_count, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        /* Chaining a feature struct whose extension the device does not support is
         * undefined, so drop it first. */
        if (!has_coopmat_ext) v12.pNext = NULL;
        get_features2(devices[d], &feats);

        /* 2.4: the packed-uint64 argmin of §3.3 rests on shaderBufferInt64Atomics,
         * which is core in 1.2.  shaderSharedInt64Atomics is NOT guaranteed, which
         * is why workgroup reductions must not use one. */
        printf("  int64 atomics   : buffer %s, shared %s%s\n",
               v12.shaderBufferInt64Atomics ? "yes" : "NO",
               v12.shaderSharedInt64Atomics ? "yes" : "no",
               v12.shaderSharedInt64Atomics ? " (present here, but §2.4 says do not rely on it)" : "");

        printf("  coopmat (§8)    : extension %s", has_coopmat_ext ? "yes" : "no");
        if (has_coopmat_ext && coop_feat.cooperativeMatrix && get_coopmat) {
            uint32_t shape_count = 0;
            get_coopmat(devices[d], &shape_count, NULL);
            VkCooperativeMatrixPropertiesKHR *shapes = calloc(shape_count ? shape_count : 1, sizeof(*shapes));
            for (uint32_t i = 0; i < shape_count; ++i) {
                shapes[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            get_coopmat(devices[d], &shape_count, shapes);
            printf(", %u shapes; fp32-accumulate ones:\n", shape_count);
            unsigned printed = 0;
            for (uint32_t i = 0; i < shape_count; ++i) {
                if (shapes[i].CType != VK_COMPONENT_TYPE_FLOAT32_KHR) continue;
                printf("      %ux%ux%u  A/B %s  C/result %s\n", shapes[i].MSize, shapes[i].NSize,
                       shapes[i].KSize, ComponentTypeName(shapes[i].AType),
                       ComponentTypeName(shapes[i].CType));
                ++printed;
            }
            if (!printed) printf("      (none — every shape accumulates in something other than fp32)\n");
            free(shapes);
        } else {
            printf(" -> fp32 tiled GEMM only, which §3.2 makes the default anyway\n");
        }

        uint32_t qcount = 0;
        get_queues(devices[d], &qcount, NULL);
        VkQueueFamilyProperties *queues = calloc(qcount ? qcount : 1, sizeof(*queues));
        get_queues(devices[d], &qcount, queues);
        printf("  compute queues  :");
        for (uint32_t q = 0; q < qcount; ++q) {
            if (!(queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            printf(" [%u: x%u%s]", q, queues[q].queueCount,
                   (queues[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? "" : " compute-only");
        }
        printf("\n");

        /* §3.6 wants ReBAR — a heap that is both DEVICE_LOCAL and HOST_VISIBLE —
         * so the 300 MB upload can skip a staging copy. */
        VkPhysicalDeviceMemoryProperties mem;
        get_mem(devices[d], &mem);
        VkDeviceSize device_local = 0, rebar = 0;
        for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
            const VkMemoryPropertyFlags f = mem.memoryTypes[t].propertyFlags;
            const VkDeviceSize heap = mem.memoryHeaps[mem.memoryTypes[t].heapIndex].size;
            if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && heap > device_local) device_local = heap;
            if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && heap > rebar) rebar = heap;
        }
        printf("  memory          : device-local %.0f MB, host-visible device-local (ReBAR) %.0f MB\n",
               (double)device_local / 1048576.0, (double)rebar / 1048576.0);

        free(queues);
        free(exts);
    }

    free(devices);
    destroy_instance(instance, NULL);
    return 0;
}
