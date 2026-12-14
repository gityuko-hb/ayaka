/*
 * Ayaka Wave P3: Cross-Platform NUMA Topology Discovery & Physical-Core Thread Pinning.
 */

#include "ayaka_kernels.h"

#include <stdint.h>
#include <algorithm>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

extern "C" {

AYAKA_API int32_t ayaka_numa_physical_cores(void) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        unsigned int hw = std::thread::hardware_concurrency();
        return hw > 1 ? static_cast<int32_t>(hw / 2) : 1;
    }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        unsigned int hw = std::thread::hardware_concurrency();
        return hw > 1 ? static_cast<int32_t>(hw / 2) : 1;
    }
    int32_t cores = 0;
    DWORD offset = 0;
    while (offset < len) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Relationship == RelationProcessorCore) {
            ++cores;
        }
        if (info->Size == 0) break;
        offset += info->Size;
    }
    return cores > 0 ? cores : 1;
}

AYAKA_API int32_t ayaka_pin_current_thread(int32_t logical_core) {
    if (logical_core < 0 || logical_core >= 64) {
        return -1;
    }
    DWORD_PTR mask = static_cast<DWORD_PTR>(1ULL << logical_core);
    DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), mask);
    return (prev != 0) ? 0 : -2;
}

}  // extern "C"

#else  // POSIX / Linux

#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <fstream>
#include <set>
#include <string>

extern "C" {

AYAKA_API int32_t ayaka_numa_physical_cores(void) {
#ifdef __linux__
    std::set<std::pair<int, int>> seen;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    for (long c = 0; c < ncpu; ++c) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream f_pkg(base + "physical_package_id");
        std::ifstream f_core(base + "core_id");
        int pkg = 0, core = 0;
        if ((f_pkg >> pkg) && (f_core >> core)) {
            seen.insert({pkg, core});
        }
    }
    if (!seen.empty()) {
        return static_cast<int32_t>(seen.size());
    }
#endif
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 1 ? static_cast<int32_t>(hw / 2) : 1;
}

AYAKA_API int32_t ayaka_pin_current_thread(int32_t logical_core) {
    if (logical_core < 0) {
        return -1;
    }
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(logical_core, &cpuset);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    return (rc == 0) ? 0 : -2;
#else
    (void)logical_core;
    return 0;
#endif
}

}  // extern "C"

#endif
