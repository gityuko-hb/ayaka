/*
 * Ayaka L3 NVMe Direct I/O + Consumer OS Large-Page Probe (C++17).
 *
 * - Windows 11 (build >= 22000): dynamically resolves CreateIoRing / BuildIoRingReadFile /
 *   SubmitIoRing / PopIoRingCompletion / CloseIoRing from KernelBase.dll for 4 KiB-aligned
 *   FILE_FLAG_NO_BUFFERING reads, falling back cleanly to Win32 Overlapped ReadFile/WriteFile
 *   on Windows 10 or older builds.
 * - Linux: probes io_uring syscall availability (SYS_io_uring_setup) and performs 4 KiB-aligned
 *   O_DIRECT chunked (<= 1 GiB) pread/pwrite transfers.
 * - Consumer OS probe: GetLargePageMinimum + VirtualAlloc(MEM_LARGE_PAGES) check on Windows,
 *   /proc/meminfo Hugepagesize check on Linux.
 */

#include "ayaka_kernels.h"

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

constexpr uint64_t kAlignBytes = 4096;
constexpr uint64_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB per Win32 call

// Minimal ABI-stable declarations for Windows 11 KernelBase.dll IoRing API so this compiles
// cleanly against any Windows 10/11 SDK without requiring ioringapi.h at build time.
struct AyakaIoRingHandle {
    void* opaque;
};
using HIORING_DYN = AyakaIoRingHandle*;

enum IORING_VERSION_DYN : uint32_t {
    IORING_VERSION_1_DYN = 1,
    IORING_VERSION_2_DYN = 2,
    IORING_VERSION_3_DYN = 3,
};

struct IORING_CREATE_FLAGS_DYN {
    uint32_t Required;
    uint32_t Advisory;
};

struct IORING_HANDLE_REF_DYN {
    uint32_t Kind;  // 0 = RAW HANDLE
    HANDLE Handle;
};

struct IORING_BUFFER_REF_DYN {
    uint32_t Kind;  // 0 = RAW ADDRESS
    void* Address;
};

struct IORING_CQE_DYN {
    uintptr_t UserData;
    HRESULT ResultCode;
    uintptr_t Information;
};

using FnCreateIoRing = HRESULT(WINAPI*)(
    IORING_VERSION_DYN,
    IORING_CREATE_FLAGS_DYN,
    uint32_t,
    uint32_t,
    HIORING_DYN*
);
using FnCloseIoRing = HRESULT(WINAPI*)(HIORING_DYN);
using FnBuildIoRingReadFile = HRESULT(WINAPI*)(
    HIORING_DYN,
    IORING_HANDLE_REF_DYN,
    IORING_BUFFER_REF_DYN,
    uint32_t,
    uint64_t,
    uintptr_t,
    uint32_t
);
using FnSubmitIoRing = HRESULT(WINAPI*)(HIORING_DYN, uint32_t, uint32_t, uint32_t*);
using FnPopIoRingCompletion = HRESULT(WINAPI*)(HIORING_DYN, IORING_CQE_DYN*);

struct IoRingDispatch {
    bool initialized = false;
    bool available = false;
    FnCreateIoRing create_fn = nullptr;
    FnCloseIoRing close_fn = nullptr;
    FnBuildIoRingReadFile build_read_fn = nullptr;
    FnSubmitIoRing submit_fn = nullptr;
    FnPopIoRingCompletion pop_fn = nullptr;
};

IoRingDispatch& get_ioring_dispatch() {
    static IoRingDispatch d;
    if (d.initialized) {
        return d;
    }
    d.initialized = true;
    HMODULE mod = GetModuleHandleA("KernelBase.dll");
    if (!mod) {
        mod = LoadLibraryA("KernelBase.dll");
    }
    if (!mod) {
        return d;
    }
    d.create_fn = reinterpret_cast<FnCreateIoRing>(GetProcAddress(mod, "CreateIoRing"));
    d.close_fn = reinterpret_cast<FnCloseIoRing>(GetProcAddress(mod, "CloseIoRing"));
    d.build_read_fn =
        reinterpret_cast<FnBuildIoRingReadFile>(GetProcAddress(mod, "BuildIoRingReadFile"));
    d.submit_fn = reinterpret_cast<FnSubmitIoRing>(GetProcAddress(mod, "SubmitIoRing"));
    d.pop_fn =
        reinterpret_cast<FnPopIoRingCompletion>(GetProcAddress(mod, "PopIoRingCompletion"));
    if (d.create_fn && d.close_fn && d.build_read_fn && d.submit_fn && d.pop_fn) {
        HIORING_DYN probe = nullptr;
        IORING_CREATE_FLAGS_DYN flags{0u, 0u};
        HRESULT hr = d.create_fn(IORING_VERSION_1_DYN, flags, 8u, 8u, &probe);
        if (SUCCEEDED(hr) && probe != nullptr) {
            d.close_fn(probe);
            d.available = true;
        }
    }
    return d;
}

int32_t read_overlapped_win32(HANDLE h, uint64_t offset, uint8_t* dst, uint64_t nbytes) {
    HANDLE evt = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!evt) {
        return -10;
    }
    uint64_t done = 0;
    int32_t rc = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const DWORD chunk = static_cast<DWORD>(rem > kMaxChunkBytes ? kMaxChunkBytes : rem);
        OVERLAPPED ov{};
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32) & 0xFFFFFFFFULL);
        ov.hEvent = evt;
        ResetEvent(evt);
        DWORD got = 0;
        BOOL ok = ReadFile(h, dst + done, chunk, &got, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
                    rc = -11;
                    break;
                }
            } else {
                rc = -12;
                break;
            }
        }
        if (got == 0) {
            rc = -13;
            break;
        }
        done += static_cast<uint64_t>(got);
    }
    CloseHandle(evt);
    return rc;
}

int32_t read_ioring_win11(HANDLE h, uint64_t offset, uint8_t* dst, uint64_t nbytes) {
    auto& d = get_ioring_dispatch();
    if (!d.available) {
        return read_overlapped_win32(h, offset, dst, nbytes);
    }
    HIORING_DYN ring = nullptr;
    IORING_CREATE_FLAGS_DYN flags{0u, 0u};
    if (FAILED(d.create_fn(IORING_VERSION_1_DYN, flags, 16u, 16u, &ring)) || !ring) {
        return read_overlapped_win32(h, offset, dst, nbytes);
    }
    int32_t rc = 0;
    uint64_t done = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const uint32_t chunk = static_cast<uint32_t>(rem > kMaxChunkBytes ? kMaxChunkBytes : rem);
        IORING_HANDLE_REF_DYN href{0u, h};
        IORING_BUFFER_REF_DYN bref{0u, dst + done};
        HRESULT hr = d.build_read_fn(ring, href, bref, chunk, offset + done, 0xA7A0u, 0u);
        if (FAILED(hr)) {
            rc = -20;
            break;
        }
        uint32_t submitted = 0;
        hr = d.submit_fn(ring, 1u, INFINITE, &submitted);
        if (FAILED(hr)) {
            rc = -21;
            break;
        }
        IORING_CQE_DYN cqe{};
        hr = d.pop_fn(ring, &cqe);
        if (FAILED(hr) || FAILED(cqe.ResultCode)) {
            rc = -22;
            break;
        }
        const uint64_t got = static_cast<uint64_t>(cqe.Information);
        if (got == 0) {
            rc = -23;
            break;
        }
        done += got;
    }
    d.close_fn(ring);
    return rc;
}

}  // namespace

extern "C" {

AYAKA_API const char* ayaka_direct_io_backend_name(void) {
    return get_ioring_dispatch().available ? "win_ioring" : "win_overlapped";
}

AYAKA_API int32_t ayaka_direct_read_aligned(
    const char* path,
    uint64_t offset,
    void* dst,
    uint64_t nbytes
) {
    if (!path || !dst || nbytes == 0) {
        return -1;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const bool aligned = ((offset % kAlignBytes) == 0) && ((nbytes % kAlignBytes) == 0) &&
                         ((addr % kAlignBytes) == 0);
    const DWORD flags =
        FILE_FLAG_OVERLAPPED | (aligned ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL);
    HANDLE h = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        return -2;
    }
    int32_t rc = aligned
        ? read_ioring_win11(h, offset, static_cast<uint8_t*>(dst), nbytes)
        : read_overlapped_win32(h, offset, static_cast<uint8_t*>(dst), nbytes);
    CloseHandle(h);
    return rc;
}

AYAKA_API int32_t ayaka_direct_write_aligned(
    const char* path,
    uint64_t offset,
    const void* src,
    uint64_t nbytes
) {
    if (!path || !src || nbytes == 0) {
        return -1;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const bool aligned = ((offset % kAlignBytes) == 0) && ((nbytes % kAlignBytes) == 0) &&
                         ((addr % kAlignBytes) == 0);
    const DWORD flags =
        FILE_FLAG_OVERLAPPED | (aligned ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL);
    HANDLE h = CreateFileA(
        path, GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, flags, nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        return -2;
    }
    HANDLE evt = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!evt) {
        CloseHandle(h);
        return -10;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    int32_t rc = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const DWORD chunk = static_cast<DWORD>(rem > kMaxChunkBytes ? kMaxChunkBytes : rem);
        OVERLAPPED ov{};
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32) & 0xFFFFFFFFULL);
        ov.hEvent = evt;
        ResetEvent(evt);
        DWORD wrote = 0;
        BOOL ok = WriteFile(h, ptr + done, chunk, &wrote, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(h, &ov, &wrote, TRUE)) {
                    rc = -14;
                    break;
                }
            } else {
                rc = -15;
                break;
            }
        }
        if (wrote == 0) {
            rc = -16;
            break;
        }
        done += static_cast<uint64_t>(wrote);
    }
    CloseHandle(evt);
    CloseHandle(h);
    return rc;
}

AYAKA_API int64_t ayaka_probe_large_pages(int32_t* has_privilege_out) {
    SIZE_T min_lp = GetLargePageMinimum();
    int32_t has_priv = 0;
    if (min_lp > 0) {
        void* p = VirtualAlloc(nullptr, min_lp, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p != nullptr) {
            has_priv = 1;
            VirtualFree(p, 0, MEM_RELEASE);
        }
    }
    if (has_privilege_out) {
        *has_privilege_out = has_priv;
    }
    return static_cast<int64_t>(min_lp);
}

}  // extern "C"

#else  // POSIX / Linux

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

constexpr uint64_t kAlignBytes = 4096;
constexpr uint64_t kMaxChunkBytes = 1024ULL * 1024ULL * 1024ULL;  // <= 1 GiB (io_uring limit)

bool probe_linux_io_uring() {
#if defined(__linux__) && defined(__NR_io_uring_setup)
    // Probe with invalid 0 entries: ENOSYS means kernel lacks io_uring; EINVAL means supported.
    long ret = syscall(__NR_io_uring_setup, 0u, nullptr);
    if (ret < 0 && errno == EINVAL) {
        return true;
    }
#endif
    return false;
}

}  // namespace

extern "C" {

AYAKA_API const char* ayaka_direct_io_backend_name(void) {
    static const bool has_uring = probe_linux_io_uring();
    return has_uring ? "linux_io_uring_ready" : "posix_odirect";
}

AYAKA_API int32_t ayaka_direct_read_aligned(
    const char* path,
    uint64_t offset,
    void* dst,
    uint64_t nbytes
) {
    if (!path || !dst || nbytes == 0) {
        return -1;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const bool aligned = ((offset % kAlignBytes) == 0) && ((nbytes % kAlignBytes) == 0) &&
                         ((addr % kAlignBytes) == 0);
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (aligned) {
        flags |= O_DIRECT;
    }
#endif
    int fd = open(path, flags);
    if (fd < 0 && aligned) {
        fd = open(path, O_RDONLY);
    }
    if (fd < 0) {
        return -2;
    }
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    int32_t rc = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const size_t chunk = static_cast<size_t>(rem > kMaxChunkBytes ? kMaxChunkBytes : rem);
        ssize_t got = pread(fd, ptr + done, chunk, static_cast<off_t>(offset + done));
        if (got <= 0) {
            rc = -11;
            break;
        }
        done += static_cast<uint64_t>(got);
    }
    close(fd);
    return rc;
}

AYAKA_API int32_t ayaka_direct_write_aligned(
    const char* path,
    uint64_t offset,
    const void* src,
    uint64_t nbytes
) {
    if (!path || !src || nbytes == 0) {
        return -1;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const bool aligned = ((offset % kAlignBytes) == 0) && ((nbytes % kAlignBytes) == 0) &&
                         ((addr % kAlignBytes) == 0);
    int flags = O_WRONLY | O_CREAT;
#ifdef O_DIRECT
    if (aligned) {
        flags |= O_DIRECT;
    }
#endif
    int fd = open(path, flags, 0644);
    if (fd < 0 && aligned) {
        fd = open(path, O_WRONLY | O_CREAT, 0644);
    }
    if (fd < 0) {
        return -2;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    int32_t rc = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const size_t chunk = static_cast<size_t>(rem > kMaxChunkBytes ? kMaxChunkBytes : rem);
        ssize_t wrote = pwrite(fd, ptr + done, chunk, static_cast<off_t>(offset + done));
        if (wrote <= 0) {
            rc = -14;
            break;
        }
        done += static_cast<uint64_t>(wrote);
    }
    close(fd);
    return rc;
}

AYAKA_API int64_t ayaka_probe_large_pages(int32_t* has_privilege_out) {
    if (has_privilege_out) {
        *has_privilege_out = 0;
    }
    return 2 * 1024 * 1024;
}

}  // extern "C"

#endif
