/*
 * Ayaka UnifiedIoLink Tier B — Pre-allocated Single-File Batched Arena I/O (C++17).
 *
 * Eliminates per-block CreateFile/open/CloseHandle/os.replace and per-page CreateIoRing
 * overhead (previously ~209-360 IOPS) by keeping ONE persistent pre-allocated 4 KiB-aligned
 * Arena file and ONE persistent submission ring (Win11 IoRing / Overlapped batch / Linux
 * O_DIRECT batched pwrite/pread) submitting 64-256 SQEs per batch with WRR QoS priority
 * (HIGH read prefetches prioritized 4:1 over LOW background Seal-Once writes).
 */

#include "ayaka_kernels.h"

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <algorithm>
#include <mutex>
#include <new>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

constexpr uint64_t kPageAlign = 4096ULL;
constexpr uint32_t kDefaultQueueDepth = 256u;
constexpr uint32_t kMaxOverlappedBatch = 64u;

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

enum IORING_REF_KIND_DYN : uint32_t {
    IORING_REF_RAW_DYN = 0,
    IORING_REF_REGISTERED_DYN = 1,
};

struct IORING_HANDLE_REF_DYN {
    uint32_t Kind;
    union {
        HANDLE Handle;
        uint32_t Index;
    } Handle;
};

struct IORING_REGISTERED_BUFFER_DYN {
    uint32_t BufferIndex;
    uint32_t Offset;
};

struct IORING_BUFFER_REF_DYN {
    uint32_t Kind;
    union {
        void* Address;
        IORING_REGISTERED_BUFFER_DYN IndexAndOffset;
    } Buffer;
};

struct IORING_BUFFER_INFO_DYN {
    void* Address;
    uint32_t Length;
};

struct IORING_CQE_DYN {
    uintptr_t UserData;
    HRESULT ResultCode;
    uintptr_t Information;
};

using FnCreateIoRing = HRESULT(WINAPI*)(
    IORING_VERSION_DYN, IORING_CREATE_FLAGS_DYN, uint32_t, uint32_t, HIORING_DYN*
);
using FnCloseIoRing = HRESULT(WINAPI*)(HIORING_DYN);
using FnBuildIoRingReadFile = HRESULT(WINAPI*)(
    HIORING_DYN, IORING_HANDLE_REF_DYN, IORING_BUFFER_REF_DYN,
    uint32_t, uint64_t, uintptr_t, uint32_t
);
using FnBuildIoRingWriteFile = HRESULT(WINAPI*)(
    HIORING_DYN, IORING_HANDLE_REF_DYN, IORING_BUFFER_REF_DYN,
    uint32_t, uint64_t, uint32_t, uintptr_t, uint32_t
);
using FnBuildIoRingRegisterFileHandles = HRESULT(WINAPI*)(
    HIORING_DYN, uint32_t, const HANDLE*, uintptr_t
);
using FnBuildIoRingRegisterBuffers = HRESULT(WINAPI*)(
    HIORING_DYN, uint32_t, const IORING_BUFFER_INFO_DYN*, uintptr_t
);
using FnSubmitIoRing = HRESULT(WINAPI*)(HIORING_DYN, uint32_t, uint32_t, uint32_t*);
using FnPopIoRingCompletion = HRESULT(WINAPI*)(HIORING_DYN, IORING_CQE_DYN*);

struct ArenaIoRingApi {
    bool init = false;
    bool has_read = false;
    bool has_write = false;
    FnCreateIoRing create_fn = nullptr;
    FnCloseIoRing close_fn = nullptr;
    FnBuildIoRingReadFile read_fn = nullptr;
    FnBuildIoRingWriteFile write_fn = nullptr;
    FnBuildIoRingRegisterFileHandles reg_files_fn = nullptr;
    FnBuildIoRingRegisterBuffers reg_bufs_fn = nullptr;
    FnSubmitIoRing submit_fn = nullptr;
    FnPopIoRingCompletion pop_fn = nullptr;
};

ArenaIoRingApi& get_arena_ioring() {
    static ArenaIoRingApi api;
    if (api.init) {
        return api;
    }
    api.init = true;
    HMODULE mod = GetModuleHandleA("KernelBase.dll");
    if (!mod) {
        mod = LoadLibraryA("KernelBase.dll");
    }
    if (!mod) {
        return api;
    }
    api.create_fn = reinterpret_cast<FnCreateIoRing>(GetProcAddress(mod, "CreateIoRing"));
    api.close_fn = reinterpret_cast<FnCloseIoRing>(GetProcAddress(mod, "CloseIoRing"));
    api.read_fn = reinterpret_cast<FnBuildIoRingReadFile>(GetProcAddress(mod, "BuildIoRingReadFile"));
    api.write_fn = reinterpret_cast<FnBuildIoRingWriteFile>(GetProcAddress(mod, "BuildIoRingWriteFile"));
    api.reg_files_fn = reinterpret_cast<FnBuildIoRingRegisterFileHandles>(
        GetProcAddress(mod, "BuildIoRingRegisterFileHandles"));
    api.reg_bufs_fn = reinterpret_cast<FnBuildIoRingRegisterBuffers>(
        GetProcAddress(mod, "BuildIoRingRegisterBuffers"));
    api.submit_fn = reinterpret_cast<FnSubmitIoRing>(GetProcAddress(mod, "SubmitIoRing"));
    api.pop_fn = reinterpret_cast<FnPopIoRingCompletion>(GetProcAddress(mod, "PopIoRingCompletion"));
    if (api.create_fn && api.close_fn && api.read_fn && api.submit_fn && api.pop_fn) {
        HIORING_DYN probe = nullptr;
        IORING_CREATE_FLAGS_DYN flags{0u, 0u};
        if (SUCCEEDED(api.create_fn(IORING_VERSION_3_DYN, flags, 16u, 16u, &probe)) && probe) {
            api.close_fn(probe);
            api.has_read = true;
            api.has_write = (api.write_fn != nullptr);
        } else if (SUCCEEDED(api.create_fn(IORING_VERSION_1_DYN, flags, 16u, 16u, &probe)) && probe) {
            api.close_fn(probe);
            api.has_read = true;
            api.has_write = false;
        }
    }
    return api;
}

constexpr uint64_t kMaxRegBufChunk = 512ULL * 1024ULL * 1024ULL;

struct ArenaHandle {
    HANDLE file = INVALID_HANDLE_VALUE;
    HIORING_DYN ring = nullptr;
    uint64_t total_bytes = 0;
    uint32_t queue_depth = kDefaultQueueDepth;
    bool ring_has_write = false;
    bool has_reg_file = false;
    bool has_reg_buf = false;
    bool read_only = false;
    uintptr_t reg_slab_base = 0;
    uint64_t reg_slab_bytes = 0;
    uint64_t reg_chunk_bytes = kMaxRegBufChunk;
    HANDLE events[kMaxOverlappedBatch]{};
    std::mutex submit_mu;  // the ring and the events serve one batch at a time
};

constexpr uint32_t kMaxIoRingChunk = 128u;

/* Moves what is left of a Windows transfer after its first `done` bytes.
 *
 * Caller holds `h->submit_mu` and all earlier chunk ops have completed, so `h->events[0]` is free.
 * Starts from the page boundary containing `done` so `FILE_FLAG_NO_BUFFERING` accepts the retry. */
int32_t finish_transfer_win(ArenaHandle* h, const AyakaIoBatchDesc& d, uint64_t done) {
    uint8_t* buf = static_cast<uint8_t*>(d.host_buf);
    while (done < d.nbytes) {
        const uint64_t from = done & ~(kPageAlign - 1ULL);
        const DWORD len = static_cast<DWORD>(d.nbytes - from);
        const uint64_t at = d.arena_offset + from;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(at & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(at >> 32);
        ResetEvent(h->events[0]);
        ov.hEvent = h->events[0];
        DWORD xfer = 0;
        BOOL ok = (d.op == 0u)
            ? ReadFile(h->file, buf + from, len, &xfer, &ov)
            : WriteFile(h->file, buf + from, len, &xfer, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                return -13;
            }
            if (err != ERROR_IO_PENDING) {
                return -10;
            }
            if (!GetOverlappedResult(h->file, &ov, &xfer, TRUE)) {
                return (GetLastError() == ERROR_HANDLE_EOF) ? -13 : -12;
            }
        }
        if (from + static_cast<uint64_t>(xfer) <= done) {
            return -13;
        }
        done = from + static_cast<uint64_t>(xfer);
    }
    return 0;
}

int32_t submit_overlapped_chunk(
    ArenaHandle* h,
    const AyakaIoBatchDesc* const* items,
    uint32_t n
) {
    if (n == 0) {
        return 0;
    }
    OVERLAPPED ovs[kMaxOverlappedBatch];
    HANDLE wait_handles[kMaxOverlappedBatch];
    DWORD xfers[kMaxOverlappedBatch]{};
    uint32_t pending = 0;
    uint32_t started = 0;
    int32_t rc = 0;

    for (; started < n; ++started) {
        const uint32_t i = started;
        const AyakaIoBatchDesc* d = items[i];
        memset(&ovs[i], 0, sizeof(OVERLAPPED));
        ovs[i].Offset = static_cast<DWORD>(d->arena_offset & 0xFFFFFFFFULL);
        ovs[i].OffsetHigh = static_cast<DWORD>(d->arena_offset >> 32);
        ResetEvent(h->events[i]);
        ovs[i].hEvent = h->events[i];

        BOOL ok = FALSE;
        DWORD xfer = 0;
        if (d->op == 0u) {
            ok = ReadFile(h->file, d->host_buf, d->nbytes, &xfer, &ovs[i]);
        } else {
            ok = WriteFile(h->file, d->host_buf, d->nbytes, &xfer, &ovs[i]);
        }
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                rc = (err == ERROR_HANDLE_EOF) ? -13 : -10;
                break;
            }
            wait_handles[pending++] = h->events[i];
        }
    }
    if (pending > 0) {
        DWORD w = WaitForMultipleObjects(pending, wait_handles, TRUE, INFINITE);
        if (w == WAIT_FAILED && rc == 0) {
            rc = -11;
        }
    }
    // Whatever went wrong, the system writes to `ovs` and the buffers until each one has ended.
    for (uint32_t i = 0; i < started; ++i) {
        DWORD xfer = 0;
        if (!GetOverlappedResult(h->file, &ovs[i], &xfer, TRUE)) {
            if (rc == 0) {
                rc = (GetLastError() == ERROR_HANDLE_EOF) ? -13 : -12;
            }
        } else {
            xfers[i] = xfer;
        }
    }
    for (uint32_t i = 0; i < started && rc == 0; ++i) {
        if (xfers[i] < items[i]->nbytes) {
            rc = finish_transfer_win(h, *items[i], xfers[i]);
        }
    }
    return rc;
}

int32_t submit_ioring_chunk(
    ArenaHandle* h,
    const AyakaIoBatchDesc* const* items,
    uint32_t n
) {
    if (n > kMaxIoRingChunk) {
        return -1;
    }
    ArenaIoRingApi& api = get_arena_ioring();
    IORING_HANDLE_REF_DYN href{};
    if (h->has_reg_file) {
        href.Kind = IORING_REF_REGISTERED_DYN;
        href.Handle.Index = 0u;
    } else {
        href.Kind = IORING_REF_RAW_DYN;
        href.Handle.Handle = h->file;
    }

    uint32_t built = 0;
    int32_t rc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const AyakaIoBatchDesc* d = items[i];
        IORING_BUFFER_REF_DYN bref{};
        const uintptr_t addr = reinterpret_cast<uintptr_t>(d->host_buf);
        bool use_reg_buf = false;
        if (h->has_reg_buf && addr >= h->reg_slab_base) {
            const uint64_t rel = static_cast<uint64_t>(addr - h->reg_slab_base);
            if (rel + d->nbytes <= h->reg_slab_bytes) {
                const uint32_t buf_idx = static_cast<uint32_t>(rel / h->reg_chunk_bytes);
                const uint32_t buf_off = static_cast<uint32_t>(rel % h->reg_chunk_bytes);
                const uint64_t chunk_len = std::min(
                    h->reg_chunk_bytes,
                    h->reg_slab_bytes - static_cast<uint64_t>(buf_idx) * h->reg_chunk_bytes);
                if (static_cast<uint64_t>(buf_off) + d->nbytes <= chunk_len) {
                    bref.Kind = IORING_REF_REGISTERED_DYN;
                    bref.Buffer.IndexAndOffset.BufferIndex = buf_idx;
                    bref.Buffer.IndexAndOffset.Offset = buf_off;
                    use_reg_buf = true;
                }
            }
        }
        if (!use_reg_buf) {
            bref.Kind = IORING_REF_RAW_DYN;
            bref.Buffer.Address = d->host_buf;
        }
        HRESULT hr = E_FAIL;
        if (d->op == 0u) {
            hr = api.read_fn(h->ring, href, bref, d->nbytes, d->arena_offset, i + 1u, 0u);
        } else {
            hr = api.write_fn(h->ring, href, bref, d->nbytes, d->arena_offset, 0u, i + 1u, 0u);
        }
        if (FAILED(hr)) {
            rc = -20;
            break;
        }
        ++built;
    }
    if (built == 0) {
        return rc;
    }
    uint32_t submitted = 0;
    HRESULT hr = api.submit_fn(h->ring, built, INFINITE, &submitted);
    if (FAILED(hr)) {
        return -21;
    }
    // Every completion is taken, also after a failure: one left here would answer the next batch.
    uint64_t xfers[kMaxIoRingChunk]{};
    bool seen[kMaxIoRingChunk]{};
    for (uint32_t done = 0; done < built; ++done) {
        IORING_CQE_DYN cqe{};
        hr = api.pop_fn(h->ring, &cqe);
        if (hr != S_OK || cqe.UserData == 0 || cqe.UserData > built || FAILED(cqe.ResultCode)) {
            if (rc == 0) rc = -22;
        } else {
            const uint32_t slot = static_cast<uint32_t>(cqe.UserData - 1u);
            xfers[slot] = static_cast<uint64_t>(cqe.Information);
            seen[slot] = true;
        }
    }
    for (uint32_t i = 0; i < built && rc == 0; ++i) {
        if (!seen[i]) {
            rc = -22;
        } else if (xfers[i] < items[i]->nbytes) {
            rc = finish_transfer_win(h, *items[i], xfers[i]);
        }
    }
    return rc;
}

}  // namespace

extern "C" {

AYAKA_API const char* ayaka_arena_io_backend_name(void) {
    ArenaIoRingApi& api = get_arena_ioring();
    if (api.has_read && api.has_write) {
        return "win_ioring_v3_batched_arena";
    }
    if (api.has_read) {
        return "win_ioring_read_overlapped_write_arena";
    }
    return "win_overlapped_batched_arena";
}

AYAKA_API int32_t ayaka_arena_open(
    const char* path,
    uint64_t total_bytes,
    uint32_t queue_depth,
    void** handle_out
) {
    if (!path || !handle_out || total_bytes == 0 || (total_bytes & (kPageAlign - 1ULL)) != 0) {
        return -1;
    }
    if (queue_depth < 16u) queue_depth = 16u;
    if (queue_depth > 1024u) queue_depth = 1024u;

    HANDLE fh = CreateFileA(
        path,
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_ALWAYS,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr
    );
    if (fh == INVALID_HANDLE_VALUE) {
        return -2;
    }

    LARGE_INTEGER cur_size{};
    if (!GetFileSizeEx(fh, &cur_size) || static_cast<uint64_t>(cur_size.QuadPart) < total_bytes) {
        LARGE_INTEGER target{};
        target.QuadPart = static_cast<LONGLONG>(total_bytes);
        if (!SetFilePointerEx(fh, target, nullptr, FILE_BEGIN) || !SetEndOfFile(fh)) {
            CloseHandle(fh);
            return -3;
        }
    }

    ArenaHandle* h = new (std::nothrow) ArenaHandle{};
    if (!h) {
        CloseHandle(fh);
        return -4;
    }
    h->file = fh;
    h->total_bytes = total_bytes;
    h->queue_depth = queue_depth;
    for (uint32_t i = 0; i < kMaxOverlappedBatch; ++i) {
        h->events[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!h->events[i]) {
            ayaka_arena_close(h);
            return -5;
        }
    }

    ArenaIoRingApi& api = get_arena_ioring();
    if (api.has_read) {
        IORING_CREATE_FLAGS_DYN flags{0u, 0u};
        IORING_VERSION_DYN ver = api.has_write ? IORING_VERSION_3_DYN : IORING_VERSION_1_DYN;
        if (SUCCEEDED(api.create_fn(ver, flags, queue_depth, queue_depth, &h->ring)) && h->ring) {
            h->ring_has_write = api.has_write;
            // Wave P2: Pre-register the persistent Arena file handle at index 0 to eliminate
            // per-SQE kernel handle lookup / ObReferenceObject overhead.
            if (api.reg_files_fn) {
                HANDLE handles[1] = {h->file};
                if (SUCCEEDED(api.reg_files_fn(h->ring, 1u, handles, 0xF11Eu))) {
                    uint32_t submitted = 0;
                    if (SUCCEEDED(api.submit_fn(h->ring, 1u, INFINITE, &submitted))) {
                        IORING_CQE_DYN cqe{};
                        if (SUCCEEDED(api.pop_fn(h->ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                            h->has_reg_file = true;
                        }
                    }
                }
            }
        }
    }

    *handle_out = h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_open_readonly(
    const char* path,
    uint32_t queue_depth,
    int32_t use_direct,
    void** handle_out
) {
    if (!path || !handle_out) {
        return -1;
    }
    if (queue_depth < 16u) queue_depth = 16u;
    if (queue_depth > 1024u) queue_depth = 1024u;

    const DWORD base_flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    const DWORD share_mode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    HANDLE fh = INVALID_HANDLE_VALUE;
    if (use_direct != 0) {
        fh = CreateFileA(
            path,
            GENERIC_READ,
            share_mode,
            nullptr,
            OPEN_EXISTING,
            base_flags | FILE_FLAG_NO_BUFFERING,
            nullptr
        );
    }
    if (fh == INVALID_HANDLE_VALUE) {
        fh = CreateFileA(
            path,
            GENERIC_READ,
            share_mode,
            nullptr,
            OPEN_EXISTING,
            base_flags,
            nullptr
        );
    }
    if (fh == INVALID_HANDLE_VALUE) {
        return -2;
    }

    LARGE_INTEGER cur_size{};
    if (!GetFileSizeEx(fh, &cur_size) || cur_size.QuadPart < 0) {
        CloseHandle(fh);
        return -3;
    }

    ArenaHandle* h = new (std::nothrow) ArenaHandle{};
    if (!h) {
        CloseHandle(fh);
        return -4;
    }
    h->file = fh;
    h->total_bytes = static_cast<uint64_t>(cur_size.QuadPart);
    h->queue_depth = queue_depth;
    h->read_only = true;
    for (uint32_t i = 0; i < kMaxOverlappedBatch; ++i) {
        h->events[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!h->events[i]) {
            ayaka_arena_close(h);
            return -5;
        }
    }

    ArenaIoRingApi& api = get_arena_ioring();
    if (api.has_read) {
        IORING_CREATE_FLAGS_DYN flags{0u, 0u};
        if (SUCCEEDED(api.create_fn(IORING_VERSION_1_DYN, flags, queue_depth, queue_depth, &h->ring)) && h->ring) {
            h->ring_has_write = false;
            if (api.reg_files_fn) {
                HANDLE handles[1] = {h->file};
                if (SUCCEEDED(api.reg_files_fn(h->ring, 1u, handles, 0xF11Eu))) {
                    uint32_t submitted = 0;
                    if (SUCCEEDED(api.submit_fn(h->ring, 1u, INFINITE, &submitted))) {
                        IORING_CQE_DYN cqe{};
                        if (SUCCEEDED(api.pop_fn(h->ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                            h->has_reg_file = true;
                        }
                    }
                }
            }
        }
    }

    *handle_out = h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_register_buffer(
    void* handle,
    void* slab_ptr,
    uint64_t slab_bytes
) {
    if (!handle || !slab_ptr || slab_bytes == 0 ||
        (slab_bytes & (kPageAlign - 1ULL)) != 0 ||
        (reinterpret_cast<uintptr_t>(slab_ptr) & (kPageAlign - 1ULL)) != 0) {
        return -1;
    }
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);
    std::lock_guard<std::mutex> guard(h->submit_mu);
    ArenaIoRingApi& api = get_arena_ioring();
    if (!h->ring || !api.reg_bufs_fn) {
        return 0;  // Graceful no-op when IoRing is unavailable
    }

    // Unregister previous slab if re-registering.
    if (h->has_reg_buf) {
        if (SUCCEEDED(api.reg_bufs_fn(h->ring, 0u, nullptr, 0xB0F0u))) {
            uint32_t sub = 0;
            if (SUCCEEDED(api.submit_fn(h->ring, 1u, INFINITE, &sub))) {
                IORING_CQE_DYN cqe{};
                api.pop_fn(h->ring, &cqe);
            }
        }
        h->has_reg_buf = false;
        h->reg_slab_base = 0;
        h->reg_slab_bytes = 0;
    }

    const uint64_t chunk = kMaxRegBufChunk;
    const uint64_t num_chunks = (slab_bytes + chunk - 1ULL) / chunk;
    if (num_chunks > 1024ULL) {
        return -2;
    }
    std::vector<IORING_BUFFER_INFO_DYN> infos(static_cast<size_t>(num_chunks));
    uint8_t* base = static_cast<uint8_t*>(slab_ptr);
    for (uint64_t i = 0; i < num_chunks; ++i) {
        const uint64_t off = i * chunk;
        const uint64_t len = std::min(chunk, slab_bytes - off);
        infos[static_cast<size_t>(i)].Address = base + off;
        infos[static_cast<size_t>(i)].Length = static_cast<uint32_t>(len);
    }

    if (FAILED(api.reg_bufs_fn(h->ring, static_cast<uint32_t>(num_chunks), infos.data(), 0xB0F1u))) {
        return -3;
    }
    uint32_t submitted = 0;
    if (FAILED(api.submit_fn(h->ring, 1u, INFINITE, &submitted))) {
        return -4;
    }
    IORING_CQE_DYN cqe{};
    if (FAILED(api.pop_fn(h->ring, &cqe)) || FAILED(cqe.ResultCode)) {
        return -5;
    }
    h->has_reg_buf = true;
    h->reg_slab_base = reinterpret_cast<uintptr_t>(slab_ptr);
    h->reg_slab_bytes = slab_bytes;
    h->reg_chunk_bytes = chunk;
    return 0;
}

AYAKA_API int32_t ayaka_arena_close(void* handle) {
    if (!handle) {
        return 0;
    }
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);
    std::lock_guard<std::mutex> guard(h->submit_mu);
    ArenaIoRingApi& api = get_arena_ioring();
    if (h->ring && api.close_fn) {
        api.close_fn(h->ring);
        h->ring = nullptr;
    }
    for (uint32_t i = 0; i < kMaxOverlappedBatch; ++i) {
        if (h->events[i]) {
            CloseHandle(h->events[i]);
            h->events[i] = nullptr;
        }
    }
    if (h->file != INVALID_HANDLE_VALUE) {
        CloseHandle(h->file);
        h->file = INVALID_HANDLE_VALUE;
    }
    delete h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_submit_batch(
    void* handle,
    const AyakaIoBatchDesc* descs,
    uint32_t count
) {
    if (!handle || (count > 0 && !descs)) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);

    // WRR QoS ordering: dispatch HIGH priority (read prefetch) before LOW (background seal writes)
    std::vector<const AyakaIoBatchDesc*> ordered;
    ordered.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const AyakaIoBatchDesc& d = descs[i];
        if (h->read_only && d.op != 0u) {
            return -5;
        }
        if (!d.host_buf || d.nbytes == 0 ||
            (d.arena_offset & (kPageAlign - 1ULL)) != 0 ||
            (d.nbytes & (kPageAlign - 1u)) != 0 ||
            (reinterpret_cast<uintptr_t>(d.host_buf) & (kPageAlign - 1u)) != 0 ||
            d.arena_offset + d.nbytes > h->total_bytes) {
            return -2;
        }
        if (d.prio != 0u) {
            ordered.push_back(&d);
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (descs[i].prio == 0u) {
            ordered.push_back(&descs[i]);
        }
    }

    std::lock_guard<std::mutex> guard(h->submit_mu);
    uint32_t idx = 0;
    while (idx < count) {
        const bool is_read = (ordered[idx]->op == 0u);
        const bool use_ring = (h->ring != nullptr) && (is_read || h->ring_has_write);
        const uint32_t max_chunk = use_ring ? std::min(h->queue_depth, 128u) : kMaxOverlappedBatch;
        uint32_t end = idx;
        while (end < count && (end - idx) < max_chunk) {
            bool item_use_ring = (h->ring != nullptr) && ((ordered[end]->op == 0u) || h->ring_has_write);
            if (item_use_ring != use_ring) {
                break;
            }
            ++end;
        }
        int32_t rc = use_ring
            ? submit_ioring_chunk(h, ordered.data() + idx, end - idx)
            : submit_overlapped_chunk(h, ordered.data() + idx, end - idx);
        if (rc != 0) {
            return rc;
        }
        idx = end;
    }
    return 0;
}

}  // extern "C"

#else  // POSIX / Linux

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define AYAKA_HAS_LINUX_IO_URING 1
#endif
#endif

namespace {

constexpr uint64_t kPageAlign = 4096ULL;

/* Moves what is left of a transfer after its first `done` bytes, with plain calls.
 *
 * A read may stop at any byte, but O_DIRECT only starts at a page, so the page that was cut is
 * moved again. A call that gets no further than `done` means that the file ends there. */
int32_t finish_transfer(int fd, const AyakaIoBatchDesc& d, uint64_t done) {
    uint8_t* buf = static_cast<uint8_t*>(d.host_buf);
    while (done < d.nbytes) {
        const uint64_t from = done & ~(kPageAlign - 1ULL);
        const size_t len = static_cast<size_t>(d.nbytes - from);
        const off_t at = static_cast<off_t>(d.arena_offset + from);
        const ssize_t n = (d.op == 0u) ? ::pread(fd, buf + from, len, at)
                                       : ::pwrite(fd, buf + from, len, at);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            return -10;
        }
        if (from + static_cast<uint64_t>(n) <= done) {
            return -13;
        }
        done = from + static_cast<uint64_t>(n);
    }
    return 0;
}

#ifdef AYAKA_HAS_LINUX_IO_URING
constexpr uint32_t kMaxUringChunk = 128u;
constexpr uint32_t kMaxRefusedSubmits = 64u;
constexpr uint32_t kMaxWaitErrors = 64u;

struct LinuxUringState {
    int ring_fd = -1;
    void* sq_ptr = MAP_FAILED;
    size_t sq_map_len = 0;
    void* cq_ptr = MAP_FAILED;
    size_t cq_map_len = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_map_len = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_ring_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_ring_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    bool has_reg_file = false;
    bool has_reg_buf = false;
    uintptr_t reg_slab_base = 0;
    uint64_t reg_slab_bytes = 0;
    // Counts the batches. Completions carry it, so those of a batch that was given up do not
    // answer a later one.
    uint32_t batch = 0;
};

static inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
    return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}
static inline int sys_io_uring_enter(
    int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags
) {
    return static_cast<int>(
        syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
static inline int sys_io_uring_register(int fd, uint32_t opcode, void* arg, uint32_t nr_args) {
    return static_cast<int>(syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

static void linux_uring_close(LinuxUringState& st) {
    if (st.sqes && st.sqes != MAP_FAILED) {
        munmap(st.sqes, st.sqes_map_len);
        st.sqes = nullptr;
    }
    if (st.cq_ptr != MAP_FAILED && st.cq_ptr != st.sq_ptr) {
        munmap(st.cq_ptr, st.cq_map_len);
    }
    if (st.sq_ptr != MAP_FAILED) {
        munmap(st.sq_ptr, st.sq_map_len);
    }
    st.sq_ptr = MAP_FAILED;
    st.cq_ptr = MAP_FAILED;
    if (st.ring_fd >= 0) {
        ::close(st.ring_fd);
        st.ring_fd = -1;
    }
    st.has_reg_file = false;
    st.has_reg_buf = false;
}

static bool linux_uring_init(LinuxUringState& st, int file_fd, uint32_t queue_depth) {
    struct io_uring_params p{};
    int rfd = sys_io_uring_setup(queue_depth, &p);
    if (rfd < 0) {
        return false;
    }
    st.ring_fd = rfd;
    st.sq_map_len = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    st.cq_map_len = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        size_t max_len = std::max(st.sq_map_len, st.cq_map_len);
        st.sq_map_len = max_len;
        st.cq_map_len = max_len;
    }
    st.sq_ptr = mmap(nullptr, st.sq_map_len, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    if (st.sq_ptr == MAP_FAILED) {
        linux_uring_close(st);
        return false;
    }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        st.cq_ptr = st.sq_ptr;
    } else {
        st.cq_ptr = mmap(nullptr, st.cq_map_len, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
        if (st.cq_ptr == MAP_FAILED) {
            linux_uring_close(st);
            return false;
        }
    }
    st.sqes_map_len = p.sq_entries * sizeof(struct io_uring_sqe);
    st.sqes = reinterpret_cast<struct io_uring_sqe*>(
        mmap(nullptr, st.sqes_map_len, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES));
    if (st.sqes == MAP_FAILED) {
        st.sqes = nullptr;
        linux_uring_close(st);
        return false;
    }
    uint8_t* sqb = static_cast<uint8_t*>(st.sq_ptr);
    uint8_t* cqb = static_cast<uint8_t*>(st.cq_ptr);
    st.sq_head = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
    st.sq_tail = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
    st.sq_ring_mask = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
    st.sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
    st.cq_head = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
    st.cq_tail = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
    st.cq_ring_mask = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
    st.cqes = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);

    int fds[1] = {file_fd};
    if (sys_io_uring_register(rfd, IORING_REGISTER_FILES, fds, 1u) == 0) {
        st.has_reg_file = true;
    }
    return true;
}

/* Runs up to kMaxUringChunk transfers on the ring, and returns only when none is left on it.
 *
 * The kernel writes to the buffers until a transfer completes, and a completion that is not taken
 * would be counted for the next batch. So an error ends nothing early: what was submitted is
 * waited for, what was not is withdrawn.
 *
 * -23 is the one exception: the kernel refuses to wait, and nobody can say when it is done with
 * the buffers. The caller must not give them to anything else. */
int32_t submit_uring_chunk(
    LinuxUringState& u,
    int fd,
    const AyakaIoBatchDesc* const* items,
    uint32_t n
) {
    const uint32_t mask = *u.sq_ring_mask;
    const uint32_t cq_mask = *u.cq_ring_mask;
    const uint64_t batch = static_cast<uint64_t>(++u.batch) << 32u;
    uint32_t tail = *u.sq_tail;
    for (uint32_t i = 0; i < n; ++i) {
        const AyakaIoBatchDesc* d = items[i];
        const uint32_t sq_idx = tail & mask;
        struct io_uring_sqe* sqe = &u.sqes[sq_idx];
        memset(sqe, 0, sizeof(*sqe));
        const uintptr_t addr = reinterpret_cast<uintptr_t>(d->host_buf);
        const bool use_fixed_buf = u.has_reg_buf &&
            addr >= u.reg_slab_base &&
            static_cast<uint64_t>(addr - u.reg_slab_base) + d->nbytes <= u.reg_slab_bytes;
        if (use_fixed_buf) {
            sqe->opcode = (d->op == 0u) ? IORING_OP_READ_FIXED : IORING_OP_WRITE_FIXED;
            sqe->buf_index = 0u;
        } else {
            sqe->opcode = (d->op == 0u) ? IORING_OP_READ : IORING_OP_WRITE;
        }
        sqe->flags = u.has_reg_file ? IOSQE_FIXED_FILE : 0u;
        sqe->fd = u.has_reg_file ? 0 : fd;
        sqe->off = d->arena_offset;
        sqe->addr = reinterpret_cast<uint64_t>(d->host_buf);
        sqe->len = d->nbytes;
        sqe->user_data = batch | i;
        u.sq_array[sq_idx] = sq_idx;
        ++tail;
    }
    __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);

    int32_t results[kMaxUringChunk]{};
    bool seen[kMaxUringChunk]{};
    int32_t rc = 0;
    uint32_t waiting = n;    // in the submission queue
    uint32_t in_flight = 0;  // with the kernel
    uint32_t refused = 0;
    uint32_t wait_errors = 0;
    bool only_wait = false;
    while (waiting + in_flight > 0) {
        const uint32_t submit = only_wait ? 0u : waiting;
        const int ret = sys_io_uring_enter(
            u.ring_fd, submit, only_wait ? 1u : waiting + in_flight, IORING_ENTER_GETEVENTS);
        const int err = ret < 0 ? errno : 0;
        only_wait = false;
        if (ret > 0) {
            waiting -= static_cast<uint32_t>(ret);
            in_flight += static_cast<uint32_t>(ret);
            refused = 0;
            wait_errors = 0;
        } else if (submit > 0 && err != EINTR) {
            // EAGAIN and EBUSY pass once the kernel has finished something.
            const bool busy = err == EAGAIN || err == EBUSY;
            if (busy && in_flight > 0) {
                only_wait = true;
            } else if (busy && ++refused < kMaxRefusedSubmits) {
                sched_yield();
            } else {
                tail -= waiting;
                __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
                n -= waiting;
                waiting = 0;
                rc = -21;
            }
        } else if (err != 0 && err != EINTR) {
            const bool fatal = err == EBADF || err == EINVAL || err == EFAULT ||
                err == ENOSYS || err == EPERM;
            if (fatal || ++wait_errors >= kMaxWaitErrors) {
                if (waiting > 0) {
                    tail -= waiting;
                    __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
                    n -= waiting;
                    waiting = 0;
                }
                return -23;
            }
            sched_yield();
        }
        uint32_t head = *u.cq_head;
        const uint32_t ready = __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE);
        for (; head != ready; ++head) {
            const struct io_uring_cqe& cqe = u.cqes[head & cq_mask];
            const uint64_t slot = cqe.user_data ^ batch;
            if (slot >> 32u) {
                continue;  // from a batch that was given up
            }
            if (slot < n) {
                results[slot] = cqe.res;
                seen[slot] = true;
            } else if (rc == 0) {
                rc = -22;
            }
            if (in_flight > 0) {
                --in_flight;
            } else if (rc == 0) {
                rc = -22;
            }
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
    }
    for (uint32_t i = 0; i < n && rc == 0; ++i) {
        if (!seen[i]) {
            rc = -22;
            break;
        }
        const int32_t res = results[i];
        if (res >= 0) {
            rc = finish_transfer(fd, *items[i], static_cast<uint64_t>(res));
        } else if (res == -EAGAIN || res == -EINTR) {
            rc = finish_transfer(fd, *items[i], 0u);
        } else {
            rc = -22;
        }
    }
    return rc;
}
#endif

struct ArenaHandle {
    int fd = -1;
    uint64_t total_bytes = 0;
    uint32_t queue_depth = 256u;
    bool direct = false;
    bool read_only = false;
#ifdef AYAKA_HAS_LINUX_IO_URING
    LinuxUringState uring{};
    std::mutex uring_mu;
#endif
};

}  // namespace

extern "C" {

AYAKA_API const char* ayaka_arena_io_backend_name(void) {
#ifdef AYAKA_HAS_LINUX_IO_URING
    struct io_uring_params p{};
    int probe = sys_io_uring_setup(16u, &p);
    if (probe >= 0) {
        ::close(probe);
        return "linux_io_uring_registered_arena";
    }
    return "linux_odirect_batched_arena";
#else
    return "posix_batched_arena";
#endif
}

AYAKA_API int32_t ayaka_arena_open(
    const char* path,
    uint64_t total_bytes,
    uint32_t queue_depth,
    void** handle_out
) {
    if (!path || !handle_out || total_bytes == 0 || (total_bytes & (kPageAlign - 1ULL)) != 0) {
        return -1;
    }
    if (queue_depth < 16u) queue_depth = 16u;
    if (queue_depth > 1024u) queue_depth = 1024u;
    int flags = O_RDWR | O_CREAT;
    bool direct = false;
#ifdef O_DIRECT
    int fd = ::open(path, flags | O_DIRECT, 0644);
    if (fd >= 0) {
        direct = true;
    } else {
        fd = ::open(path, flags, 0644);
    }
#else
    int fd = ::open(path, flags, 0644);
#endif
    if (fd < 0) {
        return -2;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < total_bytes) {
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
            ::close(fd);
            return -3;
        }
    }
    ArenaHandle* h = new (std::nothrow) ArenaHandle{};
    if (!h) {
        ::close(fd);
        return -4;
    }
    h->fd = fd;
    h->total_bytes = total_bytes;
    h->queue_depth = queue_depth;
    h->direct = direct;
#ifdef AYAKA_HAS_LINUX_IO_URING
    linux_uring_init(h->uring, fd, queue_depth);
#endif
    *handle_out = h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_open_readonly(
    const char* path,
    uint32_t queue_depth,
    int32_t use_direct,
    void** handle_out
) {
    if (!path || !handle_out) {
        return -1;
    }
    if (queue_depth < 16u) queue_depth = 16u;
    if (queue_depth > 1024u) queue_depth = 1024u;
    bool direct = false;
    int fd = -1;
#ifdef O_DIRECT
    if (use_direct != 0) {
        fd = ::open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            direct = true;
        }
    }
#endif
    if (fd < 0) {
        fd = ::open(path, O_RDONLY);
    }
    if (fd < 0) {
        return -2;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return -3;
    }
    ArenaHandle* h = new (std::nothrow) ArenaHandle{};
    if (!h) {
        ::close(fd);
        return -4;
    }
    h->fd = fd;
    h->total_bytes = static_cast<uint64_t>(st.st_size);
    h->queue_depth = queue_depth;
    h->direct = direct;
    h->read_only = true;
#ifdef AYAKA_HAS_LINUX_IO_URING
    linux_uring_init(h->uring, fd, queue_depth);
#endif
    *handle_out = h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_register_buffer(
    void* handle,
    void* slab_ptr,
    uint64_t slab_bytes
) {
    if (!handle || !slab_ptr || slab_bytes == 0 ||
        (slab_bytes & (kPageAlign - 1ULL)) != 0) {
        return -1;
    }
#ifdef AYAKA_HAS_LINUX_IO_URING
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);
    std::lock_guard<std::mutex> guard(h->uring_mu);
    if (h->uring.ring_fd >= 0) {
        if (h->uring.has_reg_buf) {
            sys_io_uring_register(h->uring.ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            h->uring.has_reg_buf = false;
        }
        struct iovec iov{};
        iov.iov_base = slab_ptr;
        iov.iov_len = static_cast<size_t>(slab_bytes);
        if (sys_io_uring_register(h->uring.ring_fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
            h->uring.has_reg_buf = true;
            h->uring.reg_slab_base = reinterpret_cast<uintptr_t>(slab_ptr);
            h->uring.reg_slab_bytes = slab_bytes;
        }
    }
#endif
    return 0;
}

AYAKA_API int32_t ayaka_arena_close(void* handle) {
    if (!handle) {
        return 0;
    }
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);
#ifdef AYAKA_HAS_LINUX_IO_URING
    linux_uring_close(h->uring);
#endif
    if (h->fd >= 0) {
        ::close(h->fd);
        h->fd = -1;
    }
    delete h;
    return 0;
}

AYAKA_API int32_t ayaka_arena_submit_batch(
    void* handle,
    const AyakaIoBatchDesc* descs,
    uint32_t count
) {
    if (!handle || (count > 0 && !descs)) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }
    ArenaHandle* h = reinterpret_cast<ArenaHandle*>(handle);
    std::vector<const AyakaIoBatchDesc*> ordered;
    ordered.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const AyakaIoBatchDesc& d = descs[i];
        if (h->read_only && d.op != 0u) {
            return -5;
        }
        if (!d.host_buf || d.nbytes == 0 ||
            (d.arena_offset & (kPageAlign - 1ULL)) != 0 ||
            (d.nbytes & (kPageAlign - 1u)) != 0 ||
            d.arena_offset + d.nbytes > h->total_bytes) {
            return -2;
        }
        if (d.prio != 0u) ordered.push_back(&d);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (descs[i].prio == 0u) ordered.push_back(&descs[i]);
    }

#ifdef AYAKA_HAS_LINUX_IO_URING
    if (h->uring.ring_fd >= 0) {
        std::lock_guard<std::mutex> guard(h->uring_mu);
        const uint32_t max_chunk = std::min(h->queue_depth, kMaxUringChunk);
        for (uint32_t idx = 0; idx < count; idx += max_chunk) {
            const int32_t rc = submit_uring_chunk(
                h->uring, h->fd, ordered.data() + idx, std::min(max_chunk, count - idx));
            if (rc != 0) {
                return rc;
            }
        }
        return 0;
    }
#endif

    for (const AyakaIoBatchDesc* d : ordered) {
        const int32_t rc = finish_transfer(h->fd, *d, 0u);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

}  // extern "C"

#endif
