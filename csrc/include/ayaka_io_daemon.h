#pragma once

#include <stdint.h>

#include "ayaka_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AYAKA_IO_MAX_MISSES_PER_CMD 512u
#define AYAKA_IO_BG_RING_CAP        1024u
#define AYAKA_IO_RING_MAGIC         0x4159494Fu  /* "AYIO" */

/* 64-byte cacheline-aligned per-layer binary self-rearming handshake flags (pinned UVA).
 *
 * CUDA-Graph-Safe Protocol (invariant values on every replay, 0% SM spin):
 *   Layer L - d (GPU): writes cmd[L], then cuStreamWriteValue32(&req_flag, 1)
 *   NativeIoDaemon (CPU): polls req_flag == 1, clears req_flag = 0, executes coalesced
 *                         READ_FIXED into ZeroBouncePinnedRing[bank], stores done_flag = 1
 *   Layer L (GPU): cuStreamWaitValue32(&done_flag, EQ, 1), then cuStreamWriteValue32(&done_flag, 0)
 */
typedef struct
#ifdef _MSC_VER
__declspec(align(64))
#else
__attribute__((aligned(64)))
#endif
AyakaLayerDoorbell {
    volatile uint32_t req_flag;      /* GPU writes 1 (release), CPU clears 0 */
    volatile uint32_t done_flag;     /* CPU writes 1 (release), GPU waits == 1 then clears 0 */
    volatile uint32_t error_code;    /* 0 = OK, <0 = I/O error (checked lazily on host) */
    volatile uint32_t actual_reads;  /* telemetry: coalesced SQEs issued for this layer */
    uint8_t _pad[48];
} AyakaLayerDoorbell;

/* Per-layer GPU-written read request descriptor (fixed UVA address, CUDA-Graph-safe). */
typedef struct
#ifdef _MSC_VER
__declspec(align(64))
#else
__attribute__((aligned(64)))
#endif
AyakaLayerReadCmd {
    uint32_t miss_count;                                 /* GPU writes [0..512] */
    uint32_t superpage_bytes;                            /* 4 KiB-aligned SuperPageV2 size */
    uint64_t arena_offsets[AYAKA_IO_MAX_MISSES_PER_CMD]; /* GPU writes from device LBA table */
    uint32_t ring_slot_ids[AYAKA_IO_MAX_MISSES_PER_CMD]; /* destination slot in ZeroBouncePinnedRing */
} AyakaLayerReadCmd;

/* Lock-free SPSC ring command for LOW-priority background Seal-Once writes (CPU -> Daemon). */
typedef struct
#ifdef _MSC_VER
__declspec(align(64))
#else
__attribute__((aligned(64)))
#endif
AyakaBgWriteCmd {
    uint64_t arena_offset;
    uint64_t ring_byte_offset;       /* byte offset inside registered ZeroBouncePinnedRing */
    uint32_t nbytes;
    uint32_t _pad;
} AyakaBgWriteCmd;

typedef struct AyakaIoDaemonStats {
    uint64_t total_requests;
    uint64_t zero_miss_fastpaths;
    uint64_t total_pages_read;
    uint64_t total_sqes_issued;
    uint64_t total_bg_writes;
    uint64_t total_errors;
} AyakaIoDaemonStats;

/* Create and start the pinned C++ NativeIoDaemon thread (0 Python, 0 GIL on decode hot path). */
AYAKA_API int32_t ayaka_io_daemon_create(
    const char* arena_path,
    uint64_t arena_bytes,
    uint32_t queue_depth,
    int32_t num_layers,
    void* ring_host_ptr,
    uint64_t ring_bytes,
    uint32_t ring_slot_bytes,
    int32_t pin_core,
    void** handle_out
);

AYAKA_API int32_t ayaka_io_daemon_destroy(void* handle);

/* Wake the daemon from deep idle (WaitOnAddress / futex) at step start. */
AYAKA_API int32_t ayaka_io_daemon_wake(void* handle);

/* Enable or disable live-read SuperPageV2 footer + CRC32C verification (0 = off, non-zero = on). */
AYAKA_API int32_t ayaka_io_daemon_set_verify_crc(void* handle, int32_t enabled);

/* Return fixed UVA host & device pointers to the per-layer doorbells[num_layers] and cmds[num_layers]. */
AYAKA_API int32_t ayaka_io_daemon_get_ptrs(
    void* handle,
    void** doorbells_host_out,
    uint64_t* doorbells_dev_out,
    void** cmds_host_out,
    uint64_t* cmds_dev_out
);

/* Enqueue one LOW-priority background Seal-Once write into the lock-free SPSC ring.
 * Returns 0 on success, -2 if ring is full (caller can retry or drain).
 */
AYAKA_API int32_t ayaka_io_daemon_enqueue_bg_write(
    void* handle,
    uint64_t arena_offset,
    uint64_t ring_byte_offset,
    uint32_t nbytes
);

/* Wait until all queued background Seal-Once writes have completed (for flush / shutdown). */
AYAKA_API int32_t ayaka_io_daemon_drain_bg_writes(void* handle, uint32_t timeout_ms);

/* Number of enqueued background writes not yet completed by the daemon. */
AYAKA_API uint32_t ayaka_io_daemon_bg_inflight(void* handle);

AYAKA_API int32_t ayaka_io_daemon_stats(void* handle, AyakaIoDaemonStats* stats_out);

AYAKA_API const char* ayaka_io_daemon_backend_name(void* handle);

/* Hardware-accelerated Castagnoli CRC32C (_mm_crc32_u64 / __crc32cd + software fallback). */
AYAKA_API uint32_t ayaka_crc32c(uint32_t init_crc, const void* data, uint64_t nbytes);

/* CUDA-Graph-safe 32-bit stream write / wait-EQ on an arbitrary mapped UVA device address. */
AYAKA_API int32_t ayaka_doorbell_stream_write32_ptr(
    uint64_t dev_addr,
    uint32_t value,
    void* stream
);

AYAKA_API int32_t ayaka_doorbell_stream_wait_eq32_ptr(
    uint64_t dev_addr,
    uint32_t value,
    void* stream
);

#ifdef __cplusplus
}
#endif
