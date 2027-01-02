"""Host memory probes — one reader for every ``/proc`` and ``/sys`` fact.

Two callers need the same machine facts and previously each grew its own
parser: ``configs/hardware.py`` wants total RAM, NUMA geometry and a device's
NUMA node; ``ayaka.memory.host.host_policy`` wants the container limit,
available memory, per-node free bytes and PSI pressure.  Two parsers of the
same kernel interfaces drift — one learns about cgroup v1 sentinels, the other
does not — and the failure is silent: a ceiling computed from the wrong number.

Every probe here degrades to ``None`` / ``0`` / ``()`` rather than raising.  A
machine with an unexpected cgroup layout or no ``/proc`` at all is a machine the
engine can still run on; refusing to start because a probe failed would be the
worse answer.

None of these functions import torch or initialise a CUDA context, so they are
safe to call before the fork boundary.
"""

from __future__ import annotations

import ctypes
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CgroupMemory",
    "cgroup_memory",
    "host_available_bytes",
    "host_headroom_bytes",
    "host_ram_bytes",
    "host_total_ram_bytes",
    "memory_pressure",
    "numa_free_bytes",
    "numa_node_count",
    "pci_numa_node",
]

_MEMINFO = Path("/proc/meminfo")
_PRESSURE_MEMORY = Path("/proc/pressure/memory")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_CGROUP_V2 = Path("/sys/fs/cgroup")
_CGROUP_V1_MEM = Path("/sys/fs/cgroup/memory")
_NUMA_BASE = Path("/sys/devices/system/node")
_PCI_DEVICES = Path("/sys/bus/pci/devices")

#: cgroup v1 reports "unlimited" as a sentinel near ``2**63`` rather than a
#: word, so a raw ``int`` read of that file is not usable without this filter.
_CGROUP_UNLIMITED = 1 << 62


@dataclass(frozen=True, slots=True)
class CgroupMemory:
    """The container's memory limit, when one applies.

    ``None`` means unknown or unlimited; zero is a real observation.  The
    ``flavour`` names which hierarchy answered, because an operator debugging a
    limit needs to know whether ``memory.max`` or ``memory.limit_in_bytes`` was
    the file that produced it.

    Attributes:
        limit_bytes: Tightest finite memory limit along this cgroup's ancestor chain.
        current_bytes: Memory charged to the cgroup that sets that limit, which includes what
            its other members use; without a limit, to this process's own cgroup.
        flavour: ``"cgroup-v2"``, ``"cgroup-v1"``, or ``"no-cgroup"``.
        inactive_file_bytes: Reclaimable ``inactive_file`` page cache in ``current_bytes``.
        scope_key: Deterministic BLAKE2b key identifying ``(boot_id, flavour, dev, inode)`` of
            the cgroup that leaves the least room, or ``""`` when unavailable.
        least_room_bytes: The least room any cgroup of the chain leaves, each judged by its own
            limit and its own usage. ``None`` takes it from the fields above.
    """

    limit_bytes: int | None = None
    current_bytes: int | None = None
    flavour: str = "no-cgroup"
    inactive_file_bytes: int = 0
    scope_key: str = ""
    least_room_bytes: int | None = field(default=None, compare=False)

    @property
    def working_set_bytes(self) -> int | None:
        """Charged usage minus reclaimable ``inactive_file`` pages."""
        if self.current_bytes is None:
            return None
        return max(0, self.current_bytes - self.inactive_file_bytes)

    @property
    def headroom_bytes(self) -> int | None:
        """What can still be allocated under every limit, ``inactive_file`` counted as free."""
        if self.least_room_bytes is not None:
            return self.least_room_bytes
        if self.limit_bytes is None:
            return None
        working = self.working_set_bytes
        return self.limit_bytes if working is None else max(0, self.limit_bytes - working)


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with _MEMINFO.open(encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if not parts:
                    continue
                try:
                    values[key] = int(parts[0]) * 1024
                except ValueError:
                    continue
    except OSError:
        pass
    return values


def _windows_memory_status() -> tuple[int, int] | None:
    """Return ``(total_phys_bytes, avail_phys_bytes)`` on Windows via ``GlobalMemoryStatusEx``."""
    if sys.platform != "win32":
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = (
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        )

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        ok = windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except OSError:
        return None
    if not ok:
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def host_ram_bytes() -> int | None:
    """``MemTotal``: the machine's RAM, which inside a container is the host's."""
    total = _meminfo().get("MemTotal")
    if total is not None:
        return total
    win = _windows_memory_status()
    return None if win is None else win[0]


def host_available_bytes() -> int | None:
    """``MemAvailable``: what could be used without reclaiming.

    A host can have 512 GiB installed and none of it available; a rule based on
    ``MemTotal`` cannot see that.
    """
    avail = _meminfo().get("MemAvailable")
    if avail is not None:
        return avail
    win = _windows_memory_status()
    return None if win is None else win[1]


def _read_cgroup_stat(stat_path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        lines = stat_path.read_text(encoding="ascii").splitlines()
    except OSError:
        return values
    for line in lines:
        key, _, rest = line.partition(" ")
        text = rest.strip()
        if key and text.isdigit():
            values[key] = int(text)
    return values


def _cgroup_v2_leaf() -> Path:
    """Resolve this process's cgroup v2 directory under ``_CGROUP_V2``."""
    try:
        lines = _PROC_SELF_CGROUP.read_text(encoding="ascii").splitlines()
    except OSError:
        return _CGROUP_V2
    for line in lines:
        hierarchy, _, rest = line.partition(":")
        controllers, _, rel = rest.partition(":")
        if hierarchy == "0" and controllers == "":
            rel_clean = rel.strip().lstrip("/")
            if not rel_clean:
                return _CGROUP_V2
            candidate = (_CGROUP_V2 / rel_clean).resolve()
            root = _CGROUP_V2.resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                return _CGROUP_V2
            if candidate.is_dir():
                return candidate
            return _CGROUP_V2
    return _CGROUP_V2


def _cgroup_v2_ancestors(leaf: Path) -> tuple[Path, ...]:
    """Return ``(leaf, ..., _CGROUP_V2)`` from innermost to root."""
    root = _CGROUP_V2.resolve()
    cur = leaf.resolve()
    chain: list[Path] = []
    while True:
        chain.append(cur)
        if cur == root or cur.parent == cur:
            break
        try:
            cur.parent.relative_to(root)
        except ValueError:
            break
        cur = cur.parent
    return tuple(chain)


def _compute_scope_key(flavour: str, directory: Path) -> str:
    """Compute ``blake2b(boot_id, flavour, dev, inode)`` for shared-budget coordination."""
    try:
        boot_id = _BOOT_ID.read_text(encoding="ascii").strip()
        if not boot_id:
            return ""
        st = directory.stat()
    except OSError:
        return ""
    payload = f"{boot_id}:{flavour}:{st.st_dev}:{st.st_ino}".encode("ascii", errors="replace")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


@dataclass(frozen=True, slots=True)
class _CgroupScope:
    """One cgroup v2 directory with a limit or a usage, and the page cache it is charged for."""

    directory: Path
    limit: int | None
    current: int | None
    inactive_file: int
    active_file: int

    def room(self, *, active: bool = False) -> int | None:
        """Bytes below the limit, page cache that can be dropped not counted as used."""
        if self.limit is None or self.current is None:
            return self.limit
        cache = self.inactive_file + (self.active_file if active else 0)
        return max(0, self.limit - max(0, self.current - cache))


def _cgroup_v2_scopes() -> tuple[_CgroupScope, ...]:
    """The cgroups of this process that account memory, innermost first."""
    scopes: list[_CgroupScope] = []
    for directory in _cgroup_v2_ancestors(_cgroup_v2_leaf()):
        limit = _read_int(directory / "memory.max")
        current = _read_int(directory / "memory.current")
        if limit is None and current is None:
            continue
        stat = _read_cgroup_stat(directory / "memory.stat")
        if current is None and scopes:  # no usage of its own to read: at least what we use
            inner = scopes[-1]
            current, stat = (
                inner.current,
                {"inactive_file": inner.inactive_file, "active_file": inner.active_file},
            )
        scopes.append(
            _CgroupScope(
                directory,
                limit,
                current,
                inactive_file=stat.get("inactive_file", 0),
                active_file=stat.get("active_file", 0),
            )
        )
    return tuple(scopes)


def cgroup_memory() -> CgroupMemory:
    """Read cgroup v2 up to its root, falling back to cgroup v1.

    Every ancestor limits this process too, and is charged for all its members. So the room left
    is judged for each of them by its own numbers, and the least of them counts.
    """
    scopes = _cgroup_v2_scopes()
    if scopes:
        limited = [scope for scope in scopes if scope.limit is not None]
        tightest = min(limited, key=lambda scope: scope.limit or 0, default=scopes[0])
        fullest = min(limited, key=lambda scope: scope.room() or 0, default=scopes[0])
        return CgroupMemory(
            limit_bytes=tightest.limit,
            current_bytes=tightest.current,
            flavour="cgroup-v2",
            inactive_file_bytes=tightest.inactive_file,
            scope_key=_compute_scope_key("cgroup-v2", fullest.directory),
            least_room_bytes=fullest.room(),
        )

    limit = _read_int(_CGROUP_V1_MEM / "memory.limit_in_bytes")
    current = _read_int(_CGROUP_V1_MEM / "memory.usage_in_bytes")
    if limit is not None and limit >= _CGROUP_UNLIMITED:
        limit = None
    if limit is not None or current is not None:
        v1_stat = _read_cgroup_stat(_CGROUP_V1_MEM / "memory.stat")
        v1_inactive = v1_stat.get("total_inactive_file", v1_stat.get("inactive_file", 0))
        return CgroupMemory(
            limit_bytes=limit,
            current_bytes=current,
            flavour="cgroup-v1",
            inactive_file_bytes=v1_inactive,
            scope_key=_compute_scope_key("cgroup-v1", _CGROUP_V1_MEM),
        )
    return CgroupMemory()


def host_headroom_bytes() -> int | None:
    """What this process can still allocate: available RAM, or what its container leaves if less.

    A container that has just read a checkpoint is charged for the pages of the file. They count
    as room here, as they do in ``MemAvailable``. ``None`` when the host does not say.
    """
    rooms = [host_available_bytes()]
    scopes = _cgroup_v2_scopes()
    if scopes:
        rooms += [scope.room(active=True) for scope in scopes if scope.current is not None]
    else:
        group = cgroup_memory()
        if group.limit_bytes is not None and group.current_bytes is not None:
            stat = _read_cgroup_stat(_CGROUP_V1_MEM / "memory.stat")
            cache = stat.get("inactive_file", 0) + stat.get("active_file", 0)
            rooms.append(max(0, group.limit_bytes - max(0, group.current_bytes - cache)))
    known = [room for room in rooms if room is not None]
    return min(known) if known else None


def host_total_ram_bytes() -> int | None:
    """Total host RAM, honouring a cgroup limit when one applies.

    A container's ``MemTotal`` is the *host's*, not the container's, so a
    ceiling computed from ``/proc/meminfo`` alone will happily exceed the cgroup
    limit and get the process OOM-killed by the kernel rather than refused by an
    allocator.  The answer is therefore the minimum over every limit the kernel
    exposes.
    """
    limits: list[int] = []
    total = host_ram_bytes()
    if total is not None:
        limits.append(total)
    limit = cgroup_memory().limit_bytes
    if limit is not None and 0 < limit < _CGROUP_UNLIMITED:
        limits.append(limit)
    return min(limits) if limits else None


def numa_node_count() -> int:
    """Number of NUMA nodes; ``1`` when the topology is unknown."""
    try:
        nodes = [
            entry
            for entry in _NUMA_BASE.iterdir()
            if entry.is_dir() and re.fullmatch(r"node\d+", entry.name)
        ]
    except OSError:
        return 1
    return max(1, len(nodes))


def numa_free_bytes() -> tuple[int, ...]:
    """Free bytes per NUMA node, in node order; empty when unknown.

    Pinned pages cannot migrate between nodes, so a pin that does not fit on
    one node either fails or lands split — and a split pinned buffer pays
    cross-socket DMA for the life of the engine.
    """
    try:
        nodes = sorted(
            entry
            for entry in _NUMA_BASE.iterdir()
            if entry.is_dir() and re.fullmatch(r"node\d+", entry.name)
        )
    except OSError:
        return ()
    free: list[int] = []
    for node in nodes:
        try:
            for line in (node / "meminfo").read_text(encoding="ascii").splitlines():
                if "MemFree:" in line:
                    free.append(int(line.split()[-2]) * 1024)
                    break
            else:
                free.append(0)
        except (OSError, ValueError, IndexError):
            free.append(0)
    return tuple(free)


def _normalize_pci_bus_id(bus_id: str) -> str:
    """Normalize a PCI address to the 4-digit-domain form used by sysfs.

    NVML reports an 8-digit domain (``00000000:01:00.0``), while sysfs paths
    use 4 digits (``0000:01:00.0``). Accept both, plus the short
    ``01:00.0`` form, and return an empty string for anything else.
    """
    parts = bus_id.lower().strip().split(":")
    if len(parts) == 2:
        domain_text, bus_text, function_text = "0", parts[0], parts[1]
    elif len(parts) == 3:
        domain_text, bus_text, function_text = parts
    else:
        return ""
    if not re.fullmatch(r"[0-9a-f]{2}\.[0-7]", function_text):
        return ""
    try:
        domain = int(domain_text, 16)
        bus = int(bus_text, 16)
    except ValueError:
        return ""
    return f"{domain:04x}:{bus:02x}:{function_text}"


def pci_numa_node(bus_id: str) -> int:
    """NUMA node of a PCI device, or ``-1`` when it cannot be determined."""
    if not bus_id:
        return -1
    clean = _normalize_pci_bus_id(bus_id)
    if not clean:
        return -1
    try:
        value = int((_PCI_DEVICES / clean / "numa_node").read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return -1
    return value if value >= 0 else -1


def memory_pressure() -> tuple[float, float]:
    """``(some.avg10, full.avg10)`` from ``/proc/pressure/memory``.

    PSI is the only probe that answers "is the host *struggling*" rather than
    "how much is free".  A machine at 99% used and idle is fine; a machine at
    70% used and reclaiming constantly is not, and only PSI distinguishes them.
    """
    try:
        text = _PRESSURE_MEMORY.read_text(encoding="ascii")
    except OSError:
        return 0.0, 0.0
    some = full = 0.0
    for line in text.splitlines():
        match = re.match(r"(some|full)\s+avg10=([\d.]+)", line)
        if not match:
            continue
        if match.group(1) == "some":
            some = float(match.group(2))
        else:
            full = float(match.group(2))
    return some, full
