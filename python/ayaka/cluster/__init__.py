"""Local ownership of prefill and decode requests."""

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.cluster.leases import RequestLease, RequestLeases

__all__ = ["RequestLease", "RequestLeases"]
_EXPORTS = {"leases": ("RequestLease", "RequestLeases")}
__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
