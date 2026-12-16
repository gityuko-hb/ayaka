"""Process groups for distributed inference."""

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.distributed.groups import TorchProcessGroup

__all__ = ["TorchProcessGroup"]
_EXPORTS = {"groups": ("TorchProcessGroup",)}
__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
