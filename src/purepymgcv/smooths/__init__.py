"""Smooth terms: specifications, bases and their construction."""

from .registry import Smooth, get_smooth_class, register_smooth
from .spec import SmoothSpec, TensorSmoothSpec, s, te, ti

__all__ = ["Smooth", "SmoothSpec", "TensorSmoothSpec", "get_smooth_class", "register_smooth",
           "s", "te", "ti"]


def _load_all():  # pragma: no cover - import side effects register the classes
    return None


# basis modules register themselves on import
from . import bspline, cubic, pspline, random, tensor, tprs  # noqa: E402,F401
