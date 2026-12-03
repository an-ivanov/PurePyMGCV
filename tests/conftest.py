import os
import sys
from pathlib import Path

# Keep Numba's on-disk JIT cache on the Linux filesystem (drvfs under /mnt is slow).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.home() / ".cache" / "purepymgcv-numba"))
sys.path.insert(0, str(Path(__file__).parent))
