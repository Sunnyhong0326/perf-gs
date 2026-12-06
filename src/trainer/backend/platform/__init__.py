# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Optional OS-specific probes; every probe returns None where unsupported."""
from __future__ import annotations

import sys

from trainer.backend.platform.dxgi import query_video_memory as _query_dxgi
from trainer.backend.platform.linux import query_video_memory as _query_linux


def query_video_memory(adapter_name: str) -> tuple[int, int] | None:
    """``(budget, current_usage)`` bytes for ``adapter_name``, or None where unsupported."""
    if sys.platform == "win32":
        return _query_dxgi(adapter_name)
    if sys.platform.startswith("linux"):
        return _query_linux(adapter_name)
    return None
