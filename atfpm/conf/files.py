"""Writing files so that no reader ever sees a part of them."""

import os
import secrets
from pathlib import Path


def writeSafely(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Replace a file as a whole, so that no reader sees a part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "wb") as file:
            file.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
