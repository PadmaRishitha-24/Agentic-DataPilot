"""Sandboxed filesystem operations for Agentic DataPilot report generation.

All operations are strictly confined to the dedicated `generated_reports/`
directory. Path traversal, absolute paths outside the sandbox, unsafe file
extensions, and unconfirmed overwrites of existing files are blocked.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import GENERATED_REPORTS_DIR

# Disallow executable/script formats inside generated_reports/
BLOCKED_EXTENSIONS = {
    ".py", ".pyc", ".pyo", ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".vbs", ".js",
}
MAX_READ_BYTES = 1_048_576  # 1 MB


def get_reports_root(base_dir: Optional[Path] = None) -> Path:
    """Ensure and return the resolved sandboxed generated_reports directory."""
    root = (base_dir or GENERATED_REPORTS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_safe_report_path(filename: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve a relative path strictly within `generated_reports/`.

    Raises PermissionError on path traversal, absolute paths, or symlink escapes.
    Raises ValueError on empty or malformed paths.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string.")
    if "\x00" in filename:
        raise PermissionError("Security violation: null byte detected in path.")

    root = get_reports_root(base_dir)
    raw = filename.strip()

    # Reject Windows drive letters or absolute/UNC paths immediately
    if raw.startswith(("/", "\\")) or (len(raw) >= 2 and raw[1] == ":"):
        raise PermissionError(
            f"Access denied: absolute or root-anchored path '{filename}' is not allowed. "
            f"Use a relative filename inside '{root.name}/' (e.g., 'October_Report.md')."
        )

    normalized = raw.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]

    # Allow callers that pass 'generated_reports/Report.md' as relative prefix
    if normalized == "generated_reports":
        normalized = "."
    elif normalized.startswith("generated_reports/"):
        normalized = normalized[len("generated_reports/") :]

    if not normalized:
        raise ValueError("Filename must refer to a file inside generated_reports/.")

    parts = Path(normalized).parts
    if ".." in parts:
        raise PermissionError(
            f"Access denied: path traversal ('..') is forbidden in '{filename}'."
        )

    candidate = (root / normalized).resolve()
    if not candidate.is_relative_to(root):
        raise PermissionError(
            f"Access denied: '{filename}' resolves outside '{root.name}/'."
        )

    # Extra symlink escape protection for existing parent/file symlinks
    if candidate.exists() and candidate.is_symlink():
        real_target = Path(os.path.realpath(candidate))
        if not real_target.is_relative_to(root):
            raise PermissionError(
                f"Access denied: symlink '{filename}' points outside '{root.name}/'."
            )

    return candidate


def list_files(
    subdir: Optional[str] = None,
    pattern: Optional[str] = None,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """List files inside the sandboxed generated_reports directory."""
    root = get_reports_root(base_dir)

    try:
        if subdir and subdir.strip() and subdir.strip() not in (".", "./", "generated_reports", "generated_reports/"):
            target_dir = resolve_safe_report_path(subdir, base_dir=root)
        else:
            target_dir = root
    except (PermissionError, ValueError) as e:
        return {
            "status": "error",
            "error_type": "SecurityError" if isinstance(e, PermissionError) else "InvalidPathError",
            "message": str(e),
            "files": [],
            "total_files": 0,
        }

    if not target_dir.exists() or not target_dir.is_dir():
        return {
            "status": "error",
            "error_type": "DirectoryNotFoundError",
            "message": f"Directory '{subdir or root.name}' does not exist inside {root.name}/.",
            "files": [],
            "total_files": 0,
        }

    glob_pattern = pattern.strip() if (pattern and pattern.strip()) else "*"
    files: List[Dict[str, Any]] = []
    for entry in sorted(target_dir.rglob(glob_pattern)):
        if entry.is_file() and entry.resolve().is_relative_to(root):
            stat = entry.stat()
            rel = entry.relative_to(root).as_posix()
            files.append(
                {
                    "name": entry.name,
                    "relative_path": rel,
                    "path": f"{root.name}/{rel}",
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                }
            )

    return {
        "status": "success",
        "directory": root.name,
        "total_files": len(files),
        "files": files,
    }


def read_file(
    filename: str,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read a UTF-8 text file from inside generated_reports/."""
    root = get_reports_root(base_dir)
    try:
        target = resolve_safe_report_path(filename, base_dir=root)
    except (PermissionError, ValueError) as e:
        return {
            "status": "error",
            "error_type": "SecurityError" if isinstance(e, PermissionError) else "InvalidPathError",
            "message": str(e),
        }

    if not target.exists():
        return {
            "status": "error",
            "error_type": "FileNotFoundError",
            "message": f"File '{filename}' does not exist in {root.name}/.",
        }
    if target.is_dir():
        return {
            "status": "error",
            "error_type": "IsADirectoryError",
            "message": f"'{filename}' is a directory, not a file.",
        }

    size = target.stat().st_size
    if size > MAX_READ_BYTES:
        return {
            "status": "error",
            "error_type": "FileTooLargeError",
            "message": f"File '{filename}' ({size} bytes) exceeds maximum read size ({MAX_READ_BYTES} bytes).",
        }

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {
            "status": "error",
            "error_type": "EncodingError",
            "message": f"File '{filename}' is not valid UTF-8 text.",
        }

    rel = target.relative_to(root).as_posix()
    return {
        "status": "success",
        "filename": target.name,
        "relative_path": rel,
        "path": f"{root.name}/{rel}",
        "size_bytes": len(content.encode("utf-8")),
        "content": content,
    }


def write_file(
    filename: str,
    content: str,
    overwrite: bool = False,
    confirmed: bool = False,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Write a report file inside generated_reports/ with overwrite protection."""
    root = get_reports_root(base_dir)
    if content is None:
        return {
            "status": "error",
            "error_type": "InvalidContentError",
            "message": "File content must not be None.",
        }

    try:
        target = resolve_safe_report_path(filename, base_dir=root)
    except (PermissionError, ValueError) as e:
        return {
            "status": "error",
            "error_type": "SecurityError" if isinstance(e, PermissionError) else "InvalidPathError",
            "message": str(e),
        }

    if target.suffix.lower() in BLOCKED_EXTENSIONS:
        return {
            "status": "error",
            "error_type": "SecurityError",
            "message": f"Writing executable/script extension '{target.suffix}' is blocked in {root.name}/.",
        }

    rel = target.relative_to(root).as_posix()
    existed = target.exists()

    if existed and target.is_dir():
        return {
            "status": "error",
            "error_type": "IsADirectoryError",
            "message": f"Target '{rel}' is an existing directory.",
        }

    if existed and not (overwrite and confirmed):
        return {
            "status": "error",
            "error_type": "ConfirmationRequired",
            "requires_confirmation": True,
            "filename": target.name,
            "relative_path": rel,
            "path": f"{root.name}/{rel}",
            "message": (
                f"File '{rel}' already exists in {root.name}/. "
                "Overwriting an existing file is a destructive action and requires explicit user confirmation "
                "(both overwrite=True and confirmed=True)."
            ),
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    text_content = str(content)
    target.write_text(text_content, encoding="utf-8")
    bytes_written = len(text_content.encode("utf-8"))

    return {
        "status": "success",
        "action": "overwritten" if existed else "created",
        "filename": target.name,
        "relative_path": rel,
        "path": f"{root.name}/{rel}",
        "bytes_written": bytes_written,
        "message": f"Successfully {'overwrote' if existed else 'created'} '{root.name}/{rel}' ({bytes_written} bytes).",
    }
