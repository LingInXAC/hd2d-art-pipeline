"""Shared secret redaction, shareable relative-path formatting, and filename safety helpers."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
import re
from typing import Any, Sequence

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-[0-9A-Za-z_-]{20,}\b"), "[REDACTED_SECRET_KEY]"),
    (re.compile(r"\b(?:ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|gho_[0-9A-Za-z]{20,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r'(?i)(["\']?(?:authorization|proxy-authorization)["\']?\s*[:=]\s*["\']?)(?:bearer\s+)?[^\s,;}"\'\r\n]+'), r"\1[REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[0-9A-Za-z._~+/=-]{6,}"), "Bearer [REDACTED]"),
    (re.compile(r'(?i)(["\']?(?:set-)?cookie["\']?\s*[:=]\s*["\']?)[^}"\'\r\n]+'), r"\1[REDACTED]"),
    (
        re.compile(
            r'(?i)(["\']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|'
            r'client[_-]?secret|private[_-]?key|token|secret|password|passwd|key)["\']?\s*[:=]\s*["\']?)'
            r'[^\s,\'"&;}{\]\r\n]+'
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"), r"\1[REDACTED]:[REDACTED]@"),
)

_SENSITIVE_FIELD_RE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|password|passwd|cookie|authorization|credential|private[_-]?key)"
)

_USER_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[A-Za-z]:[/\\]Users[/\\][^/\\\s\"']+"), "<USER_HOME>"),
    (re.compile(r"/Users/[^/\s\"']+"), "<USER_HOME>"),
    (re.compile(r"/home/[^/\s\"']+"), "<USER_HOME>"),
)

_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WIN_CMD_META_RE = re.compile(r'[&|<>^%!\r\n"]')


def redact_secrets(text: str, *, max_len: int | None = None) -> str:
    """Redact API keys, tokens, cookies, structured JSON secret fields, and user home paths."""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    for pat, repl in _USER_PATH_PATTERNS:
        out = pat.sub(repl, out)
    if max_len is not None and len(out) > max_len:
        out = out[: max(0, max_len - 15)] + "...[truncated]"
    return out


def redact_structured(value: Any) -> Any:
    """Recursively redact sensitive keys and string values inside parsed JSON/dict structures."""
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if _SENSITIVE_FIELD_RE.search(str(k)):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_structured(v)
        return cleaned
    if isinstance(value, list):
        return [redact_structured(v) for v in value]
    if isinstance(value, str):
        return redact_secrets(value)
    return value


def safe_report_path(
    path: Path | str | None,
    base_dir: Path | str | None = None,
    *,
    keep_absolute: bool = False,
) -> str | None:
    """Format a path for shareable JSON reports without leaking local user directories.

    Returns a POSIX relative path when inside ``base_dir`` (or current working directory),
    and ``<external>/<name>`` for paths outside the workspace unless ``keep_absolute=True``.
    """
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return raw
    p = Path(raw)
    if keep_absolute:
        return str(p)
    try:
        resolved = p.resolve()
    except OSError:
        return f"<external>/{p.name or 'file'}"

    if base_dir is not None:
        try:
            rel = resolved.relative_to(Path(base_dir).resolve())
            return rel.as_posix()
        except (ValueError, OSError):
            pass

    try:
        rel_cwd = resolved.relative_to(Path.cwd().resolve())
        return rel_cwd.as_posix()
    except (ValueError, OSError):
        pass

    if not p.is_absolute():
        norm = Path(os.path.normpath(raw))
        if not str(norm).startswith(".."):
            return norm.as_posix()
    return f"<external>/{p.name or 'file'}"


def validate_safe_stem(name: str, *, label: str = "id") -> str:
    """Validate a single filename stem (no path separators, traversal, or reserved device names)."""
    val = str(name or "").strip()
    if (
        not val
        or val in (".", "..")
        or not _SAFE_STEM_RE.fullmatch(val)
        or "/" in val
        or "\\" in val
        or PureWindowsPath(val).is_reserved()
    ):
        raise ValueError(f"Unsafe {label}: {val!r} (allowed: [A-Za-z0-9._-], no path separators or reserved names).")
    return val


def ensure_within_dir(target: Path, parent: Path, *, label: str = "output") -> Path:
    """Ensure ``target`` resolves strictly within ``parent``."""
    parent_res = parent.resolve()
    target_res = target.resolve()
    try:
        target_res.relative_to(parent_res)
    except ValueError as exc:
        raise ValueError(f"Unsafe {label} path escapes target directory.") from exc
    return target_res


def reject_windows_cmd_metachars(argv: Sequence[str]) -> None:
    """Reject cmd.exe shell metacharacters before invoking a .cmd/.bat runner on Windows."""
    for idx, tok in enumerate(argv):
        if _WIN_CMD_META_RE.search(str(tok)):
            raise ValueError(
                f"Argument #{idx} contains unsafe Windows shell metacharacters for .cmd/.bat wrapper. "
                "Use an executable binary runner directly or remove shell metacharacters."
            )
