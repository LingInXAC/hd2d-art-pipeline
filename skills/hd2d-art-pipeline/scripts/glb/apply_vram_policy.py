#!/usr/bin/env python3
"""Apply explicit Godot 4 VRAM texture compression policy (BC7/BC5/BC1) to GLB companion .import files.

Usage:
  python apply_vram_policy.py --root <godot_project_or_asset_dir> [--check]

Policy:
  - normalTexture            -> BC5 (normal_map=1, high_quality=false)
  - metallicRoughness/occl   -> BC1 (normal_map=2, high_quality=false)
  - baseColor/emissive/other -> BC7 (normal_map=2, high_quality=true)
  - All slots lock compress/mode=2, detect_3d/compress_to=0, mipmaps/generate=true.
After rewriting .import [params], re-import via:
  godot --headless --path <project> --import
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

EXT_BY_MIME = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def glb_json(path: Path) -> dict:
    with path.open("rb") as f:
        magic, _version, _length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"not a GLB: {path}")
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError(f"first chunk is not JSON: {path}")
        return json.loads(f.read(chunk_len).decode("utf-8"))


def image_roles(js: dict) -> dict[int, str]:
    roles: dict[int, str] = {}
    textures = js.get("textures", [])

    def mark(info, role: str) -> None:
        if not isinstance(info, dict) or "index" not in info:
            return
        idx = info["index"]
        tex = textures[idx] if idx < len(textures) else {}
        src = tex.get("source")
        if src is None:
            return
        prev = roles.get(src)
        if prev is None or (prev == "color" and role != "color"):
            roles[src] = role

    for mat in js.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        mark(pbr.get("baseColorTexture"), "color")
        mark(pbr.get("metallicRoughnessTexture"), "rm")
        mark(mat.get("occlusionTexture"), "rm")
        mark(mat.get("emissiveTexture"), "color")
        mark(mat.get("normalTexture"), "normal")
    return roles


def companion_textures(root: Path) -> list[tuple[Path, Path, str]]:
    glbs = sorted(root.rglob("*.glb"))
    out: list[tuple[Path, Path, str]] = []
    for glb_path in glbs:
        js = glb_json(glb_path)
        roles = image_roles(js)
        folder = glb_path.parent
        base = glb_path.stem
        for idx, img in enumerate(js.get("images", [])):
            if "uri" in img and not str(img["uri"]).startswith("data:"):
                tex = (folder / img["uri"]).resolve()
            else:
                ext = EXT_BY_MIME.get(img.get("mimeType", ""), "png")
                name = str(img.get("name") or idx)
                if os.path.splitext(name)[1].lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    name = os.path.splitext(name)[0]
                for ch in r':/\?*"|%<>':
                    name = name.replace(ch, "_")
                tex = folder / f"{base}_{name}.{ext}"
            out.append((glb_path, tex, roles.get(idx, "color")))
    return out


def wanted_params(role: str) -> dict[str, str]:
    p = {
        "compress/mode": "2",
        "detect_3d/compress_to": "0",
        "mipmaps/generate": "true",
    }
    if role == "normal":
        p.update({"compress/high_quality": "false", "compress/normal_map": "1"})
    elif role == "rm":
        p.update({"compress/high_quality": "false", "compress/normal_map": "2"})
    else:
        p.update({"compress/high_quality": "true", "compress/normal_map": "2"})
    return p


def apply(import_path: Path, params: dict[str, str], write: bool) -> list[str]:
    raw = import_path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    lines = raw.decode("utf-8").splitlines()
    section = ""
    seen = set()
    changed: list[str] = []
    params_end = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if section == "params" and params_end is None:
                params_end = i
            section = s[1:-1]
            continue
        if section != "params" or "=" not in s:
            continue
        key, val = s.split("=", 1)
        if key in params:
            seen.add(key)
            if val != params[key]:
                changed.append(f"{key}:{val}->{params[key]}")
                lines[i] = f"{key}={params[key]}"
    if section == "params" and params_end is None:
        params_end = len(lines)
    missing = [k for k in params if k not in seen]
    if missing:
        if params_end is None:
            raise ValueError(f"no [params] section: {import_path}")
        insert_at = params_end
        while insert_at > 0 and lines[insert_at - 1].strip() == "":
            insert_at -= 1
        for k in missing:
            changed.append(f"{k}:+{params[k]}")
        lines[insert_at:insert_at] = [f"{k}={params[k]}" for k in missing]
    if changed and write:
        import_path.write_bytes((eol.join(lines) + eol).encode("utf-8"))
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit or enforce Godot 4 VRAM compression policy on GLB textures.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory to scan recursively for .glb files.")
    parser.add_argument("--check", action="store_true", help="Read-only audit mode; exit 1 if any .import is noncompliant.")
    args = parser.parse_args(argv)

    rows = companion_textures(args.root.resolve())
    bad = 0
    missing_files: list[Path] = []
    for _glb, tex, role in rows:
        imp = Path(str(tex) + ".import")
        if not tex.is_file() or not imp.is_file():
            missing_files.append(tex)
            continue
        changed = apply(imp, wanted_params(role), not args.check)
        if changed:
            bad += 1
            tag = "NONCOMPLIANT" if args.check else "UPDATED"
            print(f"{tag} {tex} [{role}] {'; '.join(changed)}")
    print(f"glb_textures={len(rows)} noncompliant_or_updated={bad} missing={len(missing_files)}")
    for m in missing_files:
        print(f"MISSING {m}")
    if missing_files or (args.check and bad):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
