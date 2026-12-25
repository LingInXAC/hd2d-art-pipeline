#!/usr/bin/env python3
"""Automated open-source hygiene, privacy, MITNC license, and Skill integrity guardrail."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / "skills" / "hd2d-art-pipeline"

TEXT_EXTS = {
    ".md", ".py", ".mjs", ".js", ".json", ".toml", ".yaml", ".yml",
    ".ps1", ".sh", ".gdshader", ".txt",
}

FORBIDDEN_LEAKS = [
    ("windows_user_path", re.compile(r"[A-Za-z]:[/\\]Users[/\\](?!<)", re.I)),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("local_proxy_endpoint", re.compile(r"\b(?:127\.0\.0\.1|localhost):\d{4,5}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("sk_secret_key", re.compile(r"\bsk-[0-9A-Za-z_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|gho_[0-9A-Za-z]{20,})\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def _iter_repo_text_files() -> list[Path]:
    out: list[Path] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", "node_modules", ".pytest_cache"} for part in p.parts):
            continue
        if p.name == "test_open_source_hygiene.py":
            continue
        if p.suffix.lower() in TEXT_EXTS or p.name in {"LICENSE", ".gitignore"}:
            out.append(p)
    return sorted(out)


def scan_text_for_leaks(
    rel_label: str,
    text: str,
    patterns: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Scan text and emit ONLY file, line number, and rule name (never echo matched secret text)."""
    findings: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for tag, pat in patterns:
            if pat.search(line):
                findings.append(f"{rel_label}:{line_no}: matched rule '{tag}' (content redacted)")
    return findings


class TestOpenSourceHygiene(unittest.TestCase):
    def test_zero_personal_paths_secrets_or_private_ip(self) -> None:
        patterns = list(FORBIDDEN_LEAKS)
        extra = os.environ.get("HD2D_EXTRA_BLOCKLIST", "").strip()
        if extra:
            tokens = [t.strip() for t in extra.split(",") if t.strip()]
            if tokens:
                patterns.append(("extra_blocklist", re.compile("|".join(re.escape(t) for t in tokens), re.I)))
        violations: list[str] = []
        for fp in _iter_repo_text_files():
            txt = fp.read_text(encoding="utf-8", errors="replace")
            rel = fp.relative_to(REPO_ROOT).as_posix()
            violations.extend(scan_text_for_leaks(rel, txt, patterns))
        self.assertEqual(violations, [], "Open-source leak detected:\n" + "\n".join(violations))

    def test_hygiene_scanner_redacts_matched_secret_text(self) -> None:
        fake_secret = "AIza" + "SyFakeUnitTestToken1234567890"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "probe.txt"
            p.write_text(f"line1 ok\nkey={fake_secret}\n", encoding="utf-8")
            findings = scan_text_for_leaks("probe.txt", p.read_text(encoding="utf-8"), list(FORBIDDEN_LEAKS))
        self.assertEqual(len(findings), 1)
        self.assertIn("probe.txt:2:", findings[0])
        self.assertIn("google_api_key", findings[0])
        self.assertNotIn(fake_secret, findings[0])

    def test_mitnc_license_and_non_excluded_docs(self) -> None:
        lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MITNC-1.0", lic)
        self.assertIn("LicenseRef-MITNC-1.0", lic)

        glb_lic = (SKILL_DIR / "scripts" / "glb" / "LICENSE").read_text(encoding="utf-8")
        self.assertEqual(lic, glb_lic, "scripts/glb/LICENSE must match root LICENSE")

        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('license = "LicenseRef-MITNC-1.0"', pyproj)

        pkg = (SKILL_DIR / "scripts" / "glb" / "package.json").read_text(encoding="utf-8")
        self.assertIn('"license": "SEE LICENSE IN LICENSE"', pkg)

        # Ensure READMEs and SKILL.md do not advertise excluded clients
        for md in (REPO_ROOT / "README.md", REPO_ROOT / "README.zh-CN.md", SKILL_DIR / "SKILL.md"):
            txt = md.read_text(encoding="utf-8")
            self.assertNotRegex(txt, re.compile(r"claude\s*code", re.I), f"Excluded client advertised in {md.name}")

    def test_skill_md_frontmatter_budget_and_links(self) -> None:
        skill_md = SKILL_DIR / "SKILL.md"
        txt = skill_md.read_text(encoding="utf-8")
        lines = txt.splitlines()
        self.assertTrue(txt.startswith("---\n"), "SKILL.md must begin with YAML frontmatter")
        self.assertIn("name: hd2d-art-pipeline", txt)
        self.assertIn("description:", txt)
        self.assertLessEqual(len(lines), 120, f"SKILL.md too long ({len(lines)} lines > 120); move details to references/")
        refs = sorted((SKILL_DIR / "references").glob("*.md"))
        self.assertEqual(len(refs), 8, f"Expected 8 reference manuals (01..08), found {len(refs)}")

        yaml_txt = (SKILL_DIR / "agents" / "openai.yaml").read_text(encoding="utf-8")
        for key in ("display_name:", "short_description:", "default_prompt:", "allow_implicit_invocation:"):
            self.assertIn(key, yaml_txt)

        # Verify all relative Markdown links resolve to real files
        md_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "README.zh-CN.md",
            skill_md,
            *sorted((SKILL_DIR / "references").glob("*.md")),
        ]
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken: list[str] = []
        for md in md_files:
            content = md.read_text(encoding="utf-8")
            for target in link_re.findall(content):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (md.parent / target_path).resolve()
                if not resolved.exists():
                    broken.append(f"{md.relative_to(REPO_ROOT).as_posix()} -> {target}")
        self.assertEqual(broken, [], "Broken relative links:\n" + "\n".join(broken))

    def test_godot_shaders_are_self_contained(self) -> None:
        shader_dir = REPO_ROOT / "shaders" / "godot4"
        shaders = sorted(shader_dir.glob("*.gdshader"))
        self.assertEqual(len(shaders), 4)
        self.assertTrue((shader_dir / "hd2d_roof_smooth_alpha.gdshader").is_file())
        for sh in shaders:
            txt = sh.read_text(encoding="utf-8")
            self.assertNotIn('#include "res://', txt, f"{sh.name} must not have external res:// includes")
            self.assertNotRegex(txt, re.compile(r"\bglobal\s+uniform\b"), f"{sh.name} must not depend on external global uniforms")
            self.assertIn("shader_type spatial;", txt)


if __name__ == "__main__":
    unittest.main()
