"""Validate all plugin manifests and shared skill front matter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA_1_0_0_URL = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
EXPECTED_PLUGIN_NAME = "eval-loop-engineering"
EXPECTED_MARKETPLACE_NAME = "eval-loop-engineering-marketplace"
EXPECTED_SKILL_NAME = "eval-loop"

MANIFEST_REL_PATHS = (
    "plugin.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/marketplace.json",
    ".codex-plugin/plugin.json",
    ".agents/plugins/marketplace.json",
    ".grok-plugin/marketplace.json",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"Missing manifest: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Manifest {path} must be a JSON object")
    return data


def _parse_skill_front_matter(skill_path: Path) -> dict[str, str]:
    if not skill_path.exists():
        raise ValueError(f"Missing skill file: {skill_path}")
    lines = skill_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Skill file {skill_path} must start with YAML front matter '---'")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Skill file {skill_path} missing closing front matter '---'")

    fields: dict[str, str] = {}
    current_key: str | None = None
    for raw in lines[1:end_idx]:
        if not raw.strip():
            continue
        if raw[0].isspace() and current_key is not None:
            fields[current_key] = (fields[current_key] + " " + raw.strip()).strip()
            continue
        if ":" in raw:
            k, v = raw.split(":", 1)
            key = k.strip()
            val = v.strip()
            if val in (">", "|"):
                val = ""
            fields[key] = val
            current_key = key
    return fields


def check_manifests(plugin_root: Path | None = None) -> list[str]:
    """Validate all manifests and skill front matter. Returns list of errors (empty if valid)."""
    root = (plugin_root or Path(__file__).resolve().parent.parent).resolve()
    errors: list[str] = []

    loaded: dict[str, dict[str, Any]] = {}
    for rel in MANIFEST_REL_PATHS:
        try:
            loaded[rel] = _load_json(root / rel)
        except ValueError as exc:
            errors.append(str(exc))

    if errors:
        return errors

    # 1. Root plugin.json Agent Plugins 1.0.0 required fields.
    root_manifest = loaded["plugin.json"]
    for req in ("$schema", "name", "version", "description"):
        val = root_manifest.get(req)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"plugin.json missing required non-empty string field '{req}'")

    if root_manifest.get("$schema") != SCHEMA_1_0_0_URL:
        errors.append(
            f"plugin.json $schema must be {SCHEMA_1_0_0_URL!r}, got {root_manifest.get('$schema')!r}"
        )

    expected_name = root_manifest.get("name")
    expected_version = root_manifest.get("version")
    expected_desc = root_manifest.get("description")

    if expected_name != EXPECTED_PLUGIN_NAME:
        errors.append(
            f"plugin.json name must be {EXPECTED_PLUGIN_NAME!r}, got {expected_name!r}"
        )

    # 2. Check plugin manifests agree on name, version, description.
    for rel in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
        m = loaded[rel]
        if m.get("name") != expected_name:
            errors.append(f"{rel} name {m.get('name')!r} != {expected_name!r}")
        if m.get("version") != expected_version:
            errors.append(f"{rel} version {m.get('version')!r} != {expected_version!r}")
        if m.get("description") != expected_desc:
            errors.append(f"{rel} description disagrees with plugin.json")

    codex = loaded[".codex-plugin/plugin.json"]
    if codex.get("skills") != "./skills/":
        errors.append(f".codex-plugin/plugin.json skills must be './skills/', got {codex.get('skills')!r}")
    if not isinstance(codex.get("interface"), dict):
        errors.append(".codex-plugin/plugin.json must contain an 'interface' object")

    # 3. Check marketplace manifests.
    for rel in (
        ".claude-plugin/marketplace.json",
        ".agents/plugins/marketplace.json",
        ".grok-plugin/marketplace.json",
    ):
        mp = loaded[rel]
        if mp.get("name") != EXPECTED_MARKETPLACE_NAME:
            errors.append(
                f"{rel} marketplace name {mp.get('name')!r} != {EXPECTED_MARKETPLACE_NAME!r}"
            )
        if "version" in mp and mp.get("version") != expected_version:
            errors.append(f"{rel} version {mp.get('version')!r} != {expected_version!r}")
        if "description" in mp and mp.get("description") != expected_desc:
            errors.append(f"{rel} description disagrees with plugin.json")

        plugins = mp.get("plugins")
        if not isinstance(plugins, list) or not plugins:
            errors.append(f"{rel} must contain a non-empty 'plugins' list")
            continue
        entry = plugins[0]
        if not isinstance(entry, dict):
            errors.append(f"{rel} plugins[0] must be an object")
            continue
        if entry.get("name") != expected_name:
            errors.append(f"{rel} plugins[0].name {entry.get('name')!r} != {expected_name!r}")
        if "version" in entry and entry.get("version") != expected_version:
            errors.append(f"{rel} plugins[0].version {entry.get('version')!r} != {expected_version!r}")
        if "description" in entry and entry.get("description") != expected_desc:
            errors.append(f"{rel} plugins[0].description disagrees with plugin.json")

    # 4. Check skill front matter.
    skill_path = root / "skills" / EXPECTED_SKILL_NAME / "SKILL.md"
    try:
        fm = _parse_skill_front_matter(skill_path)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if fm.get("name") != EXPECTED_SKILL_NAME:
            errors.append(
                f"{skill_path} front matter name must be {EXPECTED_SKILL_NAME!r}, got {fm.get('name')!r}"
            )
        if not fm.get("description"):
            errors.append(f"{skill_path} front matter missing non-empty description")

    return errors


def main() -> int:
    errors = check_manifests()
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("MANIFESTS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
