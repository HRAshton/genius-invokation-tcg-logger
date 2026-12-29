"""Prototype audit policy: report all findings, permit only approved unfixed CVE."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

# Approved for the prototype only. A published fix automatically revokes
# this exception. Do not use this policy to approve a stable release.
PROTOTYPE_EXCEPTIONS = {("pillow", "13.0.0", "CVE-2026-137940")}


def classify(report: dict[str, Any], *, release: bool = False) -> tuple[list[str], list[str]]:
    accepted: list[str] = []
    blocked: list[str] = []
    dependencies = report["dependencies"]
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("Missing audited dependencies")
    for dependency in dependencies:
        if "skip_reason" in dependency:
            raise ValueError(f"Dependency not audited: {dependency['name']}")
        name, version = dependency["name"], dependency["version"]
        for vulnerability in dependency["vulns"]:
            identifier = vulnerability["id"]
            aliases = vulnerability.get("aliases", [])
            fixes = vulnerability["fix_versions"]
            if not isinstance(fixes, list) or not isinstance(aliases, list):
                raise ValueError("Invalid advisory data")
            finding = f"{name} {version}: {identifier}"
            approved = any(
                (name.lower(), version, advisory) in PROTOTYPE_EXCEPTIONS
                for advisory in [identifier, *aliases]
            )
            if approved and not fixes and not release:
                accepted.append(f"{finding} (prototype exception; no published fix)")
            else:
                blocked.append(f"{finding} (fixed versions: {fixes or 'none listed'})")
    return accepted, blocked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requirements", type=Path)
    parser.add_argument("--release", action="store_true",
                        help="Block all findings, including prototype exceptions")
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / "audit.json"
        result = subprocess.run([
            sys.executable, "-m", "pip_audit", "--strict", "--no-deps",
            "--disable-pip", "--format", "json", "--output", str(output),
            "-r", str(args.requirements),
        ], check=False)
        if result.returncode not in (0, 1) or not output.is_file():
            print("Dependency audit did not complete", file=sys.stderr)
            return 1
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
            accepted, blocked = classify(report, release=args.release)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"Invalid dependency audit report: {error}", file=sys.stderr)
            return 1
        if (result.returncode == 1) != bool(accepted or blocked):
            print("Audit exit status disagrees with report", file=sys.stderr)
            return 1
        for finding in accepted:
            print(f"::warning::{finding}")
        for finding in blocked:
            print(f"::error::{finding}")
        print(f"Dependency audit: {len(accepted)} accepted, {len(blocked)} blocking")
        return int(bool(blocked))


if __name__ == "__main__":
    raise SystemExit(main())
