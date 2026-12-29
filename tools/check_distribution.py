"""Validate built distributions and smoke-test a wheel outside the checkout."""
from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
import venv
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "gil_replay" / "assets"


def check_members(names: set[str]) -> None:
    forbidden = ("catalog/local-snapshot/", "artifacts/", "npm/node_modules/", "npm/.cache/")
    for name in names:
        if any(name.startswith(prefix) for prefix in forbidden):
            raise ValueError(f"Private or generated data in distribution: {name}")


def check_distribution(directory: Path, wheelhouse: Path | None = None) -> None:
    wheels = sorted(directory.glob("*.whl"))
    sdists = sorted(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("Expected exactly one wheel and one source distribution in dist")
    assets = {
        path.relative_to(ROOT / "src").as_posix()
        for path in ASSETS.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".npz", ".json"}
    }
    assets.update(path.relative_to(ROOT / "src").as_posix()
                  for path in (ROOT / "src" / "gil_replay" / "contracts").glob("*.json"))
    with ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
    check_members(names)
    missing = assets - names
    if missing:
        raise ValueError(f"Runtime assets missing from wheel: {sorted(missing)}")
    if not any(name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md") for name in names):
        raise ValueError("Third-party notices missing from wheel")
    with tarfile.open(sdists[0], "r:gz") as archive:
        source_names = {
            name.partition("/")[2] for name in archive.getnames() if "/" in name
        }
    check_members(source_names)
    if "ASSET_PROVENANCE.json" not in source_names:
        raise ValueError("Asset provenance inventory missing from sdist")
    missing = {f"src/{asset}" for asset in assets} - source_names
    if missing:
        raise ValueError(f"Runtime assets missing from sdist: {sorted(missing)}")

    with tempfile.TemporaryDirectory(prefix="gil-wheel-check-") as temporary:
        root = Path(temporary)
        env_dir = root / "venv"
        venv.EnvBuilder(with_pip=True).create(env_dir)
        scripts = env_dir / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["GIL_CATALOG_OFFLINE"] = "1"
        environment["GIL_LOCAL_CATALOG_DIR"] = str(root / "no-local-snapshot")

        def run(*args: str | Path) -> None:
            subprocess.run([str(arg) for arg in args], cwd=root, env=environment, check=True)

        index_args: list[str | Path] = []
        if wheelhouse is not None:
            index_args = ["--no-index", "--find-links", wheelhouse.resolve()]
        run(python, "-m", "pip", "install", "--only-binary=:all:",
            *index_args, wheels[0].resolve())
        run(python, "-I", "-c",
            "import sys; from pathlib import Path; import gil_replay; "
            "assert Path(gil_replay.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())")
        run(python, "-I", "-c",
            "from gil_replay.ledger import LedgerWriter, verify_bundle; "
            "w=LedgerWriter({'schema_version':4,'match_id':'wheel-v4','players':[{'id':'p'}]}); "
            "assert verify_bundle(w.bundle())['valid']; "
            "assert w.state['players']['p']['hand_count'] is None")
        for command in ("gil-logger", "gil-replay"):
            executable = scripts / (command + (".exe" if os.name == "nt" else ""))
            run(executable, "--help")
            run(executable, "catalog-check", ROOT / "catalog" / "example.catalog.json")
            run(executable, "verify", ROOT / "src" / "gil_replay" / "contracts" / "synthetic-v4.gil.json")
    print(f"Validated {len(assets)} runtime assets and both installed entry points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--wheelhouse", type=Path, help="Install dependencies from this local directory")
    args = parser.parse_args()
    check_distribution(args.directory.resolve(), args.wheelhouse)
