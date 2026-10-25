"""Entry point: fetch the raw tau-bench / tau2-bench traces.

Clones the upstream repositories into ``data/external`` at pinned commits. By
default only the directories used by the dataset builder are checked out; pass
``--full`` for complete clones. Re-running the script is safe and updates the
existing checkouts.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C  # noqa: E402

TAU_URL = "https://github.com/sierra-research/tau-bench.git"
TAU2_URL = "https://github.com/sierra-research/tau2-bench.git"

# Commits used to build the shipped dataset.
TAU_REV = "59a200c6d575d595120f1cb70fea53cef0632f6b"
TAU2_REV = "96a3ef92329baf908ffe9dfe188cea34e8701d2a"

SPARSE_PATHS: dict[str, str] = {
    "tau-bench": "historical_trajectories",
    "tau2-bench": "data/tau2/results/final",
}
REQUIRED: dict[str, Path] = {
    name: Path(path) for name, path in SPARSE_PATHS.items()
}


def _run(args: list[str], cwd: Path | None = None) -> None:
    print("+ git " + " ".join(args), flush=True)
    subprocess.run(["git", *args], cwd=cwd, check=True)


def _capture(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _is_repo(path: Path) -> bool:
    return (path / ".git").exists()


def _sparse_enabled(repo: Path) -> bool:
    result = _capture(["config", "--bool", "core.sparseCheckout"], repo)
    return result.returncode == 0 and result.stdout.strip() == "true"


def _sparse_paths(repo: Path) -> list[str]:
    result = _capture(["sparse-checkout", "list"], repo)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _has_commit(repo: Path, rev: str) -> bool:
    return _capture(["cat-file", "-e", f"{rev}^{{commit}}"], repo).returncode == 0


def _fetch_rev(repo: Path, rev: str) -> None:
    if _capture(["fetch", "--depth", "1", "origin", rev], repo).returncode != 0:
        _run(["fetch", "origin", rev], repo)


def _ensure_worktree(repo: Path, paths: tuple[str, ...], full: bool) -> None:
    if full:
        if _sparse_enabled(repo):
            _run(["sparse-checkout", "disable"], repo)
        return
    if not _sparse_enabled(repo):
        return
    current = _sparse_paths(repo)
    missing = [path for path in paths if path not in current]
    if missing:
        _run(["sparse-checkout", "set", *current, *missing], repo)


def fetch(
    dest: Path,
    name: str,
    url: str,
    rev: str,
    paths: tuple[str, ...],
    full: bool,
    force: bool,
) -> None:
    repo = dest / name
    if repo.exists():
        if not _is_repo(repo):
            if not force:
                raise SystemExit(
                    f"{repo} exists but is not a git repository; use --force to replace it"
                )
            shutil.rmtree(repo)
        else:
            origin = _capture(["remote", "get-url", "origin"], repo).stdout.strip()
            if origin != url:
                if not force:
                    raise SystemExit(
                        f"{repo} points at {origin!r}, expected {url!r}; "
                        "remove it or use --force"
                    )
                shutil.rmtree(repo)

    if not repo.exists():
        print(f"[{name}] cloning {url}", flush=True)
        args = ["clone", "--filter=blob:none", "--depth", "1"]
        if not full:
            args.append("--sparse")
        _run([*args, url, str(repo)])
    elif _capture(["status", "--porcelain"], repo).stdout.strip():
        if not force:
            raise SystemExit(f"{repo} has local changes; use --force to discard them")
        _run(["reset", "--hard"], repo)
        _run(["clean", "-fd"], repo)

    _ensure_worktree(repo, paths, full)
    if not _has_commit(repo, rev):
        _fetch_rev(repo, rev)
    _run(["-c", "advice.detachedHead=false", "checkout", "--force", rev], repo)

    head = _capture(["rev-parse", "HEAD"], repo).stdout.strip()
    print(f"[{name}] checked out {head}", flush=True)


def verify(dest: Path) -> None:
    for name, relative in REQUIRED.items():
        files = sorted((dest / name / relative).glob("*.json"))
        if not files:
            raise SystemExit(
                f"[{name}] no JSON files in {dest / name / relative}; "
                "the download may have failed"
            )
        size = sum(path.stat().st_size for path in files) / 1e6
        print(f"[{name}] {len(files)} JSON files ({size:.1f} MB) in {relative}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=C.EXTERNAL_DIR)
    parser.add_argument("--tau-rev", default=TAU_REV)
    parser.add_argument("--tau2-rev", default=TAU2_REV)
    parser.add_argument("--full", action="store_true", help="check out the complete repositories")
    parser.add_argument(
        "--force", action="store_true", help="discard local changes and replace checkouts"
    )
    args = parser.parse_args()

    if shutil.which("git") is None:
        raise SystemExit("git is required but was not found on PATH")

    dest = args.dest if args.dest.is_absolute() else C.ROOT / args.dest
    dest.mkdir(parents=True, exist_ok=True)
    try:
        fetch(
            dest,
            "tau-bench",
            TAU_URL,
            args.tau_rev,
            (SPARSE_PATHS["tau-bench"],),
            args.full,
            args.force,
        )
        fetch(
            dest,
            "tau2-bench",
            TAU2_URL,
            args.tau2_rev,
            (SPARSE_PATHS["tau2-bench"],),
            args.full,
            args.force,
        )
        verify(dest)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"git command failed: {' '.join(error.cmd)}") from error

    print(f"[done] raw traces are in {dest}", flush=True)


if __name__ == "__main__":
    main()
