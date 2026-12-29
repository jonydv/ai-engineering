import subprocess
from pathlib import Path

from oncall.retrieval.corpus import CORPUS_DIR, RAW_DIR, CorpusSource, load_sources


def _git(directory: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(directory), *args], check=True)


def _is_current(directory: Path, commit: str) -> bool:
    head = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return head.stdout.strip() == commit


def fetch(source: CorpusSource, raw_dir: Path) -> None:
    target = raw_dir / source.name
    if not target.exists():
        target.mkdir(parents=True)
        _git(target, "init", "--quiet")
        _git(target, "remote", "add", "origin", source.repository)
    if _is_current(target, source.commit):
        return
    _git(target, "sparse-checkout", "set", "--no-cone", *[f"/{path}/" for path in source.paths])
    _git(target, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", source.commit)
    _git(target, "checkout", "--quiet", "--force", source.commit)


def main() -> None:
    for source in load_sources(CORPUS_DIR):
        print(f"Fetching {source.name} at {source.commit[:8]}")
        fetch(source, RAW_DIR)


if __name__ == "__main__":
    main()
