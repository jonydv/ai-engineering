import ast
import io
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

from oncall.core.constants import ENCODING

PYTHON_SUFFIX = ".py"
HASH_COMMENT_SUFFIXES = frozenset({".yml", ".yaml", ".toml"})
HASH_COMMENT_NAMES = frozenset({"Dockerfile", ".gitignore", ".dockerignore", ".env.example"})
GIT_LIST_COMMAND = ("git", "ls-files", "--cached", "--others", "--exclude-standard")
COMMENT_PREFIX = "#"
DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _python_violations(source: str) -> Iterator[tuple[int, str]]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], "comment"
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, DOCSTRING_OWNERS) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            yield first.lineno, "docstring"


def _line_violations(source: str) -> Iterator[tuple[int, str]]:
    for number, line in enumerate(source.splitlines(), start=1):
        if line.lstrip().startswith(COMMENT_PREFIX):
            yield number, "comment"


def find_violations(path: Path) -> list[tuple[int, str]]:
    if path.suffix == PYTHON_SUFFIX:
        return list(_python_violations(path.read_text(encoding=ENCODING)))
    if path.suffix in HASH_COMMENT_SUFFIXES or path.name in HASH_COMMENT_NAMES:
        return list(_line_violations(path.read_text(encoding=ENCODING)))
    return []


def main() -> None:
    listed = subprocess.run(GIT_LIST_COMMAND, capture_output=True, text=True, check=True)
    paths = [Path(line) for line in listed.stdout.splitlines()]
    failures = [
        f"{path}:{number}: {kind}"
        for path in paths
        if path.is_file()
        for number, kind in find_violations(path)
    ]
    if failures:
        print("\n".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
