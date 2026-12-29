from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from oncall.core.constants import ENCODING
from oncall.core.schemas import Document

CORPUS_DIR = Path("data/corpus")
RAW_DIR = CORPUS_DIR / "raw"
SOURCES_FILE = "sources.json"
MARKDOWN_GLOB = "*.md"
SECTION_INDEX_NAME = "_index.md"
MIN_DOCUMENT_CHARS = 200

_FRONT_MATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_TITLE_RE = re.compile(r"^title:\s*[\"']?(.+?)[\"']?\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SHORTCODE_RE = re.compile(r"\{\{[<%]\s*/?\s*([\w-]+)(.*?)/?\s*[%>]\}\}", re.DOTALL)
_SHORTCODE_TEXT_RE = re.compile(r"\btext=\"([^\"]+)\"")
_SHORTCODE_TERM_RE = re.compile(r"\bterm_id=\"([^\"]+)\"")
_SHORTCODE_ARGUMENT_RE = re.compile(r"\"([^\"]+)\"")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
HEADING_SHORTCODE = "heading"


class CorpusSource(BaseModel):
    name: str
    repository: str
    commit: str
    license: str
    root: str
    paths: list[str]
    web_url: str


def load_sources(corpus_dir: Path) -> list[CorpusSource]:
    raw = json.loads((corpus_dir / SOURCES_FILE).read_text(encoding=ENCODING))
    return [CorpusSource.model_validate(item) for item in raw]


def _expand_shortcode(match: re.Match[str]) -> str:
    name, arguments = match.group(1), match.group(2)
    text = _SHORTCODE_TEXT_RE.search(arguments) or _SHORTCODE_TERM_RE.search(arguments)
    if text:
        return text.group(1)
    argument = _SHORTCODE_ARGUMENT_RE.search(arguments)
    if name == HEADING_SHORTCODE and argument:
        return argument.group(1)
    return ""


def clean_markdown(raw: str) -> tuple[str, str]:
    text = raw.replace("\r\n", "\n")
    title = ""
    front_matter = _FRONT_MATTER_RE.match(text)
    if front_matter:
        found = _TITLE_RE.search(front_matter.group(1))
        title = found.group(1) if found else ""
        text = text[front_matter.end() :]
    text = _HTML_COMMENT_RE.sub("", text)
    text = _SHORTCODE_RE.sub(_expand_shortcode, text)
    text = _LINK_RE.sub(r"\1", text)
    text = _BLANK_LINES_RE.sub("\n\n", text).strip()
    if not title:
        heading = _HEADING_RE.search(text)
        title = heading.group(1).strip() if heading else ""
    return title, text


def load_source(source: CorpusSource, raw_dir: Path) -> list[Document]:
    root = raw_dir / source.name / source.root
    documents: list[Document] = []
    for path in sorted(root.rglob(MARKDOWN_GLOB)):
        if path.name == SECTION_INDEX_NAME:
            continue
        title, content = clean_markdown(path.read_text(encoding=ENCODING))
        if len(content) < MIN_DOCUMENT_CHARS:
            continue
        relative = path.relative_to(root)
        slug = relative.with_suffix("").as_posix()
        documents.append(
            Document(
                id=f"{source.name}/{slug}",
                title=title or relative.stem,
                content=content,
                source=f"{source.web_url}/{relative.as_posix()}",
                metadata={"license": source.license},
            )
        )
    return documents


def load_corpus(corpus_dir: Path = CORPUS_DIR, raw_dir: Path = RAW_DIR) -> list[Document]:
    documents = [
        document for source in load_sources(corpus_dir) for document in load_source(source, raw_dir)
    ]
    if not documents:
        raise FileNotFoundError(
            f"No documents found under {raw_dir}. Run scripts/fetch_corpus.py first."
        )
    return documents
