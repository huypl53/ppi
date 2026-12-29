"""MkDocs hooks for mounting repository-root docs without duplicating them."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mkdocs.structure.files import File

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.livereload import LiveReloadServer
    from mkdocs.structure.files import Files
    from mkdocs.structure.pages import Page

REPO_ROOT = Path(__file__).resolve().parent.parent
ONLINE_DOCS_PREFIX = "https://github.com/huypl53/ppi/blob/master/docs/"
ONLINE_EXAMPLES_PREFIX = "https://github.com/huypl53/ppi/tree/master/examples/"

ROOT_PAGES: dict[str, Path] = {
    "index.md": REPO_ROOT / "README.md",
    "glossary.md": REPO_ROOT / "GLOSSARY.md",
}


def on_files(files: Files, *, config: MkDocsConfig) -> Files:
    """Mount README.md and GLOSSARY.md so each stays a single source of truth at repo root."""
    for doc_path, source in ROOT_PAGES.items():
        content = source.read_text(encoding="utf-8")
        if doc_path == "index.md":
            # Turn GitHub doc links used for PyPI into site-local links.
            content = content.replace(f"]({ONLINE_DOCS_PREFIX}", "](")
        files.append(File.generated(config, doc_path, content=content))
    return files


def on_page_markdown(
    markdown: str, *, page: Page, config: MkDocsConfig, files: Files
) -> str:
    """Rewrite repo-root relative links inside docs/ so they resolve in the built site."""
    return (
        markdown.replace("](../README.md", "](index.md")
        .replace("](../GLOSSARY.md", "](glossary.md")
        .replace("](../examples/", f"]({ONLINE_EXAMPLES_PREFIX}")
    )


def on_pre_page(page: Page, *, config: MkDocsConfig, files: Files) -> Page:
    """Point edit links of mounted root files at their real paths on GitHub."""
    source = ROOT_PAGES.get(page.file.src_uri)
    if source is not None and config.repo_url:
        repo = config.repo_url.rstrip("/")
        page.edit_url = f"{repo}/edit/master/{source.name}"
    return page


def on_serve(
    server: LiveReloadServer, *, config: MkDocsConfig, builder: object
) -> LiveReloadServer:
    """Reload local previews when mounted root files change."""
    for source in ROOT_PAGES.values():
        server.watch(str(source))
    return server
