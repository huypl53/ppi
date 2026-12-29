"""MkDocs hooks for including repository-root documents without duplicating them."""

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
GLOSSARY_SRC = REPO_ROOT / "GLOSSARY.md"
GLOSSARY_DOC_PATH = "glossary.md"


def on_files(files: Files, *, config: MkDocsConfig) -> Files:
    """Mount root GLOSSARY.md as glossary.md so the single source of truth stays at repo root."""
    content = GLOSSARY_SRC.read_text(encoding="utf-8")
    files.append(File.generated(config, GLOSSARY_DOC_PATH, content=content))
    return files


def on_pre_page(page: Page, *, config: MkDocsConfig, files: Files) -> Page:
    """Point the edit link of the generated glossary page at root GLOSSARY.md."""
    if page.file.src_uri == GLOSSARY_DOC_PATH and config.repo_url:
        repo = config.repo_url.rstrip("/")
        page.edit_url = f"{repo}/edit/master/GLOSSARY.md"
    return page


def on_serve(
    server: LiveReloadServer, *, config: MkDocsConfig, builder: object
) -> LiveReloadServer:
    """Reload local previews when root GLOSSARY.md changes."""
    server.watch(str(GLOSSARY_SRC))
    return server
