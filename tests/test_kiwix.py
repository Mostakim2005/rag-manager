"""Tests for on-demand Kiwix .zim archive lookup and CLI/MCP helpers."""

from __future__ import annotations

import gc
from pathlib import Path

from libzim.writer import Creator, Hint, Item, StringProvider

from rag_manager.kiwix import list_local_zims, read_zim_article, search_zims


class _TestZimItem(Item):  # type: ignore[misc]
    def __init__(self, path: str, title: str, html: str) -> None:
        super().__init__()
        self._path = path
        self._title = title
        self._html = html

    def get_path(self) -> str:
        return self._path

    def get_title(self) -> str:
        return self._title

    def get_mimetype(self) -> str:
        return "text/html"

    def get_contentprovider(self) -> StringProvider:
        return StringProvider(self._html)

    def get_hints(self) -> dict[Hint, int]:
        return {Hint.FRONT_ARTICLE: 1}


def _build_sample_zim(path: Path) -> None:
    with Creator(path).config_indexing(True, "en") as creator:
        creator.add_item(
            _TestZimItem(
                "A/Ohms_Law",
                "Ohm's Law",
                "<html><body><h1>Ohm's Law</h1>"
                "<p>Voltage equals current times resistance.</p></body></html>",
            )
        )
        creator.add_item(
            _TestZimItem(
                "A/Kirchhoff",
                "Kirchhoff's Circuit Laws",
                "<html><body><h1>Kirchhoff</h1>"
                "<p>Current conservation at a node.</p></body></html>",
            )
        )


def test_kiwix_list_search_and_read(tmp_path: Path) -> None:
    zim_path = tmp_path / "stem_sample.zim"
    _build_sample_zim(zim_path)
    gc.collect()

    archives = list_local_zims(kiwix_dir=tmp_path)
    assert len(archives) == 1
    assert archives[0]["name"] == "stem_sample.zim"

    res = search_zims("Ohm", kiwix_dir=tmp_path, limit=5)
    assert res["archives_searched"] == 1
    assert res["count"] >= 1
    assert res["hits"][0]["title"] == "Ohm's Law"
    assert "Voltage equals current" in res["hits"][0]["snippet"]

    article = read_zim_article("stem_sample.zim", "A/Kirchhoff", kiwix_dir=tmp_path)
    assert article["title"] == "Kirchhoff's Circuit Laws"
    assert "Current conservation at a node." in article["text"]
