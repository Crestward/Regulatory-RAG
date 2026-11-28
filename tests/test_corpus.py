"""Tests for BYO-corpus loading and the generic folder importer."""

from __future__ import annotations

from regrag.corpus import load_documents
from regrag.sources.documents import import_folder


def test_loads_plain_text_folder_recursively(tmp_path):
    (tmp_path / "refunds.md").write_text(
        "# Refund Policy\n\nRefunds within 30 days.\n", encoding="utf-8"
    )
    sub = tmp_path / "guides"
    sub.mkdir()
    (sub / "support.txt").write_text("Support is 9-5 Mon-Fri.\n", encoding="utf-8")

    docs = {d.section_id: d for d in load_documents(tmp_path)}
    assert set(docs) == {"refunds", "guides/support"}
    assert docs["refunds"].title == "Refund Policy"   # from first heading
    assert docs["guides/support"].title == "support"  # falls back to filename
    assert all(d.status == "in_force" for d in docs.values())


def test_fenced_markdown_still_parses(tmp_path):
    (tmp_path / "rule.md").write_text(
        "---\nsection_id: R 1\ntitle: A Rule\nstatus: superseded\nsuperseded_by: R 2\n---\n\nBody.\n",
        encoding="utf-8",
    )
    doc = load_documents(tmp_path)[0]
    assert doc.section_id == "R 1" and doc.status == "superseded"
    assert doc.superseded_by == "R 2" and not doc.is_current


def test_readme_is_skipped(tmp_path):
    (tmp_path / "README.md").write_text("Just notes.\n", encoding="utf-8")
    (tmp_path / "doc.txt").write_text("Real content.\n", encoding="utf-8")
    ids = [d.section_id for d in load_documents(tmp_path)]
    assert ids == ["doc"]


def test_empty_corpus_raises(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_import_folder_writes_fenced_markdown(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("Hello world.\n", encoding="utf-8")
    out = tmp_path / "out"

    results = import_folder(src, out, include_pdf=False)
    assert len(results) == 1
    # Round-trips through the loader as a proper document.
    docs = load_documents(out)
    assert docs[0].section_id == "a"
    assert "Hello world." in docs[0].text
