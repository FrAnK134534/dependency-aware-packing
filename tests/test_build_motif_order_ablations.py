from __future__ import annotations

import importlib.util
from pathlib import Path

from dapacking.data.documents import Document


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "packing_strategies"
    / "scripts"
    / "build_motif_order_ablations.py"
)
SPEC = importlib.util.spec_from_file_location("build_motif_order_ablations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_default_only_reorders_dependency_motif_windows() -> None:
    docids = ["a", "b", "c"]
    assert MODULE._reorder_docids(
        docids,
        role="",
        mode="reverse",
        seed=42,
    ) == docids
    assert MODULE._reorder_docids(
        docids,
        role="dependency_motif",
        mode="reverse",
        seed=42,
    ) == ["c", "b", "a"]


def test_reorder_all_windows_supports_high_precision_controls() -> None:
    docids = ["a", "b", "c"]
    assert MODULE._reorder_docids(
        docids,
        role="",
        mode="reverse",
        seed=42,
        reorder_all_windows=True,
    ) == ["c", "b", "a"]
    random_order = MODULE._reorder_docids(
        docids,
        role="",
        mode="random",
        seed=42,
        reorder_all_windows=True,
    )
    assert sorted(random_order) == sorted(docids)
    assert random_order != docids


def test_method_names_can_match_registered_high_precision_methods() -> None:
    names = MODULE._resolve_method_names(
        ["correct", "random", "reverse"],
        prefix="dependency_aware_high_precision_same_docs",
        overrides=[
            "correct=dependency_aware_high_precision_hard_only",
            "random=dependency_aware_high_precision_same_docs_random_order",
            "reverse=dependency_aware_high_precision_same_docs_reverse_order",
        ],
    )
    assert names == {
        "correct": "dependency_aware_high_precision_hard_only",
        "random": "dependency_aware_high_precision_same_docs_random_order",
        "reverse": "dependency_aware_high_precision_same_docs_reverse_order",
    }


def test_all_orders_share_the_same_fitted_document_content(monkeypatch) -> None:
    monkeypatch.setattr(MODULE, "count_tokens", len)
    monkeypatch.setattr(
        MODULE,
        "truncate_to_tokens",
        lambda text, limit: (text[:limit], max(len(text) - limit, 0)),
    )
    documents = {
        "a": Document("a", "a" * 40, {"path": "a.py"}),
        "b": Document("b", "b" * 40, {"path": "b.py"}),
    }
    orders = {
        "correct": ["a", "b"],
        "reverse": ["b", "a"],
    }

    fitted, truncated = MODULE._fit_shared_content_for_all_orders(
        orders,
        documents,
        max_tokens=140,
    )

    assert truncated > 0
    assert set(fitted) == {"a", "b"}
    for order in orders.values():
        serialized = "\n\n".join(
            MODULE.format_document_for_window(fitted[docid]) for docid in order
        )
        assert len(serialized) <= 140
