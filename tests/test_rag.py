"""Unit tests for Phase 5 strict openFDA recall matching, vector formatting, and citations."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

from cva.rag.embeddings import format_vector_literal
from cva.rag.openfda import fetch_openfda_recalls, match_recall_to_product
from cva.rag.retriever import EvidenceBundle, RecallEvidence, ReviewEvidence


def test_match_recall_exact_upc_matches() -> None:
    recall = {
        "recall_number": "F-1234-2023",
        "recalling_firm": "Example Snack Corp",
        "product_description": "Granola Bites 10oz pouches",
        "code_info": "UPC 0-12345-67890-5 LOT 99A",
        "recall_initiation_date": "20230210",
    }
    m = match_recall_to_product(
        product_title="Granola Bites Original",
        product_brand="Example Snack",
        product_upc="012345678905",
        recall=recall,
    )
    assert m.match_level == "exact_upc"
    assert m.applies_to_product is True


def test_match_recall_same_brand_different_product_is_contextual_only() -> None:
    # Real-world safety test: same manufacturer (Conagra) recalls frozen lasagna,
    # NOT Slim Jim meat sticks! We must NEVER claim that recall applies to Slim Jim.
    recall = {
        "recall_number": "F-9999-2023",
        "recalling_firm": "Conagra Brands Inc",
        "product_description": "Frozen Spinach Lasagna Family Tray 32 oz",
        "code_info": "Lot ABC123",
        "recall_initiation_date": "20230401",
    }
    m = match_recall_to_product(
        product_title="Slim Jim Original 'N Cheese, Original Flavor, 0.9 oz 10 ct",
        product_brand="Conagra",
        product_upc="026200123456",
        recall=recall,
    )
    assert m.match_level == "contextual_only"
    assert m.applies_to_product is False


def test_match_recall_ignores_certification_boilerplate_tokens() -> None:
    # Real bug caught against live openFDA: Nutiva Coconut Oil vs Nutiva Protein Shake
    # shared ['gmo', 'non', 'usda', 'vegan'] — must be contextual_only, NOT a recall match!
    recall = {
        "recall_number": "F-1984-2017",
        "recalling_firm": "Nutiva",
        "product_description": (
            "Nutiva Nuture Vitality Organic Plant Protein Superfood 30 Shake - Chocolate; "
            "Non-GMO, USDA Organic, Vegan, Gluten-Free"
        ),
        "code_info": "Product # PBP101",
        "recall_initiation_date": "20170317",
    }
    m = match_recall_to_product(
        product_title="Nutiva Organic Steam-Refined Coconut Oil, 54 Fl Oz, USDA Organic, Non-GMO, Vegan",
        product_brand="Nutiva",
        product_upc="692752101052",
        recall=recall,
    )
    assert m.match_level == "contextual_only"
    assert m.applies_to_product is False


def test_match_recall_strong_brand_and_distinctive_title_tokens() -> None:
    recall = {
        "recall_number": "F-5555-2022",
        "recalling_firm": "Haribo of America, Inc.",
        "product_description": "Haribo Gummi Candy Strawberries 5 lb Bulk Bags",
        "code_info": "Various lots",
        "recall_initiation_date": "20220615",
    }
    m = match_recall_to_product(
        product_title="Haribo Gummi Candy, Strawberries, 5-Pound Bag",
        product_brand="Haribo",
        product_upc=None,
        recall=recall,
    )
    assert m.match_level == "strong_brand_product"
    assert m.applies_to_product is True


def test_match_recall_blocks_future_recall_during_historical_replay() -> None:
    recall = {
        "recall_number": "F-2024-0001",
        "recalling_firm": "Haribo",
        "product_description": "Haribo Gummi Candy Strawberries 5 lb",
        "code_info": "012345678905",
        "recall_initiation_date": "20240115",
    }
    m = match_recall_to_product(
        product_title="Haribo Gummi Candy, Strawberries, 5-Pound Bag",
        product_brand="Haribo",
        product_upc="012345678905",
        recall=recall,
        as_of_date=date(2023, 8, 1),
    )
    assert m.match_level == "contextual_only"
    assert m.applies_to_product is False
    assert "after_as_of" in m.match_reason


def test_fetch_openfda_recalls_returns_empty_on_404() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    with patch("cva.rag.openfda.requests.get", return_value=mock_resp):
        assert fetch_openfda_recalls("NonExistentBrandXYZ") == []


def test_vector_literal_and_evidence_bundle_source_ids() -> None:
    lit = format_vector_literal([0.1, -0.25, 1.0])
    assert lit == "[0.1000000,-0.2500000,1.0000000]"

    bundle = EvidenceBundle(
        parent_asin="P1",
        query="stale",
        reviews=[
            ReviewEvidence(
                source_id="REV:10",
                review_id=10,
                parent_asin="P1",
                review_month=date(2023, 8, 1),
                rating=1.0,
                title="Stale",
                text="Stale box",
                similarity=0.89,
            )
        ],
        contextual_recalls=[
            RecallEvidence(
                source_id="FDA:F-1",
                recall_number="F-1",
                match_level="contextual_only",
                applies_to_product=False,
                match_reason="Different product",
            )
        ],
    )
    assert bundle.valid_source_ids == {"REV:10", "FDA:F-1"}


def test_fetch_openfda_recalls_retries_on_429_and_succeeds() -> None:
    resp_429 = MagicMock(status_code=429, ok=False)
    resp_ok = MagicMock(status_code=200, ok=True)
    resp_ok.json.return_value = {"results": [{"recall_number": "F-1"}]}
    with (
        patch("cva.rag.openfda.requests.get", side_effect=[resp_429, resp_ok]) as mock_get,
        patch("cva.rag.openfda.time.sleep"),
    ):
        out = fetch_openfda_recalls("Twinings")
    assert len(out) == 1
    assert mock_get.call_count == 2


def test_match_recall_ignores_ingredient_processing_words_like_dried() -> None:
    # Real false positive caught during 30-product sync: Navitas Goji Berries vs Goji Bar
    # matched on ['dried', 'goji'] because 'dried' appeared in the bar's ingredient list.
    recall = {
        "recall_number": "F-1687-2016",
        "recalling_firm": "Navitas Naturals",
        "product_description": (
            "Navitas Naturals Superfood Goji bar: Tangy berry, Acai, Nut Bar. "
            "Ingredients: Organic roasted cashew, almond, dried goji berry."
        ),
        "code_info": "Lot 123",
        "recall_initiation_date": "20160602",
    }
    m = match_recall_to_product(
        product_title="Navitas Organics Goji Berries, 4 oz. Bag, 4 Servings - Organic, Sun-Dried",
        product_brand="Navitas Naturals",
        product_upc="858847000109",
        recall=recall,
    )
    assert m.match_level == "contextual_only"
    assert m.applies_to_product is False


def _upc_match(code_info: str) -> str:
    return match_recall_to_product(
        product_title="Slim Jim",
        product_brand="Conagra",
        product_upc="012345678905",
        recall={"recall_number": "F-1", "code_info": code_info},
    ).match_level


def test_upc_match_never_joins_unrelated_numbers() -> None:
    # The digits run together as ...012345678905, but no such UPC is printed here
    assert _upc_match("Lot 99012345, best by 678905") == "contextual_only"
    assert _upc_match("Case 7012345678905123") == "contextual_only"


def test_upc_match_accepts_common_formats() -> None:
    for text in ("UPC 0 12345 67890 5", "UPC: 12345678905;", "GTIN 00012345678905", "2 0-12345-67890-5"):
        assert _upc_match(text) == "exact_upc", text


def test_fetch_openfda_recalls_reads_every_page() -> None:
    pages = []
    for size in (2, 1):
        resp = MagicMock(status_code=200, ok=True)
        resp.json.return_value = {"results": [{"recall_number": "F"}] * size}
        pages.append(resp)
    with patch("cva.rag.openfda.requests.get", side_effect=pages) as mock_get:
        assert len(fetch_openfda_recalls("Conagra", page_size=2)) == 3
    assert mock_get.call_args_list[1].kwargs["params"]["skip"] == "2"
