import asyncio
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.retrieval.filters import (
    extract_filters_from_query,
    normalize_form_types,
    resolve_company_alias,
    summarize_coverage_gap,
)
from app.retrieval.search import HybridRetriever, fetch_published_coverage, rrf_fuse


def test_alias_and_ticker_resolution() -> None:
    assert resolve_company_alias("AAPL") == "Apple"
    assert resolve_company_alias("msft") == "Microsoft"
    assert resolve_company_alias("ACTIVSIONBLIZZARD") == "Activision Blizzard"
    assert resolve_company_alias("atvi") == "Activision Blizzard"
    assert resolve_company_alias("ko") == "Coca-Cola"
    assert resolve_company_alias("NVDA") == "NVIDIA"
    assert resolve_company_alias("Microsoft Corporation") == "Microsoft"
    assert resolve_company_alias("The Coca-Cola Company") == "Coca-Cola"
    assert resolve_company_alias("Walmart Inc.") == "Walmart"
    assert resolve_company_alias("Advanced Micro Devices") == "AMD"
    assert resolve_company_alias("Apple Inc. (AAPL)") == "Apple"
    assert normalize_form_types(["10k", "10-q", "none", "all"]) == ("10-K", "10-Q")


def test_extract_filters_handles_multi_year_multi_company_and_excluded_forms() -> None:
    q1 = (
        "Across Apple's 2021–2025 10-Ks, how did the revenue mix between iPhone, "
        "Services, Mac, iPad, and Wearables change?"
    )
    f1 = extract_filters_from_query(q1)
    assert f1.companies == ("Apple",)
    assert f1.fiscal_years == (2021, 2022, 2023, 2024, 2025)
    assert f1.form_types == ("10-K",)

    f2 = extract_filters_from_query("Compare Apple and NVIDIA supplier risks in 2022")
    assert f2.companies == ("Apple", "NVIDIA")
    assert f2.fiscal_years == (2022,)

    f3 = extract_filters_from_query("Show Costco 8-K filings from 2023")
    assert f3.companies == ("Costco",)
    assert f3.form_types == ("8-K",)


def test_coverage_gap_flags_missing_year_company_and_excluded_forms() -> None:
    available = {("Apple", 2022, "10-K"), ("Apple", 2023, "10-Q"), ("Microsoft", 2022, "10-K")}

    apple_2025 = extract_filters_from_query("Apple 2022 to 2025 10-K revenue")
    gaps = summarize_coverage_gap(apple_2025, available)
    assert ("Apple", 2025) in gaps.missing_periods
    assert ("Apple", 2022) not in gaps.missing_periods
    assert any("FY2025" in w for w in gaps.warnings)

    nvda_gap = summarize_coverage_gap(extract_filters_from_query("NVIDIA 2022 10-K"), available)
    assert nvda_gap.missing_companies == ("NVIDIA",)

    eight_k_gap = summarize_coverage_gap(extract_filters_from_query("Apple 8-K 2023"), available)
    assert eight_k_gap.excluded_forms == ("8-K",)
    assert any("outside pilot coverage" in w for w in eight_k_gap.warnings)


def test_rrf_fuse_boosts_hybrid_overlap() -> None:
    p_both, p_sem, p_lex = uuid4(), uuid4(), uuid4()
    doc_id = uuid4()

    def row(pid, idx):
        return {
            "passage_id": pid,
            "document_id": doc_id,
            "document_version": "a" * 64,
            "company": "Apple",
            "ticker": "AAPL",
            "form_type": "10-K",
            "fiscal_year": 2022,
            "fiscal_period": "FY",
            "pdf_page": 24,
            "printed_page_label": "21",
            "section": "Products and Services Performance",
            "passage_index": idx,
            "content": f"passage {idx}",
        }

    fused = rrf_fuse(
        [row(p_sem, 1), row(p_both, 2)],
        [row(p_lex, 3), row(p_both, 2)],
        rrf_k=60,
        top_k=3,
    )
    assert fused[0].passage_id == p_both
    assert fused[0].semantic_rank == 2
    assert fused[0].lexical_rank == 2
    assert fused[0].rrf_score == pytest.approx(2 / 62)


def test_hybrid_retriever_short_circuits_excluded_forms_and_absent_companies() -> None:
    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class FakeDB:
        async def execute(self, stmt):
            from types import SimpleNamespace

            return FakeResult([SimpleNamespace(company="Apple", fiscal_year=2022, form_type="10-K")])

    class FailIfCalledEmbedder:
        async def embed_texts(self, *args, **kwargs):
            raise AssertionError("Embedder should not be called when coverage is empty")

    retriever = HybridRetriever(embedder=FailIfCalledEmbedder())

    res_8k = asyncio.run(retriever.retrieve(FakeDB(), "Show Apple 8-K from 2022"))
    assert res_8k.hits == ()
    assert res_8k.gaps.excluded_forms == ("8-K",)

    res_nvda = asyncio.run(retriever.retrieve(FakeDB(), "NVIDIA 2022 10-K"))
    assert res_nvda.hits == ()
    assert res_nvda.gaps.missing_companies == ("NVIDIA",)

    res_missing_year = asyncio.run(retriever.retrieve(FakeDB(), "Apple 2025 10-K revenue"))
    assert res_missing_year.hits == ()
    assert ("Apple", 2025) in res_missing_year.gaps.missing_periods

    res_wrong_form = asyncio.run(retriever.retrieve(FakeDB(), "Apple 2022 10-Q revenue"))
    assert res_wrong_form.hits == ()


def test_fetch_published_coverage_and_empty_db_short_circuit() -> None:
    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class EmptyDB:
        async def execute(self, stmt):
            return FakeResult([])

    class FailIfCalledEmbedder:
        async def embed_texts(self, *args, **kwargs):
            raise AssertionError("Embedder should not be called on empty DB")

    empty_res = asyncio.run(HybridRetriever(embedder=FailIfCalledEmbedder()).retrieve(EmptyDB(), "AI risks"))
    assert empty_res.hits == ()

    unavail = asyncio.run(fetch_published_coverage(object()))
    assert unavail.available is False

    empty_cov = asyncio.run(fetch_published_coverage(EmptyDB()))
    assert empty_cov.available is True
    assert empty_cov.total_filings == 0

    class PopulatedDB:
        async def execute(self, stmt):
            return FakeResult(
                [
                    SimpleNamespace(
                        company="Apple",
                        ticker="AAPL",
                        fiscal_year=2022,
                        form_type="10-K",
                        fiscal_period="FY",
                    ),
                    SimpleNamespace(
                        company="Apple",
                        ticker="AAPL",
                        fiscal_year=2023,
                        form_type="10-Q",
                        fiscal_period="Q3",
                    ),
                ]
            )

    pop = asyncio.run(fetch_published_coverage(PopulatedDB()))
    assert pop.available is True
    assert pop.total_filings == 2
    assert pop.companies[0].years == [2022, 2023]
    assert pop.companies[0].forms == ["10-K", "10-Q"]
    assert pop.companies[0].filings == ["2022 10-K", "2023 Q3 10-Q"]


def test_live_apple_retrieval_and_gap_reporting() -> None:
    url = os.getenv("BRAVO_TEST_DATABASE_URL")
    if not url or not os.getenv("BRAVO_LIVE_EMBED_TEST"):
        pytest.skip("Set BRAVO_TEST_DATABASE_URL and BRAVO_LIVE_EMBED_TEST=1 for live retrieval test")

    async def check() -> None:
        db = create_async_engine(url)
        sessions = async_sessionmaker(db, expire_on_commit=False)
        try:
            async with sessions() as session:
                result = await HybridRetriever().retrieve(
                    session,
                    "Across Apple's 2021-2025 10-Ks, how did the revenue mix between "
                    "iPhone, Services, Mac, iPad, and Wearables change?",
                    top_k=6,
                )
            assert ("Apple", 2025) in result.gaps.missing_periods
            assert result.hits
            assert any(
                h.company == "Apple"
                and h.fiscal_year == 2022
                and h.pdf_page == 24
                and "205,489" in h.content
                for h in result.hits
            )
        finally:
            await db.dispose()

    asyncio.run(check())


def test_retrieve_many_batches_embeddings_balances_hits_and_merges_gaps(monkeypatch) -> None:
    from app.retrieval.filters import RetrievalFilters

    class FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class FakeDB:
        async def execute(self, stmt):
            return FakeResult(
                [
                    SimpleNamespace(company="Apple", fiscal_year=2022, form_type="10-K"),
                    SimpleNamespace(company="Microsoft", fiscal_year=2022, form_type="10-K"),
                ]
            )

    embedder = SimpleNamespace(embed_texts=None)
    embed_calls: list[list[str]] = []

    async def fake_embed_texts(texts, **_kwargs):
        embed_calls.append(list(texts))
        return [[0.1, 0.2] for _ in texts]

    embedder.embed_texts = fake_embed_texts
    retriever = HybridRetriever(embedder=embedder)

    def make_hit(company: str, rrf: float):
        return SimpleNamespace(
            passage_id=uuid4(),
            company=company,
            rrf_score=rrf,
        )

    from app.retrieval.search import RetrievedPassage

    apple_hits = [
        RetrievedPassage(
            passage_id=uuid4(),
            document_id=uuid4(),
            document_version="a" * 64,
            company="Apple",
            ticker="AAPL",
            form_type="10-K",
            fiscal_year=2022,
            fiscal_period="FY",
            pdf_page=10 + i,
            printed_page_label=None,
            section="Risk Factors",
            passage_index=i,
            content=f"Apple hit {i}",
            rrf_score=0.5 - i * 0.01,
        )
        for i in range(3)
    ]
    msft_hits = [
        RetrievedPassage(
            passage_id=uuid4(),
            document_id=uuid4(),
            document_version="b" * 64,
            company="Microsoft",
            ticker="MSFT",
            form_type="10-K",
            fiscal_year=2022,
            fiscal_period="FY",
            pdf_page=20 + i,
            printed_page_label=None,
            section="MD&A",
            passage_index=i,
            content=f"MSFT hit {i}",
            rrf_score=0.2 - i * 0.01,
        )
        for i in range(3)
    ]

    async def fake_search_with_vector(db, active, *_args, **_kwargs):
        return apple_hits if "Apple" in active.companies else msft_hits

    monkeypatch.setattr(retriever, "_search_with_vector", fake_search_with_vector)

    res = asyncio.run(
        retriever.retrieve_many(
            FakeDB(),
            [
                RetrievalFilters(query="Apple risks", companies=("Apple",), fiscal_years=(2022,)),
                RetrievalFilters(query="Microsoft cloud", companies=("Microsoft",), fiscal_years=(2022,)),
                RetrievalFilters(query="NVIDIA risks", companies=("NVIDIA",), fiscal_years=(2022,)),
            ],
            top_k=4,
            expand_neighbors=False,
        )
    )
    assert embed_calls == [["Apple risks", "Microsoft cloud"]]
    assert [h.company for h in res.hits] == ["Apple", "Microsoft", "Apple", "Microsoft"]
    assert res.gaps.missing_companies == ("NVIDIA",)

    no_match = asyncio.run(
        retriever.retrieve_many(
            FakeDB(),
            [
                RetrievalFilters(query="NVIDIA 2022", companies=("NVIDIA",), fiscal_years=(2022,)),
                RetrievalFilters(query="Tesla 2022", companies=("Tesla",), fiscal_years=(2022,)),
            ],
            expand_neighbors=False,
        )
    )
    assert no_match.hits == ()
    assert len(embed_calls) == 1
    assert no_match.gaps.missing_companies == ("NVIDIA", "Tesla")


def test_fiscal_year_range_and_four_issuer_slice_balance():
    query = "Compare Apple, Costco, Microsoft and Walmart FY2021–FY2023"
    filters = extract_filters_from_query(query)
    assert filters.fiscal_years == (2021, 2022, 2023)
    pairs = {(company, year, "10-K") for company in filters.companies for year in filters.fiscal_years}

    class FakeDB:
        calls = 0

        async def execute(self, stmt):
            self.calls += 1
            rows = [
                {"bucket": i, "lexical": False, "passage_id": uuid4(), "document_id": uuid4(),
                     "document_version": "a" * 64, "company": c, "ticker": "ABC", "form_type": "10-K",
                     "fiscal_year": y, "fiscal_period": "FY", "pdf_page": 1, "printed_page_label": None,
                     "section": None, "passage_index": rank, "content": "example"}
                for i, (c, y, _) in enumerate(sorted(pairs)) for rank in range(2)
            ]
            return SimpleNamespace(mappings=lambda: rows)

    from unittest.mock import AsyncMock

    db = FakeDB()
    embedder = SimpleNamespace(embed_texts=AsyncMock(return_value=[[0.1] * 768]))
    res = asyncio.run(HybridRetriever(embedder).retrieve_many(
        db, [filters], available_pairs=pairs, expand_neighbors=False,
    ))
    assert {(h.company, h.fiscal_year, h.form_type) for h in res.hits} == pairs
    assert db.calls == 1
