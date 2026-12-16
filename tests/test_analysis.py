from decimal import Decimal

import pytest

from app.analysis import (
    AnalysisGap,
    AnalysisPlan,
    Figure,
    annual_fact,
    calculate,
    product_sales,
)


def test_annual_fact_uses_correct_column_and_ignores_future_disclosures():
    def row(start, end, value):
        return {
            "form": "10-K",
            "fp": "FY",
            "fy": 2022,
            "filed": "2023-02-01",
            "accn": "0000000001-23-000001",
            "start": start,
            "end": end,
            "val": value,
        }

    rows = [
        row("2021-01-01", "2021-12-31", 100_000_000),
        row("2022-01-01", "2022-12-31", 120_000_000),
        row("2022-10-01", "2022-12-31", 30_000_000),
    ]
    facts = {
        "cik": 1,
        "entityName": "Example",
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": rows}},
                "Other": {"units": {"USD": [row("2023-01-01", "2023-03-31", 10)]}},
            }
        },
    }
    assert annual_fact(facts, "revenue", 2022)[0] == 120
    assert annual_fact(facts, "revenue", 2021, 2022)[0] == 100
    with pytest.raises(AnalysisGap):
        annual_fact(facts, "revenue", 2021)
    rows.append(row("2022-01-01", "2022-12-31", 5))
    with pytest.raises(AnalysisGap):
        annual_fact(facts, "revenue", 2022)


def test_sales_row_uses_year_header_and_explicit_scale():
    row = "| iPhone (1) | $ 205,489 | 7 % | $ 191,973 |"
    table = (
        "Net sales (in millions):\n|  | 2022 | Change | 2021 |\n| --- | --- | --- | --- |\n"
        + row
    )
    assert product_sales(table, "iPhone", 2021) == (Decimal(191973), row)
    assert product_sales(table, "Mac", 2021) is None
    assert product_sales(table.replace("in millions", ""), "iPhone", 2021) is None


def test_comparison_direction_uses_first_company_as_baseline():
    figures = [
        Figure("AAPL", 2022, Decimal(394328), "[SEC 1]"),
        Figure("MSFT", 2022, Decimal(198270), "[SEC 2]"),
    ]
    answer = calculate(figures, "compare")
    assert "MSFT FY2022 was $196,058 million lower than AAPL FY2022" in answer
    assert "-49.72%" in answer
    assert "higher than MSFT" in calculate(figures[::-1], "compare")


def test_projection_and_compound_rate():
    figures = [
        Figure("ABC", y, Decimal(v), "[1]") for y, v in enumerate([100, 110, 121], 2020)
    ]
    assert "10.00%" in calculate(figures, "cagr")
    assert "FY2023 projection: $133.10" in calculate(figures, "compound")
    assert "FY2023 projection: $131.50" in calculate(figures, "linear")
    figures[0] = Figure("ABC", 2020, Decimal(0), "[1]")
    assert "omitted" in calculate(figures, "compare")
    with pytest.raises(AnalysisGap):
        calculate(figures, "compound")


def test_annual_plan_normalizes_shared_year_and_rejects_forecast_gaps():
    plan = AnalysisPlan(
        metric="revenue",
        operation="compare",
        tickers=["AAPL", "MSFT"],
        years=[2022, 2022],
    )
    assert plan.years == [2022]
    with pytest.raises(AnalysisGap):
        AnalysisPlan(
            metric="revenue",
            operation="forecast",
            tickers=["AAPL"],
            years=[2020, 2021, 2023],
        )


def test_plan_resolves_company_names_method_aliases_and_multi_compare():
    plan = AnalysisPlan(
        metric="revenue",
        operation="compare",
        tickers=["Apple", "Microsoft", "Tesla Inc."],
        years=[2022],
    )
    assert plan.tickers == ["AAPL", "MSFT", "TSLA"]

    forecast = AnalysisPlan(
        metric="revenue",
        operation="forecast",
        tickers=["Costco"],
        years=[2021, 2022, 2023],
        method="cagr",
    )
    assert forecast.tickers == ["COST"]
    assert forecast.method == "compound"

    multi = calculate(
        [
            Figure("AAPL", 2022, Decimal(100), "[SEC 1]"),
            Figure("MSFT", 2022, Decimal(200), "[SEC 2]"),
            Figure("TSLA", 2022, Decimal(80), "[SEC 3]"),
        ],
        "compare",
    )
    assert "MSFT FY2022 was $100 million higher than AAPL FY2022" in multi
    assert "TSLA FY2022 was $20 million lower than AAPL FY2022" in multi


def test_full_year_10k_with_q4_marker_excludes_quarter_and_late_filing():
    row = {
        "form": "10-K", "fp": "Q4", "fy": 2019, "filed": "2019-10-11",
        "accn": "0000909832-19-000019", "start": "2018-09-03",
        "end": "2019-09-01", "val": 152703000000,
    }
    rows = [row, {**row, "start": "2019-06-01", "val": 1}]
    facts = {"cik": 1, "entityName": "Example", "facts": {
        "us-gaap": {"Revenues": {"units": {"USD": rows}}}
    }}
    assert annual_fact(facts, "revenue", 2019)[0] == 152703
    row["filed"] = "2020-04-01"
    with pytest.raises(AnalysisGap):
        annual_fact(facts, "revenue", 2019)


def test_edgar_concurrent_issuer_results_keep_plan_order(monkeypatch):
    import asyncio

    from app.analysis import edgar_figures
    from app.models import WebSource

    ready = asyncio.Event()

    async def lookup(client, ticker):
        if ticker == "AAPL":
            await asyncio.wait_for(ready.wait(), timeout=1)
        else:
            ready.set()
        return ticker

    def fact(ticker, *_):
        return Decimal(1), WebSource(title=ticker, url="https://www.sec.gov/Archives/edgar/data/1/x")

    monkeypatch.setattr("app.analysis.search_edgar", lookup)
    monkeypatch.setattr("app.analysis.annual_fact", fact)
    plan = AnalysisPlan(metric="revenue", operation="compare", tickers=["AAPL", "MSFT"], years=[2022])
    figures, sources = asyncio.run(edgar_figures(plan, "test"))
    assert [source.title for source in sources] == ["AAPL", "MSFT"]
    assert [(f.ticker, f.citation) for f in figures] == [("AAPL", "[SEC 1]"), ("MSFT", "[SEC 2]")]


def test_sales_mix_requires_reconciling_columns_and_reports_signed_shift():
    from app.analysis import sales_mix

    table = (
        "Net sales by category (in millions):\n| | 2022 | 2021 |\n| --- | --- | --- |\n"
        "| A (1) | $ 90 | $ 50 |\n| B | 80 | 20 |\n| C | 30 | 30 |\n"
        "| Total net sales | $ 200 | $ 100 |"
    )
    answer = sales_mix(table, [2021, 2022])
    assert "50.00%) → $90 (45.00%) (-5.00 percentage points)" in answer
    assert "Largest absolute shift: B (+20.00 percentage points)" in answer
    assert sales_mix(table.replace("$ 200", "$ 201"), [2021, 2022]) is None
    assert sales_mix(table, [2021, 2023]) is None
