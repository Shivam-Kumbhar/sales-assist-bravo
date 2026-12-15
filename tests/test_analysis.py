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
