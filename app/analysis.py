"""Financial analysis over annual SEC disclosures. Models select tools, Python owns the numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Self

import httpx
from pydantic import BaseModel, Field, model_validator

from app.models import WebSource


class AnalysisGap(Exception):
    """A user-visible reason why a calculation cannot be supported."""


class AnalysisPlan(BaseModel, extra="forbid"):
    metric: Literal[
        "revenue",
        "net_income",
        "operating_income",
        "gross_profit",
        "operating_cash_flow",
    ]
    tickers: list[str] = Field(min_length=1, max_length=2)
    years: list[int] = Field(min_length=1, max_length=10)
    operation: Literal["compare", "cagr", "forecast"]
    product: str | None = Field(default=None, min_length=1, max_length=80)
    report_year: int | None = Field(default=None, ge=2000, le=2100)

    @model_validator(mode="after")
    def check_inputs(self) -> Self:
        self.tickers = [ticker.strip().upper() for ticker in self.tickers]
        if any(not re.fullmatch(r"[A-Z][A-Z.-]{0,9}", t) for t in self.tickers):
            raise AnalysisGap("Please specify the company tickers.")
        self.tickers = list(dict.fromkeys(self.tickers))
        self.years = list(dict.fromkeys(self.years))
        if not all(2000 <= year <= 2100 for year in self.years):
            raise AnalysisGap("Please specify valid fiscal years.")
        if self.product and self.metric != "revenue":
            raise AnalysisGap("Product comparisons currently support net sales only.")
        if self.operation == "compare":
            if len(self.tickers) * len(self.years) != 2:
                raise AnalysisGap(
                    "Compare two fiscal years or two companies in one fiscal year."
                )
        elif (
            len(self.tickers) != 1
            or self.years != sorted(self.years)
            or len(self.years) < 2
        ):
            raise AnalysisGap(
                "Trend calculations need one company and at least two years in order."
            )
        if self.operation == "forecast" and (
            len(self.years) < 3
            or self.years != list(range(self.years[0], self.years[-1] + 1))
        ):
            raise AnalysisGap(
                "A projection needs at least three consecutive annual figures."
            )
        return self


@dataclass(frozen=True)
class Figure:
    ticker: str
    year: int
    millions: Decimal
    citation: str

    def describe(self) -> str:
        return (
            f"{self.ticker} FY{self.year}: ${self.millions:,f} million {self.citation}"
        )


_TAGS = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ),
    "net_income": ("NetIncomeLoss",),
    "operating_income": ("OperatingIncomeLoss",),
    "gross_profit": ("GrossProfit",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
}


async def search_edgar(client: httpx.AsyncClient, ticker: str) -> dict:
    response = await client.get(
        "https://efts.sec.gov/LATEST/search-index", params={"keysTyped": ticker}
    )
    response.raise_for_status()
    hits = response.json()["hits"]["hits"]
    ids = {
        int(hit["_id"])
        for hit in hits
        if ticker in re.findall(r"[A-Z][A-Z.-]*", hit["_source"].get("tickers") or "")
    }
    if len(ids) != 1:
        raise AnalysisGap(
            f"SEC search could not identify a unique issuer for {ticker}."
        )
    cik = ids.pop()
    response = await client.get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    )
    response.raise_for_status()
    facts = response.json()
    if int(facts["cik"]) != cik:
        raise AnalysisGap(f"SEC issuer mismatch for {ticker}.")
    return facts


def annual_fact(
    facts: dict, metric: str, year: int, report_year: int | None = None
) -> tuple[Decimal, WebSource]:
    # fy is the report year. Comparative columns in later reports also carry that year.
    gaap = facts["facts"].get("us-gaap", {})
    report_year = report_year or year

    def annual_rows(tag: str):
        for row in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if (
                row["form"] != "10-K"
                or row.get("fp") != "FY"
                or row.get("fy") != report_year
            ):
                continue
            if row.get("start"):
                end = date.fromisoformat(row["end"])
                if 350 <= (end - date.fromisoformat(row["start"])).days <= 380:
                    yield end, row

    # Anchor the period on annual financial statement flows. Other disclosures can have future dates.
    candidates = {
        tag: list(annual_rows(tag)) for tags in _TAGS.values() for tag in tags
    }
    latest = max((end for rows in candidates.values() for end, _ in rows), default=None)
    offset = report_year - year
    for tag in _TAGS[metric]:
        matches = [
            row
            for end, row in candidates[tag]
            if latest and 350 * offset <= (latest - end).days <= 380 * offset
        ]
        if not matches:
            continue
        row = matches[0]
        end = row["end"]
        if (
            len({(r["end"], r["val"]) for r in matches}) != 1
            or abs(int(end[:4]) - year) > 1
        ):
            break
        if (
            not latest
            or not 0 <= (date.fromisoformat(row["filed"]) - latest).days <= 180
        ):
            break
        accession = row["accn"]
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            break
        url = f"https://www.sec.gov/Archives/edgar/data/{int(facts['cik'])}/{accession.replace('-', '')}"
        return Decimal(str(row["val"])) / 1_000_000, WebSource(
            title=f"{facts['entityName']} FY{report_year} 10-K · {tag} · year ended {end}",
            url=f"{url}/{accession}-index.htm",
        )
    raise AnalysisGap(
        f"I couldn’t verify {facts['entityName']} FY{year} {metric.replace('_', ' ')} in SEC data."
    )


def calculate(figures: list[Figure], method: str) -> str:
    first, last = figures[0], figures[-1]
    delta = last.millions - first.millions
    if method == "compare":
        baseline = f"{first.ticker} FY{first.year}"
        target = f"{last.ticker} FY{last.year}"
        if not delta:
            return f"{target} and {baseline} are equal."
        direction = "higher" if delta > 0 else "lower"
        change = f"{target} was ${abs(delta):,f} million {direction} than {baseline}."
        if first.millions <= 0:
            return (
                change
                + " Percentage change omitted because the baseline is zero or negative."
            )
        return f"{change} Relative difference: {delta:,f} / {first.millions:,f} = {delta / first.millions:+.2%}."
    years = last.year - first.year
    if method in {"cagr", "compound"}:
        if any(f.millions <= 0 for f in figures):
            raise AnalysisGap("Compound growth requires positive inputs.")
        rate = (last.millions / first.millions) ** (Decimal(1) / years) - 1
        if method == "cagr":
            return (
                f"Compound annual growth (last / first)^(1 / {years}) − 1 = {rate:.2%}."
            )
        estimate = last.millions * (1 + rate)
        assumption = f"the historical compound growth rate of {rate:.2%} continues"
    elif method == "linear":
        slope = delta / years
        estimate = last.millions + slope
        assumption = f"the average annual change of {slope:+,.2f} million USD continues"
    else:
        raise AnalysisGap("That calculation method is unavailable.")
    return f"FY{last.year + 1} projection: ${estimate:,.2f} million, assuming {assumption}."


def product_sales(content: str, product: str, year: int) -> tuple[Decimal, str] | None:
    """Only read a named row under an explicit year and sales caption."""
    caption, _, table = content.partition("|")
    if not re.search(r"\b(?:net sales|revenues?)\b", caption, re.IGNORECASE):
        return None
    scale = re.search(r"\bin (millions|thousands|billions)\b", caption, re.IGNORECASE)
    if not scale or "$" not in table:
        return None
    rows = [line for line in ("|" + table).splitlines() if line.startswith("|")]
    headers = [s.strip() for s in rows[0].strip("|").split("|")]
    if headers.count(str(year)) != 1:
        return None
    column = headers.index(str(year))
    for row in rows[2:]:
        cells = [s.strip() for s in row.strip("|").split("|")]
        label = re.sub(r"(?:\s*\(\d+\))+$", "", cells[0])
        if label.casefold() != product.casefold() or len(cells) != len(headers):
            continue
        raw = cells[column].removeprefix("$").strip()
        if re.fullmatch(r"\d+(?:,\d{3})*(?:\.\d+)?", raw):
            factor = {"thousands": Decimal("0.001"), "millions": 1, "billions": 1000}
            return Decimal(raw.replace(",", "")) * factor[scale[1].lower()], row
    return None


async def edgar_figures(
    plan: AnalysisPlan, user_agent: str
) -> tuple[list[Figure], list[WebSource]]:
    figures, sources = [], []
    async with httpx.AsyncClient(
        headers={"User-Agent": user_agent}, timeout=15
    ) as client:
        for ticker in plan.tickers:
            facts = await search_edgar(client, ticker)
            for year in plan.years:
                value, source = annual_fact(facts, plan.metric, year, plan.report_year)
                sources.append(source)
                figures.append(Figure(ticker, year, value, f"[SEC {len(sources)}]"))
    return figures, sources
