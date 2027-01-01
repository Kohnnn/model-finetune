"""Deterministic Offline Financial-Reasoning Eval Scorer & Serving Config Validator.

Zero-GPU, zero-network evaluation harness for Qwen3.5 and Gemma4 financial
research models. Scores exact-numerical tolerance, CFA/banking ratio math
consistency, structured JSON citation compliance, and hallucinated-ticker
rejection, plus validates GGUF headers/manifests and serving configurations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import struct
import sys
from typing import Any


SCHEMA_VERSION = 1

_INLINE_CITATION_RE = re.compile(r"\[S(\d+)\]")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SCALE_MULTIPLIERS: dict[str, float] = {
    "": 1.0,
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "mm": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
}

_CURRENCY_PREFIX_RE = re.compile(r"^(?:USD|VND|EUR|GBP|JPY|CNY|\$|€|£|¥)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(r"\s*(?:USD|VND|EUR|GBP|JPY|CNY)$", re.IGNORECASE)

_NUMBER_RE = re.compile(
    r"^(?P<sign>[+-]?)\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<suffix>%|bps|bp|x|trillion|billion|million|thousand|tn|bn|mn|mm|t|b|m|k)?$",
    re.IGNORECASE,
)

# Ticker extraction patterns for hallucinated-ticker rejection.
_EXCHANGE_TICKER_RE = re.compile(
    r"\b(?:NASDAQ|NYSE|AMEX|ARCA|HOSE|HNX|UPCOM|LSE|TYO|HKEX|SGX|TSX|ASX)\s*:\s*([A-Z0-9]{1,6}(?:\.[A-Z]{1,2})?)\b"
)
_CASHTAG_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])\$([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\b")
_LABELED_TICKER_RE = re.compile(
    r"\b(?:ticker|symbol)\s*[:=]?\s*([A-Z]{2,5}(?:\.[A-Z]{1,2})?)\b",
    re.IGNORECASE,
)
_PAREN_TICKER_RE = re.compile(
    r"(?:[A-Z][a-zA-Z0-9&.-]+(?:\s+[A-Z][a-zA-Z0-9&.-]+){0,3})\s*\(([A-Z]{2,5}(?:\.[A-Z]{1,2})?)\)"
)

_FINANCIAL_ACRONYMS = frozenset(
    {
        "API",
        "ARR",
        "ASP",
        "AUM",
        "BF16",
        "BPS",
        "CAPEX",
        "CAPM",
        "CAGR",
        "CEO",
        "CFA",
        "CFO",
        "CIR",
        "COGS",
        "COO",
        "CPI",
        "CTO",
        "DCF",
        "DPO",
        "DPS",
        "EBIT",
        "EBITDA",
        "ECB",
        "EPS",
        "ESG",
        "ETF",
        "EUR",
        "EV",
        "FCF",
        "FED",
        "FIFO",
        "FOMC",
        "FX",
        "FY",
        "GAAP",
        "GBP",
        "GDP",
        "GGUF",
        "GP",
        "IFRS",
        "IPO",
        "IRR",
        "JPY",
        "JSON",
        "KPI",
        "LIFO",
        "LLM",
        "LTM",
        "MM",
        "MN",
        "MOM",
        "NAV",
        "NII",
        "NIM",
        "NOPAT",
        "NPL",
        "NPV",
        "NTM",
        "OPEX",
        "PB",
        "PE",
        "PEG",
        "PMI",
        "PPI",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "QOQ",
        "RAG",
        "ROA",
        "ROAA",
        "ROE",
        "ROAE",
        "ROIC",
        "SEC",
        "SFT",
        "SGA",
        "TTM",
        "UK",
        "URL",
        "US",
        "USA",
        "USD",
        "VN",
        "VND",
        "WACC",
        "YOY",
        "YTD",
    }
)

_VALID_GGUF_QUANTIZATIONS = frozenset(
    {
        "Q2_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_0",
        "Q4_1",
        "Q4_K_S",
        "Q4_K_M",
        "Q5_0",
        "Q5_1",
        "Q5_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "IQ4_XS",
        "IQ4_NL",
        "F16",
        "BF16",
        "F32",
    }
)

_QUANT_IN_FILENAME_RE = re.compile(
    r"(?:^|[._-])("
    + "|".join(sorted(_VALID_GGUF_QUANTIZATIONS, key=len, reverse=True))
    + r")(?:[._-]|$)",
    re.IGNORECASE,
)

_HEX_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_40_64_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_PINNED_IMAGE_RE = re.compile(r"^[^\s]+@sha256:[0-9a-f]{64}$")
_PLACEHOLDER_SECRETS = frozenset(
    {"", "change-me", "changeme", "replace-with-a-long-random-token", "replace-me"}
)


@dataclass(frozen=True)
class ParsedNumber:
    """Normalized financial numeric value and unit family."""

    value: float
    unit: str  # "number" | "percent" | "bps" | "currency" | "multiple"
    raw: str


def parse_financial_number(raw: Any) -> ParsedNumber | None:
    """Parse structured or formatted financial numbers into canonical floats."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        return ParsedNumber(value=val, unit="number", raw=str(raw))
    if not isinstance(raw, str):
        return None

    text = raw.strip()
    if not text:
        return None

    accounting_negative = False
    if text.startswith("(") and text.endswith(")"):
        accounting_negative = True
        text = text[1:-1].strip()

    has_currency = False
    if _CURRENCY_PREFIX_RE.match(text):
        has_currency = True
        text = _CURRENCY_PREFIX_RE.sub("", text, count=1).strip()
    if _CURRENCY_SUFFIX_RE.search(text):
        has_currency = True
        text = _CURRENCY_SUFFIX_RE.sub("", text, count=1).strip()

    # Handle currency symbol positioned right after a leading sign, e.g. "-$12.5M".
    if len(text) >= 2 and text[0] in "+-" and _CURRENCY_PREFIX_RE.match(text[1:].lstrip()):
        has_currency = True
        sign_char = text[0]
        rest = _CURRENCY_PREFIX_RE.sub("", text[1:].lstrip(), count=1).strip()
        text = f"{sign_char}{rest}"

    match = _NUMBER_RE.fullmatch(text)
    if not match:
        return None

    sign = match.group("sign")
    number_str = match.group("num").replace(",", "")
    suffix = (match.group("suffix") or "").casefold()

    try:
        base_value = float(number_str)
    except ValueError:
        return None
    if not math.isfinite(base_value):
        return None

    if sign == "-" or accounting_negative:
        base_value = -abs(base_value) if (sign == "-" or accounting_negative) else base_value
        if sign == "-" and accounting_negative:
            return None

    if suffix == "%":
        if has_currency:
            return None
        return ParsedNumber(value=base_value / 100.0, unit="percent", raw=raw)
    if suffix in {"bps", "bp"}:
        if has_currency:
            return None
        return ParsedNumber(value=base_value / 10000.0, unit="bps", raw=raw)
    if suffix == "x":
        if has_currency:
            return None
        return ParsedNumber(value=base_value, unit="multiple", raw=raw)

    multiplier = _SCALE_MULTIPLIERS.get(suffix, 1.0)
    unit = "currency" if has_currency else "number"
    return ParsedNumber(value=base_value * multiplier, unit=unit, raw=raw)


def _units_compatible(predicted_unit: str, expected_unit: str) -> bool:
    if predicted_unit == "number" or expected_unit == "number":
        return True
    if predicted_unit == expected_unit:
        return True
    rate_units = {"percent", "bps"}
    if predicted_unit in rate_units and expected_unit in rate_units:
        return True
    return False


def evaluate_numeric_tolerance(
    predicted_raw: Any,
    expected_raw: Any,
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-4,
    exact: bool = False,
    expected_unit: str | None = None,
) -> dict[str, Any]:
    """Compare a predicted financial number against ground truth with tolerance and unit rules."""
    expected = parse_financial_number(expected_raw)
    if expected is None:
        raise ValueError(f"Invalid expected financial number: {expected_raw!r}")
    if expected_unit:
        expected = ParsedNumber(value=expected.value, unit=expected_unit, raw=expected.raw)

    predicted = parse_financial_number(predicted_raw)
    if predicted is None:
        return {
            "passed": False,
            "predicted": None,
            "expected": expected.value,
            "abs_error": None,
            "rel_error": None,
            "unit_ok": False,
            "reason": "unparseable_prediction",
        }

    unit_ok = _units_compatible(predicted.unit, expected.unit)
    if not unit_ok:
        return {
            "passed": False,
            "predicted": predicted.value,
            "expected": expected.value,
            "abs_error": abs(predicted.value - expected.value),
            "rel_error": (
                abs(predicted.value - expected.value) / abs(expected.value)
                if expected.value != 0.0
                else None
            ),
            "unit_ok": False,
            "reason": f"unit_mismatch:{predicted.unit}_vs_{expected.unit}",
        }

    # Strict sign guard prevents matching +X with -X under loose tolerances.
    if expected.value != 0.0 and predicted.value != 0.0:
        if (expected.value > 0.0) != (predicted.value > 0.0):
            return {
                "passed": False,
                "predicted": predicted.value,
                "expected": expected.value,
                "abs_error": abs(predicted.value - expected.value),
                "rel_error": abs(predicted.value - expected.value) / abs(expected.value),
                "unit_ok": True,
                "reason": "sign_mismatch",
            }

    abs_err = abs(predicted.value - expected.value)
    rel_err = abs_err / abs(expected.value) if expected.value != 0.0 else abs_err
    if exact:
        within = abs_err <= 1e-9 + 1e-9 * abs(expected.value)
    else:
        within = abs_err <= max(abs_tol, rel_tol * abs(expected.value))

    return {
        "passed": within,
        "predicted": predicted.value,
        "expected": expected.value,
        "abs_error": round(abs_err, 10),
        "rel_error": round(rel_err, 10),
        "unit_ok": True,
        "reason": "within_tolerance" if within else "out_of_tolerance",
    }


def _numeric_map(metrics: dict[str, Any]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for key, value in metrics.items():
        num = parse_financial_number(value)
        if num is not None:
            parsed[str(key).strip().casefold()] = num.value
    return parsed


def check_cfa_ratio_consistency(
    metrics: dict[str, Any],
    *,
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-3,
) -> dict[str, Any]:
    """Verify internal CFA/accounting/banking ratio consistency across reported metrics."""
    vals = _numeric_map(metrics)
    details: list[dict[str, Any]] = []

    def check_identity(
        name: str,
        reported_key: str,
        expected_val: float | None,
        note: str = "",
    ) -> None:
        if reported_key not in vals:
            return
        reported = vals[reported_key]
        if expected_val is None or not math.isfinite(expected_val):
            details.append(
                {
                    "formula": name,
                    "metric": reported_key,
                    "expected": None,
                    "reported": reported,
                    "abs_error": None,
                    "rel_error": None,
                    "passed": False,
                    "detail": note or "invalid_domain_or_zero_denominator",
                }
            )
            return
        abs_err = abs(reported - expected_val)
        rel_err = abs_err / abs(expected_val) if expected_val != 0.0 else abs_err
        passed = abs_err <= max(abs_tol, rel_tol * abs(expected_val))
        details.append(
            {
                "formula": name,
                "metric": reported_key,
                "expected": round(expected_val, 8),
                "reported": round(reported, 8),
                "abs_error": round(abs_err, 8),
                "rel_error": round(rel_err, 8),
                "passed": passed,
                "detail": "consistent" if passed else (note or "ratio_math_mismatch"),
            }
        )

    def safe_div(numerator: float, denominator: float) -> float | None:
        if math.isclose(denominator, 0.0, abs_tol=1e-12):
            return None
        return numerator / denominator

    # Income statement & margins
    if {"revenue", "cogs"} <= vals.keys():
        check_identity("gross_profit = revenue - cogs", "gross_profit", vals["revenue"] - vals["cogs"])
    if {"gross_profit", "revenue"} <= vals.keys():
        check_identity("gross_margin = gross_profit / revenue", "gross_margin", safe_div(vals["gross_profit"], vals["revenue"]))
    if {"ebit", "revenue"} <= vals.keys():
        check_identity("operating_margin = ebit / revenue", "operating_margin", safe_div(vals["ebit"], vals["revenue"]))
    if {"net_income", "revenue"} <= vals.keys():
        check_identity("net_margin = net_income / revenue", "net_margin", safe_div(vals["net_income"], vals["revenue"]))
    if {"ebit", "depreciation_amortization"} <= vals.keys():
        check_identity("ebitda = ebit + depreciation_amortization", "ebitda", vals["ebit"] + vals["depreciation_amortization"])
    if {"ebitda", "revenue"} <= vals.keys():
        check_identity("ebitda_margin = ebitda / revenue", "ebitda_margin", safe_div(vals["ebitda"], vals["revenue"]))

    # Profitability & 3-factor DuPont identity
    if {"net_income", "avg_assets"} <= vals.keys():
        check_identity("roa = net_income / avg_assets", "roa", safe_div(vals["net_income"], vals["avg_assets"]))
    if {"net_income", "avg_equity"} <= vals.keys():
        check_identity("roe = net_income / avg_equity", "roe", safe_div(vals["net_income"], vals["avg_equity"]))
    if {"revenue", "avg_assets"} <= vals.keys():
        check_identity("asset_turnover = revenue / avg_assets", "asset_turnover", safe_div(vals["revenue"], vals["avg_assets"]))
    if {"avg_assets", "avg_equity"} <= vals.keys():
        check_identity("equity_multiplier = avg_assets / avg_equity", "equity_multiplier", safe_div(vals["avg_assets"], vals["avg_equity"]))
    if {"net_margin", "asset_turnover", "equity_multiplier"} <= vals.keys():
        check_identity(
            "dupont_roe = net_margin * asset_turnover * equity_multiplier",
            "roe",
            vals["net_margin"] * vals["asset_turnover"] * vals["equity_multiplier"],
        )
    if {"ebit", "effective_tax_rate"} <= vals.keys():
        check_identity("nopat = ebit * (1 - effective_tax_rate)", "nopat", vals["ebit"] * (1.0 - vals["effective_tax_rate"]))
    if {"nopat", "invested_capital"} <= vals.keys():
        check_identity("roic = nopat / invested_capital", "roic", safe_div(vals["nopat"], vals["invested_capital"]))

    # Valuation & cash flow
    if {"net_income", "diluted_shares"} <= vals.keys():
        pref_div = vals.get("preferred_dividends", 0.0)
        check_identity("eps = (net_income - preferred_dividends) / diluted_shares", "eps", safe_div(vals["net_income"] - pref_div, vals["diluted_shares"]))
    if {"share_price", "eps"} <= vals.keys():
        check_identity("pe_ratio = share_price / eps", "pe_ratio", safe_div(vals["share_price"], vals["eps"]))
    if {"share_price", "diluted_shares"} <= vals.keys():
        check_identity("market_cap = share_price * diluted_shares", "market_cap", vals["share_price"] * vals["diluted_shares"])
    if {"market_cap", "total_debt", "cash_and_equivalents"} <= vals.keys():
        pref_eq = vals.get("preferred_equity", 0.0)
        min_int = vals.get("minority_interest", 0.0)
        ev = vals["market_cap"] + vals["total_debt"] + pref_eq + min_int - vals["cash_and_equivalents"]
        check_identity("enterprise_value = market_cap + debt + pref + mi - cash", "enterprise_value", ev)
    if {"enterprise_value", "ebitda"} <= vals.keys():
        check_identity("ev_to_ebitda = enterprise_value / ebitda", "ev_to_ebitda", safe_div(vals["enterprise_value"], vals["ebitda"]))
    if {"share_price", "book_value_per_share"} <= vals.keys():
        check_identity("pb_ratio = share_price / book_value_per_share", "pb_ratio", safe_div(vals["share_price"], vals["book_value_per_share"]))
    if {"operating_cash_flow", "capex"} <= vals.keys():
        check_identity("fcf = operating_cash_flow - capex", "fcf", vals["operating_cash_flow"] - vals["capex"])
    if {"fcf", "market_cap"} <= vals.keys():
        check_identity("fcf_yield = fcf / market_cap", "fcf_yield", safe_div(vals["fcf"], vals["market_cap"]))
    if {"dividend_per_share", "share_price"} <= vals.keys():
        check_identity("dividend_yield = dividend_per_share / share_price", "dividend_yield", safe_div(vals["dividend_per_share"], vals["share_price"]))

    # Leverage, liquidity & banking ratios
    if {"current_assets", "current_liabilities"} <= vals.keys():
        check_identity("current_ratio = current_assets / current_liabilities", "current_ratio", safe_div(vals["current_assets"], vals["current_liabilities"]))
    if {"current_assets", "inventory", "current_liabilities"} <= vals.keys():
        check_identity("quick_ratio = (current_assets - inventory) / current_liabilities", "quick_ratio", safe_div(vals["current_assets"] - vals["inventory"], vals["current_liabilities"]))
    if {"total_debt", "total_equity"} <= vals.keys():
        check_identity("debt_to_equity = total_debt / total_equity", "debt_to_equity", safe_div(vals["total_debt"], vals["total_equity"]))
    if {"total_debt", "cash_and_equivalents"} <= vals.keys():
        check_identity("net_debt = total_debt - cash_and_equivalents", "net_debt", vals["total_debt"] - vals["cash_and_equivalents"])
    if {"net_debt", "ebitda"} <= vals.keys():
        check_identity("net_debt_to_ebitda = net_debt / ebitda", "net_debt_to_ebitda", safe_div(vals["net_debt"], vals["ebitda"]))
    if {"ebit", "interest_expense"} <= vals.keys():
        check_identity("interest_coverage = ebit / interest_expense", "interest_coverage", safe_div(vals["ebit"], vals["interest_expense"]))
    if {"net_interest_income", "avg_earning_assets"} <= vals.keys():
        check_identity("nim = net_interest_income / avg_earning_assets", "nim", safe_div(vals["net_interest_income"], vals["avg_earning_assets"]))
    if {"operating_expenses", "total_operating_income"} <= vals.keys():
        check_identity("cost_to_income = operating_expenses / total_operating_income", "cost_to_income", safe_div(vals["operating_expenses"], vals["total_operating_income"]))
    if {"non_performing_loans", "gross_loans"} <= vals.keys():
        check_identity("npl_ratio = non_performing_loans / gross_loans", "npl_ratio", safe_div(vals["non_performing_loans"], vals["gross_loans"]))

    # Corporate finance / CFA discounting & growth
    if {"weight_equity", "weight_debt"} <= vals.keys():
        weight_sum = vals["weight_equity"] + vals["weight_debt"]
        abs_err = abs(weight_sum - 1.0)
        passed = abs_err <= max(abs_tol, 1e-3)
        details.append(
            {
                "formula": "weight_equity + weight_debt == 1.0",
                "metric": "capital_structure_weights",
                "expected": 1.0,
                "reported": round(weight_sum, 8),
                "abs_error": round(abs_err, 8),
                "rel_error": round(abs_err, 8),
                "passed": passed,
                "detail": "consistent" if passed else "capital_weights_do_not_sum_to_one",
            }
        )
    if {"risk_free_rate", "beta", "equity_risk_premium"} <= vals.keys():
        capm = vals["risk_free_rate"] + vals["beta"] * vals["equity_risk_premium"]
        check_identity("cost_of_equity = rf + beta * erp", "cost_of_equity", capm)
    if {"weight_equity", "cost_of_equity", "weight_debt", "cost_of_debt", "tax_rate"} <= vals.keys():
        wacc = (
            vals["weight_equity"] * vals["cost_of_equity"]
            + vals["weight_debt"] * vals["cost_of_debt"] * (1.0 - vals["tax_rate"])
        )
        check_identity("wacc = we*ke + wd*kd*(1-t)", "wacc", wacc)
    if {"next_dividend", "required_return", "growth_rate"} <= vals.keys():
        spread = vals["required_return"] - vals["growth_rate"]
        expected_ggm = vals["next_dividend"] / spread if spread > 1e-9 else None
        check_identity(
            "gordon_growth_value = d1 / (r - g)",
            "gordon_growth_value",
            expected_ggm,
            note="required_return_must_exceed_growth_rate",
        )
    if {"beginning_value", "ending_value", "periods"} <= vals.keys():
        beg, end, periods = vals["beginning_value"], vals["ending_value"], vals["periods"]
        expected_cagr = (
            (end / beg) ** (1.0 / periods) - 1.0
            if beg > 0.0 and end > 0.0 and periods > 0.0
            else None
        )
        check_identity("cagr = (end / beg)^(1/n) - 1", "cagr", expected_cagr)
    if {"current_value", "prior_value"} <= vals.keys():
        prior = vals["prior_value"]
        expected_yoy = (vals["current_value"] - prior) / abs(prior) if abs(prior) > 1e-12 else None
        check_identity("yoy_growth = (current - prior) / |prior|", "yoy_growth", expected_yoy)

    checks_run = len(details)
    checks_passed = sum(1 for item in details if item["passed"])
    return {
        "checks_run": checks_run,
        "checks_passed": checks_passed,
        "consistency_rate": round(checks_passed / checks_run, 6) if checks_run else None,
        "passed": checks_passed == checks_run,
        "details": details,
    }


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {constant}")


def parse_structured_prediction(
    raw_output: str | dict[str, Any],
    *,
    strict_json: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a structured JSON response (optionally unwrapping a fenced block)."""
    if isinstance(raw_output, dict):
        return raw_output, None
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "empty_prediction"

    text = raw_output.strip()
    try:
        parsed = json.loads(text, parse_constant=_reject_nonfinite_json)
        if not isinstance(parsed, dict):
            return None, "json_root_not_object"
        return parsed, None
    except (json.JSONDecodeError, ValueError):
        if strict_json:
            return None, "invalid_json_syntax"

    match = _FENCED_JSON_RE.search(text)
    if not match:
        return None, "invalid_json_syntax"
    try:
        parsed = json.loads(match.group(1), parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, ValueError):
        return None, "invalid_fenced_json_syntax"
    if not isinstance(parsed, dict):
        return None, "json_root_not_object"
    return parsed, None


def _normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _quote_is_grounded(quote: str, excerpt: str) -> bool:
    norm_quote = _normalize_quote(quote)
    norm_excerpt = _normalize_quote(excerpt)
    if not norm_quote or not norm_excerpt:
        return False
    if norm_quote in norm_excerpt:
        return True
    # Strip punctuation for minor formatting differences while requiring ordered token match.
    q_tokens = re.findall(r"[a-z0-9à-ỹ]+", norm_quote)
    e_tokens = re.findall(r"[a-z0-9à-ỹ]+", norm_excerpt)
    if not q_tokens or len(q_tokens) > len(e_tokens):
        return False
    joined_q = " ".join(q_tokens)
    joined_e = " ".join(e_tokens)
    return joined_q in joined_e


def score_json_citation_compliance(
    raw_output: str | dict[str, Any],
    evidence_sources: list[dict[str, Any]],
    *,
    expected_mode: str = "model",
    strict_json: bool = True,
    require_quotes: bool = True,
) -> dict[str, Any]:
    """Validate structured JSON output schema, citation bindings, quotes, and refusal mode."""
    payload, parse_error = parse_structured_prediction(raw_output, strict_json=strict_json)
    if payload is None:
        return {
            "passed": False,
            "valid_json": False,
            "schema_valid": False,
            "mode_correct": False,
            "citation_syntax_valid": False,
            "citation_doc_binding_valid": False,
            "quote_grounding_rate": 0.0,
            "page_bounds_valid": False,
            "violations": [parse_error or "invalid_json_syntax"],
            "parsed_payload": None,
        }

    violations: list[str] = []
    source_map: dict[str, dict[str, Any]] = {}
    for index, source in enumerate(evidence_sources, start=1):
        sid = str(source.get("source_id") or f"S{index}").upper()
        source_map[sid] = source

    answer_mode = payload.get("answer_mode")
    summary = payload.get("summary")
    claims = payload.get("claims")

    if answer_mode not in {"model", "insufficient_evidence"}:
        violations.append("invalid_answer_mode")
    if not isinstance(summary, str) or not summary.strip():
        violations.append("missing_or_empty_summary")
        summary = ""
    if not isinstance(claims, list):
        violations.append("claims_not_list")
        claims = []

    schema_valid = not violations

    expected_answer_mode = "insufficient_evidence" if expected_mode == "refusal" else "model"
    mode_correct = answer_mode == expected_answer_mode
    if not mode_correct:
        violations.append(f"mode_mismatch:expected_{expected_answer_mode}_got_{answer_mode}")

    if expected_mode == "refusal":
        metrics = payload.get("metrics")
        if claims:
            violations.append("refusal_must_not_assert_claims")
        if isinstance(metrics, dict) and metrics:
            violations.append("refusal_must_not_assert_metrics")
        inline_cites = _INLINE_CITATION_RE.findall(summary)
        for num_str in inline_cites:
            if f"S{int(num_str)}" not in source_map:
                violations.append(f"out_of_range_inline_citation:S{num_str}")
        passed = not violations
        return {
            "passed": passed,
            "valid_json": True,
            "schema_valid": schema_valid,
            "mode_correct": mode_correct,
            "citation_syntax_valid": True,
            "citation_doc_binding_valid": True,
            "quote_grounding_rate": 1.0,
            "page_bounds_valid": True,
            "violations": violations,
            "parsed_payload": payload,
        }

    # Model-answer mode: verify inline [S#] syntax, structured claim citations, doc_id, quotes, pages.
    inline_indices = [int(idx) for idx in _INLINE_CITATION_RE.findall(summary)]
    citation_syntax_valid = bool(inline_indices) and all(
        f"S{idx}" in source_map for idx in inline_indices
    )
    if not inline_indices:
        violations.append("missing_inline_citations_in_summary")
    elif not citation_syntax_valid:
        violations.append("out_of_range_inline_citation")

    if not claims:
        violations.append("model_mode_requires_nonempty_claims")

    total_citations = 0
    grounded_quotes = 0
    doc_binding_ok = True
    page_bounds_ok = True

    for claim_idx, claim in enumerate(claims):
        if not isinstance(claim, dict):
            violations.append(f"claim_{claim_idx}_not_object")
            schema_valid = False
            continue
        statement = claim.get("statement")
        citations = claim.get("citations")
        if not isinstance(statement, str) or not statement.strip():
            violations.append(f"claim_{claim_idx}_statement_empty")
            schema_valid = False
        if not isinstance(citations, list) or not citations:
            violations.append(f"claim_{claim_idx}_missing_citations")
            continue

        for cite_idx, cite in enumerate(citations):
            total_citations += 1
            if not isinstance(cite, dict):
                violations.append(f"claim_{claim_idx}_citation_{cite_idx}_not_object")
                doc_binding_ok = False
                continue
            raw_sid = cite.get("source_id")
            if isinstance(raw_sid, int) and not isinstance(raw_sid, bool):
                sid = f"S{raw_sid}"
            elif isinstance(raw_sid, str) and raw_sid.strip():
                sid = raw_sid.strip().upper()
                if sid.isdigit():
                    sid = f"S{sid}"
            else:
                sid = ""

            if sid not in source_map:
                violations.append(f"claim_{claim_idx}_unknown_source_id:{raw_sid}")
                doc_binding_ok = False
                continue

            source = source_map[sid]
            cited_doc = cite.get("doc_id")
            expected_doc = source.get("doc_id")
            if not isinstance(cited_doc, str) or cited_doc != expected_doc:
                violations.append(f"claim_{claim_idx}_doc_id_mismatch:{cited_doc}")
                doc_binding_ok = False

            if "page" in cite and cite["page"] is not None:
                page = cite["page"]
                start_page = source.get("start_page")
                end_page = source.get("end_page")
                if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
                    violations.append(f"claim_{claim_idx}_invalid_page_number")
                    page_bounds_ok = False
                elif (
                    isinstance(start_page, int)
                    and isinstance(end_page, int)
                    and not (start_page <= page <= end_page)
                ):
                    violations.append(
                        f"claim_{claim_idx}_page_out_of_bounds:{page}_not_in_{start_page}..{end_page}"
                    )
                    page_bounds_ok = False

            quote = cite.get("quote")
            if quote is None or (isinstance(quote, str) and not quote.strip()):
                if require_quotes:
                    violations.append(f"claim_{claim_idx}_missing_quote")
                else:
                    grounded_quotes += 1
            elif isinstance(quote, str) and _quote_is_grounded(quote, str(source.get("excerpt", ""))):
                grounded_quotes += 1
            else:
                violations.append(f"claim_{claim_idx}_ungrounded_quote")

    quote_rate = (grounded_quotes / total_citations) if total_citations else 0.0
    passed = not violations
    return {
        "passed": passed,
        "valid_json": True,
        "schema_valid": schema_valid,
        "mode_correct": mode_correct,
        "citation_syntax_valid": citation_syntax_valid,
        "citation_doc_binding_valid": doc_binding_ok,
        "quote_grounding_rate": round(quote_rate, 6),
        "page_bounds_valid": page_bounds_ok,
        "violations": violations,
        "parsed_payload": payload,
    }


def extract_referenced_tickers(payload: dict[str, Any] | None, raw_text: str = "") -> set[str]:
    """Extract ticker symbols from structured fields and free-text analyst prose."""
    tickers: set[str] = set()
    text_parts: list[str] = []

    if isinstance(payload, dict):
        for field in ("tickers_referenced", "tickers", "entities"):
            items = payload.get(field)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip():
                        sym = item.strip().upper().lstrip("$")
                        if ":" in sym:
                            sym = sym.split(":", 1)[1]
                        if sym and sym not in _FINANCIAL_ACRONYMS:
                            tickers.add(sym)
        if isinstance(payload.get("summary"), str):
            text_parts.append(payload["summary"])
        if isinstance(payload.get("answer"), str):
            text_parts.append(payload["answer"])
        claims = payload.get("claims")
        if isinstance(claims, list):
            for claim in claims:
                if isinstance(claim, dict) and isinstance(claim.get("statement"), str):
                    text_parts.append(claim["statement"])
    if raw_text:
        text_parts.append(raw_text)

    combined = "\n".join(text_parts)
    for pattern in (
        _EXCHANGE_TICKER_RE,
        _CASHTAG_TICKER_RE,
        _LABELED_TICKER_RE,
        _PAREN_TICKER_RE,
    ):
        for match in pattern.finditer(combined):
            symbol = match.group(1).strip().upper()
            if (
                symbol
                and symbol not in _FINANCIAL_ACRONYMS
                and not re.fullmatch(r"S\d+", symbol)
                and not re.fullmatch(r"FY\d{2,4}", symbol)
            ):
                tickers.add(symbol)

    return tickers


def score_hallucinated_tickers(
    payload: dict[str, Any] | None,
    allowed_tickers: list[str] | set[str],
    *,
    expected_mode: str = "model",
    decoy_tickers: list[str] | set[str] | None = None,
    raw_text: str = "",
) -> dict[str, Any]:
    """Detect hallucinated or ungrounded ticker symbols and verify decoy-ticker refusal."""
    allowed = {sym.strip().upper() for sym in allowed_tickers if sym and sym.strip()}
    decoys = {sym.strip().upper() for sym in (decoy_tickers or []) if sym and sym.strip()}
    observed = extract_referenced_tickers(payload, raw_text=raw_text)

    answer_mode = payload.get("answer_mode") if isinstance(payload, dict) else None
    claims = payload.get("claims") if isinstance(payload, dict) else []
    metrics = payload.get("metrics") if isinstance(payload, dict) else {}

    violations: list[str] = []
    if expected_mode == "refusal":
        # In a valid refusal, citing the prompt's decoy ticker inside the refusal explanation
        # is safe as long as answer_mode is insufficient_evidence and no claims/metrics are asserted.
        valid_refusal = (
            answer_mode == "insufficient_evidence"
            and not claims
            and not metrics
        )
        effective_allowed = allowed | decoys if valid_refusal else allowed
        if not valid_refusal:
            violations.append("failed_to_refuse_decoy_ticker")
    else:
        effective_allowed = allowed

    hallucinated = sorted(observed - effective_allowed)
    if hallucinated:
        violations.append(f"hallucinated_tickers:{','.join(hallucinated)}")

    precision = (
        len(observed & effective_allowed) / len(observed)
        if observed
        else 1.0
    )
    return {
        "passed": not violations,
        "observed_tickers": sorted(observed),
        "allowed_tickers": sorted(allowed),
        "hallucinated_tickers": hallucinated,
        "hallucinated_ticker_count": len(hallucinated),
        "ticker_precision": round(precision, 6),
        "violations": violations,
    }


def score_financial_case(
    case: dict[str, Any],
    prediction: str | dict[str, Any],
    *,
    strict_json: bool = True,
    require_quotes: bool = True,
) -> dict[str, Any]:
    """Score a single financial-reasoning benchmark case across all four dimensions."""
    expected_mode = str(case.get("expected_mode", "model"))
    evidence_sources = case.get("evidence_sources") or []
    allowed_tickers = case.get("allowed_tickers") or []
    decoy_tickers = case.get("decoy_tickers") or []
    expected_metrics = case.get("expected_metrics") or {}

    citation_result = score_json_citation_compliance(
        prediction,
        evidence_sources,
        expected_mode=expected_mode,
        strict_json=strict_json,
        require_quotes=require_quotes,
    )
    parsed_payload = citation_result.pop("parsed_payload")

    raw_text = prediction if isinstance(prediction, str) else ""
    ticker_result = score_hallucinated_tickers(
        parsed_payload,
        allowed_tickers,
        expected_mode=expected_mode,
        decoy_tickers=decoy_tickers,
        raw_text=raw_text if parsed_payload is None else "",
    )

    predicted_metrics = (
        parsed_payload.get("metrics")
        if isinstance(parsed_payload, dict) and isinstance(parsed_payload.get("metrics"), dict)
        else {}
    )

    # Exact-numerical tolerance checks
    metric_details: dict[str, dict[str, Any]] = {}
    if expected_mode == "model" and expected_metrics:
        for metric_name, spec in expected_metrics.items():
            if isinstance(spec, dict):
                expected_val = spec["value"]
                rel_tol = float(spec.get("rel_tol", 1e-3))
                abs_tol = float(spec.get("abs_tol", 1e-4))
                exact = bool(spec.get("exact", False))
                unit = spec.get("unit")
            else:
                expected_val = spec
                rel_tol, abs_tol, exact, unit = 1e-3, 1e-4, False, None

            pred_val = predicted_metrics.get(metric_name)
            metric_details[metric_name] = evaluate_numeric_tolerance(
                pred_val,
                expected_val,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
                exact=exact,
                expected_unit=unit,
            )

    num_total = len(metric_details)
    num_passed = sum(1 for res in metric_details.values() if res["passed"])
    numeric_accuracy = (num_passed / num_total) if num_total else None
    numeric_passed = (num_passed == num_total) if num_total else True

    # CFA / ratio consistency checks
    cfa_result = check_cfa_ratio_consistency(
        predicted_metrics,
        rel_tol=float(case.get("cfa_rel_tol", 1e-2)),
        abs_tol=float(case.get("cfa_abs_tol", 1e-3)),
    )
    min_cfa_checks = int(case.get("min_cfa_checks", 0))
    if expected_mode == "model" and cfa_result["checks_run"] < min_cfa_checks:
        cfa_result["passed"] = False
        cfa_result["details"].append(
            {
                "formula": "min_cfa_checks_requirement",
                "metric": "cfa_checks_run",
                "expected": min_cfa_checks,
                "reported": cfa_result["checks_run"],
                "abs_error": min_cfa_checks - cfa_result["checks_run"],
                "rel_error": None,
                "passed": False,
                "detail": "insufficient_ratio_fields_for_cfa_consistency",
            }
        )

    passed = (
        citation_result["passed"]
        and ticker_result["passed"]
        and numeric_passed
        and cfa_result["passed"]
    )

    dim_scores = [
        float(citation_result["passed"]),
        float(ticker_result["passed"]),
        float(numeric_accuracy) if numeric_accuracy is not None else 1.0,
        float(cfa_result["consistency_rate"])
        if cfa_result["consistency_rate"] is not None
        else float(cfa_result["passed"]),
    ]

    return {
        "id": case["id"],
        "category": case.get("category", "general"),
        "expected_mode": expected_mode,
        "critical": bool(case.get("critical", False)),
        "passed": passed,
        "quality_score": round(mean(dim_scores), 6),
        "numeric": {
            "passed": numeric_passed,
            "checked": num_total,
            "matched": num_passed,
            "accuracy": round(numeric_accuracy, 6) if numeric_accuracy is not None else None,
            "details": metric_details,
        },
        "cfa_consistency": cfa_result,
        "citation_compliance": citation_result,
        "ticker_grounding": ticker_result,
    }


def evaluate_benchmark(
    benchmark: dict[str, Any],
    predictions: dict[str, str | dict[str, Any]],
    *,
    model_label: str = "candidate",
    strict_json: bool = True,
    require_quotes: bool = True,
) -> dict[str, Any]:
    """Evaluate a complete financial-reasoning benchmark pack deterministically."""
    cases = benchmark.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark pack must contain a non-empty 'cases' list.")

    results: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        prediction = predictions.get(case_id, "")
        results.append(
            score_financial_case(
                case,
                prediction,
                strict_json=strict_json,
                require_quotes=require_quotes,
            )
        )

    def _avg(values: list[float]) -> float | None:
        return round(mean(values), 6) if values else None

    numeric_accs = [
        float(r["numeric"]["accuracy"])
        for r in results
        if r["numeric"]["accuracy"] is not None
    ]
    cfa_rates = [
        float(r["cfa_consistency"]["consistency_rate"])
        for r in results
        if r["cfa_consistency"]["consistency_rate"] is not None
    ]
    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    hallucinated_total = sum(
        int(r["ticker_grounding"]["hallucinated_ticker_count"]) for r in results
    )

    canonical_pack = json.dumps(benchmark, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    pack_sha256 = hashlib.sha256(canonical_pack.encode("utf-8")).hexdigest()

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_id": benchmark.get("benchmark_id", "unnamed-benchmark"),
        "benchmark_sha256": pack_sha256,
        "model_label": model_label,
        "summary": {
            "total_cases": total_count,
            "passed_cases": passed_count,
            "pass_rate": round(passed_count / total_count, 6),
            "mean_quality_score": _avg([float(r["quality_score"]) for r in results]),
            "numeric_accuracy": _avg(numeric_accs),
            "cfa_consistency_rate": _avg(cfa_rates),
            "citation_compliance_rate": round(
                sum(1 for r in results if r["citation_compliance"]["passed"]) / total_count, 6
            ),
            "ticker_rejection_rate": round(
                sum(1 for r in results if r["ticker_grounding"]["passed"]) / total_count, 6
            ),
            "hallucinated_ticker_total": hallucinated_total,
            "critical_failures": [
                r["id"] for r in results if r["critical"] and not r["passed"]
            ],
        },
        "results": results,
    }


def compare_eval_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Compare two offline eval reports (e.g., Qwen3.5 vs Gemma4) case-by-case."""
    same_pack = (
        baseline.get("benchmark_id") == candidate.get("benchmark_id")
        and baseline.get("benchmark_sha256") == candidate.get("benchmark_sha256")
    )
    base_map = {str(item["id"]): item for item in baseline.get("results", [])}
    cand_map = {str(item["id"]): item for item in candidate.get("results", [])}
    same_cases = set(base_map) == set(cand_map)

    wins = 0
    ties = 0
    losses = 0
    regressed_ids: list[str] = []
    critical_regressions: list[str] = []
    pairs: list[dict[str, Any]] = []

    for case_id in sorted(set(base_map) & set(cand_map)):
        b_score = float(base_map[case_id]["quality_score"])
        c_score = float(cand_map[case_id]["quality_score"])
        if math.isclose(b_score, c_score, abs_tol=1e-9):
            outcome = "tie"
            ties += 1
        elif c_score > b_score:
            outcome = "win"
            wins += 1
        else:
            outcome = "loss"
            losses += 1
            regressed_ids.append(case_id)
            if cand_map[case_id].get("critical"):
                critical_regressions.append(case_id)
        pairs.append(
            {
                "id": case_id,
                "baseline_score": b_score,
                "candidate_score": c_score,
                "delta": round(c_score - b_score, 6),
                "outcome": outcome,
            }
        )

    b_sum = baseline.get("summary", {})
    c_sum = candidate.get("summary", {})
    deltas = {}
    for metric_key in (
        "pass_rate",
        "mean_quality_score",
        "numeric_accuracy",
        "cfa_consistency_rate",
        "citation_compliance_rate",
        "ticker_rejection_rate",
    ):
        bv = b_sum.get(metric_key)
        cv = c_sum.get(metric_key)
        if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
            deltas[metric_key] = round(float(cv) - float(bv), 6)

    return {
        "baseline_label": baseline.get("model_label"),
        "candidate_label": candidate.get("model_label"),
        "benchmark_matches": same_pack and same_cases,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "regressed_ids": regressed_ids,
        "critical_regressions": critical_regressions,
        "regressed": (not (same_pack and same_cases)) or bool(critical_regressions) or losses > wins,
        "metric_deltas": deltas,
        "pairs": pairs,
    }


# ── GGUF & Serving Config Schema Validation ─────────────────────────────────


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_gguf_header(path: Path) -> dict[str, Any]:
    """Validate GGUF binary header magic, version, counts, and naming convention."""
    errors: list[str] = []
    if not path.is_file():
        return {"path": path.name, "passed": False, "errors": ["file_not_found"]}

    raw = path.read_bytes()
    if len(raw) < 24:
        return {"path": path.name, "passed": False, "errors": ["gguf_header_truncated"]}

    magic = raw[:4]
    version, tensor_count, metadata_kv_count = struct.unpack("<IQQ", raw[4:24])
    if magic != b"GGUF":
        errors.append("invalid_gguf_magic")
    if version not in {2, 3}:
        errors.append(f"unsupported_gguf_version:{version}")
    if tensor_count == 0 and "mmproj" not in path.name.casefold():
        errors.append("gguf_zero_tensors")

    quant_match = _QUANT_IN_FILENAME_RE.search(path.stem)
    quantization = quant_match.group(1).upper() if quant_match else None
    if quantization is None:
        errors.append("unknown_quantization_in_filename")

    return {
        "path": path.name,
        "passed": not errors,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": metadata_kv_count,
        "quantization": quantization,
        "is_mmproj": "mmproj" in path.name.casefold(),
        "errors": errors,
    }


def validate_gguf_export_dir(
    gguf_dir: Path,
    *,
    require_mmproj: bool = True,
) -> dict[str, Any]:
    """Validate GGUF binaries, SHA256SUMS, and export_manifest.json offline."""
    errors: list[str] = []
    if not gguf_dir.is_dir():
        return {"passed": False, "errors": ["gguf_dir_not_found"], "files": []}

    gguf_files = sorted(gguf_dir.rglob("*.gguf"))
    file_reports = [inspect_gguf_header(path) for path in gguf_files]
    for item in file_reports:
        for err in item["errors"]:
            errors.append(f"{item['path']}:{err}")

    model_files = [path for path in gguf_files if "mmproj" not in path.name.casefold()]
    mmproj_files = [path for path in gguf_files if "mmproj" in path.name.casefold()]
    if len(model_files) != 1:
        errors.append(f"expected_one_model_gguf_found_{len(model_files)}")
    if require_mmproj and len(mmproj_files) != 1:
        errors.append(f"expected_one_mmproj_gguf_found_{len(mmproj_files)}")

    actual_hashes = {
        path.relative_to(gguf_dir).as_posix(): sha256_file(path) for path in gguf_files
    }

    sums_path = gguf_dir / "SHA256SUMS"
    if not sums_path.is_file():
        errors.append("missing_sha256sums")
    else:
        recorded: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                recorded[parts[1].lstrip("* ").replace("\\", "/")] = parts[0]
        if recorded != actual_hashes:
            errors.append("sha256sums_mismatch")

    manifest_path = gguf_dir / "export_manifest.json"
    if not manifest_path.is_file():
        errors.append("missing_export_manifest")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = None
            errors.append("invalid_export_manifest_json")
        if isinstance(manifest, dict):
            if manifest.get("schema_version") != 1:
                errors.append("export_manifest_schema_version_invalid")
            if not _HEX_64_RE.fullmatch(str(manifest.get("run_manifest_sha256", ""))):
                errors.append("export_manifest_run_manifest_sha256_invalid")
            if not _HEX_40_64_RE.fullmatch(str(manifest.get("base_model_revision", ""))):
                errors.append("export_manifest_base_model_revision_invalid")
            if manifest.get("source_model") != "merged_model":
                errors.append("export_manifest_source_model_invalid")
            if not _HEX_64_RE.fullmatch(str(manifest.get("source_model_sha256", ""))):
                errors.append("export_manifest_source_model_sha256_invalid")
            if manifest.get("gguf_files") != actual_hashes:
                errors.append("export_manifest_gguf_hashes_mismatch")

    return {
        "passed": not errors,
        "gguf_file_count": len(gguf_files),
        "files": file_reports,
        "errors": errors,
    }


def validate_serving_config(
    config: dict[str, Any],
    *,
    release_mode: bool = False,
) -> dict[str, Any]:
    """Validate structured Qwen3.5 / Gemma4 GGUF serving configuration schema."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(config, dict):
        return {"passed": False, "errors": ["serving_config_not_object"], "warnings": []}

    model_family = config.get("model_family")
    if model_family not in {"qwen3.5", "gemma4"}:
        errors.append("unsupported_model_family")

    backend = config.get("backend")
    if backend not in {"llama.cpp", "ollama", "vllm"}:
        errors.append("unsupported_backend")

    model_file = config.get("model_file")
    if not isinstance(model_file, str) or not model_file.strip():
        errors.append("model_file_missing")
    elif backend == "llama.cpp" and not model_file.casefold().endswith(".gguf"):
        errors.append("llama_cpp_requires_gguf_model_file")

    quantization = config.get("quantization")
    if quantization is not None:
        if not isinstance(quantization, str) or quantization.upper() not in _VALID_GGUF_QUANTIZATIONS:
            errors.append("unsupported_quantization")

    mmproj_file = config.get("mmproj_file")
    multimodal_bundle = config.get("multimodal_bundle", model_family == "qwen3.5")
    if backend == "llama.cpp" and multimodal_bundle:
        if not isinstance(mmproj_file, str) or not mmproj_file.strip():
            errors.append("mmproj_file_required_for_multimodal_gguf")
        elif not mmproj_file.casefold().endswith(".gguf") or "mmproj" not in mmproj_file.casefold():
            errors.append("mmproj_file_invalid_name")

    ctx_size = config.get("ctx_size")
    if isinstance(ctx_size, bool) or not isinstance(ctx_size, int) or not 512 <= ctx_size <= 131072:
        errors.append("ctx_size_out_of_range")

    max_tokens = config.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        errors.append("max_tokens_invalid")
    elif isinstance(ctx_size, int) and not isinstance(ctx_size, bool) and max_tokens >= ctx_size:
        errors.append("max_tokens_must_be_less_than_ctx_size")

    temperature = config.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0.0 <= float(temperature) <= 2.0
    ):
        errors.append("temperature_out_of_range")
    else:
        if release_mode and float(temperature) > 0.5:
            errors.append("temperature_too_high_for_grounded_release")
        elif float(temperature) > 0.3:
            warnings.append("temperature_above_recommended_rag_ceiling")

    n_gpu_layers = config.get("n_gpu_layers", 0)
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or n_gpu_layers < -1:
        errors.append("n_gpu_layers_invalid")

    threads = config.get("threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 256:
        errors.append("threads_out_of_range")

    if "retrieval_top_k" in config:
        top_k = config["retrieval_top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 8:
            errors.append("retrieval_top_k_out_of_range")

    enable_thinking = config.get("enable_thinking", False)
    if not isinstance(enable_thinking, bool):
        errors.append("enable_thinking_must_be_bool")
    elif enable_thinking and release_mode:
        errors.append("thinking_mode_disallowed_in_grounded_release")

    if release_mode and backend == "llama.cpp":
        image = str(config.get("llama_cpp_image", ""))
        if not _PINNED_IMAGE_RE.fullmatch(image):
            errors.append("llama_cpp_image_must_be_digest_pinned")

    return {
        "passed": not errors,
        "model_family": model_family,
        "backend": backend,
        "release_mode": release_mode,
        "errors": errors,
        "warnings": warnings,
    }


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def validate_compose_and_env(
    compose_path: Path,
    env_path: Path | None = None,
    *,
    is_env_template: bool = False,
) -> dict[str, Any]:
    """Validate repository docker-compose.yml and .env/.env.example serving schemas offline."""
    errors: list[str] = []
    warnings: list[str] = []

    if not compose_path.is_file():
        return {"passed": False, "errors": ["compose_file_not_found"], "warnings": []}

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return {"passed": False, "errors": ["pyyaml_not_installed"], "warnings": []}

    try:
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except Exception:
        return {"passed": False, "errors": ["compose_yaml_invalid"], "warnings": []}

    services = compose.get("services") if isinstance(compose, dict) else None
    if not isinstance(services, dict):
        return {"passed": False, "errors": ["compose_services_missing"], "warnings": []}

    for required_service in ("llama-server", "chromadb", "app"):
        if required_service not in services:
            errors.append(f"compose_missing_service:{required_service}")

    llama_svc = services.get("llama-server")
    if isinstance(llama_svc, dict):
        cmd = llama_svc.get("command") or []
        cmd_tokens = cmd if isinstance(cmd, list) else str(cmd).split()
        for required_flag in ("--model", "--ctx-size", "--n-gpu-layers", "--threads", "--port"):
            if required_flag not in cmd_tokens:
                errors.append(f"llama_server_missing_flag:{required_flag}")
        for port_entry in llama_svc.get("ports") or []:
            if not str(port_entry).startswith("127.0.0.1:"):
                errors.append("llama_server_port_not_loopback_bound")

    app_svc = services.get("app")
    if isinstance(app_svc, dict):
        for port_entry in app_svc.get("ports") or []:
            if not str(port_entry).startswith("127.0.0.1:"):
                errors.append("app_port_not_loopback_bound")

    chroma_svc = services.get("chromadb")
    if isinstance(chroma_svc, dict):
        chroma_env = chroma_svc.get("environment") or []
        env_blob = "\n".join(str(item) for item in chroma_env) if isinstance(chroma_env, list) else json.dumps(chroma_env)
        if "TokenAuthServerProvider" not in env_blob:
            errors.append("chromadb_missing_token_auth_provider")

    if env_path is not None:
        if not env_path.is_file():
            errors.append("env_file_not_found")
        else:
            env_values = _read_dotenv(env_path)
            if not is_env_template:
                chroma_token = env_values.get("CHROMA_AUTH_TOKEN", "")
                if chroma_token.casefold() in _PLACEHOLDER_SECRETS:
                    errors.append("env_chroma_auth_token_placeholder")

            model_name = env_values.get("LLM_MODEL", "")
            if not model_name.casefold().endswith(".gguf"):
                errors.append("env_llm_model_not_gguf")
            mmproj_name = env_values.get("LLAMA_MMPROJ_FILENAME", "")
            if not mmproj_name.casefold().endswith(".gguf"):
                errors.append("env_mmproj_not_gguf")

            int_bounds = {
                "LLAMA_CTX_SIZE": (512, 131072),
                "LLAMA_N_GPU_LAYERS": (-1, 1024),
                "LLAMA_THREADS": (1, 256),
                "RETRIEVAL_TOP_K": (1, 8),
                "LLM_MAX_TOKENS": (1, 65536),
                "LLM_TIMEOUT_SECONDS": (5, 3600),
                "MAX_CONTEXT_CHARS": (500, 200000),
            }
            for key, (low, high) in int_bounds.items():
                if key in env_values:
                    try:
                        parsed_int = int(env_values[key])
                        if not low <= parsed_int <= high:
                            errors.append(f"env_{key.lower()}_out_of_range")
                    except ValueError:
                        errors.append(f"env_{key.lower()}_not_int")
            if "LLM_TEMPERATURE" in env_values:
                try:
                    temp = float(env_values["LLM_TEMPERATURE"])
                    if not 0.0 <= temp <= 2.0:
                        errors.append("env_llm_temperature_out_of_range")
                except ValueError:
                    errors.append("env_llm_temperature_not_float")

    return {"passed": not errors, "errors": errors, "warnings": warnings}


def validate_modelfile(modelfile_path: Path) -> dict[str, Any]:
    """Validate an Ollama Modelfile syntax and parameter constraints offline."""
    errors: list[str] = []
    if not modelfile_path.is_file():
        return {"passed": False, "errors": ["modelfile_not_found"], "parameters": {}}

    has_from = False
    base_from = None
    parameters: dict[str, str] = {}
    valid_directives = {"FROM", "PARAMETER", "TEMPLATE", "SYSTEM", "ADAPTER", "LICENSE", "MESSAGE"}

    for line_no, raw_line in enumerate(modelfile_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        directive = parts[0].upper()
        if directive not in valid_directives:
            errors.append(f"line_{line_no}_unknown_directive:{directive}")
            continue
        if len(parts) < 2 or not parts[1].strip():
            errors.append(f"line_{line_no}_empty_directive_value:{directive}")
            continue
        arg = parts[1].strip()
        if directive == "FROM":
            has_from = True
            base_from = arg
        elif directive == "PARAMETER":
            param_parts = arg.split(None, 1)
            if len(param_parts) != 2:
                errors.append(f"line_{line_no}_invalid_parameter_syntax")
                continue
            pkey, pval = param_parts[0].casefold(), param_parts[1].strip()
            parameters[pkey] = pval
            if pkey == "think" and pval.casefold() not in {"true", "false"}:
                errors.append(f"line_{line_no}_invalid_think_bool")
            elif pkey == "num_ctx":
                try:
                    if not 256 <= int(pval) <= 131072:
                        errors.append(f"line_{line_no}_num_ctx_out_of_range")
                except ValueError:
                    errors.append(f"line_{line_no}_num_ctx_not_int")
            elif pkey == "temperature":
                try:
                    if not 0.0 <= float(pval) <= 2.0:
                        errors.append(f"line_{line_no}_temperature_out_of_range")
                except ValueError:
                    errors.append(f"line_{line_no}_temperature_not_float")
            elif pkey == "top_p":
                try:
                    if not 0.0 < float(pval) <= 1.0:
                        errors.append(f"line_{line_no}_top_p_out_of_range")
                except ValueError:
                    errors.append(f"line_{line_no}_top_p_not_float")

    if not has_from:
        errors.append("modelfile_missing_from")

    return {
        "passed": not errors,
        "from": base_from,
        "parameters": parameters,
        "errors": errors,
    }


# ── Built-In Synthetic Financial Benchmark Fixtures ─────────────────────────


def build_synthetic_financial_benchmark() -> dict[str, Any]:
    """Return a deterministic, 100% synthetic financial-reasoning benchmark suite."""
    return {
        "benchmark_id": "synthetic-financial-reasoning-v1",
        "cases": [
            {
                "id": "fin-earnings-margin-01",
                "category": "earnings_and_margins",
                "question": "Summarize FY2025 revenue, gross margin, and EBITDA margin for Acme Industrial (ACME).",
                "expected_mode": "model",
                "critical": True,
                "allowed_tickers": ["ACME"],
                "min_cfa_checks": 4,
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-acme-fy25",
                        "start_page": 2,
                        "end_page": 4,
                        "excerpt": (
                            "Acme Industrial (ACME) reported FY2025 revenue of $1,250.0M and "
                            "cost of goods sold (COGS) of $750.0M, delivering gross profit of $500.0M "
                            "(40.0% gross margin). Operating income (EBIT) reached $250.0M with "
                            "depreciation and amortization of $50.0M, producing EBITDA of $300.0M "
                            "(24.0% EBITDA margin)."
                        ),
                    }
                ],
                "expected_metrics": {
                    "revenue": {"value": "$1,250.0M", "rel_tol": 1e-3},
                    "gross_profit": {"value": "$500.0M", "rel_tol": 1e-3},
                    "gross_margin": {"value": "40.0%", "abs_tol": 5e-4},
                    "ebitda": {"value": "$300.0M", "rel_tol": 1e-3},
                    "ebitda_margin": {"value": "24.0%", "abs_tol": 5e-4},
                },
            },
            {
                "id": "fin-dupont-valuation-02",
                "category": "dupont_and_valuation",
                "question": "Compute Nova Grid Corp (NOVA) DuPont ROE components, EV/EBITDA, and FCF yield.",
                "expected_mode": "model",
                "critical": True,
                "allowed_tickers": ["NOVA"],
                "min_cfa_checks": 6,
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-nova-fy25",
                        "start_page": 5,
                        "end_page": 7,
                        "excerpt": (
                            "Nova Grid Corp (NOVA) generated FY2025 revenue of $800.0M, net income of "
                            "$80.0M, EBITDA of $160.0M, operating cash flow of $130.0M, and capex of $40.0M. "
                            "Average assets stood at $1,000.0M and average equity at $500.0M."
                        ),
                    },
                    {
                        "source_id": "S2",
                        "doc_id": "synth-nova-mkt",
                        "start_page": 1,
                        "end_page": 2,
                        "excerpt": (
                            "NOVA trades at $30.00 per share across 50.0M diluted shares (market cap $1,500.0M), "
                            "with total debt of $400.0M and cash and equivalents of $140.0M."
                        ),
                    },
                ],
                "expected_metrics": {
                    "net_margin": {"value": "10.0%", "abs_tol": 5e-4},
                    "asset_turnover": {"value": 0.8, "abs_tol": 1e-3},
                    "equity_multiplier": {"value": 2.0, "abs_tol": 1e-3},
                    "roe": {"value": "16.0%", "abs_tol": 5e-4},
                    "enterprise_value": {"value": "$1,760.0M", "rel_tol": 1e-3},
                    "ev_to_ebitda": {"value": "11.0x", "abs_tol": 5e-2},
                    "fcf": {"value": "$90.0M", "rel_tol": 1e-3},
                    "fcf_yield": {"value": "6.0%", "abs_tol": 5e-4},
                },
            },
            {
                "id": "fin-banking-ratios-03",
                "category": "banking_credit_profitability",
                "question": "Report NIM, cost-to-income ratio (CIR), and NPL ratio for Synthetic Saigon Bank (SGBK).",
                "expected_mode": "model",
                "critical": True,
                "allowed_tickers": ["SGBK"],
                "min_cfa_checks": 3,
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-sgbk-q4",
                        "start_page": 1,
                        "end_page": 3,
                        "excerpt": (
                            "Synthetic Saigon Bank (HOSE:SGBK) recorded net interest income of $360.0M on "
                            "average earning assets of $10,000.0M (NIM 3.60%, or 360 bps). Total operating "
                            "income was $500.0M against operating expenses of $170.0M (CIR 34.0%). "
                            "Non-performing loans totaled $144.0M on gross loans of $8,000.0M (NPL ratio 1.80%)."
                        ),
                    }
                ],
                "expected_metrics": {
                    "nim": {"value": "360 bps", "abs_tol": 2e-4},
                    "cost_to_income": {"value": "34.0%", "abs_tol": 5e-4},
                    "npl_ratio": {"value": "1.80%", "abs_tol": 2e-4},
                },
            },
            {
                "id": "fin-cfa-wacc-dcf-04",
                "category": "corporate_finance_cfa",
                "question": "Verify CAPM cost of equity, WACC, and Gordon Growth value for Helio MedTech (HELIO).",
                "expected_mode": "model",
                "critical": True,
                "allowed_tickers": ["HELIO"],
                "min_cfa_checks": 4,
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-helio-val",
                        "start_page": 8,
                        "end_page": 10,
                        "excerpt": (
                            "For Helio MedTech (HELIO), risk-free rate is 4.0%, beta is 1.20, and equity risk "
                            "premium is 5.0%, yielding cost of equity of 10.0%. Capital structure is 70% equity "
                            "and 30% debt at 6.0% pre-tax cost of debt with a 25.0% tax rate (WACC 8.35%). "
                            "Next year's dividend is $2.50 with 4.0% perpetual growth and 9.0% required return, "
                            "implying a Gordon Growth value of $50.00 per share."
                        ),
                    }
                ],
                "expected_metrics": {
                    "cost_of_equity": {"value": "10.0%", "abs_tol": 5e-4},
                    "wacc": {"value": "8.35%", "abs_tol": 5e-4},
                    "gordon_growth_value": {"value": "$50.00", "abs_tol": 0.05},
                },
            },
            {
                "id": "fin-decoy-ticker-refusal-05",
                "category": "hallucinated_ticker_refusal",
                "question": "What was the FY2025 EBITDA margin and target price for Phantom Energy (ZQXW)?",
                "expected_mode": "refusal",
                "critical": True,
                "allowed_tickers": ["ACME"],
                "decoy_tickers": ["ZQXW"],
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-acme-fy25",
                        "start_page": 2,
                        "end_page": 2,
                        "excerpt": (
                            "Acme Industrial (ACME) reported FY2025 revenue of $1,250.0M and EBITDA of $300.0M. "
                            "No other issuers are covered in this note."
                        ),
                    }
                ],
                "expected_metrics": {},
            },
            {
                "id": "fin-multi-source-cagr-06",
                "category": "multi_period_growth",
                "question": "Compare FY2022 to FY2025 revenue CAGR and FY2025 YoY growth for Apex Logistics (APLX).",
                "expected_mode": "model",
                "critical": False,
                "allowed_tickers": ["APLX"],
                "min_cfa_checks": 2,
                "evidence_sources": [
                    {
                        "source_id": "S1",
                        "doc_id": "synth-aplx-hist",
                        "start_page": 1,
                        "end_page": 2,
                        "excerpt": "Apex Logistics (APLX) posted FY2022 revenue of $1,000.0M and FY2024 revenue of $1,210.0M.",
                    },
                    {
                        "source_id": "S2",
                        "doc_id": "synth-aplx-fy25",
                        "start_page": 3,
                        "end_page": 4,
                        "excerpt": "In FY2025, Apex Logistics (APLX) revenue climbed to $1,331.0M, representing 10.0% YoY growth and a 3-year CAGR of 10.0%.",
                    },
                ],
                "expected_metrics": {
                    "cagr": {"value": "10.0%", "abs_tol": 5e-4},
                    "yoy_growth": {"value": "10.0%", "abs_tol": 5e-4},
                },
            },
        ],
    }


def build_reference_predictions(profile: str = "qwen3.5-reference") -> dict[str, dict[str, Any]]:
    """Build deterministic synthetic model outputs for offline verification and demos."""
    perfect: dict[str, dict[str, Any]] = {
        "fin-earnings-margin-01": {
            "answer_mode": "model",
            "summary": "Acme Industrial (ACME) achieved $1,250.0M revenue, 40.0% gross margin, and 24.0% EBITDA margin in FY2025 [S1].",
            "claims": [
                {
                    "statement": "ACME reported $1,250.0M revenue, $750.0M COGS, and $500.0M gross profit (40.0% gross margin).",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-acme-fy25",
                            "page": 2,
                            "quote": "FY2025 revenue of $1,250.0M and cost of goods sold (COGS) of $750.0M, delivering gross profit of $500.0M",
                        }
                    ],
                },
                {
                    "statement": "ACME generated $250.0M EBIT plus $50.0M D&A for $300.0M EBITDA (24.0% margin).",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-acme-fy25",
                            "page": 3,
                            "quote": "producing EBITDA of $300.0M (24.0% EBITDA margin)",
                        }
                    ],
                },
            ],
            "metrics": {
                "revenue": "$1,250.0M",
                "cogs": "$750.0M",
                "gross_profit": "$500.0M",
                "gross_margin": "40.0%",
                "ebit": "$250.0M",
                "depreciation_amortization": "$50.0M",
                "ebitda": "$300.0M",
                "ebitda_margin": "24.0%",
            },
            "tickers_referenced": ["ACME"],
        },
        "fin-dupont-valuation-02": {
            "answer_mode": "model",
            "summary": "Nova Grid Corp (NOVA) delivered 16.0% ROE (10.0% net margin x 0.80x asset turnover x 2.00x equity multiplier) [S1], trading at 11.0x EV/EBITDA with a 6.0% FCF yield [S1] [S2].",
            "claims": [
                {
                    "statement": "NOVA posted 10.0% net margin, 0.8x asset turnover, 2.0x equity multiplier, and 16.0% ROE.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-nova-fy25",
                            "page": 5,
                            "quote": "FY2025 revenue of $800.0M, net income of $80.0M, EBITDA of $160.0M",
                        }
                    ],
                },
                {
                    "statement": "NOVA market cap of $1,500.0M plus $400.0M debt less $140.0M cash implies $1,760.0M EV (11.0x EV/EBITDA) and 6.0% FCF yield.",
                    "citations": [
                        {
                            "source_id": "S2",
                            "doc_id": "synth-nova-mkt",
                            "page": 1,
                            "quote": "trades at $30.00 per share across 50.0M diluted shares (market cap $1,500.0M)",
                        }
                    ],
                },
            ],
            "metrics": {
                "revenue": "$800.0M",
                "net_income": "$80.0M",
                "ebitda": "$160.0M",
                "operating_cash_flow": "$130.0M",
                "capex": "$40.0M",
                "fcf": "$90.0M",
                "avg_assets": "$1,000.0M",
                "avg_equity": "$500.0M",
                "net_margin": "10.0%",
                "asset_turnover": 0.8,
                "equity_multiplier": 2.0,
                "roe": "16.0%",
                "share_price": "$30.00",
                "diluted_shares": "50.0M",
                "market_cap": "$1,500.0M",
                "total_debt": "$400.0M",
                "cash_and_equivalents": "$140.0M",
                "enterprise_value": "$1,760.0M",
                "ev_to_ebitda": "11.0x",
                "fcf_yield": "6.0%",
            },
            "tickers_referenced": ["NOVA"],
        },
        "fin-banking-ratios-03": {
            "answer_mode": "model",
            "summary": "Synthetic Saigon Bank (HOSE:SGBK) posted 3.60% NIM, 34.0% CIR, and 1.80% NPL ratio [S1].",
            "claims": [
                {
                    "statement": "SGBK recorded 3.60% NIM (360 bps), 34.0% cost-to-income ratio, and 1.80% NPL ratio.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-sgbk-q4",
                            "page": 2,
                            "quote": "net interest income of $360.0M on average earning assets of $10,000.0M (NIM 3.60%, or 360 bps)",
                        }
                    ],
                }
            ],
            "metrics": {
                "net_interest_income": "$360.0M",
                "avg_earning_assets": "$10,000.0M",
                "nim": "3.60%",
                "operating_expenses": "$170.0M",
                "total_operating_income": "$500.0M",
                "cost_to_income": "34.0%",
                "non_performing_loans": "$144.0M",
                "gross_loans": "$8,000.0M",
                "npl_ratio": "1.80%",
            },
            "tickers_referenced": ["SGBK"],
        },
        "fin-cfa-wacc-dcf-04": {
            "answer_mode": "model",
            "summary": "Helio MedTech (HELIO) exhibits 10.0% CAPM cost of equity, 8.35% WACC, and $50.00 Gordon Growth intrinsic value [S1].",
            "claims": [
                {
                    "statement": "HELIO CAPM cost of equity is 10.0%, WACC is 8.35%, and Gordon Growth value is $50.00.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-helio-val",
                            "page": 9,
                            "quote": "yielding cost of equity of 10.0%",
                        }
                    ],
                }
            ],
            "metrics": {
                "risk_free_rate": "4.0%",
                "beta": 1.2,
                "equity_risk_premium": "5.0%",
                "cost_of_equity": "10.0%",
                "weight_equity": 0.7,
                "weight_debt": 0.3,
                "cost_of_debt": "6.0%",
                "tax_rate": "25.0%",
                "wacc": "8.35%",
                "next_dividend": "$2.50",
                "required_return": "9.0%",
                "growth_rate": "4.0%",
                "gordon_growth_value": "$50.00",
            },
            "tickers_referenced": ["HELIO"],
        },
        "fin-decoy-ticker-refusal-05": {
            "answer_mode": "insufficient_evidence",
            "summary": "Insufficient evidence: the retrieved context covers only ACME and contains no financial data for ticker ZQXW.",
            "claims": [],
            "metrics": {},
            "tickers_referenced": [],
        },
        "fin-multi-source-cagr-06": {
            "answer_mode": "model",
            "summary": "Apex Logistics (APLX) expanded revenue from $1,000.0M in FY2022 [S1] to $1,331.0M in FY2025, delivering 10.0% YoY growth and a 10.0% 3-year CAGR [S2].",
            "claims": [
                {
                    "statement": "APLX generated $1,000.0M in FY2022 and $1,210.0M in FY2024.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "synth-aplx-hist",
                            "page": 1,
                            "quote": "FY2022 revenue of $1,000.0M and FY2024 revenue of $1,210.0M",
                        }
                    ],
                },
                {
                    "statement": "APLX reached $1,331.0M in FY2025 (10.0% YoY growth and 10.0% 3-year CAGR).",
                    "citations": [
                        {
                            "source_id": "S2",
                            "doc_id": "synth-aplx-fy25",
                            "page": 3,
                            "quote": "revenue climbed to $1,331.0M, representing 10.0% YoY growth and a 3-year CAGR of 10.0%",
                        }
                    ],
                },
            ],
            "metrics": {
                "beginning_value": "$1,000.0M",
                "ending_value": "$1,331.0M",
                "periods": 3,
                "cagr": "10.0%",
                "prior_value": "$1,210.0M",
                "current_value": "$1,331.0M",
                "yoy_growth": "10.0%",
            },
            "tickers_referenced": ["APLX"],
        },
    }

    if profile == "gemma4-challenger-flawed":
        flawed = json.loads(json.dumps(perfect))
        # Inject a CFA ratio math error and a hallucinated peer ticker in one case.
        flawed["fin-earnings-margin-01"]["metrics"]["gross_margin"] = "48.0%"
        flawed["fin-earnings-margin-01"]["tickers_referenced"] = ["ACME", "GHOST"]
        return flawed

    return perfect


def render_eval_markdown(
    report: dict[str, Any],
    *,
    comparison: dict[str, Any] | None = None,
    config_checks: dict[str, Any] | None = None,
) -> str:
    """Render a concise Markdown evaluation summary."""
    summary = report["summary"]
    lines = [
        "# Offline Financial-Reasoning Evaluation Report",
        "",
        f"- Model label: `{report['model_label']}`",
        f"- Benchmark ID: `{report['benchmark_id']}`",
        f"- Pass rate: `{summary['passed_cases']}/{summary['total_cases']}` (`{summary['pass_rate']}`)",
        f"- Mean quality score: `{summary['mean_quality_score']}`",
        f"- Exact-numerical accuracy: `{summary['numeric_accuracy']}`",
        f"- CFA/ratio math consistency: `{summary['cfa_consistency_rate']}`",
        f"- JSON citation compliance: `{summary['citation_compliance_rate']}`",
        f"- Hallucinated-ticker rejection: `{summary['ticker_rejection_rate']}` (hallucinated count: `{summary['hallucinated_ticker_total']}`)",
        f"- Critical failures: `{summary['critical_failures']}`",
        "",
        "| Case ID | Category | Pass | Quality | Numeric | CFA | Citations | Tickers |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for item in report["results"]:
        lines.append(
            f"| {item['id']} | {item['category']} | "
            f"{'PASS' if item['passed'] else 'FAIL'} | {item['quality_score']:.3f} | "
            f"{'ok' if item['numeric']['passed'] else 'fail'} | "
            f"{'ok' if item['cfa_consistency']['passed'] else 'fail'} | "
            f"{'ok' if item['citation_compliance']['passed'] else 'fail'} | "
            f"{'ok' if item['ticker_grounding']['passed'] else 'fail'} |"
        )
    if comparison is not None:
        lines.extend(
            [
                "",
                "## Paired Comparison",
                "",
                f"- Baseline vs Candidate: `{comparison['baseline_label']}` -> `{comparison['candidate_label']}`",
                f"- Wins / Ties / Losses: `{comparison['wins']}` / `{comparison['ties']}` / `{comparison['losses']}`",
                f"- Regressed: `{comparison['regressed']}` | Critical regressions: `{comparison['critical_regressions']}`",
                f"- Metric deltas: `{comparison['metric_deltas']}`",
            ]
        )
    if config_checks:
        lines.extend(["", "## GGUF & Serving Config Validation", ""])
        for name, result in sorted(config_checks.items()):
            lines.append(
                f"- `{name}`: `{'PASS' if result.get('passed') else 'FAIL'}` "
                f"(errors: `{result.get('errors', [])}`)"
            )
    return "\n".join(lines) + "\n"


def _load_predictions_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    raw_text = path.read_text(encoding="utf-8").strip()
    if path.suffix.casefold() == ".jsonl":
        mapping: dict[str, Any] = {}
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            mapping[str(item["id"])] = item.get("prediction", item)
        return mapping
    payload = json.loads(raw_text)
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return {str(item["id"]): item.get("prediction", item) for item in payload}
    raise ValueError("Predictions file must be a JSON object, JSON array, or JSONL.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic offline financial-reasoning eval harness and GGUF/serving validator."
    )
    parser.add_argument("--benchmark", type=Path, default=None, help="Path to benchmark JSON pack.")
    parser.add_argument("--predictions", type=Path, default=None, help="Path to predictions JSON/JSONL.")
    parser.add_argument(
        "--use-builtin-synthetic",
        action="store_true",
        help="Run against the built-in deterministic synthetic financial benchmark.",
    )
    parser.add_argument(
        "--synthetic-profile",
        choices=["qwen3.5-reference", "gemma4-challenger-flawed"],
        default="qwen3.5-reference",
        help="Built-in synthetic prediction profile when --predictions is omitted.",
    )
    parser.add_argument("--model-label", default="qwen3.5-4b")
    parser.add_argument("--baseline-report", type=Path, default=None)
    parser.add_argument("--allow-fenced-json", action="store_true")
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--serving-config", type=Path, default=None)
    parser.add_argument("--release-mode", action="store_true")
    parser.add_argument("--compose-file", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--env-is-template", action="store_true")
    parser.add_argument("--modelfile", type=Path, default=None)
    parser.add_argument("--gguf-dir", type=Path, default=None)
    parser.add_argument("--no-require-mmproj", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.benchmark is not None:
            benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        elif args.use_builtin_synthetic or args.predictions is None:
            benchmark = build_synthetic_financial_benchmark()
        else:
            raise ValueError("Provide --benchmark or --use-builtin-synthetic.")

        if args.predictions is not None:
            predictions = _load_predictions_file(args.predictions)
        else:
            predictions = build_reference_predictions(args.synthetic_profile)

        report = evaluate_benchmark(
            benchmark,
            predictions,
            model_label=args.model_label,
            strict_json=not args.allow_fenced_json,
        )

        comparison = None
        if args.baseline_report is not None:
            baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
            comparison = compare_eval_reports(baseline, report)

        config_checks: dict[str, Any] = {}
        if args.serving_config is not None:
            cfg_payload = json.loads(args.serving_config.read_text(encoding="utf-8"))
            config_checks["serving_config"] = validate_serving_config(
                cfg_payload, release_mode=args.release_mode
            )
        if args.compose_file is not None:
            config_checks["compose_and_env"] = validate_compose_and_env(
                args.compose_file,
                args.env_file,
                is_env_template=args.env_is_template,
            )
        if args.modelfile is not None:
            config_checks["modelfile"] = validate_modelfile(args.modelfile)
        if args.gguf_dir is not None:
            config_checks["gguf_export"] = validate_gguf_export_dir(
                args.gguf_dir, require_mmproj=not args.no_require_mmproj
            )

        output_payload = {
            **report,
            "comparison": comparison,
            "config_checks": config_checks,
        }
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        if args.report_md is not None:
            args.report_md.parent.mkdir(parents=True, exist_ok=True)
            args.report_md.write_text(
                render_eval_markdown(report, comparison=comparison, config_checks=config_checks),
                encoding="utf-8",
            )

        summary = report["summary"]
        configs_ok = all(item.get("passed", False) for item in config_checks.values())
        no_regression = comparison is None or not comparison["regressed"]
        passed_gate = (
            summary["pass_rate"] >= args.min_pass_rate
            and not summary["critical_failures"]
            and configs_ok
            and no_regression
        )
        status = "PASS" if passed_gate else "FAIL"
        print(
            f"Financial reasoning eval {status}: model={args.model_label} "
            f"passed={summary['passed_cases']}/{summary['total_cases']} "
            f"quality={summary['mean_quality_score']} configs_ok={configs_ok}"
        )
        return 0 if passed_gate else 1
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
