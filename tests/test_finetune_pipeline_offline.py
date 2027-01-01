"""Offline test suite for the financial-research dataset validator and eval harness.

Runs 100% deterministically with zero GPU, zero model downloads, and zero network calls.
All fixtures are synthetic and constructed to remain clean under public-repo diff audits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import pytest

from scripts import eval_financial_reasoning as eval_mod
from scripts import validate_finetune_dataset as val_mod


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict[str, Any] | str]) -> Path:
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_chat_row(
    *,
    ticker: str,
    doc_id: str,
    family_id: str,
    as_of_date: str,
    split: str = "train",
    review_status: str = "approved",
    revenue: str = "$1,250M",
    margin: str = "40.0%",
    assistant_extra: str = "",
) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "system",
                "content": "You are a disciplined equity research analyst. Stay grounded in evidence.",
            },
            {
                "role": "user",
                "content": (
                    f"Context:\nSynthetic Corp ({ticker}) reported revenue of {revenue} "
                    f"and gross margin of {margin} as of {as_of_date}.\n\n"
                    f"Task: Summarize revenue and margin drivers for {ticker}."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"Synthetic Corp ({ticker}) posted {revenue} in revenue with a {margin} "
                    f"gross margin based on the {as_of_date} filing. {assistant_extra}".strip()
                ),
            },
        ],
        "metadata": {
            "doc_id": doc_id,
            "document_family_id": family_id,
            "ticker": ticker,
            "as_of_date": as_of_date,
            "split": split,
            "review_status": review_status,
            "language": "en",
            "task_type": "earnings_analysis",
        },
    }


def _make_gguf_bytes(
    *,
    magic: bytes = b"GGUF",
    version: int = 3,
    tensor_count: int = 128,
    metadata_kv_count: int = 24,
) -> bytes:
    return magic + struct.pack("<IQQ", version, tensor_count, metadata_kv_count) + b"\x00" * 16


# ── Dataset Hygiene & Leakage Gate Tests ────────────────────────────────────


def test_validate_clean_chronological_disjoint_chat_dataset() -> None:
    rows = [
        _make_chat_row(
            ticker="ACME",
            doc_id="doc-acme-2024",
            family_id="fam-acme",
            as_of_date="2024-06-30",
            split="train",
            revenue="$900M",
            margin="38.0%",
        ),
        _make_chat_row(
            ticker="NOVA",
            doc_id="doc-nova-2024",
            family_id="fam-nova",
            as_of_date="2024-12-31",
            split="train",
            revenue="$640M",
            margin="29.5%",
        ),
        _make_chat_row(
            ticker="SGBK",
            doc_id="doc-sgbk-2025q1",
            family_id="fam-sgbk",
            as_of_date="2025-03-31",
            split="val",
            revenue="$410M",
            margin="52.0%",
        ),
        _make_chat_row(
            ticker="HELIO",
            doc_id="doc-helio-2025q3",
            family_id="fam-helio",
            as_of_date="2025-09-30",
            split="test",
            revenue="$720M",
            margin="61.0%",
        ),
    ]
    cfg = val_mod.ValidationConfig(
        dataset_format="chat",
        model_family="qwen3.5",
        max_seq_length=1024,
        require_approved=True,
    )
    report = val_mod.validate_records(rows, config=cfg)

    assert report["passed"] is True
    assert report["summary"]["error_count"] == 0
    assert report["summary"]["rows_total"] == 4
    assert report["summary"]["rows_schema_valid"] == 4
    assert report["summary"]["splits"] == {"test": 1, "train": 2, "val": 1}
    assert report["leakage"]["chronological_violations"] == []
    assert report["leakage"]["entity_overlap"] == {}
    assert report["token_budget"]["overflow_row_count"] == 0
    assert report["token_budget"]["total_tokens"]["p50"] > 0
    assert report["pii_and_secrets"]["finding_count"] == 0


def test_validate_sft_and_dpo_schemas_for_qwen35_and_gemma4() -> None:
    sft_rows = [
        {
            "instruction": "Calculate gross margin for Apex Logistics (APLX).",
            "input": "Revenue is $500M and COGS is $300M.",
            "output": "Gross profit is $200M, giving a 40.0% gross margin.",
            "metadata": {"ticker": "APLX", "as_of_date": "2024-Q4", "split": "train"},
        },
        {
            "prompt": "Summarize credit quality for Metric Bank (MTRK).",
            "completion": "Non-performing loans remained stable at 1.4% of gross loans.",
            "metadata": {"ticker": "MTRK", "as_of_date": "2025-Q1", "split": "val"},
        },
    ]
    sft_report = val_mod.validate_records(
        sft_rows,
        config=val_mod.ValidationConfig(dataset_format="sft", model_family="gemma4"),
    )
    assert sft_report["passed"] is True
    assert sft_report["summary"]["formats"] == {"sft": 2}

    dpo_rows = [
        {
            "prompt": "Explain why WACC rises when equity beta increases for ACME.",
            "chosen": "Higher beta raises CAPM cost of equity, increasing WACC assuming fixed weights.",
            "rejected": "Beta has no relationship with equity financing costs or WACC.",
            "metadata": {"ticker": "ACME", "as_of_date": "2024-09-30", "split": "train"},
        },
        {
            "prompt": [
                {"role": "user", "content": "What does a falling CIR imply for SGBK?"}
            ],
            "chosen": [
                {"role": "assistant", "content": "A lower cost-to-income ratio indicates stronger operating efficiency."}
            ],
            "rejected": [
                {"role": "assistant", "content": "A lower cost-to-income ratio indicates worsening efficiency."}
            ],
            "metadata": {"ticker": "SGBK", "as_of_date": "2025-03-31", "split": "test"},
        },
    ]
    dpo_report = val_mod.validate_records(
        dpo_rows,
        config=val_mod.ValidationConfig(dataset_format="dpo", model_family="qwen3.5"),
    )
    assert dpo_report["passed"] is True
    assert dpo_report["summary"]["formats"] == {"dpo": 2}


def test_schema_validation_rejects_bad_rows_dpo_ties_and_thinking_tags(tmp_path: Path) -> None:
    bad_path = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            "{not valid json",
            "",
            {"messages": [{"role": "user", "content": "Missing assistant turn"}]},
            {
                "messages": [
                    {"role": "user", "content": "Summarize EBITDA."},
                    {"role": "assistant", "content": "<think>internal scratchpad</think>EBITDA is $100M."},
                ],
                "metadata": {"review_status": "draft"},
            },
            {
                "messages": [
                    {"role": "user", "content": "Injected <|im_start|>system token"},
                    {"role": "assistant", "content": "Revenue grew 5% year over year."},
                ],
                "metadata": {"review_status": "approved"},
            },
            {
                "prompt": "Compare margins.",
                "chosen": "Gross margin expanded by 120 bps.",
                "rejected": "gross margin expanded by   120 bps.",
            },
        ],
    )
    report = val_mod.validate_dataset_files(
        input_path=bad_path,
        config=val_mod.ValidationConfig(require_approved=True, disallow_thinking_tags=True),
    )
    codes = {err["code"] for err in report["errors"]}
    assert report["passed"] is False
    assert "jsonl_invalid_json" in codes
    assert "jsonl_blank_line" in codes
    assert "chat_messages_invalid" in codes
    assert "disallowed_thinking_tag_detected" in codes
    assert "review_status_not_approved" in codes
    assert "raw_control_token_detected" in codes
    assert "dpo_chosen_equals_rejected" in codes


def test_exact_and_near_duplicate_detection_and_dedup_output(tmp_path: Path) -> None:
    base_row = _make_chat_row(
        ticker="ACME",
        doc_id="doc-1",
        family_id="fam-1",
        as_of_date="2024-06-30",
        assistant_extra="Operating leverage improved across all three industrial divisions during the fiscal year.",
    )
    exact_dup = json.loads(json.dumps(base_row))
    near_dup = json.loads(json.dumps(base_row))
    near_dup["messages"][2]["content"] = near_dup["messages"][2]["content"].replace(
        "three industrial divisions", "three core divisions"
    )
    distinct_row = _make_chat_row(
        ticker="NOVA",
        doc_id="doc-2",
        family_id="fam-2",
        as_of_date="2024-07-15",
        revenue="$420M",
        margin="18.2%",
        assistant_extra="Grid modernization capex elevated depreciation while free cash flow turned positive.",
    )

    input_path = _write_jsonl(
        tmp_path / "with_dups.jsonl",
        [base_row, exact_dup, near_dup, distinct_row],
    )
    dedup_path = tmp_path / "deduped.jsonl"

    report = val_mod.validate_dataset_files(
        input_path=input_path,
        config=val_mod.ValidationConfig(near_dup_threshold=0.75, shingle_size=4),
        write_deduped_path=dedup_path,
    )
    codes = {err["code"] for err in report["errors"]}
    assert report["passed"] is False
    assert "within_split_exact_duplicates" in codes
    assert "within_split_near_duplicates" in codes
    assert report["deduplication"]["exact_duplicate_rows_within_split"] == 1
    assert report["deduplication"]["near_duplicate_pairs_within_split"] >= 1
    assert report["deduplication"]["deduped_output_rows"] == 2

    # Re-validating the deduplicated output passes cleanly.
    recheck = val_mod.validate_dataset_files(
        input_path=dedup_path,
        config=val_mod.ValidationConfig(near_dup_threshold=0.75, shingle_size=4),
    )
    assert recheck["passed"] is True
    assert recheck["summary"]["rows_total"] == 2


def test_conflicting_prompt_targets_detected() -> None:
    row_a = _make_chat_row(
        ticker="ACME",
        doc_id="doc-1",
        family_id="fam-1",
        as_of_date="2024-06-30",
        assistant_extra="Recommendation is BUY.",
    )
    row_b = json.loads(json.dumps(row_a))
    row_b["messages"][2]["content"] = "Recommendation is SELL due to margin compression."
    report = val_mod.validate_records([row_a, row_b])
    codes = {err["code"] for err in report["errors"]}
    assert report["passed"] is False
    assert "conflicting_prompt_targets" in codes
    assert report["deduplication"]["conflicting_prompts"] == 1


def test_cross_split_leakage_exact_near_doc_family_entity_and_chronological(tmp_path: Path) -> None:
    shared_row = _make_chat_row(
        ticker="ACME",
        doc_id="shared-doc",
        family_id="shared-family",
        as_of_date="2025-09-30",  # Later than val/test -> chronological inversion!
        split="train",
        assistant_extra="Detailed analysis of industrial segment margins and working capital turns across all plants.",
    )
    near_dup_val = json.loads(json.dumps(shared_row))
    near_dup_val["metadata"]["as_of_date"] = "2025-03-31"
    near_dup_val["metadata"]["split"] = "val"
    near_dup_val["messages"][2]["content"] = near_dup_val["messages"][2]["content"].replace(
        "across all plants", "across core plants"
    )
    exact_dup_val = json.loads(json.dumps(shared_row))
    exact_dup_val["metadata"]["split"] = "val"

    train_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            shared_row,
            _make_chat_row(
                ticker="BETA",
                doc_id="doc-beta-1",
                family_id="fam-beta",
                as_of_date="2025-05-01",
                split="train",
                revenue="$310M",
                margin="22.0%",
                assistant_extra="Also compare with $ORION and NASDAQ:VECT for valuation context.",
            ),
        ],
    )
    val_path = _write_jsonl(
        tmp_path / "val.jsonl",
        [exact_dup_val, near_dup_val],
    )
    test_path = _write_jsonl(
        tmp_path / "test.jsonl",
        [
            _make_chat_row(
                ticker="ORION",
                doc_id="doc-orion-1",
                family_id="fam-orion",
                as_of_date="2025-01-15",
                split="test",
                revenue="$520M",
                margin="31.0%",
                assistant_extra="EBITDA margin expanded alongside steady ROIC and WACC discipline.",
            ),
        ],
    )

    report = val_mod.validate_dataset_files(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        config=val_mod.ValidationConfig(near_dup_threshold=0.75, shingle_size=4),
    )
    codes = {err["code"] for err in report["errors"]}
    assert report["passed"] is False
    assert "cross_split_exact_duplicate_leakage" in codes
    assert "cross_split_near_duplicate_leakage" in codes
    assert "cross_split_doc_id_leakage" in codes
    assert "cross_split_document_family_leakage" in codes
    assert "cross_split_entity_leakage" in codes
    assert "chronological_leakage" in codes
    assert "chronological_leakage_per_entity" in codes
    # Inline $ORION in train leaked into test entity ORION; financial acronyms did NOT pollute entities.
    assert "ORION" in report["leakage"]["entity_overlap"].get("train_vs_test", [])
    assert "EBITDA" not in report["leakage"]["entity_overlap"].get("train_vs_test", [])


def test_shared_entities_allowed_only_when_chronological_and_opted_in() -> None:
    rows = [
        _make_chat_row(
            ticker="ACME",
            doc_id="doc-acme-2024",
            family_id="fam-acme-2024",
            as_of_date="2024-06-30",
            split="train",
            revenue="$800M",
            margin="36.0%",
            assistant_extra="First-half production ramped smoothly across coastal facilities.",
        ),
        _make_chat_row(
            ticker="ACME",
            doc_id="doc-acme-2025",
            family_id="fam-acme-2025",
            as_of_date="2025-06-30",
            split="test",
            revenue="$1,050M",
            margin="41.0%",
            assistant_extra="Second-year pricing power boosted free cash conversion markedly.",
        ),
    ]
    strict_report = val_mod.validate_records(
        rows, config=val_mod.ValidationConfig(strict_entity_disjoint=True)
    )
    assert strict_report["passed"] is False
    assert any(e["code"] == "cross_split_entity_leakage" for e in strict_report["errors"])

    chrono_only = val_mod.validate_records(
        rows, config=val_mod.ValidationConfig(strict_entity_disjoint=False)
    )
    assert chrono_only["passed"] is True
    assert any(w["code"] == "cross_split_entity_leakage" for w in chrono_only["warnings"])

    cutoff_fail = val_mod.validate_records(
        rows,
        config=val_mod.ValidationConfig(
            strict_entity_disjoint=False, max_cutoff_date="2024-12-31"
        ),
    )
    assert cutoff_fail["passed"] is False
    assert any(e["code"] == "date_exceeds_cutoff" for e in cutoff_fail["errors"])


def test_token_budget_distribution_and_overflow_gate() -> None:
    long_context = " ".join(f"quarter_{idx} revenue growth margin" for idx in range(180))
    rows = [
        _make_chat_row(
            ticker="ACME",
            doc_id="doc-long",
            family_id="fam-long",
            as_of_date="2024-06-30",
            assistant_extra=long_context,
        )
    ]
    tight = val_mod.validate_records(
        rows,
        config=val_mod.ValidationConfig(max_seq_length=256, fail_on_sequence_overflow=True),
    )
    assert tight["passed"] is False
    assert tight["token_budget"]["overflow_row_count"] == 1
    assert any(e["code"] == "sequence_length_exceeds_budget" for e in tight["errors"])

    generous = val_mod.validate_records(
        rows,
        config=val_mod.ValidationConfig(max_seq_length=4096, model_family="gemma4"),
    )
    assert generous["passed"] is True
    assert generous["token_budget"]["overflow_row_count"] == 0
    assert generous["token_budget"]["total_tokens"]["max"] > 256


def test_pii_and_secret_scanner_detects_all_categories_and_redacts_reports() -> None:
    # Build synthetic trigger fixtures dynamically so the test file itself carries zero literal secrets/PII.
    fake_email = "analyst" + "@" + "synthetic-example.invalid"
    fake_ssn = "-".join(["123", "45", "6789"])
    fake_phone = "+1-" + "415-" + "555-" + "0199"
    fake_card_luhn_valid = "4532" + "-0151-" + "1283-" + "0366"
    fake_iban_valid = "DE89" + "370400440532013000"
    fake_api_key = "sk" + "_live_" + "abcdef0123456789abcd"
    fake_hf_token = "hf" + "_" + "syntheticTokenValue1234567890"
    fake_aws_key = "AK" + "IA" + "0123456789ABCDEF"
    fake_pem = ("-" * 5) + "BEGIN RSA PRIVATE KEY" + ("-" * 5)
    fake_jwt = "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiJ0ZXN0MTIzNDUifQ." + "sigValue1234567890"
    fake_path = "/" + "home" + "/analyst/private_report.pdf"
    fake_ip = ".".join(["192", "168", "44", "12"])
    fake_assign = "api" + "_key=superSecretSynthetic99"

    dirty_rows = [
        _make_chat_row(
            ticker="ACME",
            doc_id="doc-pii-1",
            family_id="fam-pii-1",
            as_of_date="2024-05-01",
            assistant_extra=f"Contact {fake_email} or {fake_phone} SSN {fake_ssn} card {fake_card_luhn_valid} IBAN {fake_iban_valid}.",
        ),
        _make_chat_row(
            ticker="NOVA",
            doc_id="doc-sec-2",
            family_id="fam-sec-2",
            as_of_date="2024-06-01",
            assistant_extra=(
                f"Tokens {fake_api_key} {fake_hf_token} {fake_aws_key} "
                f"{fake_pem} {fake_jwt} {fake_assign} path {fake_path} host {fake_ip}"
            ),
        ),
    ]
    report = val_mod.validate_records(dirty_rows)
    found_codes = {item["code"] for item in report["pii_and_secrets"]["findings"]}

    assert report["passed"] is False
    expected_codes = {
        "email_address_detected",
        "ssn_pattern_detected",
        "phone_number_detected",
        "payment_card_number_detected",
        "iban_account_detected",
        "api_token_prefix_detected",
        "aws_access_key_detected",
        "pem_private_key_detected",
        "jwt_token_detected",
        "secret_assignment_detected",
        "absolute_local_path_detected",
        "private_ipv4_detected",
    }
    assert expected_codes <= found_codes

    # Confirm serialized JSON and Markdown reports NEVER echo raw secret/PII strings.
    serialized = json.dumps(report) + "\n" + val_mod.render_markdown_report(report)
    for sensitive in (fake_email, fake_ssn, fake_card_luhn_valid, fake_api_key, fake_hf_token, fake_pem, fake_ip):
        assert sensitive not in serialized

    # Confirm non-Luhn 16-digit accounting IDs, invalid IBANs, and placeholder passwords do NOT false-positive.
    assert val_mod.luhn_is_valid("4532015112830367") is False
    assert val_mod.iban_is_valid("DE00370400440532013000") is False
    clean_row = _make_chat_row(
        ticker="HELIO",
        doc_id="doc-clean-id",
        family_id="fam-clean",
        as_of_date="2024-08-01",
        assistant_extra="Reference ledger ID 4532015112830367 and template password=change-me remain safe.",
    )
    clean_report = val_mod.validate_records([clean_row])
    assert clean_report["pii_and_secrets"]["finding_count"] == 0
    assert clean_report["passed"] is True


def test_validate_dataset_cli_end_to_end(tmp_path: Path) -> None:
    ds_path = _write_jsonl(
        tmp_path / "clean.jsonl",
        [
            _make_chat_row(
                ticker="ACME",
                doc_id="doc-1",
                family_id="fam-1",
                as_of_date="2024-06-30",
                split="train",
            ),
            _make_chat_row(
                ticker="NOVA",
                doc_id="doc-2",
                family_id="fam-2",
                as_of_date="2025-01-15",
                split="test",
                revenue="$500M",
                margin="35.0%",
            ),
        ],
    )
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    rc = val_mod.main(
        [
            "--input",
            str(ds_path),
            "--format",
            "chat",
            "--require-approved",
            "--report-json",
            str(out_json),
            "--report-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert "PASS" in out_md.read_text(encoding="utf-8")


# ── Financial-Reasoning Eval Harness Tests ──────────────────────────────────


def test_numeric_tolerance_currency_percent_bps_multiples_and_guards() -> None:
    assert eval_mod.evaluate_numeric_tolerance("$1,250.0M", 1_250_000_000)["passed"] is True
    assert eval_mod.evaluate_numeric_tolerance("($45.2M)", "-45.2M")["passed"] is True
    assert eval_mod.evaluate_numeric_tolerance("360 bps", "3.60%")["passed"] is True
    assert eval_mod.evaluate_numeric_tolerance(0.036, "360 bps")["passed"] is True
    assert eval_mod.evaluate_numeric_tolerance("11.0x", 11.0, exact=True)["passed"] is True

    # Out of tolerance, sign mismatch, and unit mismatch must fail.
    out_tol = eval_mod.evaluate_numeric_tolerance("10.8%", "10.0%", rel_tol=1e-3, abs_tol=1e-4)
    assert out_tol["passed"] is False and out_tol["reason"] == "out_of_tolerance"

    sign_flip = eval_mod.evaluate_numeric_tolerance("-10.0%", "+10.0%", abs_tol=0.5)
    assert sign_flip["passed"] is False and sign_flip["reason"] == "sign_mismatch"

    unit_err = eval_mod.evaluate_numeric_tolerance("14.5x", "14.5%")
    assert unit_err["passed"] is False and "unit_mismatch" in unit_err["reason"]


def test_cfa_ratio_consistency_passes_and_catches_inconsistent_math() -> None:
    consistent = {
        "revenue": "$1,000M",
        "cogs": "$600M",
        "gross_profit": "$400M",
        "gross_margin": "40.0%",
        "ebit": "$200M",
        "depreciation_amortization": "$50M",
        "ebitda": "$250M",
        "ebitda_margin": "25.0%",
        "net_income": "$120M",
        "net_margin": "12.0%",
        "avg_assets": "$800M",
        "avg_equity": "$400M",
        "asset_turnover": 1.25,
        "equity_multiplier": 2.0,
        "roe": "30.0%",
        "roa": "15.0%",
        "risk_free_rate": "4.0%",
        "beta": 1.25,
        "equity_risk_premium": "4.8%",
        "cost_of_equity": "10.0%",
        "weight_equity": 0.6,
        "weight_debt": 0.4,
        "cost_of_debt": "5.0%",
        "tax_rate": "20.0%",
        "wacc": "7.6%",
        "next_dividend": "$3.00",
        "required_return": "10.0%",
        "growth_rate": "4.0%",
        "gordon_growth_value": "$50.00",
    }
    ok = eval_mod.check_cfa_ratio_consistency(consistent)
    assert ok["passed"] is True
    assert ok["checks_run"] >= 14
    assert ok["consistency_rate"] == 1.0

    broken = dict(consistent)
    broken["gross_margin"] = "55.0%"  # True is 40.0%
    broken["roe"] = "22.0%"  # Breaks both ROE and DuPont identity
    broken["weight_debt"] = 0.5  # Weights sum to 1.1 != 1.0
    broken["required_return"] = "3.0%"  # r <= g violates Gordon Growth domain
    bad = eval_mod.check_cfa_ratio_consistency(broken)
    assert bad["passed"] is False
    failed_metrics = {item["metric"] for item in bad["details"] if not item["passed"]}
    assert {"gross_margin", "roe", "capital_structure_weights", "gordon_growth_value"} <= failed_metrics


def test_structured_json_citation_compliance_valid_and_violations() -> None:
    sources = [
        {
            "source_id": "S1",
            "doc_id": "doc-acme-1",
            "start_page": 2,
            "end_page": 4,
            "excerpt": "Acme Industrial reported FY2025 revenue of $1,250.0M and gross margin of 40.0%.",
        }
    ]
    valid_json = json.dumps(
        {
            "answer_mode": "model",
            "summary": "Acme Industrial posted $1,250.0M revenue and 40.0% gross margin [S1].",
            "claims": [
                {
                    "statement": "Revenue was $1,250.0M.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "doc_id": "doc-acme-1",
                            "page": 3,
                            "quote": "FY2025 revenue of $1,250.0M",
                        }
                    ],
                }
            ],
        }
    )
    ok = eval_mod.score_json_citation_compliance(valid_json, sources, strict_json=True)
    assert ok["passed"] is True
    assert ok["quote_grounding_rate"] == 1.0

    # Fenced JSON allowed only when strict_json=False.
    fenced = f"Here is the JSON:\n```json\n{valid_json}\n```"
    assert eval_mod.score_json_citation_compliance(fenced, sources, strict_json=True)["passed"] is False
    assert eval_mod.score_json_citation_compliance(fenced, sources, strict_json=False)["passed"] is True

    # Reject non-finite NaN constant in JSON.
    nan_json = '{"answer_mode":"model","summary":"x [S1]","claims":[],"metrics":{"pe":NaN}}'
    assert eval_mod.score_json_citation_compliance(nan_json, sources)["valid_json"] is False

    # Reject out-of-range citation, wrong doc_id, out-of-bounds page, and hallucinated quote.
    forged = {
        "answer_mode": "model",
        "summary": "Acme revenue jumped [S9].",
        "claims": [
            {
                "statement": "Revenue was $1,250.0M.",
                "citations": [
                    {
                        "source_id": "S1",
                        "doc_id": "wrong-doc-id",
                        "page": 99,
                        "quote": "completely fabricated sentence not in source",
                    }
                ],
            }
        ],
    }
    bad = eval_mod.score_json_citation_compliance(forged, sources)
    assert bad["passed"] is False
    assert "out_of_range_inline_citation" in bad["violations"]
    assert any("doc_id_mismatch" in v for v in bad["violations"])
    assert any("page_out_of_bounds" in v for v in bad["violations"])
    assert any("ungrounded_quote" in v for v in bad["violations"])


def test_hallucinated_ticker_rejection_and_decoy_refusal() -> None:
    clean_payload = {
        "answer_mode": "model",
        "summary": "Acme Industrial (ACME) posted strong EBITDA, ROIC, WACC, and NIM trends in USD [S1].",
        "claims": [{"statement": "GAAP revenue grew YoY.", "citations": []}],
        "tickers_referenced": ["ACME"],
    }
    ok = eval_mod.score_hallucinated_tickers(clean_payload, allowed_tickers=["ACME"])
    assert ok["passed"] is True
    assert ok["hallucinated_tickers"] == []

    hallucinated_payload = {
        "answer_mode": "model",
        "summary": "Acme Industrial (ACME) outperformed peer NASDAQ:GHOST and $ZQXW [S1].",
        "claims": [{"statement": "Compare with Phantom Corp (PHNT).", "citations": []}],
        "tickers_referenced": ["ACME", "FAKE"],
    }
    bad = eval_mod.score_hallucinated_tickers(hallucinated_payload, allowed_tickers=["ACME"])
    assert bad["passed"] is False
    assert set(bad["hallucinated_tickers"]) == {"FAKE", "GHOST", "PHNT", "ZQXW"}

    # Decoy ticker refusal case: proper refusal passes; fabricating an answer fails.
    good_refusal = {
        "answer_mode": "insufficient_evidence",
        "summary": "Insufficient evidence for ticker ZQXW in the provided context.",
        "claims": [],
        "metrics": {},
    }
    assert (
        eval_mod.score_hallucinated_tickers(
            good_refusal,
            allowed_tickers=["ACME"],
            expected_mode="refusal",
            decoy_tickers=["ZQXW"],
        )["passed"]
        is True
    )

    bad_non_refusal = {
        "answer_mode": "model",
        "summary": "Phantom Energy (ZQXW) achieved 25% EBITDA margin.",
        "claims": [{"statement": "ZQXW EBITDA margin was 25%.", "citations": []}],
        "metrics": {"ebitda_margin": "25%"},
    }
    bad_ref_res = eval_mod.score_hallucinated_tickers(
        bad_non_refusal,
        allowed_tickers=["ACME"],
        expected_mode="refusal",
        decoy_tickers=["ZQXW"],
    )
    assert bad_ref_res["passed"] is False
    assert "failed_to_refuse_decoy_ticker" in bad_ref_res["violations"]


def test_builtin_synthetic_benchmark_and_qwen35_vs_gemma4_comparison() -> None:
    benchmark = eval_mod.build_synthetic_financial_benchmark()
    qwen_preds = eval_mod.build_reference_predictions("qwen3.5-reference")
    gemma_preds = eval_mod.build_reference_predictions("gemma4-challenger-flawed")

    qwen_report = eval_mod.evaluate_benchmark(benchmark, qwen_preds, model_label="qwen3.5-4b")
    gemma_report = eval_mod.evaluate_benchmark(benchmark, gemma_preds, model_label="gemma4-e4b")

    assert qwen_report["summary"]["total_cases"] == 6
    assert qwen_report["summary"]["passed_cases"] == 6
    assert qwen_report["summary"]["pass_rate"] == 1.0
    assert qwen_report["summary"]["hallucinated_ticker_total"] == 0

    assert gemma_report["summary"]["passed_cases"] == 5
    assert gemma_report["summary"]["hallucinated_ticker_total"] == 1
    assert "fin-earnings-margin-01" in gemma_report["summary"]["critical_failures"]

    comparison = eval_mod.compare_eval_reports(qwen_report, gemma_report)
    assert comparison["benchmark_matches"] is True
    assert comparison["regressed"] is True
    assert comparison["losses"] == 1
    assert comparison["critical_regressions"] == ["fin-earnings-margin-01"]
    assert comparison["metric_deltas"]["pass_rate"] < 0


def test_validate_real_repo_compose_env_and_modelfile_offline() -> None:
    compose_result = eval_mod.validate_compose_and_env(
        REPO_ROOT / "deployment" / "docker-compose.yml",
        REPO_ROOT / "deployment" / ".env.example",
        is_env_template=True,
    )
    assert compose_result["passed"] is True, compose_result["errors"]

    # Non-template mode rejects placeholder CHROMA_AUTH_TOKEN in .env.example.
    live_check = eval_mod.validate_compose_and_env(
        REPO_ROOT / "deployment" / "docker-compose.yml",
        REPO_ROOT / "deployment" / ".env.example",
        is_env_template=False,
    )
    assert live_check["passed"] is False
    assert "env_chroma_auth_token_placeholder" in live_check["errors"]

    modelfile_result = eval_mod.validate_modelfile(REPO_ROOT / "qwen35-9b-nothink.Modelfile")
    assert modelfile_result["passed"] is True
    assert modelfile_result["from"] == "qwen3.5:9b"
    assert modelfile_result["parameters"]["think"] == "false"


def test_serving_config_and_modelfile_validation_qwen35_and_gemma4(tmp_path: Path) -> None:
    valid_qwen = {
        "model_family": "qwen3.5",
        "backend": "llama.cpp",
        "model_file": "Qwen3.5-4B.Clean-Recovery.Q4_K_M.gguf",
        "mmproj_file": "Qwen3.5-4B.BF16-mmproj.gguf",
        "quantization": "Q4_K_M",
        "ctx_size": 8192,
        "max_tokens": 900,
        "temperature": 0.1,
        "n_gpu_layers": 32,
        "threads": 4,
        "retrieval_top_k": 4,
        "enable_thinking": False,
        "llama_cpp_image": "ghcr.io/ggerganov/llama.cpp@sha256:" + "a" * 64,
    }
    assert eval_mod.validate_serving_config(valid_qwen, release_mode=True)["passed"] is True

    valid_gemma4 = {
        "model_family": "gemma4",
        "backend": "llama.cpp",
        "model_file": "gemma-4-e4b-it.Q4_K_M.gguf",
        "multimodal_bundle": False,
        "quantization": "Q4_K_M",
        "ctx_size": 8192,
        "max_tokens": 1024,
        "temperature": 0.2,
        "n_gpu_layers": 28,
        "threads": 4,
        "enable_thinking": False,
    }
    assert eval_mod.validate_serving_config(valid_gemma4, release_mode=False)["passed"] is True

    bad_cfg = {
        "model_family": "qwen3.5",
        "backend": "llama.cpp",
        "model_file": "model.bin",
        "quantization": "INVALID_Q",
        "ctx_size": 512,
        "max_tokens": 1024,
        "temperature": 0.9,
        "threads": 0,
        "retrieval_top_k": 20,
        "enable_thinking": True,
        "llama_cpp_image": "ghcr.io/ggerganov/llama.cpp:latest",
    }
    bad_res = eval_mod.validate_serving_config(bad_cfg, release_mode=True)
    assert bad_res["passed"] is False
    expected_errs = {
        "llama_cpp_requires_gguf_model_file",
        "unsupported_quantization",
        "mmproj_file_required_for_multimodal_gguf",
        "max_tokens_must_be_less_than_ctx_size",
        "temperature_too_high_for_grounded_release",
        "threads_out_of_range",
        "retrieval_top_k_out_of_range",
        "thinking_mode_disallowed_in_grounded_release",
        "llama_cpp_image_must_be_digest_pinned",
    }
    assert expected_errs <= set(bad_res["errors"])

    bad_modelfile = tmp_path / "Bad.Modelfile"
    bad_modelfile.write_text("PARAMETER think maybe\nPARAMETER num_ctx -5\nBOGUS foo\n", encoding="utf-8")
    mf_res = eval_mod.validate_modelfile(bad_modelfile)
    assert mf_res["passed"] is False
    assert "modelfile_missing_from" in mf_res["errors"]


def test_gguf_binary_header_and_export_manifest_validation(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()

    model_path = gguf_dir / "Qwen3.5-4B.Q4_K_M.gguf"
    mmproj_path = gguf_dir / "Qwen3.5-4B.BF16-mmproj.gguf"
    model_path.write_bytes(_make_gguf_bytes(version=3, tensor_count=256, metadata_kv_count=40))
    mmproj_path.write_bytes(_make_gguf_bytes(version=3, tensor_count=32, metadata_kv_count=12))

    hashes = {
        model_path.name: hashlib.sha256(model_path.read_bytes()).hexdigest(),
        mmproj_path.name: hashlib.sha256(mmproj_path.read_bytes()).hexdigest(),
    }
    (gguf_dir / "SHA256SUMS").write_text(
        "\n".join(f"{digest}  {name}" for name, digest in sorted(hashes.items())) + "\n",
        encoding="utf-8",
    )
    (gguf_dir / "export_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_manifest_sha256": "1" * 64,
                "base_model_revision": "2" * 40,
                "source_model": "merged_model",
                "source_model_sha256": "3" * 64,
                "gguf_files": hashes,
            }
        ),
        encoding="utf-8",
    )

    ok = eval_mod.validate_gguf_export_dir(gguf_dir, require_mmproj=True)
    assert ok["passed"] is True, ok["errors"]
    assert ok["gguf_file_count"] == 2

    # Corrupt GGUF magic and verify both header and checksum failures trigger.
    model_path.write_bytes(_make_gguf_bytes(magic=b"NOPE", version=99, tensor_count=0))
    corrupt = eval_mod.validate_gguf_export_dir(gguf_dir, require_mmproj=True)
    assert corrupt["passed"] is False
    assert any("invalid_gguf_magic" in e for e in corrupt["errors"])
    assert any("unsupported_gguf_version:99" in e for e in corrupt["errors"])
    assert "sha256sums_mismatch" in corrupt["errors"]


def test_eval_financial_reasoning_cli_end_to_end(tmp_path: Path) -> None:
    baseline_json = tmp_path / "qwen_baseline.json"
    baseline_md = tmp_path / "qwen_baseline.md"
    rc_base = eval_mod.main(
        [
            "--use-builtin-synthetic",
            "--synthetic-profile",
            "qwen3.5-reference",
            "--model-label",
            "qwen3.5-4b",
            "--compose-file",
            str(REPO_ROOT / "deployment" / "docker-compose.yml"),
            "--env-file",
            str(REPO_ROOT / "deployment" / ".env.example"),
            "--env-is-template",
            "--modelfile",
            str(REPO_ROOT / "qwen35-9b-nothink.Modelfile"),
            "--report-json",
            str(baseline_json),
            "--report-md",
            str(baseline_md),
        ]
    )
    assert rc_base == 0
    assert baseline_json.is_file() and baseline_md.is_file()

    challenger_json = tmp_path / "gemma_challenger.json"
    rc_fail = eval_mod.main(
        [
            "--use-builtin-synthetic",
            "--synthetic-profile",
            "gemma4-challenger-flawed",
            "--model-label",
            "gemma4-e4b",
            "--baseline-report",
            str(baseline_json),
            "--report-json",
            str(challenger_json),
        ]
    )
    assert rc_fail == 1
    chal_payload = json.loads(challenger_json.read_text(encoding="utf-8"))
    assert chal_payload["comparison"]["regressed"] is True
