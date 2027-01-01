"""Offline Financial-Research Fine-Tuning Dataset Validator & Leakage Gate.

Deterministic, stdlib-only hygiene gate for Qwen3.5 and Gemma4 JSONL datasets
(chat, SFT, and DPO formats). Performs schema validation, exact and MinHash-LSH
near-duplicate detection, train/val/test chronological and entity/document-family
leakage checks, token-length budget profiling, and redacted PII/secret scanning.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys
from typing import Any, Iterable
import unicodedata


SCHEMA_VERSION = 1

SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "eval": "val",
    "dev": "val",
    "test": "test",
    "holdout": "test",
}

SPLIT_ORDER: dict[str, int] = {"train": 0, "val": 1, "test": 2}

VALID_CHAT_ROLES = {"system", "user", "assistant", "tool"}

MODEL_TEMPLATE_OVERHEAD: dict[str, tuple[int, int]] = {
    # (tokens_per_message_wrapper, conversation_fixed_overhead)
    "qwen3.5": (4, 2),
    "gemma4": (4, 2),
    "generic": (3, 2),
}

# Deterministic universal hash parameters over Mersenne prime 2^61 - 1.
_MERSENNE_PRIME = (1 << 61) - 1


def _build_hash_params(num_perm: int) -> tuple[tuple[int, int], ...]:
    params: list[tuple[int, int]] = []
    for index in range(num_perm):
        seed_bytes = hashlib.sha256(f"minhash-perm-{index}".encode("ascii")).digest()
        a = int.from_bytes(seed_bytes[:8], "little") % (_MERSENNE_PRIME - 1) + 1
        b = int.from_bytes(seed_bytes[8:16], "little") % _MERSENNE_PRIME
        params.append((a, b))
    return tuple(params)


_DEFAULT_HASH_PARAMS = _build_hash_params(64)

# Control-token and thinking-tag patterns relevant to Qwen3.5 & Gemma4.
_THINKING_TAG_RE = re.compile(r"</?think>|<\|\s*thought\s*\|>", re.IGNORECASE)
_CONTROL_TOKEN_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|im_start|>", "<|im_end|>"),
    ("<start_of_turn>", "<end_of_turn>"),
)

# Financial ticker / entity extraction patterns and acronym exclusions.
_EXCHANGE_TICKER_RE = re.compile(
    r"\b(?:NASDAQ|NYSE|AMEX|ARCA|HOSE|HNX|UPCOM|LSE|TYO|HKEX|SGX|TSX|ASX)\s*:\s*([A-Z0-9]{1,6}(?:\.[A-Z]{1,2})?)\b"
)
_CASHTAG_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])\$([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\b")
_LABELED_TICKER_RE = re.compile(
    r"\b(?:ticker|symbol)\s*[:=]\s*([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\b",
    re.IGNORECASE,
)

_FINANCIAL_ACRONYM_STOPWORDS = frozenset(
    {
        "API",
        "ARR",
        "ASP",
        "AUM",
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
        "MA",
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
        "QOQ",
        "RAG",
        "ROA",
        "ROAA",
        "ROE",
        "ROAE",
        "ROIC",
        "SEC",
        "SFT",
        "SG&A",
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

# Date parsing patterns.
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T\s].*)?$")
_YEAR_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_QUARTER_RE = re.compile(
    r"^(?:(\d{4})[-/\s]?Q([1-4])|Q([1-4])[-/\s]?(\d{4}))$",
    re.IGNORECASE,
)
_FY_RE = re.compile(r"^FY\s*(\d{4})$", re.IGNORECASE)
_QUARTER_END_MONTH_DAY = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}

# PII & secret detection regexes (constructed to avoid literal secret strings).
_PEM_PRIVATE_KEY_RE = re.compile(r"-{5}BEGIN (?:[A-Z ]+ )?PRIVATE KEY-{5}")
_TOKEN_PREFIXES = (
    "sk" + "_live_",
    "sk" + "_test_",
    "sk" + "-proj-",
    "sk" + "-",
    "pk" + "_live_",
    "gh" + "p_",
    "gh" + "o_",
    "gh" + "u_",
    "gh" + "s_",
    "github" + "_pat_",
    "hf" + "_",
    "xox" + "b-",
    "xox" + "p-",
    "xox" + "a-",
    "AI" + "za",
)
_TOKEN_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    + "|".join(re.escape(prefix) for prefix in _TOKEN_PREFIXES)
    + r")[A-Za-z0-9_-]{16,}\b"
)
_AWS_ACCESS_KEY_RE = re.compile(
    r"\b(?:" + "AK" + "IA|" + "AS" + "IA" + r")[0-9A-Z]{16}\b"
)
_JWT_RE = re.compile(
    r"\b" + "ey" + r"J[A-Za-z0-9_-]{10,}\." + "ey" + r"J[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
    r"private[_-]?key|secret[_-]?key|password|passwd|hf[_-]?token|"
    r"chroma[_-]?auth[_-]?token|bearer)\s*[:=]\s*['\"]?([A-Za-z0-9/+_.-]{8,})['\"]?",
    re.IGNORECASE,
)
_PLACEHOLDER_VALUES = frozenset(
    {
        "change-me",
        "changeme",
        "replace-me",
        "replace-with-a-long-random-token",
        "redacted",
        "example",
        "placeholder",
        "your-token-here",
        "your_api_key",
        "none",
        "null",
    }
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"
)
_SSN_RE = re.compile(r"(?<![A-Za-z0-9])(\d{3})-(\d{2})-(\d{4})(?![A-Za-z0-9])")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-](?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}"
    r"|\(\d{3}\)\s*\d{3}[-.\s]\d{4})(?!\d)"
)
_CREDIT_CARD_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d[ -]?){13,19}(?![A-Za-z0-9])")
_IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2}[A-Z0-9]{11,30})\b")

_OS_ROOT_DIRS = ("home", "Users", "var", "tmp", "srv", "root")
_LOCAL_PATH_RE = re.compile(
    r"(?:^|[\s\"'`(])(?:[A-Za-z]:[\\/][^/\s\"'`]+|/(?:"
    + "|".join(_OS_ROOT_DIRS)
    + r")/[^\s\"'`]+|\\\\[A-Za-z0-9._-]+\\[^\s\"'`]+)"
)
_PRIVATE_IPV4_RE = re.compile(
    r"(?<!\d)(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"|172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r"|192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?!\d)"
)

_TOKEN_CHUNK_RE = re.compile(
    r"[A-Za-zÀ-ỹ]+|\d+(?:[.,]\d+)?|[\u4e00-\u9fff]|[^\s\w]",
    re.UNICODE,
)


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration knobs for offline dataset validation and leakage gates."""

    dataset_format: str = "auto"
    model_family: str = "qwen3.5"
    max_seq_length: int = 1024
    min_target_tokens: int = 4
    near_dup_threshold: float = 0.85
    shingle_size: int = 5
    num_perm: int = 64
    num_bands: int = 16
    require_approved: bool = False
    allow_empty_assistant: bool = False
    disallow_thinking_tags: bool = True
    strict_entity_disjoint: bool = True
    strict_chronological: bool = True
    fail_on_sequence_overflow: bool = True
    fail_on_near_duplicates: bool = True
    max_cutoff_date: str | None = None

    def __post_init__(self) -> None:
        if self.dataset_format not in {"auto", "chat", "sft", "dpo"}:
            raise ValueError(f"Unsupported dataset_format: {self.dataset_format}")
        if self.model_family not in MODEL_TEMPLATE_OVERHEAD:
            raise ValueError(f"Unsupported model_family: {self.model_family}")
        if self.max_seq_length <= 0:
            raise ValueError("max_seq_length must be positive")
        if not 0.0 < self.near_dup_threshold <= 1.0:
            raise ValueError("near_dup_threshold must be in (0, 1]")
        if self.shingle_size < 1:
            raise ValueError("shingle_size must be >= 1")
        if self.num_perm <= 0 or self.num_bands <= 0 or self.num_perm % self.num_bands != 0:
            raise ValueError("num_perm must be a positive multiple of num_bands")


def normalize_text(text: str) -> str:
    """Canonicalize Unicode and whitespace for deterministic deduplication."""
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip().casefold()


def estimate_tokens(text: str, model_family: str = "qwen3.5") -> int:
    """Deterministic subword token estimator without external tokenizer files."""
    if not text:
        return 0
    total = 0
    for chunk in _TOKEN_CHUNK_RE.findall(text):
        if len(chunk) == 1:
            total += 1
        elif chunk[0].isdigit():
            # Digits split roughly 1-3 chars per BPE token across Qwen3.5/Gemma4.
            total += max(1, math.ceil(len(chunk) / 2.5))
        else:
            # Non-ASCII diacritic words (e.g. Vietnamese) average more subwords.
            non_ascii = any(ord(ch) > 127 for ch in chunk)
            divisor = 3.2 if non_ascii else 4.2
            if model_family == "gemma4":
                divisor += 0.2
            total += max(1, math.ceil(len(chunk) / divisor))
    return total


def detect_row_format(row: dict[str, Any]) -> str | None:
    """Detect whether a row is chat, DPO, or SFT format."""
    if "messages" in row:
        return "chat"
    if any(key in row for key in ("chosen", "rejected")):
        return "dpo"
    if any(key in row for key in ("instruction", "output", "prompt", "completion")):
        return "sft"
    return None


def _render_dpo_field(value: Any) -> tuple[str | None, bool]:
    """Extract text from a DPO string or list-of-messages field."""
    if isinstance(value, str):
        return value, True
    if isinstance(value, list) and value:
        parts: list[str] = []
        for item in value:
            if (
                not isinstance(item, dict)
                or item.get("role") not in VALID_CHAT_ROLES
                or not isinstance(item.get("content"), str)
            ):
                return None, False
            parts.append(item["content"])
        return "\n".join(parts), True
    return None, False


def _has_unbalanced_control_tokens(text: str) -> bool:
    for start_tok, end_tok in _CONTROL_TOKEN_PAIRS:
        starts = text.count(start_tok)
        ends = text.count(end_tok)
        if starts != ends or starts > 0 or ends > 0:
            return True
    return False


def validate_row_schema(
    row: dict[str, Any],
    expected_format: str,
    config: ValidationConfig,
) -> tuple[str | None, list[str], dict[str, str]]:
    """Validate chat/SFT/DPO row structure and return extracted text segments."""
    errors: list[str] = []
    detected = detect_row_format(row)
    target_format = detected if expected_format == "auto" else expected_format

    if target_format is None:
        return None, ["unknown_row_format"], {}
    if expected_format != "auto" and detected != expected_format:
        errors.append(f"format_mismatch_expected_{expected_format}")

    segments: dict[str, str] = {}

    if target_format == "chat":
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            errors.append("chat_messages_invalid")
            return target_format, errors, segments

        roles: list[str] = []
        prompt_parts: list[str] = []
        target_parts: list[str] = []
        for idx, message in enumerate(messages):
            if not isinstance(message, dict):
                errors.append("chat_message_not_object")
                return target_format, errors, segments
            role = message.get("role")
            content = message.get("content")
            if role not in VALID_CHAT_ROLES or not isinstance(content, str):
                errors.append("chat_message_role_or_content_invalid")
                return target_format, errors, segments
            if idx > 0 and role == "system":
                errors.append("chat_system_not_first")
            roles.append(role)
            if role == "assistant":
                target_parts.append(content)
            else:
                prompt_parts.append(content)

        if "user" not in roles or "assistant" not in roles:
            errors.append("chat_missing_user_or_assistant")
        if roles and roles[-1] != "assistant":
            errors.append("chat_must_end_with_assistant")

        prompt_text = "\n".join(prompt_parts)
        target_text = "\n".join(target_parts)
        if not prompt_text.strip():
            errors.append("chat_prompt_empty")
        if not config.allow_empty_assistant and not target_text.strip():
            errors.append("assistant_target_empty")

        segments = {
            "prompt": prompt_text,
            "target": target_text,
            "full": f"{prompt_text}\n{target_text}",
        }

    elif target_format == "sft":
        if "instruction" in row or "output" in row:
            instruction = row.get("instruction")
            extra_input = row.get("input", "")
            output = row.get("output")
            if not isinstance(instruction, str) or not instruction.strip():
                errors.append("sft_instruction_invalid")
                instruction = ""
            if extra_input is not None and not isinstance(extra_input, str):
                errors.append("sft_input_invalid")
                extra_input = ""
            if not isinstance(output, str):
                errors.append("sft_output_invalid")
                output = ""
            elif not config.allow_empty_assistant and not output.strip():
                errors.append("assistant_target_empty")
            prompt_text = f"{instruction}\n{extra_input}".strip() if extra_input else instruction
            target_text = output
        else:
            prompt = row.get("prompt")
            completion = row.get("completion")
            if not isinstance(prompt, str) or not prompt.strip():
                errors.append("sft_prompt_invalid")
                prompt = ""
            if not isinstance(completion, str):
                errors.append("sft_completion_invalid")
                completion = ""
            elif not config.allow_empty_assistant and not completion.strip():
                errors.append("assistant_target_empty")
            prompt_text = prompt
            target_text = completion

        segments = {
            "prompt": prompt_text,
            "target": target_text,
            "full": f"{prompt_text}\n{target_text}",
        }

    elif target_format == "dpo":
        prompt_text, prompt_ok = _render_dpo_field(row.get("prompt"))
        chosen_text, chosen_ok = _render_dpo_field(row.get("chosen"))
        rejected_text, rejected_ok = _render_dpo_field(row.get("rejected"))
        if not prompt_ok or not (prompt_text or "").strip():
            errors.append("dpo_prompt_invalid")
        if not chosen_ok or not (chosen_text or "").strip():
            errors.append("dpo_chosen_invalid")
        if not rejected_ok or not (rejected_text or "").strip():
            errors.append("dpo_rejected_invalid")
        if (
            chosen_ok
            and rejected_ok
            and chosen_text is not None
            and rejected_text is not None
            and normalize_text(chosen_text) == normalize_text(rejected_text)
        ):
            errors.append("dpo_chosen_equals_rejected")

        safe_prompt = prompt_text or ""
        safe_chosen = chosen_text or ""
        safe_rejected = rejected_text or ""
        segments = {
            "prompt": safe_prompt,
            "target": safe_chosen,
            "chosen": safe_chosen,
            "rejected": safe_rejected,
            "full": f"{safe_prompt}\n{safe_chosen}\n{safe_rejected}",
        }

    # Check control-token injection and disallowed thinking tags.
    combined_text = segments.get("full", "")
    if combined_text and _has_unbalanced_control_tokens(combined_text):
        errors.append("raw_control_token_detected")
    if config.disallow_thinking_tags and _THINKING_TAG_RE.search(segments.get("target", "")):
        errors.append("disallowed_thinking_tag_detected")

    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        errors.append("metadata_not_object")
    if config.require_approved:
        status = metadata.get("review_status") if isinstance(metadata, dict) else None
        if status != "approved":
            errors.append("review_status_not_approved")

    return target_format, errors, segments


def estimate_row_token_budget(
    row: dict[str, Any],
    detected_format: str | None,
    segments: dict[str, str],
    model_family: str = "qwen3.5",
) -> dict[str, int]:
    """Estimate prompt, target, and total rendered tokens for a dataset row."""
    per_msg_overhead, conv_overhead = MODEL_TEMPLATE_OVERHEAD[model_family]
    if detected_format == "chat" and isinstance(row.get("messages"), list):
        msg_count = len(row["messages"])
        overhead = msg_count * per_msg_overhead + conv_overhead
    elif detected_format == "dpo":
        overhead = 3 * per_msg_overhead + conv_overhead
    else:
        overhead = 2 * per_msg_overhead + conv_overhead

    prompt_tokens = estimate_tokens(segments.get("prompt", ""), model_family)
    target_tokens = estimate_tokens(segments.get("target", ""), model_family)
    if detected_format == "dpo":
        chosen_tokens = estimate_tokens(segments.get("chosen", ""), model_family)
        rejected_tokens = estimate_tokens(segments.get("rejected", ""), model_family)
        total_tokens = prompt_tokens + max(chosen_tokens, rejected_tokens) + overhead
        return {
            "prompt_tokens": prompt_tokens,
            "target_tokens": chosen_tokens,
            "chosen_tokens": chosen_tokens,
            "rejected_tokens": rejected_tokens,
            "total_tokens": total_tokens,
        }

    total_tokens = prompt_tokens + target_tokens + overhead
    return {
        "prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
        "total_tokens": total_tokens,
    }


def luhn_is_valid(digits: str) -> bool:
    """Validate payment-card digit sequences using the Luhn checksum."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        checksum += value
    return checksum % 10 == 0


def iban_is_valid(candidate: str) -> bool:
    """Validate IBAN strings using ISO 13616 mod-97 arithmetic."""
    compact = re.sub(r"\s+", "", candidate).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    remainder = 0
    for ch in expanded:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


def _iter_string_fields(value: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield prefix or "root", value
    elif isinstance(value, dict):
        for key, nested in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _iter_string_fields(nested, child)
    elif isinstance(value, list):
        for idx, nested in enumerate(value):
            child = f"{prefix}[{idx}]"
            yield from _iter_string_fields(nested, child)


def scan_pii_and_secrets(row: Any) -> list[dict[str, str]]:
    """Scan all string fields for secrets, PII, and private infrastructure leaks.

    Returns redacted finding descriptors only; matched values are never emitted.
    """
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def record(field: str, category: str, code: str) -> None:
        key = (field, code)
        if key not in seen:
            seen.add(key)
            findings.append({"field": field, "category": category, "code": code})

    for field, text in _iter_string_fields(row):
        if not text:
            continue
        if _PEM_PRIVATE_KEY_RE.search(text):
            record(field, "secret", "pem_private_key_detected")
        if _TOKEN_PREFIX_RE.search(text):
            record(field, "secret", "api_token_prefix_detected")
        if _AWS_ACCESS_KEY_RE.search(text):
            record(field, "secret", "aws_access_key_detected")
        if _JWT_RE.search(text):
            record(field, "secret", "jwt_token_detected")
        for match in _SECRET_ASSIGNMENT_RE.finditer(text):
            assigned = match.group(1).strip().casefold()
            if assigned not in _PLACEHOLDER_VALUES:
                record(field, "secret", "secret_assignment_detected")
                break
        if _EMAIL_RE.search(text):
            record(field, "pii", "email_address_detected")
        for match in _SSN_RE.finditer(text):
            area, group, serial = match.groups()
            if area not in {"000", "666"} and not area.startswith("9") and group != "00" and serial != "0000":
                record(field, "pii", "ssn_pattern_detected")
                break
        if _PHONE_RE.search(text):
            record(field, "pii", "phone_number_detected")
        for match in _CREDIT_CARD_RE.finditer(text):
            digits = re.sub(r"\D", "", match.group(0))
            if luhn_is_valid(digits):
                record(field, "pii", "payment_card_number_detected")
                break
        for match in _IBAN_RE.finditer(text):
            if iban_is_valid(match.group(1)):
                record(field, "pii", "iban_account_detected")
                break
        if _LOCAL_PATH_RE.search(text):
            record(field, "private_infra", "absolute_local_path_detected")
        if _PRIVATE_IPV4_RE.search(text):
            record(field, "private_infra", "private_ipv4_detected")

    return findings


def parse_financial_date(raw: Any) -> datetime | None:
    """Parse ISO-8601 dates, YYYY-MM, quarters (YYYY-Q1), or FYYYYY into UTC datetime."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    iso_match = _ISO_DATE_RE.match(text)
    if iso_match:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            try:
                year, month, day = (int(part) for part in iso_match.groups())
                return datetime(year, month, day, tzinfo=timezone.utc)
            except ValueError:
                return None

    ym_match = _YEAR_MONTH_RE.match(text)
    if ym_match:
        year, month = int(ym_match.group(1)), int(ym_match.group(2))
        if 1 <= month <= 12:
            return datetime(year, month, 1, tzinfo=timezone.utc)
        return None

    q_match = _QUARTER_RE.match(text)
    if q_match:
        if q_match.group(1):
            year, quarter = int(q_match.group(1)), int(q_match.group(2))
        else:
            quarter, year = int(q_match.group(3)), int(q_match.group(4))
        month, day = _QUARTER_END_MONTH_DAY[quarter]
        return datetime(year, month, day, tzinfo=timezone.utc)

    fy_match = _FY_RE.match(text)
    if fy_match:
        year = int(fy_match.group(1))
        return datetime(year, 12, 31, tzinfo=timezone.utc)

    return None


def extract_row_date(row: dict[str, Any]) -> tuple[datetime | None, bool]:
    """Extract row timestamp from top-level or metadata fields.

    Returns (parsed_datetime, had_unparseable_date_field).
    """
    date_keys = (
        "as_of_date",
        "report_date",
        "published_at",
        "fiscal_period_end",
        "date",
        "timestamp",
    )
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for container in (metadata, row):
        for key in date_keys:
            if key in container and container[key] not in (None, ""):
                parsed = parse_financial_date(container[key])
                if parsed is not None:
                    return parsed, False
                return None, True
    return None, False


def extract_split(row: dict[str, Any], default_split: str = "train") -> tuple[str, bool]:
    """Resolve canonical split name ('train', 'val', 'test') and validity."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    raw = metadata.get("split", row.get("split"))
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default_split, True
    if not isinstance(raw, str):
        return default_split, False
    canonical = SPLIT_ALIASES.get(raw.strip().casefold())
    if canonical is None:
        return default_split, False
    return canonical, True


def extract_entities(row: dict[str, Any], text: str) -> set[str]:
    """Extract issuer/entity/ticker identifiers from metadata and explicit text tags."""
    entities: set[str] = set()
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}

    single_keys = ("entity_id", "entity", "issuer", "company", "ticker")
    list_keys = ("entities", "tickers", "issuers")

    for container in (metadata, row):
        for key in single_keys:
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                entities.add(value.strip().upper())
        for key in list_keys:
            values = container.get(key)
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, str) and item.strip():
                        entities.add(item.strip().upper())

    for pattern in (_EXCHANGE_TICKER_RE, _CASHTAG_TICKER_RE, _LABELED_TICKER_RE):
        for match in pattern.finditer(text):
            symbol = match.group(1).strip().upper()
            if symbol and symbol not in _FINANCIAL_ACRONYM_STOPWORDS:
                entities.add(symbol)

    return entities


def compute_shingles(text: str, width: int = 5) -> set[str]:
    """Build deterministic word k-shingles (with graceful fallback on short text)."""
    tokens = re.findall(r"[a-z0-9à-ỹ]+", normalize_text(text))
    if not tokens:
        return set()
    effective_width = min(width, len(tokens))
    return {
        " ".join(tokens[idx : idx + effective_width])
        for idx in range(len(tokens) - effective_width + 1)
    }


def compute_minhash(
    shingles: set[str],
    num_perm: int = 64,
    hash_params: tuple[tuple[int, int], ...] | None = None,
) -> tuple[int, ...]:
    """Compute a deterministic MinHash signature over a shingle set."""
    if not shingles:
        return (0,) * num_perm
    params = (
        hash_params
        if hash_params is not None
        else (_DEFAULT_HASH_PARAMS if num_perm == 64 else _build_hash_params(num_perm))
    )
    base_hashes = [
        int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        % _MERSENNE_PRIME
        for shingle in sorted(shingles)
    ]
    signature: list[int] = []
    for a, b in params:
        min_hash = _MERSENNE_PRIME
        for h in base_hashes:
            candidate = (a * h + b) % _MERSENNE_PRIME
            if candidate < min_hash:
                min_hash = candidate
        signature.append(min_hash)
    return tuple(signature)


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    """Compute exact Jaccard similarity between two shingle sets."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _nearest_rank(values: list[int], percentile: int) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def _token_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "total": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(values),
        "total": sum(values),
        "min": min(values),
        "mean": round(mean(values), 2),
        "p50": _nearest_rank(values, 50),
        "p90": _nearest_rank(values, 90),
        "p95": _nearest_rank(values, 95),
        "p99": _nearest_rank(values, 99),
        "max": max(values),
    }


def _length_bucket(token_count: int) -> str:
    if token_count <= 256:
        return "0-256"
    if token_count <= 512:
        return "257-512"
    if token_count <= 1024:
        return "513-1024"
    if token_count <= 2048:
        return "1025-2048"
    if token_count <= 4096:
        return "2049-4096"
    return "4097+"


def validate_records(
    records: Iterable[dict[str, Any]],
    config: ValidationConfig | None = None,
) -> dict[str, Any]:
    """Run all offline dataset hygiene and leakage gates over an iterable of rows."""
    cfg = config or ValidationConfig()
    cutoff_dt = parse_financial_date(cfg.max_cutoff_date) if cfg.max_cutoff_date else None
    if cfg.max_cutoff_date and cutoff_dt is None:
        raise ValueError(f"Unparseable max_cutoff_date: {cfg.max_cutoff_date}")

    hash_params = (
        _DEFAULT_HASH_PARAMS if cfg.num_perm == 64 else _build_hash_params(cfg.num_perm)
    )
    rows_per_band = cfg.num_perm // cfg.num_bands

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    pii_secret_findings: list[dict[str, Any]] = []

    format_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    total_token_list: list[int] = []
    prompt_token_list: list[int] = []
    target_token_list: list[int] = []
    bucket_counts: Counter[str] = Counter()
    overflow_rows: list[int] = []
    short_target_rows: list[int] = []

    exact_full_index: dict[str, list[tuple[int, str]]] = defaultdict(list)
    prompt_to_targets: dict[str, set[str]] = defaultdict(set)

    # Structures for near-duplicate LSH and leakage detection.
    row_shingles: dict[int, set[str]] = {}
    row_splits: dict[int, str] = {}
    row_exact_hash: dict[int, str] = {}
    lsh_buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)

    split_docs: dict[str, set[str]] = defaultdict(set)
    split_families: dict[str, set[str]] = defaultdict(set)
    split_entities: dict[str, set[str]] = defaultdict(set)
    split_dates: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    entity_split_dates: dict[str, dict[str, list[tuple[datetime, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    valid_rows = 0
    total_rows = 0
    kept_row_indices: list[int] = []
    dropped_duplicate_rows: set[int] = set()

    for row_number, raw_row in enumerate(records, start=1):
        total_rows += 1
        if not isinstance(raw_row, dict):
            errors.append({"row": row_number, "code": "row_not_object"})
            continue
        if "_parse_error" in raw_row:
            errors.append({"row": row_number, "code": str(raw_row["_parse_error"])})
            continue

        # 1. PII and secret scanning (runs on every object row regardless of schema).
        row_leaks = scan_pii_and_secrets(raw_row)
        for leak in row_leaks:
            entry = {"row": row_number, **leak}
            pii_secret_findings.append(entry)
            errors.append(
                {
                    "row": row_number,
                    "code": leak["code"],
                    "category": leak["category"],
                    "field": leak["field"],
                }
            )

        # 2. Split & date metadata extraction.
        forced_split = raw_row.get("_forced_split")
        if isinstance(forced_split, str) and forced_split in SPLIT_ORDER:
            split_name = forced_split
            meta_split, meta_ok = extract_split(raw_row, default_split=forced_split)
            if not meta_ok:
                errors.append({"row": row_number, "code": "split_value_invalid"})
            elif meta_split != forced_split:
                warnings.append(
                    {
                        "row": row_number,
                        "code": "split_metadata_overridden_by_file",
                        "metadata_split": meta_split,
                        "file_split": forced_split,
                    }
                )
        else:
            default_split = str(raw_row.get("_default_split", "train"))
            split_name, split_ok = extract_split(raw_row, default_split=default_split)
            if not split_ok:
                errors.append({"row": row_number, "code": "split_value_invalid"})
        split_counts[split_name] += 1
        row_splits[row_number] = split_name

        row_date, bad_date = extract_row_date(raw_row)
        if bad_date:
            errors.append({"row": row_number, "code": "date_field_unparseable"})
        elif row_date is not None:
            split_dates[split_name].append((row_date, row_number))
            if cutoff_dt is not None and row_date > cutoff_dt:
                errors.append(
                    {
                        "row": row_number,
                        "code": "date_exceeds_cutoff",
                        "date": row_date.date().isoformat(),
                        "cutoff": cutoff_dt.date().isoformat(),
                    }
                )

        # 3. Schema validation.
        detected_format, schema_errors, segments = validate_row_schema(
            raw_row, cfg.dataset_format, cfg
        )
        if detected_format:
            format_counts[detected_format] += 1
        for code in schema_errors:
            errors.append({"row": row_number, "code": code})

        if not segments:
            continue
        if not schema_errors:
            valid_rows += 1

        # 4. Token-length budget distribution.
        budget = estimate_row_token_budget(
            raw_row, detected_format, segments, cfg.model_family
        )
        total_toks = budget["total_tokens"]
        prompt_toks = budget["prompt_tokens"]
        target_toks = budget["target_tokens"]
        total_token_list.append(total_toks)
        prompt_token_list.append(prompt_toks)
        target_token_list.append(target_toks)
        bucket_counts[_length_bucket(total_toks)] += 1

        if total_toks > cfg.max_seq_length:
            overflow_rows.append(row_number)
            issue = {
                "row": row_number,
                "code": "sequence_length_exceeds_budget",
                "estimated_tokens": total_toks,
                "max_seq_length": cfg.max_seq_length,
            }
            if cfg.fail_on_sequence_overflow:
                errors.append(issue)
            else:
                warnings.append(issue)

        if target_toks < cfg.min_target_tokens and not cfg.allow_empty_assistant:
            short_target_rows.append(row_number)
            warnings.append(
                {
                    "row": row_number,
                    "code": "target_below_min_tokens",
                    "estimated_target_tokens": target_toks,
                    "min_target_tokens": cfg.min_target_tokens,
                }
            )

        # 5. Exact deduplication & conflicting prompts.
        full_norm = normalize_text(segments["full"])
        prompt_norm = normalize_text(segments["prompt"])
        target_norm = normalize_text(segments["target"])
        full_digest = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
        row_exact_hash[row_number] = full_digest
        exact_full_index[full_digest].append((row_number, split_name))
        if prompt_norm:
            prompt_to_targets[prompt_norm].add(target_norm)

        # 6. Near-duplicate MinHash-LSH indexing.
        shingles = compute_shingles(segments["full"], width=cfg.shingle_size)
        row_shingles[row_number] = shingles
        signature = compute_minhash(
            shingles, num_perm=cfg.num_perm, hash_params=hash_params
        )
        for band_idx in range(cfg.num_bands):
            start = band_idx * rows_per_band
            band_key = (band_idx, signature[start : start + rows_per_band])
            lsh_buckets[band_key].append(row_number)

        # 7. Document, document-family, and entity indexing across splits.
        metadata = raw_row.get("metadata") if isinstance(raw_row.get("metadata"), dict) else {}
        doc_id = metadata.get("doc_id", raw_row.get("doc_id"))
        if isinstance(doc_id, str) and doc_id.strip():
            split_docs[split_name].add(doc_id.strip())
        family_id = metadata.get("document_family_id", raw_row.get("document_family_id"))
        if isinstance(family_id, str) and family_id.strip():
            split_families[split_name].add(family_id.strip())

        entities = extract_entities(raw_row, segments["full"])
        for entity in entities:
            split_entities[split_name].add(entity)
            if row_date is not None:
                entity_split_dates[entity][split_name].append((row_date, row_number))

    if total_rows == 0:
        errors.append({"row": None, "code": "dataset_empty"})

    # Evaluate exact duplicates and cross-split exact leakage.
    exact_dup_within_split = 0
    exact_cross_split_leaks: list[dict[str, Any]] = []
    exact_clusters = 0
    for entries in exact_full_index.values():
        if len(entries) <= 1:
            continue
        exact_clusters += 1
        anchor_row = entries[0][0]
        for dup_row, _ in entries[1:]:
            dropped_duplicate_rows.add(dup_row)
        splits_present = sorted({split for _, split in entries})
        if len(splits_present) > 1:
            exact_cross_split_leaks.append(
                {
                    "rows": [row_id for row_id, _ in entries],
                    "splits": splits_present,
                }
            )
            errors.append(
                {
                    "row": anchor_row,
                    "code": "cross_split_exact_duplicate_leakage",
                    "rows": [row_id for row_id, _ in entries],
                    "splits": splits_present,
                }
            )
        else:
            exact_dup_within_split += len(entries) - 1

    if exact_dup_within_split > 0:
        errors.append(
            {
                "row": None,
                "code": "within_split_exact_duplicates",
                "count": exact_dup_within_split,
            }
        )

    conflicting_prompts = sum(1 for targets in prompt_to_targets.values() if len(targets) > 1)
    if conflicting_prompts > 0:
        errors.append(
            {
                "row": None,
                "code": "conflicting_prompt_targets",
                "count": conflicting_prompts,
            }
        )

    # Evaluate MinHash-LSH candidate pairs with exact Jaccard verification.
    candidate_pairs: set[tuple[int, int]] = set()
    for bucket_rows in lsh_buckets.values():
        if len(bucket_rows) < 2:
            continue
        for i in range(len(bucket_rows)):
            left_row = bucket_rows[i]
            for j in range(i + 1, len(bucket_rows)):
                right_row = bucket_rows[j]
                pair = (left_row, right_row) if left_row < right_row else (right_row, left_row)
                candidate_pairs.add(pair)

    near_dup_pairs: list[dict[str, Any]] = []
    near_cross_split_leaks: list[dict[str, Any]] = []
    for left_row, right_row in sorted(candidate_pairs):
        if row_exact_hash.get(left_row) == row_exact_hash.get(right_row):
            continue
        sim = jaccard_similarity(row_shingles[left_row], row_shingles[right_row])
        if sim >= cfg.near_dup_threshold:
            left_split = row_splits[left_row]
            right_split = row_splits[right_row]
            record_pair = {
                "row_a": left_row,
                "row_b": right_row,
                "split_a": left_split,
                "split_b": right_split,
                "jaccard": round(sim, 4),
            }
            near_dup_pairs.append(record_pair)
            dropped_duplicate_rows.add(right_row)
            if left_split != right_split:
                near_cross_split_leaks.append(record_pair)
                errors.append(
                    {
                        "row": right_row,
                        "code": "cross_split_near_duplicate_leakage",
                        **record_pair,
                    }
                )

    within_split_near_dups = [
        pair for pair in near_dup_pairs if pair["split_a"] == pair["split_b"]
    ]
    if within_split_near_dups:
        issue = {
            "row": None,
            "code": "within_split_near_duplicates",
            "count": len(within_split_near_dups),
            "threshold": cfg.near_dup_threshold,
        }
        if cfg.fail_on_near_duplicates:
            errors.append(issue)
        else:
            warnings.append(issue)

    # Evaluate document, document-family, and entity leakage across splits.
    present_splits = sorted(split_counts.keys(), key=lambda s: SPLIT_ORDER.get(s, 99))
    doc_overlap: dict[str, list[str]] = {}
    family_overlap: dict[str, list[str]] = {}
    entity_overlap: dict[str, list[str]] = {}

    for i in range(len(present_splits)):
        for j in range(i + 1, len(present_splits)):
            s1, s2 = present_splits[i], present_splits[j]
            pair_label = f"{s1}_vs_{s2}"
            shared_docs = sorted(split_docs[s1] & split_docs[s2])
            if shared_docs:
                doc_overlap[pair_label] = shared_docs
                errors.append(
                    {
                        "row": None,
                        "code": "cross_split_doc_id_leakage",
                        "splits": [s1, s2],
                        "count": len(shared_docs),
                    }
                )
            shared_families = sorted(split_families[s1] & split_families[s2])
            if shared_families:
                family_overlap[pair_label] = shared_families
                errors.append(
                    {
                        "row": None,
                        "code": "cross_split_document_family_leakage",
                        "splits": [s1, s2],
                        "count": len(shared_families),
                    }
                )
            shared_entities = sorted(split_entities[s1] & split_entities[s2])
            if shared_entities:
                entity_overlap[pair_label] = shared_entities
                issue = {
                    "row": None,
                    "code": "cross_split_entity_leakage",
                    "splits": [s1, s2],
                    "entities": shared_entities,
                    "count": len(shared_entities),
                }
                if cfg.strict_entity_disjoint:
                    errors.append(issue)
                else:
                    warnings.append(issue)

    # Evaluate chronological leakage (global split ordering + per-entity ordering).
    chronological_violations: list[dict[str, Any]] = []
    ordered_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for earlier, later in ordered_pairs:
        if split_dates[earlier] and split_dates[later]:
            max_earlier, max_earlier_row = max(split_dates[earlier], key=lambda item: item[0])
            min_later, min_later_row = min(split_dates[later], key=lambda item: item[0])
            if max_earlier > min_later:
                violation = {
                    "scope": "global",
                    "earlier_split": earlier,
                    "later_split": later,
                    "max_earlier_date": max_earlier.date().isoformat(),
                    "max_earlier_row": max_earlier_row,
                    "min_later_date": min_later.date().isoformat(),
                    "min_later_row": min_later_row,
                }
                chronological_violations.append(violation)
                issue = {"row": min_later_row, "code": "chronological_leakage", **violation}
                if cfg.strict_chronological:
                    errors.append(issue)
                else:
                    warnings.append(issue)

    for entity, per_split in sorted(entity_split_dates.items()):
        for earlier, later in ordered_pairs:
            if per_split[earlier] and per_split[later]:
                max_earlier, max_earlier_row = max(per_split[earlier], key=lambda item: item[0])
                min_later, min_later_row = min(per_split[later], key=lambda item: item[0])
                if max_earlier > min_later:
                    violation = {
                        "scope": "entity",
                        "entity": entity,
                        "earlier_split": earlier,
                        "later_split": later,
                        "max_earlier_date": max_earlier.date().isoformat(),
                        "max_earlier_row": max_earlier_row,
                        "min_later_date": min_later.date().isoformat(),
                        "min_later_row": min_later_row,
                    }
                    chronological_violations.append(violation)
                    issue = {
                        "row": min_later_row,
                        "code": "chronological_leakage_per_entity",
                        **violation,
                    }
                    if cfg.strict_chronological:
                        errors.append(issue)
                    else:
                        warnings.append(issue)

    kept_row_indices = [
        row_num for row_num in range(1, total_rows + 1) if row_num not in dropped_duplicate_rows
    ]

    split_date_ranges = {
        split: {
            "min": min(d for d, _ in dates).date().isoformat(),
            "max": max(d for d, _ in dates).date().isoformat(),
            "dated_rows": len(dates),
        }
        for split, dates in sorted(split_dates.items())
        if dates
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "passed": len(errors) == 0,
        "config": asdict(cfg),
        "summary": {
            "rows_total": total_rows,
            "rows_schema_valid": valid_rows,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "formats": dict(sorted(format_counts.items())),
            "splits": dict(sorted(split_counts.items())),
            "dedup_kept_rows": len(kept_row_indices),
            "dedup_dropped_rows": len(dropped_duplicate_rows),
        },
        "deduplication": {
            "exact_duplicate_clusters": exact_clusters,
            "exact_duplicate_rows_within_split": exact_dup_within_split,
            "exact_cross_split_leaks": exact_cross_split_leaks,
            "conflicting_prompts": conflicting_prompts,
            "near_duplicate_threshold": cfg.near_dup_threshold,
            "near_duplicate_pairs_total": len(near_dup_pairs),
            "near_duplicate_pairs_within_split": len(within_split_near_dups),
            "near_duplicate_cross_split_leaks": near_cross_split_leaks,
            "near_duplicate_pairs": near_dup_pairs,
            "dropped_row_numbers": sorted(dropped_duplicate_rows),
        },
        "leakage": {
            "doc_id_overlap": doc_overlap,
            "document_family_overlap": family_overlap,
            "entity_overlap": entity_overlap,
            "chronological_violations": chronological_violations,
            "split_date_ranges": split_date_ranges,
            "split_entity_counts": {
                split: len(entities) for split, entities in sorted(split_entities.items())
            },
        },
        "token_budget": {
            "model_family": cfg.model_family,
            "max_seq_length": cfg.max_seq_length,
            "overflow_row_count": len(overflow_rows),
            "overflow_rows": overflow_rows,
            "short_target_row_count": len(short_target_rows),
            "total_tokens": _token_stats(total_token_list),
            "prompt_tokens": _token_stats(prompt_token_list),
            "target_tokens": _token_stats(target_token_list),
            "length_buckets": dict(sorted(bucket_counts.items())),
        },
        "pii_and_secrets": {
            "finding_count": len(pii_secret_findings),
            "by_category": dict(
                sorted(Counter(item["category"] for item in pii_secret_findings).items())
            ),
            "findings": pii_secret_findings,
        },
        "errors": errors,
        "warnings": warnings,
    }


def load_jsonl_rows(
    path: Path,
    default_split: str | None = None,
    *,
    forced_split: str | None = None,
) -> list[dict[str, Any]]:
    """Read a JSONL file into row dicts, preserving parse errors deterministically."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                rows.append({"_parse_error": "jsonl_blank_line"})
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                rows.append({"_parse_error": "jsonl_invalid_json"})
                continue
            if not isinstance(parsed, dict):
                rows.append({"_parse_error": "row_not_object"})
                continue
            if forced_split is not None or default_split is not None:
                copied = dict(parsed)
                if forced_split is not None:
                    copied["_forced_split"] = forced_split
                if default_split is not None:
                    copied["_default_split"] = default_split
                rows.append(copied)
            else:
                rows.append(parsed)
    return rows


def validate_dataset_files(
    input_path: Path | None = None,
    *,
    train_path: Path | None = None,
    val_path: Path | None = None,
    test_path: Path | None = None,
    config: ValidationConfig | None = None,
    write_deduped_path: Path | None = None,
) -> dict[str, Any]:
    """Load one or split-separated JSONL files, validate, and optionally write deduped rows."""
    rows: list[dict[str, Any]] = []
    if input_path is not None:
        rows.extend(load_jsonl_rows(input_path))
    if train_path is not None:
        rows.extend(load_jsonl_rows(train_path, forced_split="train"))
    if val_path is not None:
        rows.extend(load_jsonl_rows(val_path, forced_split="val"))
    if test_path is not None:
        rows.extend(load_jsonl_rows(test_path, forced_split="test"))

    if input_path is None and train_path is None and val_path is None and test_path is None:
        raise ValueError("Provide --input or at least one of --train-path/--val-path/--test-path.")

    report = validate_records(rows, config=config)

    if write_deduped_path is not None:
        dropped = set(report["deduplication"]["dropped_row_numbers"])
        write_deduped_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with write_deduped_path.open("w", encoding="utf-8") as handle:
            for idx, row in enumerate(rows, start=1):
                if idx in dropped or "_parse_error" in row:
                    continue
                clean_row = {
                    k: v
                    for k, v in row.items()
                    if k not in {"_default_split", "_forced_split"}
                }
                handle.write(json.dumps(clean_row, ensure_ascii=False) + "\n")
                written += 1
        report["deduplication"]["deduped_output_rows"] = written

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise, redacted Markdown summary suitable for CI or review logs."""
    summary = report["summary"]
    dedup = report["deduplication"]
    leakage = report["leakage"]
    budget = report["token_budget"]
    pii = report["pii_and_secrets"]
    total_stats = budget["total_tokens"]

    lines = [
        "# Offline Fine-Tuning Dataset Validation Report",
        "",
        f"- Gate status: `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- Rows total / schema-valid: `{summary['rows_total']}` / `{summary['rows_schema_valid']}`",
        f"- Errors / warnings: `{summary['error_count']}` / `{summary['warning_count']}`",
        f"- Detected formats: `{summary['formats']}`",
        f"- Splits: `{summary['splits']}`",
        f"- Model family / max seq length: `{budget['model_family']}` / `{budget['max_seq_length']}`",
        "",
        "## Deduplication & Leakage",
        "",
        f"- Exact duplicate clusters: `{dedup['exact_duplicate_clusters']}` "
        f"(within-split rows: `{dedup['exact_duplicate_rows_within_split']}`, "
        f"cross-split leaks: `{len(dedup['exact_cross_split_leaks'])}`)",
        f"- Near-duplicate pairs (Jaccard >= {dedup['near_duplicate_threshold']}): "
        f"`{dedup['near_duplicate_pairs_total']}` "
        f"(cross-split leaks: `{len(dedup['near_duplicate_cross_split_leaks'])}`)",
        f"- Conflicting prompt targets: `{dedup['conflicting_prompts']}`",
        f"- Doc ID overlaps: `{len(leakage['doc_id_overlap'])}` | "
        f"Document family overlaps: `{len(leakage['document_family_overlap'])}` | "
        f"Entity overlaps: `{len(leakage['entity_overlap'])}`",
        f"- Chronological violations: `{len(leakage['chronological_violations'])}`",
        "",
        "## Token-Length Budget",
        "",
        f"- Total tokens: `{total_stats['total']}` | Mean: `{total_stats['mean']}` | "
        f"p50: `{total_stats['p50']}` | p95: `{total_stats['p95']}` | "
        f"p99: `{total_stats['p99']}` | Max: `{total_stats['max']}`",
        f"- Overflow rows (> {budget['max_seq_length']}): `{budget['overflow_row_count']}`",
        f"- Length buckets: `{budget['length_buckets']}`",
        "",
        "## PII & Secret Hygiene",
        "",
        f"- Findings: `{pii['finding_count']}` | By category: `{pii['by_category']}`",
    ]
    if report["errors"]:
        lines.extend(["", "## Gate Errors (Redacted)", ""])
        for err in report["errors"][:50]:
            lines.append(f"- row={err.get('row')} code=`{err.get('code')}`")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline dataset hygiene, deduplication, leakage, token budget, and PII/secret gate."
    )
    parser.add_argument("--input", type=Path, default=None, help="Single JSONL dataset path.")
    parser.add_argument("--train-path", type=Path, default=None, help="Optional train split JSONL.")
    parser.add_argument("--val-path", type=Path, default=None, help="Optional val/eval split JSONL.")
    parser.add_argument("--test-path", type=Path, default=None, help="Optional test split JSONL.")
    parser.add_argument(
        "--format",
        dest="dataset_format",
        choices=["auto", "chat", "sft", "dpo"],
        default="auto",
        help="Dataset schema format (default: auto).",
    )
    parser.add_argument(
        "--model-family",
        choices=["qwen3.5", "gemma4", "generic"],
        default="qwen3.5",
        help="Target model family for token-budget estimation.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--min-target-tokens", type=int, default=4)
    parser.add_argument("--near-dup-threshold", type=float, default=0.85)
    parser.add_argument("--shingle-size", type=int, default=5)
    parser.add_argument("--require-approved", action="store_true")
    parser.add_argument("--allow-empty-assistant", action="store_true")
    parser.add_argument("--allow-thinking-tags", action="store_true")
    parser.add_argument("--allow-shared-entities-chronological", action="store_true")
    parser.add_argument("--allow-within-split-near-dups", action="store_true")
    parser.add_argument("--allow-sequence-overflow", action="store_true")
    parser.add_argument("--max-cutoff-date", default=None, help="Optional ISO cutoff date.")
    parser.add_argument("--write-deduped", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = ValidationConfig(
            dataset_format=args.dataset_format,
            model_family=args.model_family,
            max_seq_length=args.max_seq_length,
            min_target_tokens=args.min_target_tokens,
            near_dup_threshold=args.near_dup_threshold,
            shingle_size=args.shingle_size,
            require_approved=args.require_approved,
            allow_empty_assistant=args.allow_empty_assistant,
            disallow_thinking_tags=not args.allow_thinking_tags,
            strict_entity_disjoint=not args.allow_shared_entities_chronological,
            fail_on_sequence_overflow=not args.allow_sequence_overflow,
            fail_on_near_duplicates=not args.allow_within_split_near_dups,
            max_cutoff_date=args.max_cutoff_date,
        )
        report = validate_dataset_files(
            input_path=args.input,
            train_path=args.train_path,
            val_path=args.val_path,
            test_path=args.test_path,
            config=cfg,
            write_deduped_path=args.write_deduped,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(render_markdown_report(report), encoding="utf-8")

    summary = report["summary"]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"Dataset validation {status}: rows={summary['rows_total']} "
        f"errors={summary['error_count']} warnings={summary['warning_count']}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
