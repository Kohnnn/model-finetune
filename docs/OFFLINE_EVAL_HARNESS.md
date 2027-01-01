# Offline Financial-Research Dataset Validator & Eval Harness

This document describes the deterministic, zero-GPU, zero-network validation and evaluation harness for Qwen3.5 and Gemma4 financial-research fine-tuning workflows in `Kohnnn/model-finetune`.

It complements the existing release-time tools (`finetune/audit_dataset.py`, `deployment/evaluate_claim_ledger.py`, and `finetune/validate_release.py`) by adding fast pre-training dataset hygiene/leakage gates and offline financial-reasoning & serving-config verification that run in CI or on any workstation without GPU hardware, model weight downloads, or external APIs.

## Architecture

```text
+--------------------------+      +--------------------------------------+
| SFT / Chat / DPO JSONL   | ---> | scripts/validate_finetune_dataset.py |
| (single or split files)  |      |  - Schema & control-token gate       |
+--------------------------+      |  - Exact & MinHash-LSH dedup         |
                                  |  - Chronological & entity leakage    |
                                  |  - Qwen3.5 / Gemma4 token budgets    |
                                  |  - Redacted PII / secret scanner     |
                                  +--------------------------------------+

+--------------------------+      +--------------------------------------+
| Synthetic or held-out    | ---> | scripts/eval_financial_reasoning.py  |
| benchmark + predictions  |      |  - Exact-numerical tolerance         |
| + GGUF / serving configs |      |  - CFA & banking ratio consistency   |
+--------------------------+      |  - Structured JSON citation grounding|
                                  |  - Hallucinated-ticker rejection     |
                                  |  - GGUF / Compose / Modelfile schema |
                                  +--------------------------------------+
```

## 1. Dataset Hygiene & Leakage Gate (`scripts/validate_finetune_dataset.py`)

### Supported Formats
- **Chat** (`--format chat`): `{"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": "..."}], "metadata": {...}}`
- **SFT** (`--format sft`): `{"instruction": "...", "input": "...", "output": "..."}` or `{"prompt": "...", "completion": "..."}`
- **DPO** (`--format dpo`): `{"prompt": ..., "chosen": ..., "rejected": ...}` (string or message-list values; rejects identical `chosen` and `rejected`)
- **Auto** (`--format auto`, default): detects each row's schema automatically.

### Checks Enforced
1. **Schema & Control-Token Hygiene**:
   - Validates JSONL framing, required roles/fields, non-empty assistant completions (unless `--allow-empty-assistant`), and optional `metadata.review_status == "approved"` (`--require-approved`).
   - Flags raw ChatML / Gemma4 control tokens (`<|im_start|>`, `<|im_end|>`, `<start_of_turn>`, `<end_of_turn>`) embedded in row content and `<think>` blocks (unless `--allow-thinking-tags`).
2. **Exact & Near-Duplicate Deduplication**:
   - Detects exact duplicates on canonical NFKC whitespace-normalized text and conflicting assistant targets for identical prompts.
   - Uses deterministic 64-permutation MinHash with 16-band LSH candidate generation and exact Jaccard verification (`--near-dup-threshold`, default `0.85`) to catch paraphrased/minor-edit duplicates.
   - Optionally writes a deterministically deduplicated dataset via `--write-deduped`.
3. **Train / Val / Test Leakage Detection**:
   - Accepts either separate files (`--train-path`, `--val-path`, `--test-path`) or a single file with `split` / `metadata.split` (`train`, `val`/`eval`, `test`).
   - Blocks cross-split exact duplicates, near-duplicates, shared `doc_id`, shared `document_family_id`, and shared entities/tickers (extracted from metadata plus exchange-qualified, cashtag, and labeled ticker expressions while ignoring financial acronyms such as `EBITDA`, `WACC`, `ROIC`, `NIM`, `NPL`).
   - Enforces global and per-entity chronological ordering (`train <= val <= test`) across ISO-8601 dates, `YYYY-MM`, `YYYY-Q[1-4]`, and `FYYYYY`, plus optional `--max-cutoff-date`.
   - Pass `--allow-shared-entities-chronological` only for intentional forward-in-time issuer splits where chronological non-inversion remains strictly enforced.
4. **Token-Length Budget Distribution**:
   - Deterministic subword token estimator calibrated for `qwen3.5` and `gemma4` (including chat template overhead and Vietnamese diacritic weighting).
   - Emits `min`, `mean`, `p50`, `p90`, `p95`, `p99`, `max`, histogram buckets, and fails rows exceeding `--max-seq-length` (matching `finetune/train.py`'s no-truncation rule).
5. **Redacted PII & Secret Scanning**:
   - Scans all string values for PEM keys, API/token prefixes, AWS keys, JWTs, non-placeholder credential assignments, email addresses, SSNs, Luhn-verified payment card numbers, mod-97-verified IBANs, phone numbers, absolute local paths, and RFC-1918/CGNAT private IPv4 addresses.
   - Never prints or writes raw sensitive values to console, JSON, or Markdown reports.

### Example Commands

```bash
# Validate a single multi-split dataset for Qwen3.5 with strict approval and budget gates
python3 scripts/validate_finetune_dataset.py \
  --input path/to/dataset.jsonl \
  --format chat \
  --model-family qwen3.5 \
  --max-seq-length 1024 \
  --require-approved \
  --report-json validation_report.json \
  --report-md validation_report.md

# Validate split files and emit a deterministically deduplicated copy
python3 scripts/validate_finetune_dataset.py \
  --train-path splits/train.jsonl \
  --val-path splits/val.jsonl \
  --test-path splits/test.jsonl \
  --model-family gemma4 \
  --write-deduped splits/deduped.jsonl
```

## 2. Financial-Reasoning Eval Harness (`scripts/eval_financial_reasoning.py`)

### Scoring Dimensions
1. **Exact-Numerical Tolerance**:
   - Normalizes currencies (`$`, `USD`, `VND`, `EUR`, etc.), accounting negatives `($45.2M)`, scale suffixes (`K`/`M`/`B`/`T`), percentages (`3.60%`), basis points (`360 bps`), and valuation multiples (`11.0x`).
   - Enforces configurable `rel_tol` / `abs_tol` / `exact` checks, strict sign matching, and unit compatibility (allowing `%` <-> `bps` conversion while rejecting `x` vs `%` mismatches).
2. **CFA & Banking Ratio Math Consistency**:
   - Verifies internal accounting and CFA mathematical identities across reported `metrics`, including:
     - Margins & earnings: Gross Profit, Gross/Operating/Net/EBITDA Margins, EBITDA.
     - Profitability & 3-factor DuPont: ROA, ROE, Asset Turnover, Equity Multiplier, `ROE = Net Margin * Asset Turnover * Equity Multiplier`, NOPAT, ROIC.
     - Valuation & cash flow: EPS, P/E, Market Cap, Enterprise Value, EV/EBITDA, P/B, FCF, FCF Yield, Dividend Yield.
     - Liquidity, leverage & banking: Current Ratio, Quick Ratio, Debt/Equity, Net Debt, Net Debt/EBITDA, Interest Coverage, NIM, Cost-to-Income (CIR), NPL Ratio.
     - Corporate finance & growth: Capital structure weight sum (`we + wd = 1`), CAPM Cost of Equity, WACC, Gordon Growth Model (`r > g`), CAGR, and YoY Growth.
3. **Structured JSON Citation Compliance**:
   - Validates strict JSON syntax (rejecting `NaN`/`Infinity`; optional `--allow-fenced-json`), required top-level schema (`answer_mode`, `summary`, `claims`), inline `[S#]` syntax bounds, `source_id -> doc_id` binding, page span bounds, verbatim/normalized quote containment in the cited excerpt, and strict `insufficient_evidence` refusal behavior.
4. **Hallucinated-Ticker Rejection**:
   - Extracts tickers from `tickers_referenced` and prose (exchange-qualified, cashtag, labeled, and parenthetical company tags) while excluding financial acronyms.
   - Rejects any ticker absent from the case's `allowed_tickers`, and verifies models refuse decoy-ticker prompts (`expected_mode: "refusal"`) rather than fabricating financials.
5. **GGUF & Serving Config Schema Validation**:
   - **GGUF export directory** (`--gguf-dir`): inspects binary GGUF v2/v3 headers (`GGUF` magic, version, tensor/KV counts, filename quantization tag), verifies `SHA256SUMS`, and checks `export_manifest.json` lineage fields.
   - **Structured serving config** (`--serving-config`): validates Qwen3.5 and Gemma4 serving profiles (`backend`, `model_file`, Qwen3.5 `mmproj_file`, `quantization`, `ctx_size`, `max_tokens < ctx_size`, `temperature`, `n_gpu_layers`, `threads`, `retrieval_top_k`, `enable_thinking`, and digest-pinned `llama_cpp_image` under `--release-mode`).
   - **Compose, env & Modelfile** (`--compose-file`, `--env-file`, `--modelfile`): validates loopback port bindings (`127.0.0.1`), `llama-server` flags, Chroma token auth, env numeric bounds, and Ollama `Modelfile` directives.

### Structured JSON Prediction Contract

```json
{
  "answer_mode": "model",
  "summary": "Acme Industrial (ACME) posted $1,250.0M revenue and 40.0% gross margin [S1].",
  "claims": [
    {
      "statement": "FY2025 gross margin reached 40.0% on $500.0M gross profit.",
      "citations": [
        {
          "source_id": "S1",
          "doc_id": "synth-acme-fy25",
          "page": 2,
          "quote": "delivering gross profit of $500.0M (40.0% gross margin)"
        }
      ]
    }
  ],
  "metrics": {
    "revenue": "$1,250.0M",
    "cogs": "$750.0M",
    "gross_profit": "$500.0M",
    "gross_margin": "40.0%"
  },
  "tickers_referenced": ["ACME"]
}
```

### Example Commands

```bash
# Run built-in synthetic benchmark + validate repository serving configs offline
python3 scripts/eval_financial_reasoning.py \
  --use-builtin-synthetic \
  --model-label qwen3.5-4b \
  --compose-file deployment/docker-compose.yml \
  --env-file deployment/.env.example \
  --env-is-template \
  --modelfile qwen35-9b-nothink.Modelfile \
  --report-json qwen35_eval.json \
  --report-md qwen35_eval.md

# Compare a Gemma4 challenger prediction set against the Qwen3.5 baseline
python3 scripts/eval_financial_reasoning.py \
  --benchmark path/to/benchmark.json \
  --predictions path/to/gemma4_predictions.jsonl \
  --model-label gemma4-e4b \
  --baseline-report qwen35_eval.json \
  --report-json gemma4_vs_qwen35.json \
  --report-md gemma4_vs_qwen35.md
```

## 3. Running Offline Verification Tests

```bash
python3 -m pytest -q tests/test_finetune_pipeline_offline.py
```

All tests execute strictly offline with synthetic fixtures, zero external downloads, and fast clean exit.
