# 🔍 Policy Hallucination Checker

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)
![Gemini Decisions API](https://img.shields.io/badge/Gemini-Decisions%20API%20(gemini--decision--1)-4285F4?logo=google&logoColor=white)
![Gemini 3.5 Flash-Lite](https://img.shields.io/badge/Gemini-3.5%20Flash--Lite-8E75B2?logo=googlegemini&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Thin%20Plumbing-1C3C3C?logo=langchain&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Rich](https://img.shields.io/badge/CLI-Rich-009485)
![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)

A fast, honest CLI tool that checks whether claims in an AI customer-support answer are actually grounded in a reference policy document. It extracts atomic claims with **Gemini 3.5 Flash-Lite**, scores every claim in parallel with the **Gemini Decisions API (`gemini-decision-1`)**, attaches per-claim reasoning and verbatim quotes, verifies those quotes in plain Python, and assigns a **RAG (🟢 Green / 🟡 Amber / 🔴 Red)** status.

---

## ⚙️ How the Pipeline Works

1. **✂️ Extract claims (`gemini-3.5-flash-lite`)** — breaks the AI answer into atomic, self-contained factual statements, resolving pronouns and removing greetings/filler.
2. **📄 Select passages (`grounded/retrieval.py`)** — passes the full policy when it fits within `full_doc_token_limit` (default ~3,000 tokens); otherwise chunks verbatim text and retrieves the top 5 chunks with cached BM25.
3. **⚡ Score all claims in parallel (`gemini-decision-1` via Gemini Decisions API)** — evaluates every claim against the shared policy in **one zero-output-token forward pass** (`type="choice"` across `supported`, `partially_supported`, `unsupported`), returning calibrated confidence and per-category probabilities.
4. **💬 Generate per-claim reasoning & quotes (`gemini-3.5-flash-lite`)** — one single batched structured call returns a 1-sentence reason and verbatim `evidence_quote` for every claim while the CLI spinner updates live.
5. **🛡️ Verify quotes & assign RAG (`grounded/checker.py`, plain Python)** — checks every `evidence_quote` against the full document (case- and whitespace-normalized). Fabricated quotes or unquoted `supported` claims are downgraded to `not_supported` (`confidence <= 0.30`, `RAG: RED`).

### 🚦 RAG Status Rules

| RAG | Condition |
| :--- | :--- |
| 🟢 **GREEN** | `supported` with calibrated probability `>= 0.80` |
| 🟡 **AMBER** | `partially_supported`, or `supported` with probability `< 0.80` |
| 🔴 **RED** | `not_supported`, or downgraded by the evidence quote guard |

---

## 🚀 Quick Start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10+.

### 1. Install dependencies
```bash
uv sync
```

### 2. Configure your Gemini API key (for live runs)
Copy `.env.example` to `.env` and add your `GOOGLE_API_KEY` (or `GEMINI_API_KEY`):

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Default models in `.env`:
```env
GOOGLE_API_KEY=your-gemini-api-key-here
GROUNDED_MODEL=gemini-3.5-flash-lite
GROUNDED_DECISION_MODEL=gemini-decision-1
```

---

## 🧪 Run the Bundled Examples

Omitting `--judge` runs live with Gemini (`gemini-3.5-flash-lite` + `gemini-decision-1`). Add `--judge fake` to run completely offline without an API key.

### 1. ✅ Supported Example (every claim is in the policy → exit code `0`)
**Live (Gemini):**
```bash
uv run python -m grounded --doc examples/supported/policy.md --answer examples/supported/answer.txt
```
**Offline (`FakeJudge`):**
```bash
uv run python -m grounded --doc examples/supported/policy.md --answer examples/supported/answer.txt --judge fake
```

### 2. ❌ Not Supported Example (hallucinated guarantees & perks → exit code `1`)
**Live (Gemini):**
```bash
uv run python -m grounded --doc examples/not_supported/policy.md --answer examples/not_supported/answer.txt
```
**Offline (`FakeJudge`):**
```bash
uv run python -m grounded --doc examples/not_supported/policy.md --answer examples/not_supported/answer.txt --judge fake
```

### 3. ⚠️ Mixed Example (supported + partially supported + not supported → exit code `1`)
**Live (Gemini):**
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt
```
**Offline (`FakeJudge`):**
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --judge fake
```

---

## 🎨 Output Formats (`--format`)

Switch output formats with `--format` (append `--judge fake` to test any format offline, or `--no-color` to disable ANSI colors):

### ✨ `pretty` *(default — Rich panels with RAG badges & probabilities)*
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --format pretty
```

### 📊 `table` *(wrapped Rich table — no truncation)*
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --format table
```

### 📝 `text` *(plain bulleted list, zero ANSI codes — ready to paste into tickets)*
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --format text
```

### 📦 `json` *(structured JSON with `verdicts`, `summary`, and `rag_summary` — `| jq` friendly)*
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --format json
```

### 🚫 Disable colors
```bash
uv run python -m grounded --doc examples/mixed/policy.md --answer examples/mixed/answer.txt --no-color
```

---

## 🧭 Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Every claim is `supported` |
| `1` | At least one claim is `partially_supported` or `not_supported` |
| `2` | Usage or configuration error (missing file or missing API key) |

---

## 📸 Sample Output (`--format pretty`)

```text
┌─ ✔ SUPPORTED [RAG: GREEN] ──────────────────────────────────────────────────┐
│ Standard shipping is free on orders over $50 and takes 5 to 7 business      │
│ days.                                                                       │
│ Evidence: "Standard shipping is free on orders over $50 and takes 5 to 7    │
│ business days."                                                             │
│ Reason: The policy states free standard shipping over $50 with a 5 to 7     │
│ business day timeframe.                                                     │
│ Confidence: ██████████ 0.98                                                 │
│ Probabilities: sup=0.98 · part=0.01 · unsup=0.01                            │
└─────────────────────────────────────────────────────────────────────────────┘
┌─ ✔ SUPPORTED [RAG: GREEN] ──────────────────────────────────────────────────┐
│ All Northwind Home Goods products include a 1-year limited warranty         │
│ covering manufacturing defects.                                             │
│ Evidence: "All Northwind Home Goods products include a 1-year limited       │
│ warranty covering manufacturing defects from the date of purchase."         │
│ Reason: The policy confirms a 1-year limited warranty for manufacturing     │
│ defects.                                                                    │
│ Confidence: ██████████ 0.95                                                 │
│ Probabilities: sup=0.95 · part=0.04 · unsup=0.01                            │
└─────────────────────────────────────────────────────────────────────────────┘
┌─ ◐ PARTIALLY SUPPORTED [RAG: AMBER] ────────────────────────────────────────┐
│ You can return any item within 30 days of delivery for a full refund, no    │
│ questions asked.                                                            │
│ Evidence: "Customers may return unused items in their original packaging    │
│ within 30 days of delivery for a full refund. A valid original receipt or   │
│ order confirmation is required for all returns."                            │
│ Reason: The 30-day full refund is in the policy, but returns require unused │
│ condition, original packaging, and a receipt rather than no questions       │
│ asked.                                                                      │
│ Confidence: █████████░ 0.88                                                 │
│ Probabilities: sup=0.07 · part=0.88 · unsup=0.05                            │
└─────────────────────────────────────────────────────────────────────────────┘
┌─ ✘ NOT SUPPORTED [RAG: RED] ────────────────────────────────────────────────┐
│ Orders over $100 also include complimentary gift wrapping.                  │
│ No supporting evidence found                                                │
│ Reason: The policy never mentions complimentary gift wrapping.              │
│ Confidence: █████████░ 0.91                                                 │
│ Probabilities: sup=0.03 · part=0.06 · unsup=0.91                            │
└─────────────────────────────────────────────────────────────────────────────┘
2 supported · 1 partial · 1 not supported  |  RAG: 2 green · 1 amber · 1 red
```

---

## ✅ Running Tests

```bash
uv run pytest -q
```

All 23 offline tests run without an API key (using `FakeJudge` and a mocked Decisions API client). The optional `@pytest.mark.live` test runs automatically if `GOOGLE_API_KEY` or `GEMINI_API_KEY` is set in your shell.

---

## 🏗️ Tech Stack & Design Decisions

| Component | Choice | Why |
| :--- | :--- | :--- |
| ⚡ **Parallel classification** | `google-genai` Decisions API (`gemini-decision-1`) | Evaluates all claims against the shared policy in **one forward pass (~200 ms)** with **zero output tokens** and calibrated probabilities—much faster and cheaper than running N generative LLM judge calls. |
| 🧠 **Extraction & reasoning** | `langchain-google-genai` (`gemini-3.5-flash-lite`, `thinking_budget=0`) | `gemini-decision-1` produces zero text tokens, so Flash-Lite handles atomic claim extraction and **one single batched reasoning/quote call** for all claims without slow thinking-token overhead. |
| 🔌 **Thin LangChain plumbing** | `langchain-core`, `langchain-text-splitters`, `langchain-community` | Used strictly for structured output (`with_structured_output`), retries, verbatim splitting, and BM25. No LangGraph, agents, or vector DB—the pipeline is a deterministic linear function. |
| 🔎 **Retrieval strategy** | Full-doc fast path + cached `BM25Retriever` (`\w+` tokenizer) | Most policy docs fit under 3,000 tokens, so sending the full text eliminates retrieval recall errors. Longer docs fall back to cached BM25 with zero embedding downloads. |
| 🛡️ **Evidence self-check** | Plain Python (`grounded/checker.py`) | Models occasionally paraphrase or invent quotes. Verifying `evidence_quote` outside the LLM guarantees no ungrounded citation can pass as `supported`. |
| 🎨 **Presentation & CLI** | `rich`, `argparse`, `python-dotenv`, `pydantic` | All terminal formatting lives in `grounded/render.py`, keeping core logic pure and easy to test with an in-memory `Console`. |

---

## ⚠️ Known Limitations

- **Two-step verdict & reasoning split**: `gemini-decision-1` assigns verdicts and probabilities while `gemini-3.5-flash-lite` writes the explanation and quote afterward; occasionally the reasoning step may miss a verbatim quote for a nuanced `supported` claim, triggering the conservative evidence guard.
- **Claim extraction drift**: Complex or ambiguous sentences can still be merged or split imperfectly during extraction.
- **Lexical retrieval on long docs**: When a document exceeds `full_doc_token_limit`, BM25 can miss pure paraphrases (no semantic or hybrid retrieval).
- **Plain-text input only**: Supports `.md` and `.txt` files only (no PDF/HTML parsing).
