<p align="center">
  <img src="docs/hero.gif" alt="Cascade retrieval pipeline -- animated overview" width="100%"/>
</p>

# Cascade Retrieval Pipeline

> Vector search -> structured filter -> LLM hard-gate -> LLM soft-rank. A small reference implementation for the kind of high-precision retrieval problem where neither pure semantic search nor pure rules will get you there alone.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Made by Samarth](https://img.shields.io/badge/made%20by-Samarth%20Saxena-purple.svg)](https://samsaxena.vercel.app/)

---

## Why this exists

A lot of real retrieval problems don't fit cleanly into either bucket:

- **Pure vector search** is great at "find me things semantically near this query" but indifferent to hard constraints. It will happily return a brilliant biologist when you asked for a tax lawyer with a JD and 3+ years of corporate transaction work.
- **Pure structured filters** are precise but blind. They can enforce "must have a JD" but can't tell you whether the JD-holder *actually does* corporate-transaction work or just listed it as a passing interest.

The fix is a **cascade**: cheap, fast stages narrow the candidate set first, so the expensive LLM stages only run on a small, well-qualified shortlist. Each stage does what it's good at; nothing wastes tokens on candidates that should already have been filtered out.

This repo is a single-file Python implementation of that pattern, with **10 domain-specific job-search profiles** as the worked example (tax lawyer, MD physician, mathematics PhD, quant finance, etc.). The architecture is the point -- the domains just give it something concrete to chew on.

---

## Architecture

| Stage | What it does | Tool | Set size in / out    |
|---|---|---|----------------------|
| 1. Embed | Turn the query into a vector | Voyage AI `voyage-3` | 1 query -> 1 vector  |
| 2. ANN search | Vector similarity + metadata filter | Turbopuffer | corpus -> top 80–300 |
| 3. Structured filter | Per-domain Python rules over degrees, schools, years of experience | stdlib | ~80–300 -> ~15–120   |
| 4. LLM hard-gate | Binary pass/fail on must-have criteria | OpenAI `gpt-4o-mini` | ~15–120 -> ~5–60     |
| 5. LLM soft-rank | 1–10 score per nuanced criterion, summed for ranking | OpenAI `gpt-4o` | ~5–60 -> top 10      |

The two LLM stages use **different models on purpose**: a cheap small model for the bulk binary gating, the larger model only for the final qualitative ranking where judgement matters most. That split is most of the cost story.

See [`docs/architecture.svg`](docs/architecture.svg) for the diagram.

---

## Results

Sample run across 10 domain queries against a private candidate corpus, scored by an external eval harness (per-criterion pass rates + 1–10 averages, combined into a single 0–100 score):

| Query                        | Score  | Hard pass-rate | Notes |
|------------------------------|--------|----------------|-------|
| Mechanical Engineer          | 91.33  | 100% / 100%    | Cleanest signal -- structured fields map directly to criteria |
| Junior Corporate Lawyer      | 90.33  | 100% / 100%    | Tight Python pre-filter on M&A + reputed law school |
| Healthcare Investment Banker | 89.00  | 100% / 100%    | Domain-specific MBA + banking-experience filters |
| Mathematics PhD              | 86.67  | 100% / 100%    | Heavy filtering -- only 3 candidates survived gating |
| Tax Lawyer                   | 85.67  | 100% / 100%    | JD + IRS / corporate transaction soft criteria |
| Quantitative Finance         | 85.33  | 100% / 100%    | M7 MBA + 3+ years quant filter |
| Radiologist                  | 79.00  | 100%           | Soft criterion `board_certification` is the bottleneck |
| Biology Expert (PhD)         | 66.67  | 80% / 80%      | Top-US-univ filter discards too aggressively |
| Doctor (MD), GP              | 63.50  | ~93% avg       | "Top US MD" hard criterion is the weak link |
| Anthropology PhD Student     | 19.33  | 100% / 30%     | "Recent PhD program" criterion fails on most matches |

**Mean: 75.7 · Median: 85.5**

Full per-criterion breakdown: [`results/sample_run.txt`](results/sample_run.txt).

### Where the pipeline struggles

The lowest-scoring queries (`anthropology`, `doctors_md`, `biology_expert`) all fail in the same place: the structured-filter stage is **too greedy** for niche credentialing requirements. "Top US MD school" and "recent PhD program" are subjective enough that hard rules over a school whitelist exclude reasonable matches. Loosening these to LLM-judged criteria would likely lift those scores by 10–20 points.

The high-scoring queries (`mechanical_engineers`, `bankers`) all share one property: their criteria translate cleanly to structured fields (years of experience, degree type, school list). When the structure of the question matches the structure of the data, the cascade is hard to beat.

### Cost back-of-envelope

For the 10-query sample run, average per-query cost on OpenAI:

- **Hard-gate** (`gpt-4o-mini`, ~30 candidates × ~600 tokens) ≈ $0.003 / query
- **Soft-rank** (`gpt-4o`, ~10 candidates × ~1500 tokens) ≈ $0.04 / query
- **Embedding** (Voyage `voyage-3`, 1 query) ≈ negligible

≈ **$0.04 per ranked shortlist of 10**, dominated by the soft-rank stage. Switching the hard-gate to a smaller / cheaper model is essentially free; the leverage point for cost optimisation is the soft-rank model choice or batching.

---

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure secrets
cp .env.example .env
# edit .env -- fill in TPUF_API_KEY, VOYAGE_API_KEY, OPENAI_API_KEY
# the candidate corpus must already be indexed in your Turbopuffer namespace

# 3. Load env vars and run
export $(grep -v '^#' .env | xargs)        # macOS/Linux
python pipeline.py                           # all 10 queries
python pipeline.py tax_lawyer radiology      # subset
```

On Windows PowerShell, replace the `export` line with:
```powershell
Get-Content .env | ForEach-Object {
  if ($_ -match '^([^#=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) }
}
```

The `EVAL_ENDPOINT` env var is **optional**. If unset, the pipeline prints the ranked top-K and skips the eval submission step -- useful for dry-running against your own corpus without an external grader.

---

## Adapting it to your own retrieval problem

The structure is domain-agnostic. To re-target:

1. **Index your corpus in Turbopuffer** with whatever attributes you want to filter on.
2. **Edit `INCLUDE_ATTRS`** in `pipeline.py` to match your schema.
3. **Add an entry to `QUERIES`** with your query text, hard criteria, soft criteria, and (optionally) a custom Python post-filter function in `python_post_filter()`.
4. The hard-gate and soft-rank prompts read criteria from the `QUERIES` config -- no prompt edits required for new domains.

The Voyage embedder and OpenAI clients can be swapped for any equivalent -- they're only used in `embed_query()` and the two `llm_*()` helpers.

---

## Engineering notes

A few things that ended up mattering more than expected:

**Over-retrieve aggressively at stage 2.** The cascade only works if stage 2 has high recall -- anything filtered out here is gone forever. `top_k=80` was the floor; for niche domains (`doctors_md`, `radiology`) it had to go up to 150–300 to give the structured filter enough survivors to find the real matches.

**Structured filters are unreasonably effective when the data is structured.** For the queries where degrees and experience are stored as parseable fields (`yrs_3::school_X::degree_Y::fos_Z`), a 30-line Python rule routinely outperforms what an LLM would do with the same information -- and it costs nothing per query. The temptation is always to throw an LLM at every stage. The boring answer is usually right.

**Different models for different stages is most of the cost win.** Using `gpt-4o-mini` for the hard-gate (binary, high-volume) and `gpt-4o` only for the final ranking (low-volume, judgement-heavy) is roughly a 10× cost saving versus running `gpt-4o` for everything, with no measurable quality drop on the gating step.

**The lowest-scoring queries failed at the structured-filter stage, not the LLM stage.** This was counterintuitive -- I'd assumed the LLM stages would be the bottleneck. In practice, when a hard criterion is itself fuzzy ("top US MD school", "recent PhD program"), pushing it from Python rules into an LLM-judged criterion is almost always a net win.

---

## About

Built by **Samarth Saxena** -- software engineer interested in retrieval systems, LLM cascades, and the practical infrastructure that turns a model checkpoint into a product.

[Portfolio](https://samsaxena.vercel.app/) · [GitHub](https://github.com/samarth1337) · [LinkedIn](https://www.linkedin.com/in/samarth-saxena-/)

Released under the [MIT License](LICENSE). Issues and PRs welcome.
