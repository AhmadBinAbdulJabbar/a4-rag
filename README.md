# University Policy RAG

A small command-line RAG application for a fictional university-policy document set. It loads Markdown and text files, chunks them locally, builds an embedding index once, retrieves the top five chunks, and asks a Google Gemini model for a structured, citation-backed answer.

## Setup

Requirements: Python 3.11 or newer and `uv`.

```bash
uv sync
cp .env.example .env
```

Add `GOOGLE_API_KEY` to `.env`. `EMBED_MODEL` and `CHAT_MODEL` are optional; defaults are `gemini-embedding-001` and `gemini-3.5-flash`.

## Run

```bash
uv run ask.py "What is the minimum attendance required to sit the final exam?"
uv run ask.py "What is the grading scale?" --json
uv run ask.py "What is the minimum attendance required?" --debug
uv run ask.py "What is the fee refund rule?" --reindex
uv run ask.py "What is the fee refund rule?" --top-k 3
```

The first run builds `.index/`. The generated index is local and ignored by Git, so a fresh clone builds it once using the configured embedding key. Later runs load the saved chunks and vectors and embed only the question. Use `--reindex` after changing documents or index settings.

## Chunking and retrieval

Chunks use character windows of 800 characters with 150 characters of overlap. The size is long enough to hold a complete policy paragraph or rule, while overlap preserves context when a rule crosses a window boundary.

Retrieval uses top `k=5` chunks. Chunks and question vectors are L2-normalized, so similarity is a NumPy dot product.

## Refusal threshold

`MIN_SCORE` is `0.60`. Retrieval is refused below this threshold before the answer model is called. The remaining top chunks are checked by a second gate: the model must set `can_answer=true`, and every citation must use a retrieved chunk ID and a whitespace-normalized verbatim quote from that chunk. If no valid citations remain, the result is refused.

The threshold was selected from live query embeddings against this corpus: the lowest of four representative in-domain questions scored 0.720, while an unrelated sourdough question scored 0.539. A 0.60 threshold sits between those observed values. A semantically adjacent but unsupported question about space-travel leave scored 0.653, so it reaches the model; the structured `can_answer` gate must refuse it rather than treating retrieval similarity alone as evidence.

## Document sources

The 12 Markdown files in `docs/` are fictional, public sample university policies created for this assignment. They are synthetic rather than copied from a real institution. They cover admissions, attendance, fees, examinations, grading, academic integrity, accessibility, library services, student conduct, withdrawal, appeals, and degree requirements.

## Examples

Run the real example generator after adding a valid `.env` key:

```bash
uv run scripts/run_examples.py
```

This writes `examples.md` from real model runs. The four answerable examples use different source files, and one off-topic question demonstrates a refusal.

## Project layout

- `ask.py`: command-line entry point
- `rag/config.py`: tunable values and paths
- `rag/loader.py`: recursive document loading
- `rag/chunker.py`: overlap chunking and stable IDs
- `rag/llm.py`: the only model-SDK integration file
- `rag/index.py`: index persistence and staleness checks
- `rag/retriever.py`: NumPy cosine search
- `rag/answerer.py`: prompts, refusal, and citation validation
- `rag/schemas.py`: Pydantic models
- `tests/`: network-free unit tests

## Tests

```bash
uv run pytest
```

## Limitations

This project handles Markdown and plain text only. It does not parse PDFs, maintain conversation memory, rerank results, use a vector database, or combine retrieval with web search.
