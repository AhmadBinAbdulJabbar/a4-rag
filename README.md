# University Policy RAG

A small command-line RAG application for a fictional university-policy document set. It loads Markdown and text files, chunks them locally, builds an embedding index once, retrieves the top five chunks, and asks a Google Gemini model for a structured, citation-backed answer.

## Setup

Requirements: Python 3.11 or newer and `uv`.

```bash
uv sync
cp .env.example .env
```

Add `GOOGLE_API_KEY` to `.env`; Google is used for document and question embeddings. To enable the optional answer-generation fallback, also add `GROQ_API_KEY`. The fallback uses Groq's official Python SDK, installed by `uv sync`. `EMBED_MODEL`, `CHAT_MODEL`, and `GROQ_CHAT_MODEL` are optional; defaults are `gemini-embedding-001`, `gemini-3.5-flash`, and `openai/gpt-oss-20b`, respectively.

## Run

```bash
uv run ask.py "What is the minimum attendance required to sit the final exam?"
uv run ask.py "What is the grading scale?" --json
uv run ask.py "What is the minimum attendance required?" --debug
uv run ask.py "What is the fee refund rule?" --reindex
uv run ask.py "What is the fee refund rule?" --top-k 3
```

The first run builds `.index/`. The generated index is local and ignored by Git, so a fresh clone builds it once using the configured embedding key. Later runs load the saved chunks and vectors and embed only the question. Use `--reindex` after changing documents or index settings.

## What happens when you run the command?

For example:

```bash
uv run ask.py "What is the minimum attendance required to sit the final exam?"
```

Here is the execution flow in plain language:

1. **UV starts the script.** `uv run` checks the project dependencies against `uv.lock`, uses the project's virtual environment, and runs the root-level `ask.py` script. You do not need to activate the virtual environment yourself.
2. **The CLI reads configuration.** `ask.py` loads values from `.env` into the process environment, then reads the question and command-line options. It checks that the question, `docs/` folder, and `--top-k` value are valid.
3. **It finds or builds the document index.** `ensure_index()` in `rag/index.py` checks whether `.index/` exists and whether its metadata still matches the documents and settings. If it is missing or out of date, the program reads `.md` and `.txt` files from `docs/`, splits them into 800-character chunks with 150-character overlap, and gives each chunk a stable ID such as `attendance_policy.md#000`.
4. **It embeds documents only when needed.** On the first run (or after a document or index-setting change), `rag/llm.py` sends the chunks to the configured embedding model in batches and saves their normalized vectors in `.index/vectors.npy`. It also saves chunk text in `chunks.json` and index settings in `meta.json`. These files stay local and are ignored by Git.
5. **It embeds the question and searches.** The question is embedded once. `rag/retriever.py` compares that vector with the saved document vectors using NumPy dot products, then returns the five highest-scoring chunks (the default `TOP_K`).
6. **It decides whether to answer.** `rag/answerer.py` first checks the best similarity score against `MIN_SCORE`. If the score is too low, it refuses without calling the answer model. Otherwise, it sends only the retrieved chunks and the question to the chat model, asking for an `Answer` with citations.
7. **It verifies the citations.** Before output, the program drops citations whose chunk ID was not retrieved, whose source file does not match that chunk, or whose quoted text is not present in the chunk after whitespace normalization. If the model refuses or no valid citation remains, the program returns `I don't know`.
8. **It prints the result.** By default, `ask.py` prints a readable answer and citations to the terminal. Add `--json` for structured JSON, or `--debug` to print retrieved chunk IDs, scores, and text previews to stderr.

On later runs, steps 3 and 4 load the saved index instead of embedding every document again. Only the new question is embedded. The API key is read from the environment by `rag/llm.py`; it is never printed as part of this flow.

If Gemini fails to generate the answer and `GROQ_API_KEY` is configured, the application retries answer generation through Groq using the same retrieved chunks and a JSON Schema response. Citation validation and the refusal checks still run on the fallback response. Groq is only a fallback for answer generation: Gemini is still required to embed documents and each question.

### If an API request fails

The CLI reports a safe summary of the provider status. If Gemini answer generation fails and a Groq key is configured, the application tries Groq before reporting an answer error. For `HTTP 429`, the provider has rate-limited the request or the project has reached its current quota. Wait and retry; if it continues, check the relevant provider project quota for the API key in `.env`. Groq fallback does not replace Gemini embeddings, so embedding-related quota errors still require resolving Google API access or quota. The CLI does not print raw provider responses or API keys.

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
