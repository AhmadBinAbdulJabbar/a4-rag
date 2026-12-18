# AGENTS.md

Instructions for coding agents (GitHub Copilot and others) working in this repo. Read `PRD.md` (what to build) and `PLAN.md` (order of work) first.

## Project in one paragraph

A command-line RAG tool over my own documents. `uv run ask.py "question"` loads and chunks documents in `docs/`, embeds chunks once (saved in `.index/`), finds the top 5 chunks by cosine similarity, asks a model for a structured answer with citations (source file + chunk id), and says "I don't know" when the documents do not support an answer. It is a university assignment: the student must be able to explain every line.

## Hard rules (never break)

1. **No RAG frameworks or vector databases.** Do not add or import LangChain, LlamaIndex, Haystack, Chroma, FAISS, Pinecone, Qdrant, Weaviate, sentence-transformers pipelines wrapping search, or similar. Chunking, cosine search and prompting are written by hand with `numpy`.
2. **Never read, print, log, copy or commit secrets.** Do not open `.env`. Do not put any key in code, tests, docs, examples, notebooks or commit messages. Keys come only from environment variables (loaded via `python-dotenv`). `.env` must stay in `.gitignore`. If you ever see a key in a file that is staged, stop and tell me.
3. **Never commit private documents.** Only files I place in `docs/` are indexed. Do not invent or fetch documents.
4. **Embed documents once.** The question path embeds only the question. Chunk vectors are loaded from `.index/`.
5. **Send only the top k chunks to the model.** Never the whole corpus.
6. **Never guess.** If the retrieved chunks do not support an answer, the output is "I don't know". Do not add fallback behaviour that answers from the model's own knowledge.
7. **Citations must be verifiable.** Every citation has `source_file`, `chunk_id` and a short verbatim `quote`. Code must check the chunk id was retrieved and the quote is really inside that chunk, and drop citations that fail.
8. **Entry point is `ask.py` at the repo root**, run with `uv run ask.py "..."`. Keep it working on a fresh clone with nothing but a `.env`.

## Stack

- Python 3.11+, `uv` for everything (`uv add`, `uv run`, `uv sync`). Commit `pyproject.toml` and `uv.lock`.
- Allowed runtime deps: `numpy`, `pydantic`, `python-dotenv`, and one model SDK (default `google-genai`). Dev dep: `pytest`.
- Ask me before adding any other dependency.
- Model SDK calls live only in `rag/llm.py`. Model names come from `config.py` / env vars (`EMBED_MODEL`, `CHAT_MODEL`), not hard-coded in several places. Check the current model names in the provider docs rather than assuming.

## Code style

- Small functions with type hints and a one-line docstring saying what and why. Plain Python, no clever tricks, no metaclasses, no decorators beyond the standard ones. I must be able to explain every line.
- Put tunable numbers in `rag/config.py`: `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, `TOP_K=5`, `MIN_SCORE`, model names, paths.
- Use pydantic models for structured data (`Chunk`, `Citation`, `Answer`). Use the model SDK's structured output / JSON schema mode rather than parsing free text with regex.
- Chunk ids are stable and human-readable: `<filename>#<zero-padded index>`.
- Vectors are L2-normalised once at index time; search is a dot product.
- Handle errors with clear messages (missing API key, missing docs folder, empty question, rate limits with retry and backoff). No bare `except:`.
- Output goes to stdout for results and stderr for debug logs. `--json` prints only JSON.
- No emojis in output or code comments. Keep comments for the why, not the what.

## Workflow

- Follow the phases in `PLAN.md` in order. Do one phase at a time, run its check, then stop and summarise what you changed and why, so I can read it.
- Before writing code for a phase, say in two or three sentences what you are about to do.
- Prefer editing existing files over creating new ones. Do not restructure the layout in `PLAN.md` without asking.
- Write tests for pure logic (chunking, cosine search, citation validation, refusal rules). Tests must not call the network; pass fake model output instead.
- Commit in small steps with clear messages. First commit is `.gitignore`, `.env.example`, `pyproject.toml`, `uv.lock` only.

## Commands

```
uv sync                                  # install deps
uv run ask.py "your question"            # answer a question
uv run ask.py "..." --json               # structured output only
uv run ask.py "..." --debug              # show retrieved chunks and scores
uv run ask.py "..." --reindex            # force rebuilding .index/
uv run pytest                            # run tests
uv run scripts/run_examples.py           # draft examples.md from the 5 questions
```

## What "done" means

- Fresh clone + `.env` + `uv run ask.py "..."` works.
- 10+ documents are indexed and used.
- Each of the 5 example answers has citations I have personally opened and checked; one example is a correct "I don't know".
- `README.md` states how to run, the chunk size (800 / 150) and why, the `MIN_SCORE` and why, and where the documents came from.
- `git log -p` contains no API key.

## When unsure

Ask me instead of guessing. Do not hide errors, do not fake output in `examples.md`: every example must come from a real run.
