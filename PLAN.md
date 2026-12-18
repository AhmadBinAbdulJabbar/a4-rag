# PLAN: building RAG v0, step by step

Read `PRD.md` for requirements and `AGENTS.md` for rules. Work through the phases in order. Finish and test each phase before starting the next. After each phase, stop and show me what changed so I can read and understand it.

## Target layout

```
.
├── ask.py                  # entry point (thin: parse args, call pipeline, print)
├── rag/
│   ├── __init__.py
│   ├── config.py           # chunk size, overlap, top_k, MIN_SCORE, model names, paths
│   ├── loader.py           # read files from docs/
│   ├── chunker.py          # overlap chunking + stable chunk ids
│   ├── llm.py              # the ONLY file that imports the model SDK (embed + generate)
│   ├── index.py            # build / save / load / staleness check for .index/
│   ├── retriever.py        # cosine search, top k
│   ├── answerer.py         # prompt, structured output, citation validation, refusal
│   └── schemas.py          # pydantic: Chunk, Citation, Answer
├── scripts/
│   └── run_examples.py     # runs the 5 questions and drafts examples.md
├── tests/
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_answerer.py    # citation validation, no network
├── docs/                   # 10+ documents
├── .index/                 # generated; decide in Phase 6 whether to commit
├── examples.md
├── README.md
├── PRD.md  PLAN.md  AGENTS.md
├── pyproject.toml  uv.lock
├── .env.example
└── .gitignore
```

## Phase 0: safe repo setup (do this FIRST, before any code)

1. `git init`, then create `.gitignore` containing at least: `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `.pytest_cache/`.
2. Create `.env.example` with placeholders only: `GOOGLE_API_KEY=your-key-here`, plus optional `EMBED_MODEL=` and `CHAT_MODEL=` lines.
3. Create my real `.env` locally (I do this, never the agent).
4. `uv init`, add deps: `uv add numpy pydantic python-dotenv google-genai`, dev dep: `uv add --dev pytest`.
5. First commit contains only the ignore file, example env, pyproject and lockfile. Confirm `git status` does not list `.env`.

Check: `git ls-files` shows no `.env`.

## Phase 1: documents

1. I pick one topic I know well, so I can judge right from wrong. Put 10+ `.md` or `.txt` files in `docs/`, each with real content (roughly 1 to 5 KB or more; a few longer ones so chunking actually matters).
2. Files should cover different sub-topics so questions land on different files.
3. If any are private, put a small sample set in `docs/` instead and keep the private ones outside the repo.
4. Write down where each came from (for the README sources section).

Check: `ls docs | wc -l` is 10 or more.

## Phase 2: load and chunk

1. `schemas.py`: `Chunk(chunk_id, source_file, index, text)`.
2. `loader.py`: `load_documents(folder) -> list[tuple[filename, text]]`. Recursive, `.md`/`.txt`, UTF-8, skip empty.
3. `chunker.py`: `chunk_text(text, size=800, overlap=150) -> list[str]`. Step = size - overlap. Raise if overlap >= size. Strip whitespace, skip empty. Optional nicety: snap the end of a window back to the last whitespace so words are not cut in half (keep simple).
4. `chunk_documents(docs)` assigns ids like `fees.md#004`.
5. `tests/test_chunker.py`: short text gives one chunk; overlap is correct (last 150 chars of chunk n equal first 150 of chunk n+1 when not snapping); ids are unique and stable; invalid overlap raises.

Check: `uv run pytest` passes; print chunk count per file.

## Phase 3: embed and save the index

1. `llm.py`: `embed_texts(texts, kind="document"|"query") -> np.ndarray`. Batch (max 100 per request), retry with exponential backoff on rate limit errors, small sleep between batches. Use the document task type for chunks and the query task type for questions if the provider supports it.
2. `index.py`:
   - `build_index(chunks)` embeds all chunks, L2-normalises, saves `.index/vectors.npy`, `.index/chunks.json`, `.index/meta.json` (chunk size, overlap, embed model, docs hash).
   - `load_index()` returns chunks + vectors.
   - `is_stale()` compares meta against current config and docs hash.
   - `ensure_index()` loads, or rebuilds if missing or stale.
3. The question path must never re-embed chunks.

Check: first run creates `.index/`; second run is fast and makes zero chunk-embedding calls (log a line with `--debug`).

## Phase 4: search

1. `retriever.py`: `search(query_vec, vectors, chunks, k=5) -> list[(Chunk, score)]`. Vectors are normalised so cosine = dot product. Use `np.argsort`/`argpartition`, return sorted high to low.
2. `tests/test_retriever.py` with tiny hand-made vectors: the nearest vector wins, scores are sorted, k larger than the number of chunks is handled.
3. Temporary `ask.py --debug` prints the top 5 ids, scores and first 100 characters of each.

Check: for 5 questions I know the answers to, the right chunk is in the top 5. Note the scores of good matches and of an off-topic question; I need them for Phase 5.

## Phase 5: answer, citations, refusal

1. `schemas.py`: `Citation(source_file, chunk_id, quote)`, `Answer(can_answer, answer, citations)`.
2. `answerer.py`:
   - Gate 1: if top score < `MIN_SCORE`, return the refusal without a model call.
   - Build the prompt: system rules (answer only from chunks, cite every claim, quote must be copied exactly from the chunk, set `can_answer=false` if the chunks do not contain the answer), then the top k chunks each labelled with source file and chunk id, then the question.
   - Call the model with structured output (JSON schema from the pydantic model), temperature low (0 to 0.2).
   - Validate: drop citations whose chunk id is not in the retrieved set; drop those whose quote is not a whitespace-normalised substring of that chunk; if `can_answer` is true but nothing valid remains, refuse.
3. `tests/test_answerer.py` (no network, pass in fake model output): hallucinated chunk id dropped; fake quote dropped; all citations invalid -> refusal; `can_answer=false` -> refusal.
4. Tune `MIN_SCORE` from the Phase 4 numbers: put it between the typical off-topic score and the lowest good-match score. Prefer slightly low, since gate 2 catches the rest. Record the reasoning in the README.

Check: five questions, each with the right answer and a citation I opened and confirmed. Off-topic question refuses. A question that is in the topic area but not covered by any doc also refuses (this is the hard case, and the best choice for the refusal example).

## Phase 6: `ask.py` polish and fresh-clone test

1. `ask.py` args: `question` (positional), `--json`, `--debug`, `--reindex`, `--top-k`.
2. Clear errors: missing question, missing `docs/`, missing API key (point to `.env.example`).
3. Decide whether to commit `.index/`. Safer for the TA: auto-build on first run (needs a valid key). Optionally commit `.index/` so a run works without re-embedding the corpus; vectors contain no secrets. Whichever I choose, document it in the README.
4. Fresh clone test: `git clone <repo> /tmp/fresh && cd /tmp/fresh`, copy in `.env`, run `uv run ask.py "<question>"`. Must work with no other steps.

## Phase 7: examples.md and README

1. `scripts/run_examples.py` runs my 5 questions (stored in the script) and writes a draft `examples.md` with, for each: question, answer, citations, and the full text of each cited chunk. Questions: 4 answerable from different files, 1 correct refusal.
2. I then open every cited chunk and confirm the answer is truly supported. Fix prompt or settings if not, rerun.
3. README sections: what it is; setup (`uv sync`, copy `.env.example` to `.env`, add key); run command with an example; chunk size 800 / overlap 150 and why (long enough to hold a full rule or paragraph, overlap so a sentence at a boundary is not lost, tuned in Week 6); how refusal works and the `MIN_SCORE` value; where the documents came from; project layout; limitations.

## Phase 8: submit

1. Search history for secrets: `git log -p | grep -iE "api[_-]?key|AIza|sk-"` and check `git ls-files` for `.env`. If a key ever got committed, rewrite history or recreate the repo before pushing, and rotate the key.
2. Push to GitHub (public, or add the TA as a collaborator).
3. Google Classroom: Assignment 5, Add or create, Link, paste the repo URL, Turn in.
4. Late rule: 48 hours of grace at 10% off, then zero.

## Phase 9 (stretch, Track B)

1. Make chunk size a parameter and store each index in its own folder (`.index/800-150/`, `.index/400-75/`).
2. `eval_questions.json`: my five questions with the expected source file (and chunk id if known).
3. `scripts/compare_chunks.py`: for each setting and question, check whether an expected chunk is in the top 5. Print a table of hit counts.
4. Put the table and a two-sentence conclusion in the README.

## Common mistakes to avoid (from the assignment)

- Citations that do not support the answer. Open and read every cited chunk.
- Sending all chunks to the model. Only top k.
- Re-embedding the documents on every question. Embed once, save, embed only the question.
