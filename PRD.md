# PRD: RAG v0 over my own documents

Assignment 5, Week 5, Agentic AI Developer (IEC). Due Friday 18 December 2026, 11:59 PM, via Google Classroom. 100 points.
This is the first version of Project 2. Week 6 measures it, Week 7 ships it, so keep the code clean and easy to change.

## 1. Goal

A command-line tool that answers questions from a folder of my own documents. It loads them, chunks them, embeds them once, finds the best chunks for a question, and answers with citations (source file + chunk id). If the documents do not cover the question, it says "I don't know" instead of guessing.

## 2. Hard constraints (from the assignment)

- No RAG framework. No LangChain, LlamaIndex, Haystack, Chroma, FAISS, etc. Own code for: load, chunk with overlap, embed, cosine search, top k, answer.
- At least 10 documents. If they are private, commit a small sample folder instead. Never commit private documents.
- Entry point is `ask.py` at the repo root, run as `uv run ask.py "your question"`.
- Must work on a fresh clone with that one command.
- Answer is structured output: the answer plus citations. Each citation has the source file and the chunk id.
- If no chunk supports an answer, output "I don't know". No guessing.
- `examples.md` has 5 questions, their answers and the cited chunks. One must be a correct refusal.
- README covers: how to run, chunk size and why, where the documents came from.
- An API key anywhere in Git history means 0 points. `.gitignore` and `.env.example` come in the very first commit.
- I must be able to explain every line. Prefer small, readable functions.

## 3. Grading (what the TA checks)

| Criterion | Points | How I satisfy it |
|---|---|---|
| Runs on a fresh clone with the ask command | 25 | `uv run ask.py "..."` works with only a `.env` key added. Index is built automatically on first run if missing. |
| Retrieves from 10+ documents | 15 | 10+ files in `docs/`, all indexed. Questions cover different files. |
| Answers cite chunks that really support them | 30 | Only top k chunks go to the model. Model must return a short verbatim quote per citation. Code checks the quote exists in the cited chunk and the chunk id was actually retrieved. |
| Says "I don't know" when not covered | 15 | Two gates: similarity threshold before the model call, and a `can_answer` flag in the model's structured output. |
| README and examples.md complete | 15 | Written last from real runs, with citations checked by hand. |

## 4. Users and usage

One user: me, and the TA running a test script. The TA will run a few questions and open each cited chunk to check that it supports the answer.

```
uv run ask.py "What is the minimum attendance required to sit the final exam?"
```

Expected output (human-readable by default):

```
Answer: ...

Citations:
  [1] attendance_policy.md  chunk attendance_policy.md#003
      "verbatim supporting quote..."
```

`--json` prints the structured object only. Refusal prints `I don't know. The documents do not cover this.` and exits with code 0.

## 5. Functional requirements

**FR1 Load.** Read every `.md` and `.txt` file in `docs/` (recursive). Skip empty files. Keep the filename as the source id.

**FR2 Chunk.** Character windows of 800 with 150 overlap (both configurable). Each chunk gets a stable id `<filename>#<index>` (zero padded, e.g. `fees.md#004`). Never produce empty chunks. Chunk size is tuned in Week 6, so keep it in `config.py`.

**FR3 Embed once.** Embed every chunk in batches and save to `.index/` (`chunks.json` + `vectors.npy` + `meta.json` with chunk size, overlap, model name, docs hash). On each question only the question is embedded. Rebuild automatically if the index is missing or the docs hash / settings changed. `--reindex` forces a rebuild.

**FR4 Search.** L2-normalise vectors, cosine similarity is a dot product with numpy. Return top 5 chunks with scores, sorted.

**FR5 Refusal gate 1.** If the best score is below `MIN_SCORE`, return a refusal without calling the answer model. `MIN_SCORE` is tuned from real runs (see PLAN.md, Phase 5).

**FR6 Answer.** Send only the top k chunks (with their ids) to the model. Use structured output with this schema:

```
Answer:
  can_answer: bool
  answer: str                 # empty or "I don't know" if can_answer is false
  citations: list[Citation]

Citation:
  source_file: str
  chunk_id: str
  quote: str                  # short verbatim excerpt from that chunk
```

The prompt says: answer only from the provided chunks, cite every claim, return `can_answer=false` if the chunks do not contain the answer.

**FR7 Refusal gate 2 and citation validation.** After the model replies:
- `can_answer=false` -> print the refusal.
- Any citation whose `chunk_id` was not in the retrieved set is dropped.
- Any citation whose `quote` is not a substring of that chunk (whitespace-normalised) is dropped.
- If `can_answer=true` but zero valid citations remain -> refusal.

**FR8 Output.** Human-readable by default, `--json` for the structured result. Show retrieved chunk ids and scores with `--debug`.

## 6. Non-functional requirements

- Python 3.11+, managed with `uv` (`pyproject.toml` + `uv.lock` committed).
- Dependencies kept minimal: `numpy`, `pydantic`, `python-dotenv`, and one model SDK (default `google-genai`, since I use a Google AI Studio key). The SDK is isolated in `rag/llm.py` so swapping providers touches one file.
- Secrets only from environment / `.env`. Never printed, never committed.
- Clear error if the API key is missing (tell me to copy `.env.example` to `.env`).
- Retry with backoff on rate limit errors (free tier).

## 7. Out of scope for v0

Rerankers, hybrid search, query rewriting, PDF parsing, a web UI, vector databases, conversation memory. Week 6 evaluation and Week 7 shipping come later.

## 8. Stretch (Track B, optional)

Index twice with two chunk sizes (e.g. 800/150 and 400/75). For my five questions, record which index retrieves the right chunk in the top 5 more often, and put the result table in the README. Needs `expected_chunk` / `expected_file` labels per question in `eval_questions.json`.

## 9. Definition of done

- [ ] Fresh clone in a new folder, add `.env`, `uv run ask.py "<question>"` works
- [ ] 10+ docs in `docs/`, each one indexed
- [ ] 5 questions run, each citation opened and read by me and it really says what the answer claims
- [ ] At least one question the docs cannot answer returns "I don't know"
- [ ] `examples.md` and `README.md` complete
- [ ] `git log -p` searched for the key, nothing found
- [ ] Pushed to GitHub (public, or TA added as collaborator), link submitted on Google Classroom
