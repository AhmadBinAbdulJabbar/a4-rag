"""Command-line entry point for the university-document RAG tool."""

import argparse
import sys

from dotenv import load_dotenv

from rag.answerer import REFUSAL, answer_question
from rag.config import DOCS_DIR, TOP_K
from rag.index import ensure_index
from rag.llm import embed_texts
from rag.retriever import search
from rag.schemas import Answer


def parse_args() -> argparse.Namespace:
    """Parse the command-line question and output options."""

    parser = argparse.ArgumentParser(description="Answer questions from local documents.")
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--json", action="store_true", help="Print structured JSON only")
    parser.add_argument("--debug", action="store_true", help="Print retrieval details to stderr")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the local index")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks sent to the model")
    return parser.parse_args()


def print_human(answer: Answer) -> None:
    """Print a human-readable answer and verifiable citations."""

    if not answer.can_answer:
        print(REFUSAL)
        return
    print(f"Answer: {answer.answer}")
    if answer.citations:
        print("\nCitations:")
        for number, citation in enumerate(answer.citations, start=1):
            print(f"  [{number}] {citation.source_file}  chunk {citation.chunk_id}")
            print(f'      "{citation.quote}"')


def main() -> int:
    """Run argument, environment, retrieval, and answer checks."""

    load_dotenv()
    args = parse_args()
    if not args.question or not args.question.strip():
        print("Error: provide a non-empty question.", file=sys.stderr)
        return 2
    if not DOCS_DIR.exists():
        print("Error: missing docs/ folder.", file=sys.stderr)
        return 2
    if args.top_k <= 0:
        print("Error: --top-k must be positive.", file=sys.stderr)
        return 2

    try:
        chunks, vectors = ensure_index(reindex=args.reindex)
        query_vector = embed_texts([args.question.strip()], kind="query")[0]
        retrieved = search(query_vector, vectors, chunks, k=args.top_k)
        if args.debug:
            for chunk, score in retrieved:
                print(f"{chunk.chunk_id}\t{score:.4f}\t{chunk.text[:100]}", file=sys.stderr)
        answer = answer_question(args.question.strip(), retrieved)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(answer.model_dump_json())
    else:
        print_human(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
