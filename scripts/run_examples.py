"""Run the five documented examples and draft examples.md from real results."""

from pathlib import Path
import sys

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.answerer import REFUSAL, answer_question
from rag.config import TOP_K
from rag.index import ensure_index
from rag.llm import embed_texts
from rag.retriever import search


QUESTIONS = [
    "What is the minimum attendance required to sit the final examination?",
    "When is tuition due for the autumn and spring terms?",
    "What is the grading scale for an A, B, C, D, and F?",
    "How long do standard books circulate?",
    "What is the university's policy on space travel leave?",
]


def find_chunk(chunks, chunk_id: str):
    """Find a chunk by ID so the example draft can include its full text."""

    return next((chunk for chunk in chunks if chunk.chunk_id == chunk_id), None)


def main() -> int:
    """Run all five questions and replace examples.md with the real results."""

    load_dotenv()
    chunks, vectors = ensure_index()
    sections: list[str] = ["# RAG Examples", ""]
    for number, question in enumerate(QUESTIONS, start=1):
        query_vector = embed_texts([question], kind="query")[0]
        retrieved = search(query_vector, vectors, chunks, k=TOP_K)
        answer = answer_question(question, retrieved)
        sections.append(f"## Example {number}")
        sections.append("")
        sections.append(f"Question: {question}")
        sections.append("")
        if answer.can_answer:
            sections.append(f"Answer: {answer.answer}")
        else:
            sections.append(f"Answer: {REFUSAL}")
        sections.append("")
        if answer.citations:
            sections.append("Citations:")
            sections.append("")
            shown: set[str] = set()
            for citation in answer.citations:
                if citation.chunk_id in shown:
                    continue
                shown.add(citation.chunk_id)
                chunk = find_chunk(chunks, citation.chunk_id)
                sections.append(f"### {citation.chunk_id}")
                sections.append("")
                sections.append(f"Quote: \"{citation.quote}\"")
                sections.append("")
                if chunk:
                    sections.append("Full chunk:")
                    sections.append("")
                    sections.append("```text")
                    sections.append(chunk.text)
                    sections.append("```")
        else:
            sections.append("Citations: none")
        sections.append("")

    Path("examples.md").write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")
    print("Wrote examples.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
