"""Answer prompting, refusal gates, and citation validation."""

import re

from rag.config import MIN_SCORE
from rag.llm import generate_answer
from rag.schemas import Answer, Chunk, Citation

REFUSAL = "I don't know. The documents do not cover this."


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace to make citation quotes robust to formatting."""

    return re.sub(r"\s+", " ", text).strip()


def validate_answer(answer: Answer, retrieved: list[Chunk]) -> Answer:
    """Drop invalid citations and refuse when no valid citation remains."""

    if not answer.can_answer:
        return Answer(can_answer=False, answer="", citations=[])

    retrieved_by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    valid: list[Citation] = []
    for citation in answer.citations:
        chunk = retrieved_by_id.get(citation.chunk_id)
        if chunk is None:
            continue
        if citation.source_file != chunk.source_file:
            continue
        quote = normalize_whitespace(citation.quote)
        chunk_text = normalize_whitespace(chunk.text)
        if quote and quote in chunk_text:
            valid.append(citation)

    if not valid:
        return Answer(can_answer=False, answer="", citations=[])
    return Answer(can_answer=True, answer=answer.answer, citations=valid)


def answer_question(question: str, retrieved: list[tuple[Chunk, float]]) -> Answer:
    """Apply the score gate and produce a validated structured answer."""

    if not retrieved or retrieved[0][1] < MIN_SCORE:
        return Answer(can_answer=False, answer="", citations=[])

    chunk_text = "\n\n".join(
        f"Source file: {chunk.source_file}\nChunk id: {chunk.chunk_id}\nText:\n{chunk.text}"
        for chunk, _score in retrieved
    )
    prompt = (
        "You answer questions only from the provided document chunks. "
        "Do not use outside knowledge. Answer every claim with a citation. "
        "Each citation quote must be copied verbatim from its chunk and must be short. "
        "Set can_answer=false if the chunks do not contain the answer. "
        "For can_answer=false, set answer to an empty string and citations to an empty list.\n\n"
        f"CHUNKS:\n{chunk_text}\n\nQUESTION:\n{question}"
    )
    raw_answer = generate_answer(prompt)
    return validate_answer(raw_answer, [chunk for chunk, _score in retrieved])
