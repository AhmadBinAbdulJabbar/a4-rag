"""Tests for refusal and citation validation without network calls."""

from rag.answerer import answer_question, validate_answer
from rag.schemas import Answer, Chunk, Citation


def retrieved_chunk():
    return Chunk(chunk_id="fees.md#000", source_file="fees.md", index=0, text="Tuition is due on 15 September.")


def test_hallucinated_chunk_id_is_dropped():
    answer = Answer(can_answer=True, answer="Tuition is due.", citations=[Citation(source_file="fees.md", chunk_id="fake#000", quote="Tuition")])
    assert not validate_answer(answer, [retrieved_chunk()]).can_answer


def test_fake_quote_is_dropped():
    answer = Answer(can_answer=True, answer="Tuition is due.", citations=[Citation(source_file="fees.md", chunk_id="fees.md#000", quote="Due on Mars")])
    assert not validate_answer(answer, [retrieved_chunk()]).can_answer


def test_valid_quote_is_kept():
    answer = Answer(can_answer=True, answer="Tuition is due.", citations=[Citation(source_file="fees.md", chunk_id="fees.md#000", quote="due on 15 September")])
    result = validate_answer(answer, [retrieved_chunk()])
    assert result.can_answer
    assert len(result.citations) == 1


def test_model_refusal_is_preserved():
    answer = Answer(can_answer=False, answer="", citations=[])
    assert not validate_answer(answer, [retrieved_chunk()]).can_answer


def test_low_score_refuses_without_calling_model(monkeypatch):
    def unexpected_model_call(_prompt):
        raise AssertionError("The answer model must not be called below the score threshold")

    monkeypatch.setattr("rag.answerer.generate_answer", unexpected_model_call)
    result = answer_question("Unrelated question", [(retrieved_chunk(), 0.0)])
    assert not result.can_answer


def test_quote_validation_normalizes_whitespace():
    answer = Answer(
        can_answer=True,
        answer="Tuition is due.",
        citations=[
            Citation(
                source_file="fees.md",
                chunk_id="fees.md#000",
                quote="Tuition is\tdue on\n15 September.",
            )
        ],
    )
    assert validate_answer(answer, [retrieved_chunk()]).can_answer
