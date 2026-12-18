"""Pydantic data models for chunks and answers."""

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A document chunk and its stable citation identity."""

    chunk_id: str
    source_file: str
    index: int = Field(ge=0)
    text: str


class Citation(BaseModel):
    """A verifiable citation to retrieved source text."""

    source_file: str
    chunk_id: str
    quote: str


class Answer(BaseModel):
    """A structured answer produced by the language model."""

    can_answer: bool
    answer: str
    citations: list[Citation]
