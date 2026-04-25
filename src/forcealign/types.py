from dataclasses import dataclass


@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float
    end: float
    score: float
