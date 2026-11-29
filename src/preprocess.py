"""NCS text preprocessing, sliding-window context building, and quiz JSON validation."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?다요])\s+|\n+")

NCS_INSTRUCTION_SUFFIX = (
    "문제는 '다음 중 이 내용에 알맞는 것은?' 형태로 작성하고 선택지는 4개로 구성하세요. "
    "답변은 아래 JSON 형식으로만 출력하고 다른 설명은 포함하지 마세요. "
    "question과 choice1~choice4는 문자열(string), answer는 정답 번호(1~4 정수 int)로 작성하세요: "
    '{"question": "...", "choice1": "...", "choice2": "...", "choice3": "...", "choice4": "...", "answer": 1}'
)


@dataclass(frozen=True)
class QuizItem:
    question: str
    choice1: str
    choice2: str
    choice3: str
    choice4: str
    answer: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "question": self.question,
            "choice1": self.choice1,
            "choice2": self.choice2,
            "choice3": self.choice3,
            "choice4": self.choice4,
            "answer": self.answer,
        }


def split_sentences(text: str) -> list[str]:
    """Split raw NCS explanatory text into cleaned non-empty Korean sentences."""
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    if not normalized:
        return []
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(normalized) if part.strip()]


def build_sliding_windows(sentences: list[str], radius: int = 1) -> list[str]:
    """Build [i - radius .. i + radius] sliding-window context blocks to preserve references."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    windows: list[str] = []
    for idx in range(len(sentences)):
        start = max(0, idx - radius)
        end = min(len(sentences), idx + radius + 1)
        windows.append(" ".join(sentences[start:end]))
    return windows


def build_ncs_prompt(context: str) -> str:
    """Create the standardized inference prompt for NCS 4-choice JSON question generation."""
    cleaned = context.strip()
    if not cleaned:
        raise ValueError("context must not be empty")
    return f"### 질문: {cleaned}\n\n{NCS_INSTRUCTION_SUFFIX}\n\n### 답변:"


def format_training_example(context: str, quiz: QuizItem, eos_token: str = "<|endoftext|>") -> dict[str, str]:
    """Format one (context, validated quiz JSON) pair for causal LM QLoRA fine-tuning."""
    prompt = build_ncs_prompt(context)
    answer_json = json.dumps(quiz.to_dict(), ensure_ascii=False)
    return {"text": f"{prompt} {answer_json}{eos_token}"}


def validate_quiz_json(raw_output: str) -> QuizItem:
    """Parse and validate model output against the strict 4-choice NCS quiz schema."""
    text = raw_output.strip()
    if "###" in text:
        text = text.split("###", maxsplit=1)[0].strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")

    payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Parsed output must be a JSON object")

    # Normalize legacy uppercase 'Answer' key if encountered in older model outputs.
    if "answer" not in payload and "Answer" in payload:
        payload["answer"] = payload["Answer"]

    required_str_keys = ("question", "choice1", "choice2", "choice3", "choice4")
    values: dict[str, str] = {}
    for key in required_str_keys:
        val = payload.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field '{key}' must be a non-empty string")
        values[key] = val.strip()

    choices = [values[f"choice{i}"] for i in range(1, 5)]
    if len(set(choices)) < 4:
        raise ValueError("All 4 choices must be distinct")

    answer = payload.get("answer")
    if isinstance(answer, bool) or not isinstance(answer, int) or answer not in {1, 2, 3, 4}:
        raise ValueError("Field 'answer' must be an integer between 1 and 4")

    return QuizItem(
        question=values["question"],
        choice1=values["choice1"],
        choice2=values["choice2"],
        choice3=values["choice3"],
        choice4=values["choice4"],
        answer=answer,
    )


def split_train_val(
    records: list[dict[str, str]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split formatted examples into train and validation partitions."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0.0, 1.0)")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    val_count = int(len(shuffled) * val_ratio)
    if val_ratio > 0 and len(shuffled) >= 2 and val_count == 0:
        val_count = 1
    return shuffled[val_count:], shuffled[:val_count]


def write_jsonl(records: Iterable[dict[str, str]], path: Path) -> int:
    """Write formatted training examples to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
