"""Unit tests for NCS preprocessing, sliding window, and quiz JSON schema validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import (
    QuizItem,
    build_ncs_prompt,
    build_sliding_windows,
    format_training_example,
    split_sentences,
    split_train_val,
    validate_quiz_json,
)


def test_split_sentences_and_sliding_windows_preserve_context() -> None:
    raw = (
        "벼 재배에서 시비량은 토양과 기후에 따라 달라진다. "
        "보통 표준시비량과 토양검정에 의하여 결정된다. "
        "지역별 논 유형에 따른 표준 시비방법을 활용한다."
    )
    sentences = split_sentences(raw)
    assert len(sentences) == 3

    windows = build_sliding_windows(sentences, radius=1)
    assert len(windows) == 3
    assert sentences[0] in windows[0] and sentences[1] in windows[0]
    assert all(sentence in windows[1] for sentence in sentences)
    assert sentences[1] in windows[2] and sentences[2] in windows[2]


def test_format_training_example_produces_valid_schema_and_eos() -> None:
    quiz = QuizItem(
        question="다음 중 이 내용에 알맞는 것은?",
        choice1="표준시비량과 토양검정에 의해 결정된다.",
        choice2="기후 조건과는 무관하다.",
        choice3="단일 시비량만 적용한다.",
        choice4="토양검정은 사용하지 않는다.",
        answer=1,
    )
    example = format_training_example("벼 재배 시비량 결정 원리", quiz)
    assert example["text"].startswith("### 질문: 벼 재배 시비량 결정 원리")
    assert example["text"].endswith("<|endoftext|>")
    answer_part = example["text"].split("### 답변:", maxsplit=1)[1].replace("<|endoftext|>", "")
    parsed = validate_quiz_json(answer_part)
    assert parsed == quiz


def test_validate_quiz_json_normalizes_legacy_answer_key_and_stops_at_marker() -> None:
    raw = (
        '{"question": "다음 중 알맞는 것은?", "choice1": "보기1", "choice2": "보기2", '
        '"choice3": "보기3", "choice4": "보기4", "Answer": 3}\n### 질문: 다음 문항'
    )
    parsed = validate_quiz_json(raw)
    assert parsed.answer == 3


@pytest.mark.parametrize(
    "bad_output",
    [
        "JSON 없는 일반 텍스트 응답",
        '{"question": "질문", "choice1": "A", "choice2": "A", "choice3": "C", "choice4": "D", "answer": 1}',
        '{"question": "질문", "choice1": "A", "choice2": "B", "choice3": "C", "choice4": "D", "answer": "1"}',
        '{"question": "질문", "choice1": "A", "choice2": "B", "choice3": "C", "choice4": "D", "answer": 5}',
        '{"question": "", "choice1": "A", "choice2": "B", "choice3": "C", "choice4": "D", "answer": 2}',
    ],
)
def test_validate_quiz_json_rejects_malformed_or_duplicate_outputs(bad_output: str) -> None:
    with pytest.raises(ValueError):
        validate_quiz_json(bad_output)


def test_build_ncs_prompt_rejects_blank_context() -> None:
    with pytest.raises(ValueError):
        build_ncs_prompt("   ")


def test_split_train_val_is_deterministic_and_non_overlapping() -> None:
    records = [{"text": f"sample-{i}"} for i in range(20)]
    train_a, val_a = split_train_val(records, val_ratio=0.2, seed=42)
    train_b, val_b = split_train_val(records, val_ratio=0.2, seed=42)
    assert train_a == train_b and val_a == val_b
    assert len(train_a) == 16 and len(val_a) == 4
    assert {r["text"] for r in train_a}.isdisjoint({r["text"] for r in val_a})
