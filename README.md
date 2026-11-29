# NCS 문항 생성 LLM — 전처리 · 제한 환경 QLoRA 파인튜닝 · HF Hub 어댑터 배포

> **한 줄 요약:** 공개 QLoRA 베이스라인을 바탕으로 **NCS 원문 전처리부터 학습 데이터 구성, 제한된 Colab T4(VRAM ~15GB) 환경에서의 Polyglot-ko 12.8B 파인튜닝, 그리고 Colab 세션 휘발성 제약을 극복하기 위한 Hugging Face Hub(`wlsa/quiz`) 업로드 → 재다운로드 추론까지 전 과정(End-to-End)**을 완주한 프로젝트  
> **저장소:** [github.com/jinhyn/ncs-question-generation-llm](https://github.com/jinhyn/ncs-question-generation-llm) · **Hugging Face Adapter:** `wlsa/quiz`  
> **소속 / 기간:** 블루문드림 디지털 역량 강화 및 실무형 프로젝트 (2023.05 ~ 2023.11)  
> **핵심 어필 포인트 (본인 수행 범위):**
> 1. **데이터 전처리부터 추론까지 전 과정 수행:** NCS 설명문을 정규표현식 문장 분할 · 3문장 Sliding Window · JSON 포맷으로 직접 가공해 학습 데이터로 교체 적용하고 추론까지 연결
> 2. **제한된 GPU 환경(Colab T4 15GB)에서의 OOM 해결:** 4-bit NF4 양자화 · LoRA · Gradient Checkpointing · Batch 1 / Grad Accum 2 조합으로 12.8B 모델 학습 완주
> 3. **Colab 휘발성 제약 대응 워크플로우:** 세션 종료 시 로컬 모델 파일이 초기화되는 Colab 특성을 해결하기 위해 경량 LoRA 어댑터만 Hugging Face Hub(`wlsa/quiz`)에 업로드하고, 이후 추론 환경에서 다시 다운로드해 베이스 모델에 결합·재사용하는 구조로 운영

---

## 저장소 구조 (리팩토링 정리본)

```text
ncs-question-generation-llm/
├── src/
│   ├── preprocess.py        # 한국어 문장 분할, Sliding Window([i-1,i,i+1]), JSON 스키마 검증, Train/Val 분할
│   ├── train_qlora.py       # 로컬 NCS JSONL 기반 Polyglot-ko 12.8B QLoRA 학습 CLI (T4 fp16 일관성 · truncation)
│   └── infer.py             # LoRA 어댑터(wlsa/quiz) 로드 및 4지선다 JSON 검증 추론 CLI
├── notebooks/
│   └── ncs_qlora_finetuning.ipynb  # Colab T4 실행용 정리 노트북
├── tests/
│   └── test_preprocess.py   # 전처리·윈도우·JSON 스키마 검증 단위 테스트 (10 passed)
├── requirements.txt
└── NCS LLM Portfolio Presentation.html  # 2023년 프로젝트 발표 자료
```

---

## 1. 프로젝트 목표 및 기술 스택

### 핵심 엔지니어링 목표
1. **도메인 특화 구조화 출력 학습:** NCS 직무능력 단위 설명문에서 `question`, `choice1~4`, `answer`(정수 1~4)를 포함하는 JSON 형식 객관식 문항 생성
2. **긴 설명형 원문의 문맥 손실 방지:** 문서 전체 입력 시 길이 초과, 단일 문장 입력 시 지시어·근거 단절 문제를 해결하는 3문장 Sliding Window 전처리 구성
3. **단일 Colab T4(VRAM ~15GB)에서 12.8B 모델 학습·추론 완주:** 4-bit NF4 양자화 · LoRA · Gradient Checkpointing · Gradient Accumulation으로 OOM 극복 및 경량 어댑터(`wlsa/quiz`) 배포

### Tech Stack
| Layer | Stack & Configuration |
| --- | --- |
| **Base Model** | `EleutherAI/polyglot-ko-12.8b` (GPT-NeoX 아키텍처, 한국어 사전학습 LLM) |
| **Quantization / PEFT** | `bitsandbytes` (`load_in_4bit=True`, `nf4`, `bnb_4bit_use_double_quant=True`), `peft` LoRA (`r=8`, `lora_alpha=32`, `target_modules=["query_key_value"]`, `dropout=0.05`) |
| **Training** | PyTorch, Hugging Face `transformers` (`Trainer`), `accelerate`, `datasets`, `Gradient Checkpointing`, `paged_adamw_8bit`, Batch 1 / Grad Accum 2 |
| **Data & Deployment** | Python, 정규표현식 문장 분할 + Sliding Window, GPT API(데이터 생성 보조), Hugging Face Hub(`wlsa/quiz`), Google Colab T4 |

---

## 2. 엔드투엔드 파이프라인 아키텍처

```mermaid
flowchart LR
    subgraph Data["1. NCS 도메인 데이터 전처리 · 구축"]
        Raw["NCS 직무능력 단위 원문"] --> Split["정규표현식 문장 분할<br/>src/preprocess.py"]
        Split --> Window["Sliding Window Context<br/>[i-1, i, i+1]"]
        Window --> Synth["학습 데이터 구축 (JSONL)<br/>발표 기준 1,716건"]
        Synth --> Format["표준화 Prompt + EOS<br/>### 질문 / ### 답변 + &lt;|endoftext|&gt;"]
    end

    subgraph Train["2. QLoRA 메모리 최적화 학습 (Colab T4 ~15GB)"]
        Base["Polyglot-ko 12.8B<br/>4-bit NF4 + Double Quant"] --> LoRA["LoRA Adapter<br/>r=8 · alpha=32 · query_key_value"]
        Format --> Trainer["src/train_qlora.py<br/>truncation(1024) · T4 fp16 통일<br/>Checkpointing · paged_adamw_8bit"]
        LoRA --> Trainer
    end

    subgraph Serve["3. 저장 · 검증 추론"]
        Trainer --> Hub["Hugging Face Hub<br/>LoRA Adapter (wlsa/quiz)"]
        Hub --> Infer["src/infer.py<br/>Base(4-bit) + PeftModel<br/>validate_quiz_json() 스키마 검증"]
    end
```

---

## 3. 핵심 기술 의사결정 (Why This Design?)

| 설계 영역 | 선택한 방식 | 선택 이유 |
| --- | --- | --- |
| **베이스라인 활용 범위** | 공개 QLoRA 학습 템플릿(HF PEFT / KoAlpaca) 기반 도메인 적용 | 학습 프레임워크 재구현 대신 NCS 도메인 데이터 설계·전처리, T4 VRAM 제약 해결, 모델 추론 연동에 집중 |
| **데이터 청킹 전략** | 문장 분할 + `[앞·현재·뒤 문장]` Sliding Window | 전체 입력 시 토큰·메모리 폭증, 단일 문장 시 지시어·근거 단절을 막기 위해 3문장 윈도우로 문맥 보존 |
| **메모리 최적화** | QLoRA (4-bit NF4 + Double Quant + LoRA `query_key_value`) + `Gradient Checkpointing` + `Batch 1 / Grad Accum 2` | 12.8B FP16 학습은 T4 15GB를 초과하므로 4-bit 양자화·저랭크 어댑터·Checkpointing·누적 스텝으로 Effective Batch Size(`1×2=2`) 유지 |
| **출력 형식 통제** | 표준화 JSON 스키마 + `validate_quiz_json()` 후검증 | 자유 텍스트 생성 시 키 오타·보기 중복·정답 타입 오류가 발생하므로 `question`, 고유 `choice1~4`, 정수 `answer(1~4)`를 강제 검증 |

---

## 4. 코드 리팩토링 및 결함 수정 내역 (원본 실험 노트북 대비)

기존 실험 노트북은 QLoRA 튜토리얼 노트북을 수정해 사용하면서 튜토리얼 예시 셀과 설정 불일치가 섞여 있었습니다. 저장소 정리 과정에서 다음 5가지를 코드 수준으로 수정·모듈화했습니다.

1. **튜토리얼 잔재 제거 및 로컬 NCS JSONL 로더 분리 (`src/train_qlora.py`):** 튜토리얼 데이터셋(`Amod/mental_health_counseling_conversations`)과 무관한 예시 출력 셀을 제거하고 `--dataset-path`로 로컬 NCS JSONL을 로드하도록 변경 + Train/Validation 자동 분할(`--val-ratio 0.1`) 추가.
2. **Colab T4 `fp16` / `bf16` 불일치 수정 (`resolve_compute_dtype`):** 기존 `bnb_4bit_compute_dtype=torch.bfloat16` + `fp16=True` 혼용을 수정해, T4(Turing)에서는 `torch.float16` + `fp16=True`로 통일하고 Ampere 이상 GPU에서만 `bfloat16`을 선택하도록 변경.
3. **토크나이징 시퀀스 길이 제한 추가 (`src/train_qlora.py`):** `truncation=True, max_length=1024`를 명시해 긴 NCS 문단 입력 시 OOM 위험 차단.
4. **프롬프트 JSON 스키마 통일 및 출력 검증기 추가 (`src/preprocess.py`, `src/infer.py`):** 기존 프롬프트의 `'Answer'':'insert here'` 오타와 타입 불일치를 `{"question", "choice1"~"choice4", "answer": 1~4}`로 통일하고, 추론 결과 파싱·중복 보기 차단·레거시 `Answer` 키 호환을 수행하는 `validate_quiz_json()` 구현.
5. **추론 디바이스·종료 토큰 정리 및 단위 테스트 추가 (`src/infer.py`, `tests/test_preprocess.py`):** 입력 텐서 `.to(model.device)` 이동, 하드코딩 `eos_token_id=2` 대신 `tokenizer.eos_token_id` 사용, 전처리·검증 단위 테스트 10건 작성 및 통과 확인.

---

## 5. 실행 및 검증 경계 (사실 기준)

```bash
# 로컬 전처리·스키마 검증 단위 테스트 (CPU 실행 가능)
pytest -v tests/test_preprocess.py

# Colab T4 / GPU 환경 QLoRA 학습 예시
python src/train_qlora.py --dataset-path data/ncs_train.jsonl --output-dir outputs/ncs-qlora

# 학습된 어댑터 추론 예시
python src/infer.py --adapter-id wlsa/quiz --context "<NCS 원문>"
```

- **리팩토링 코드 로컬 검증:** `py_compile`(구문 검사), 노트북 JSON 유효성 검사, `pytest -v tests/test_preprocess.py` **10 passed / 0 failed** 확인 완료.
- **발표 자료 기록 수치 (2023년 수행 당시, 재실행 아님):** 1,716건 NCS 학습 데이터, Step 10 → 1360 기준 Training Loss **`1.356 → 0.643` (52.6% 감소)**.
- **남은 한계:** 원본 1,716건 NCS JSONL 데이터셋 파일은 저장소에 포함되지 않았으며, 리팩토링된 학습 스크립트의 GPU 재학습 및 정량 문항 품질 평가(정답 타당성·근거 일치율)는 추가 수행 대상입니다.
