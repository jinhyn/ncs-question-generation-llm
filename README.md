# NCS 문항 생성 LLM — LLM Fine-Tuning & Resource Optimization Portfolio

> **한 줄 요약:** NCS 직무능력 단위 설명형 원문을 4지선다 JSON 객관식 문항으로 생성하기 위해 **Sliding Window 기반 문맥 보존 데이터 파이프라인**과 **Colab T4(VRAM ~15GB) 환경에서의 Polyglot-ko 12.8B QLoRA 메모리 최적화**를 설계·실험한 프로젝트  
> **저장소:** [github.com/jinhyn/career-portfolio-2026/tree/main/ncs-llm](https://github.com/jinhyn/ncs-question-generation-llm) · **Hugging Face Adapter:** `wlsa/quiz`  
> **소속 / 기간:** 블루문드림 디지털 역량 강화 및 실무형 프로젝트 (2023.05 ~ 2023.11)  
> **역할 및 근거 경계:** 데이터 생성·전처리 및 오픈소스 LLM Fine-tuning 환경 구성 담당. 발표 HTML과 정제 노트북(`huggingface_upload.sanitized.ipynb`)을 대조해 발표 수치와 보존 코드 간 경계를 명확히 구분합니다.

---

## 1. 프로젝트 목표 및 기술 스택

### 핵심 엔지니어링 목표
1. **도메인 특화 구조화 출력 학습:** NCS 직무능력 단위 설명문에서 `question`, `choice1~4`, `Answer`를 포함하는 JSON 형식 객관식 문항 생성
2. **긴 설명형 원문의 문맥 손실 방지:** 문서 전체 입력 시 길이 초과, 단일 문장 입력 시 지시어·근거 단절 문제를 해결하는 전처리 파이프라인 구성
3. **단일 Colab T4(VRAM ~15GB)에서 12.8B 모델 학습·추론 완주:** 하드웨어 교체 없이 4-bit 양자화·LoRA·Gradient Checkpointing·Gradient Accumulation으로 OOM 극복 및 경량 어댑터 배포

### Tech Stack (발표 HTML & 노트북 확인 기준)
| Layer | Stack & Configuration |
| --- | --- |
| **Base Model** | `EleutherAI/polyglot-ko-12.8b` (GPT-NeoX 아키텍처, 한국어 사전학습 LLM) |
| **Quantization / PEFT** | `bitsandbytes` (`load_in_4bit=True`, `nf4`, `bnb_4bit_use_double_quant=True`), `peft` LoRA (`r=8`, `lora_alpha=32`, `target_modules=["query_key_value"]`, `dropout=0.05`) |
| **Training** | PyTorch, Hugging Face `transformers` (`Trainer`), `accelerate`, `datasets`, `Gradient Checkpointing`, `paged_adamw_8bit`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2` |
| **Data & Deployment** | Python, 정규표현식 기반 문장 분할 + Sliding Window, GPT API (데이터 생성 보조), Hugging Face Hub (`wlsa/quiz`), Google Colab T4 |

---

## 2. 엔드투엔드 파이프라인 아키텍처

```mermaid
flowchart LR
    subgraph Data["1. 데이터 전처리 · 구축 (발표 자료 기준)"]
        Raw["NCS 직무능력 단위 원문"] --> Split["정규표현식 문장 분할"]
        Split --> Window["Sliding Window Context<br/>[i-1, i, i+1]"]
        Window --> Synth["GPT API 보조 생성<br/>Instruction / Output (1,716건)"]
        Synth --> Format["Prompt 포맷팅<br/>### 질문 / ### 답변 + &lt;|endoftext|&gt;"]
    end

    subgraph Train["2. QLoRA 메모리 최적화 학습 (Colab T4 ~15GB)"]
        Base["Polyglot-ko 12.8B<br/>4-bit NF4 + Double Quant"] --> LoRA["LoRA Adapter<br/>r=8 · alpha=32 · query_key_value"]
        Format --> Trainer["Trainer<br/>Batch 1 · Grad Accum 2<br/>Gradient Checkpointing · paged_adamw_8bit"]
        LoRA --> Trainer
    end

    subgraph Serve["3. 저장 · 재로드 추론"]
        Trainer --> Hub["Hugging Face Hub<br/>LoRA Adapter (wlsa/quiz)"]
        Hub --> Infer["Base(4-bit) + PeftModel.from_pretrained<br/>use_cache=True · max_new_tokens=256"]
    end
```

---

## 3. 핵심 기술 의사결정 (Why This Design?)

| 설계 영역 | 선택한 방식 | 고려한 대안 및 선택 이유 |
| --- | --- | --- |
| **데이터 청킹 전략** | 문장 분할 + `[앞·현재·뒤 문장]` Sliding Window | 문서 전체를 넣으면 토큰 길이·메모리가 폭증하고, 단일 문장만 쓰면 지시어와 앞뒤 설명 근거가 사라짐. 3문장 윈도우로 문맥 연속성과 샘플 크기를 균형 있게 확보 |
| **학습 데이터 구축** | GPT API로 `Instruction / Output` 초안 생성 → 오픈소스 `Polyglot-ko 12.8B` 학습 | 수작업으로 1,700+ 문항을 직접 제작하기엔 일정·인력 제약이 큼. 상용 API 의존을 추론 단계까지 가져가지 않고 데이터 생성 보조로만 활용해 로컬/오픈소스 모델 파인튜닝을 목표로 설정 |
| **메모리 최적화** | **QLoRA** (4-bit NF4 + Double Quantization + LoRA `query_key_value`) | 12.8B 모델을 FP16으로 전체 파인튜닝하면 가중치·그래디언트·옵티마이저 상태가 T4 15GB를 크게 초과함. 4-bit로 베이스 가중치 점유를 줄이고, 어텐션 `query_key_value` 저랭크 어댑터만 학습해 파라미터 수를 극소화 |
| **OOM 2차 대응** | `Gradient Checkpointing` + `Batch 2→1` + `Grad Accum 1→2` + `paged_adamw_8bit` | 모델 로드 성공 후에도 학습 중 Activation/Gradient 피크로 OOM 발생. Checkpointing으로 중간 활성값 저장을 줄이고, 물리 배치를 줄인 대신 누적 스텝을 늘려 Effective Batch Size(`1×2=2`)를 유지 |
| **어댑터 배포** | Hugging Face Hub에 LoRA 가중치만 업로드 (`wlsa/quiz`) | Colab 세션 종료 시 로컬 파일이 휘발되는 문제와 12.8B 전체 가중치 저장·전송 비용을 해결하기 위해 경량 어댑터만 저장하고 추론 시 베이스 모델에 결합 |

---

## 4. 코드·산출물 기반 트러블슈팅 사례

### Case 1. 긴 NCS 원문의 문맥 단절과 출력 형식 붕괴
- **문제:** 설명형 NCS 원문을 단순 길이 기준으로 자르거나 단일 문장으로 나누면 앞뒤 맥락이 끊겨 질문과 보기의 근거가 어긋나고 원하는 JSON 형식이 무너짐.
- **해결 (발표 HTML Slide 04~06):**
```python
for i in range(len(sentences)):
    start = max(0, i - 1)
    end = min(len(sentences), i + 2)
    context = sentences[start:end]

text = f"### 질문: {Instruction}\n\n### 답변: {Output}<|endoftext|>"
```
- `### 질문` / `### 답변` 구분자와 GPT-NeoX 종료 토큰(`<|endoftext|>`, `tokenizer.pad_token = tokenizer.eos_token`)을 명시해 모델이 입력과 출력 경계, 생성 종료 시점을 학습하도록 설계 (`huggingface_upload.sanitized.ipynb:79-81, 227`).

---

### Case 2. Colab T4 단일 GPU에서의 12.8B OOM 및 라이브러리 충돌 해결
- **문제:** `Polyglot-ko 12.8B` 로드 및 학습 단계에서 CUDA OOM이 반복 발생했고, 최신 `bitsandbytes`·`transformers`·`peft`·`accelerate` 간 인자·버전 충돌 발생.
- **해결 (`huggingface_upload.sanitized.ipynb:99-112, 152-198, 229-245`):**
```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)
config = LoraConfig(r=8, lora_alpha=32, target_modules=["query_key_value"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
```
- `use_cache=False`(학습 시 gradient checkpointing 호환) / `use_cache=True`(추론 시 속도 확보), `optim="paged_adamw_8bit"` 적용.
- **결과 (발표 HTML Slide 10 기록 수치):** Step 10 → 1360 (Epoch 1.59/2 시점 캡처 기준) Training Loss **`1.356 → 0.643` (52.6% 감소)**.

---

## 5. 실제 노트북 대조에서 확인한 코드 한계 및 개선 과제 (증거 투명성)

> 실제 보존된 노트북(`huggingface_upload.sanitized.ipynb`)과 발표 HTML을 대조했을 때 확인되는 한계와 향후 프로덕션화 개선 포인트입니다.

1. **보존 노트북의 데이터셋 불일치 (`ipynb:53`):** 현재 확보된 `huggingface_upload.sanitized.ipynb`는 QLoRA 튜토리얼 혼합 실험본으로 활성 `load_dataset`이 `Amod/mental_health_counseling_conversations`로 남아 있음(NCS 문항 추론 셀 `273, 315, 333`은 포함). 따라서 **발표자료의 1,716건 및 Loss 1.356→0.643은 발표 기록 수치**로 구분하며, NCS 전용 전처리·학습 원본 및 데이터셋 재확보가 필요.
2. **T4 GPU `bf16` vs `fp16` 설정 불일치 (`ipynb:107` vs `237`):** `bnb_4bit_compute_dtype=torch.bfloat16`과 `TrainingArguments(fp16=True)`가 혼용되어 있음. Colab T4(Turing 아키텍처)는 native `bfloat16`을 지원하지 않으므로 `torch.float16`으로 통일하는 것이 일관적.
3. **시퀀스 길이 제한 누락 (`ipynb:127`):** `tokenizer(samples["text"])`에 `max_length`·`truncation=True`가 빠져 있어 긴 샘플 입력 시 peak VRAM 급증 위험 존재 → 토크나이징 단계에 명시적 truncation 추가 필요.
4. **프롬프트 스키마 오타 및 타입 불일치 (`ipynb:315`):** 프롬프트에는 `answer는 int로 처리`라고 지시하면서 예시에는 `'Answer'':'insert here'`(대문자 키, 문자열 예시, 따옴표 오타)가 혼재 → Pydantic/JSON Schema 기반 제약 디코딩(Structured Output) 및 출력 파싱 검증 파이프라인 도입 필요.
5. **일반화·품질 평가 체계 부재:** Train/Validation/Test 분리 미흡, Loss 감소만으로 문항 정확도를 판단할 수 없으므로 **정답 타당성 · 원문 근거성 · JSON 파싱 성공률 · 보기 중복률** 정량 평가 및 `requirements.txt` 버전 고정 필요.
