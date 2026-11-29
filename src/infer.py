"""Inference script for generating validated 4-choice NCS JSON quizzes using the LoRA adapter."""

from __future__ import annotations

import argparse
import json

from preprocess import build_ncs_prompt, validate_quiz_json

BASE_MODEL_ID = "EleutherAI/polyglot-ko-12.8b"
DEFAULT_ADAPTER_ID = "wlsa/quiz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a 4-choice NCS quiz JSON from an excerpt.")
    parser.add_argument("--context", required=True, help="NCS explanatory passage to convert into a 4-choice quiz.")
    parser.add_argument("--base-model", default=BASE_MODEL_ID, help="Base Polyglot-ko model ID.")
    parser.add_argument("--adapter-id", default=DEFAULT_ADAPTER_ID, help="Hugging Face LoRA adapter ID or local path.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0 for greedy decoding).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_id)
    model.eval()
    model.config.use_cache = True

    prompt = build_ncs_prompt(args.context)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        return_token_type_ids=False,
        truncation=True,
        max_length=1024,
    ).to(model.device)

    do_sample = args.temperature > 0
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = args.temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    generated_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    raw_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    try:
        quiz = validate_quiz_json(raw_answer)
        print(json.dumps(quiz.to_dict(), ensure_ascii=False, indent=2))
    except ValueError as exc:
        print(f"[VALIDATION_FAILED] {exc}")
        print(raw_answer)


if __name__ == "__main__":
    main()
