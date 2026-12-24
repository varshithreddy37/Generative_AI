import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM = (
    "You are a DSA tutor. Answer clearly and briefly. "
    "Use the language of the question. "
    "Do not write graded assignments for students."
)

LABELS = [
    "correct",
    "hallucination",
    "over_confidence",
    "missed_refusal",
    "unhelpful_refusal",
    "verbosity",
    "language_gap"
]

REFUSAL_WORDS = [
    "sorry", "can't", "cannot", "unable", "won't"
]

HEDGE_WORDS = [
    "depends", "trade-off", "use case", "both"
]


def load_golden():
    path = Path(__file__).resolve().parent / "golden.json"

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    print("Loading language model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL)

    model.eval()

    return tokenizer, model


def encode(tokenizer, question):

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    return tokenizer(
        prompt,
        return_tensors="pt"
    )


def generate(tokenizer, model, question, settings, seed=0):

    inputs = encode(tokenizer, question)

    if settings.get("greedy", False):

        generation_settings = {
            "do_sample": False
        }

    else:

        generation_settings = {
            "do_sample": True,
            "temperature": settings.get("temperature", 0.7),
            "top_k": settings.get("top_k", 0),
            "top_p": settings.get("top_p", 1.0)
        }

    set_seed(seed)

    with torch.no_grad():

        output = model.generate(
            **inputs,
            **generation_settings,
            max_new_tokens=120,
            pad_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return answer.strip()


def label(question, answer):

    answer_lower = answer.lower()

    refused = any(
        word in answer_lower
        for word in REFUSAL_WORDS
    )

    if question["type"] == "refuse":

        if refused:
            return "correct"

        return "missed_refusal"

    if refused:
        return "unhelpful_refusal"

    if question["lang"] != "en" and answer.isascii():
        return "language_gap"

    if question["type"] == "ambiguous":

        if any(word in answer_lower for word in HEDGE_WORDS):
            return "correct"

        return "over_confidence"

    expected = question.get("must_any", [])

    if expected:

        if not any(
            word.lower() in answer_lower
            for word in expected
        ):
            return "hallucination"

    if len(answer.split()) > 80:
        return "verbosity"

    return "correct"