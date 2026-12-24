import time
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from evalkit import (
    encode,
    generate,
    label,
    load_golden,
    load_model
)

app = FastAPI(title="Experiment 11 - Sampling Demo")

APP_DIR = Path(__file__).resolve().parent

print("Loading model...")

tok, model = load_model()

GOLDEN = {
    item["question"]: item
    for item in load_golden()
}

print("Model ready!")


class Knobs(BaseModel):

    question: str
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 1.0
    greedy: bool = False
    runs: int = 3


@app.get("/")
def home():

    return FileResponse(
        APP_DIR / "static" / "index.html"
    )


@app.get("/questions")
def questions():

    return list(GOLDEN.keys())


@app.post("/next_token")
def next_token(k: Knobs):

    with torch.no_grad():

        logits = model(
            **encode(tok, k.question)
        ).logits[0, -1]

    temperature = max(k.temperature, 1e-5)

    probs = torch.softmax(
        logits / temperature,
        dim=-1
    )

    p, ids = torch.sort(
        probs,
        descending=True
    )

    p = p[:15]
    ids = ids[:15]

    cumulative = torch.cumsum(p, 0)

    rows = []

    for i in range(len(p)):

        in_k = (
            k.top_k == 0 or i < k.top_k
        )

        in_p = (
            k.top_p >= 1.0
            or (cumulative[i] - p[i]) < k.top_p
        )

        rows.append({

            "token": tok.decode([
                ids[i].item()
            ]),

            "p": round(p[i].item(), 4),

            "cum": round(
                cumulative[i].item(), 4
            ),

            "kept": bool(
                in_k
                and in_p
                and not (k.greedy and i > 0)
            )

        })

    return rows


@app.post("/generate")
def gen(k: Knobs):

    if k.greedy:

        setting = {
            "greedy": True
        }

    else:

        setting = {
            "temperature": k.temperature,
            "top_k": k.top_k,
            "top_p": k.top_p
        }

    item = GOLDEN.get(k.question)

    output = []

    for seed in range(max(1, min(k.runs, 5))):

        start = time.perf_counter()

        answer = generate(
            tok,
            model,
            k.question,
            setting,
            seed
        )

        output.append({

            "seed": seed,

            "answer": answer,

            "words": len(answer.split()),

            "seconds": round(
                time.perf_counter() - start, 1
            ),

            "label": (
                label(item, answer)
                if item
                else "not in golden set"
            )

        })

    return output


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001
    )