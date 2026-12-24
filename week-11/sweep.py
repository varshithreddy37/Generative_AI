import pandas as pd
import matplotlib.pyplot as plt

from evalkit import load_model, load_golden, generate, score_answer

SETTINGS = [
    {"name": "greedy", "temperature": 0, "top_k": None, "top_p": None},
    {"name": "temp_0.3", "temperature": 0.3, "top_k": None, "top_p": None},
    {"name": "temp_1.2", "temperature": 1.2, "top_k": None, "top_p": None},
    {"name": "top_k_10", "temperature": 1.2, "top_k": 10, "top_p": None},
    {"name": "top_p_0.9", "temperature": 1.2, "top_k": None, "top_p": 0.9},
]

def main():
    print("Loading model...")
    tokenizer, model = load_model()
    questions = load_golden()

    rows = []

    for setting in SETTINGS:
        seeds = [42] if setting["name"] == "greedy" else [42, 123]

        for seed in seeds:
            for question in questions:
                print(
                    f"Running {setting['name']} | "
                    f"{question['id']} | seed {seed}"
                )

                answer = generate(
                    tokenizer,
                    model,
                    question["question"],
                    temperature=setting["temperature"],
                    top_k=setting["top_k"],
                    top_p=setting["top_p"],
                    seed=seed
                )

                result = score_answer(question, answer)

                rows.append({
                    "setting": setting["name"],
                    "seed": seed,
                    "question_id": question["id"],
                    "question_type": question["type"],
                    "answer": answer,
                    "pass": result["pass"],
                    "reviewed_label": ""
                })

    df = pd.DataFrame(rows)
    df.to_csv("sweep_raw.csv", index=False)

    summary = (
        df.groupby("setting")["pass"]
        .mean()
        .reset_index(name="pass_rate")
    )

    summary.to_csv("sweep_summary.csv", index=False)

    plt.figure(figsize=(9, 5))
    plt.bar(summary["setting"], summary["pass_rate"])
    plt.ylabel("Pass Rate")
    plt.xlabel("Sampling Setting")
    plt.title("Temperature / Top-K / Top-P Comparison")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("pass_rate.png")

    print("\nExperiment completed!")
    print(summary)
    print("Generated: sweep_raw.csv, sweep_summary.csv, pass_rate.png")

if __name__ == "__main__":
    main()