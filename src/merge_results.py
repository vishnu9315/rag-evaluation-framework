import json
import os
import pandas as pd

os.makedirs("../reports", exist_ok=True)

with open("../evaluation_dataset.json", "r", encoding="utf-8") as f:
    evaluation = json.load(f)

qa = pd.read_csv("../reports/qa_results.csv")
ragas = pd.read_csv("../reports/ragas_results.csv")

rows = []

for i, item in enumerate(evaluation):

    qa_row = qa.iloc[i]
    ragas_row = ragas.iloc[i]

    # ----------------------------
    # QA Metrics
    # ----------------------------

    correctness = float(qa_row["correctness"])
    completeness = float(qa_row["completeness"])

    # ----------------------------
    # RAGAS Metrics
    # ----------------------------

    faithfulness = float(ragas_row["faithfulness"])
    answer_relevancy = float(ragas_row["answer_relevancy"])
    context_precision = float(ragas_row["context_precision"])
    context_recall = float(ragas_row["context_recall"])

    # ----------------------------
    # Convert to %
    # ----------------------------

    correctness_pct = (correctness / 5) * 100
    completeness_pct = (completeness / 5) * 100

    faithfulness_pct = faithfulness * 100
    answer_relevancy_pct = answer_relevancy * 100
    context_precision_pct = context_precision * 100
    context_recall_pct = context_recall * 100

    # ----------------------------
    # Final Score
    # ----------------------------

    final_score = round(
        correctness_pct * 0.30 +
        completeness_pct * 0.15 +
        faithfulness_pct * 0.25 +
        answer_relevancy_pct * 0.10 +
        context_precision_pct * 0.10 +
        context_recall_pct * 0.10,
        2
    )

    status = "PASS" if final_score >= 80 else "FAIL"

    rows.append({

        "TC ID": qa_row["tc_id"],

        "Query": item["question"],

        "Chatbot Response": item["answer"],

        "Expected Response": item["ground_truth"],

        "Correctness": round(correctness_pct, 2),

        "Completeness": round(completeness_pct, 2),

        "Hallucination": qa_row["hallucination"],

        "Faithfulness": round(faithfulness_pct, 2),

        "Answer Relevancy": round(answer_relevancy_pct, 2),

        "Context Precision": round(context_precision_pct, 2),

        "Context Recall": round(context_recall_pct, 2),

        "Final Score": final_score,

        "QA Status": status,

        "Remarks": qa_row["remarks"]

    })

df = pd.DataFrame(rows)

df.to_csv(
    "../reports/final_results.csv",
    index=False
)

print("Saved: reports/final_results.csv")