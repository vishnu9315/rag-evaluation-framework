import json
import os
from pathlib import Path

import requests
import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_FILE = ROOT_DIR / "evaluation_dataset.json"

load_dotenv(ROOT_DIR / ".env")

URL = os.getenv(
    "RAG_API_URL",
    "https://devapi.myscheme.gov.in/commerce-psq-service/api/rag/stream"
)
RAG_API_KEY = os.getenv("RAG_API_KEY")

if not RAG_API_KEY:
    raise RuntimeError("Missing RAG_API_KEY. Add it to your .env file before running.")

HEADERS = {
    "Content-Type": "application/json",
    "x-api-key": RAG_API_KEY
}

golden = pd.read_csv(DATA_DIR / "golden_dataset.csv")

results = []

for _, row in golden.iterrows():

    question = row["question"]

    print(f"\nProcessing: {question}")

    payload = {
        "query": question,
        "max_results": 10,
        "search_type": "hybrid",
        "type": "generate"
    }

    response = requests.post(
        URL,
        headers=HEADERS,
        json=payload,
        stream=True,
        timeout=120
    )

    answer = ""
    source_answers = []
    source_files = []

    for line in response.iter_lines():

        if not line:
            continue

        try:
            line = line.decode("utf-8")
        except Exception:
            continue

        if not line.startswith("data: "):
            continue

        data = line[6:]

        if data == "[DONE]":
            break

        try:

            obj = json.loads(data)

            # Final generated answer
            if "answer" in obj:
                answer = obj["answer"]

            # Retrieved source documents
            if "sources" in obj:

                source_answers = []
                source_files = []

                print("\n===================================================")
                print(f"Retrieved Sources for: {question}")
                print("===================================================")

                for i, source in enumerate(obj["sources"], start=1):

                    filename = source.get(
                        "filename",
                        "Unknown"
                    )

                    source_answer = source.get(
                        "source_answer",
                        ""
                    )

                    print(f"\nSource {i}")
                    print(f"File : {filename}")
                    print("-" * 80)
                    print(source_answer[:500])     # Preview only
                    print("-" * 80)

                    source_answers.append(source_answer)
                    source_files.append(filename)

        except Exception as e:
            print("Parsing Error:", e)

    results.append(
        {
            "question": question,
            "answer": answer.strip(),
            "source_answer": source_answers,
            "ground_truth": row["ground_truth"],
            "source_files": source_files
        }
    )

pd.DataFrame(results).to_json(
    OUTPUT_FILE,
    orient="records",
    indent=2
)

print("\n======================================")
print("Evaluation dataset generated.")
print(f"Saved: {OUTPUT_FILE}")
print("======================================")
