import os
import json
import time
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from ragas.llms import LangchainLLMWrapper
from langchain_aws import ChatBedrock, BedrockEmbeddings

# =====================================================
# Load Environment
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
EVALUATION_DATASET = ROOT_DIR / "evaluation_dataset.json"

load_dotenv(ROOT_DIR / ".env")

os.makedirs(REPORTS_DIR, exist_ok=True)

# =====================================================
# Judge LLM
# =====================================================

bedrock_llm = ChatBedrock(
    model_id="anthropic.claude-3-sonnet-20240229-v1:0",
    model_kwargs={
        "temperature": 0,
        "max_tokens": 4096,
    },
)

judge_llm = LangchainLLMWrapper(bedrock_llm)

# =====================================================
# Embedding Model
# =====================================================

embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0"
)

# =====================================================
# Load Evaluation Dataset
# =====================================================

with open(EVALUATION_DATASET, "r", encoding="utf-8") as f:
    data = json.load(f)

dataset = Dataset.from_dict(
    {
        "user_input": [d["question"] for d in data],
        "response": [d["answer"] for d in data],
        "retrieved_contexts": [d["source_answer"] for d in data],
        "reference": [d["ground_truth"] for d in data],
    }
)

print(dataset)

# =====================================================
# Batch Configuration
# =====================================================

BATCH_SIZE = 2

all_results = []

# =====================================================
# Evaluate Batch-by-Batch
# =====================================================

for start in range(0, len(dataset), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(dataset))

    print("\n" + "=" * 70)
    print(f"Evaluating Batch: {start + 1} to {end}")
    print("=" * 70)

    batch = dataset.select(range(start, end))

    retries = 0
    MAX_RETRIES = 5

    while retries < MAX_RETRIES:

        try:

            result = evaluate(
                dataset=batch,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                ],
                llm=judge_llm,
                embeddings=embeddings,
            )

            batch_df = result.to_pandas()

            all_results.append(batch_df)

            print(f"Batch {start + 1}-{end} completed successfully.")

            break

        except Exception as e:

            retries += 1

            wait_time = 60 * retries

            print("\nBedrock Throttled!")
            print(e)

            print(f"Retry {retries}/{MAX_RETRIES}")

            print(f"Waiting {wait_time} seconds...\n")

            time.sleep(wait_time)

    else:

        print(f"Skipping Batch {start + 1}-{end} after maximum retries.")

    # Small delay before next batch
    print("Sleeping 90 seconds before next batch...\n")
    time.sleep(90)

# =====================================================
# Merge Results
# =====================================================

print("\nMerging all batch results...")

if not all_results:
    raise RuntimeError("No RAGAS results were generated. Check the batch errors above.")

final_df = pd.concat(all_results, ignore_index=True)

print(final_df)

# =====================================================
# Save CSV
# =====================================================

final_df.to_csv(
    REPORTS_DIR / "ragas_results.csv",
    index=False
)

print("\n===================================")
print("RAGAS Evaluation Completed")
print(f"Saved: {REPORTS_DIR / 'ragas_results.csv'}")
print("===================================")
