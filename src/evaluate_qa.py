import json
import pandas as pd

from dotenv import load_dotenv
from langchain_aws import ChatBedrock

load_dotenv()

llm = ChatBedrock(
    model_id="anthropic.claude-3-sonnet-20240229-v1:0",
    model_kwargs={
        "temperature": 0,
        "max_tokens": 4096
    }
)

with open(
    "../evaluation_dataset.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

results = []

for idx, item in enumerate(data, start=1):

    question = item["question"]
    expected = item["ground_truth"]
    actual = item["answer"]

    source_answer = item.get("source_answer", [])

    if isinstance(source_answer, list):
        contexts = "\n\n".join(source_answer)
    else:
        contexts = source_answer

    print("\n======================================================")
    print(f"Evaluating TC{idx:03}")
    print(f"Source Answer Length: {len(contexts)}")
    print("======================================================")

    prompt = f"""
You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.

Your task is to evaluate whether the chatbot answer is correct, complete,
and grounded in the retrieved source evidence.

====================================================
Question
====================================================

{question}

====================================================
Retrieved Source Evidence
====================================================

{contexts}

====================================================
Expected Answer
====================================================

{expected}

====================================================
Generated Answer
====================================================

{actual}

====================================================
Evaluation Criteria
====================================================

Correctness (0-5)

5 = Completely correct.
4 = Mostly correct with minor omissions.
3 = Partially correct.
2 = Major mistakes.
1 = Mostly incorrect.
0 = Completely incorrect.

----------------------------------------------------

Completeness (0-5)

5 = Covers all important information.
4 = Missing minor details.
3 = Covers about half.
2 = Covers very little.
1 = Barely answers.
0 = No useful answer.

----------------------------------------------------

Hallucination (YES / NO)

Return YES only if the generated answer contains
information NOT supported by BOTH:

1. Retrieved Source Evidence
2. Expected Answer

Return NO otherwise.

====================================================
Important Rules
====================================================

1. Compare meaning, not wording.
2. Different wording is acceptable.
3. Extra information is acceptable ONLY IF supported
   by the retrieved evidence.
4. Unsupported information is hallucination.
5. Return ONLY valid JSON.

Example:

{{
  "correctness": 5,
  "completeness": 5,
  "hallucination": "NO",
  "remarks": "The answer is accurate and fully supported."
}}
"""

    response = llm.invoke(prompt)

    print("\n================ RESPONSE TYPE ================")
    print(type(response.content))
    print("==============================================")

    print("\n================ RAW RESPONSE ================")
    print(response.content)
    print("==============================================")

    # -------------------------------------------------
    # Handle Bedrock response
    # -------------------------------------------------

    if isinstance(response.content, str):
        content = response.content.strip()

    elif isinstance(response.content, list):

        print("\nDetected list response from Bedrock")

        content = ""

        for block in response.content:

            print(block)

            if isinstance(block, dict):

                if "text" in block:
                    content += block["text"]

            elif hasattr(block, "text"):
                content += block.text

        content = content.strip()

    else:
        content = str(response.content)

    print("\n================ CONTENT ================")
    print(content)
    print("=========================================")

    try:

        # Remove markdown if present
        if content.startswith("```"):
            content = content.replace("```json", "")
            content = content.replace("```", "")
            content = content.strip()

        # Extract JSON if Claude added explanation
        start = content.find("{")
        end = content.rfind("}")

        if start != -1 and end != -1:
            content = content[start:end + 1]

        print("\n============= FINAL CONTENT TO PARSE =============")
        print(content)
        print("==================================================")

        print("\nAttempting JSON Parse...\n")

        result = json.loads(content)

        print("✅ JSON Parsed Successfully")

        results.append(
            {
                "tc_id": f"TC{idx:03}",
                "question": question,
                "correctness": result["correctness"],
                "completeness": result["completeness"],
                "hallucination": result["hallucination"],
                "remarks": result["remarks"]
            }
        )

    except Exception as e:

        print("\n❌ JSON Parsing Failed")
        print(e)

        print("\nContent Received:")
        print(content)

        results.append(
            {
                "tc_id": f"TC{idx:03}",
                "question": question,
                "correctness": 0,
                "completeness": 0,
                "hallucination": "UNKNOWN",
                "remarks": f"Parsing Error: {e}"
            }
        )

df = pd.DataFrame(results)

df.to_csv(
    "../reports/qa_results.csv",
    index=False
)

print("\n====================================")
print("QA Evaluation Completed")
print("Saved: ../reports/qa_results.csv")
print("====================================")