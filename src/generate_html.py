import pandas as pd
from datetime import datetime

# Load data
df = pd.read_csv("../reports/final_results.csv")

total = len(df)
passed = len(df[df["QA Status"]=="PASS"])
failed = len(df[df["QA Status"]=="FAIL"])

avg_score = round(df["Final Score"].mean(), 2)
avg_faithfulness = round(df["Faithfulness"].mean(), 2)
avg_answer_relevancy = round(df["Answer Relevancy"].mean(), 2)
avg_context_precision = round(df["Context Precision"].mean(), 2)
avg_context_recall = round(df["Context Recall"].mean(), 2)
pass_rate = round((passed / total) * 100, 2) if total > 0 else 0

generated = datetime.now().strftime("%d-%b-%Y %H:%M")

# Build rows efficiently using a list
table_rows = []

for _, row in df.iterrows():
    # Dynamic styling badges based on status
    if row["QA Status"] == "PASS":
        status_badge = '<span class="badge bg-success-subtle text-success border border-success-subtle px-3 py-2 fs-6">PASS</span>'
    else:
        status_badge = '<span class="badge bg-danger-subtle text-danger border border-danger-subtle px-3 py-2 fs-6">FAIL</span>'

    row_html = f"""
    <tr>
        <td class="fw-bold text-secondary">{row['TC ID']}</td>
        <td class="text-wrap" style="max-width: 300px;">{row['Query']}</td>
        <td><span class="fw-semibold text-primary">{row['Final Score']}</span></td>
        <td>{status_badge}</td>
        <td>
            <details class="details-card">
                <summary class="btn btn-sm btn-outline-secondary fw-medium">View Evaluation Details</summary>
                <div class="details-content mt-3 p-3 bg-white border rounded shadow-sm">
                    <div class="row g-3">
                        <div class="col-md-6">
                            <h6 class="text-muted uppercase small fw-bold">Expected Response</h6>
                            <div class="p-3 bg-light rounded border text-secondary text-wrap">{row['Expected Response']}</div>
                        </div>
                        <div class="col-md-6">
                            <h6 class="text-muted uppercase small fw-bold">Chatbot Response</h6>
                            <div class="p-3 bg-light rounded border text-secondary text-wrap">{row['Chatbot Response']}</div>
                        </div>
                    </div>

                    <div class="mt-4">
                        <h6 class="text-muted uppercase small fw-bold mb-2">Metric Breakdown</h6>
                        <div class="table-responsive">
                            <table class="table table-sm table-bordered text-center align-middle m-0">
                                <thead class="table-light text-muted small">
                                    <tr>
                                        <th>Correctness</th>
                                        <th>Completeness</th>
                                        <th>Hallucination</th>
                                        <th>Faithfulness</th>
                                        <th>Answer Relevancy</th>
                                        <th>Context Precision</th>
                                        <th>Context Recall</th>
                                        <th>Final Score</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <tr>
                                        <td>{row['Correctness']}</td>
                                        <td>{row['Completeness']}</td>
                                        <td>{row['Hallucination']}</td>
                                        <td>{row['Faithfulness']}</td>
                                        <td>{row['Answer Relevancy']}</td>
                                        <td>{row['Context Precision']}</td>
                                        <td>{row['Context Recall']}</td>
                                        <td class="fw-bold text-primary">{row['Final Score']}</td>
                                    </tr>
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <div class="mt-3">
                        <h6 class="text-muted uppercase small fw-bold">Remarks</h6>
                        <p class="fst-italic text-secondary bg-light p-2 rounded border-start border-3 border-info m-0">{row['Remarks'] if pd.notna(row['Remarks']) else 'No remarks available.'}</p>
                    </div>
                </div>
            </details>
        </td>
    </tr>
    """
    table_rows.append(row_html)

rows_joined = "".join(table_rows)

html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Commerce RAG Evaluation Report</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {{
            background-color: #f8f9fa;
            font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        .hero-banner {{
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            color: white;
            padding: 2.5rem 0;
            margin-bottom: 2rem;
            border-bottom: 4px solid #3b82f6;
        }}
        .metric-card {{
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            border: none;
            border-radius: 12px;
        }}
        .metric-card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
        }}
        .table-container {{
            background: white;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            padding: 1.5rem;
            margin-top: 2rem;
        }}
        details summary {{
            cursor: pointer;
            list-style: none;
            display: inline-block;
        }}
        details summary::-webkit-details-marker {{
            display: none;
        }}
        .details-card {{
            position: relative;
        }}
        .text-wrap {{
            white-space: pre-wrap;
            word-break: break-word;
        }}
    </style>
</head>
<body>

    <div class="hero-banner">
        <div class="container">
            <div class="d-flex justify-content-between align-items-center flex-wrap gap-3">
                <div>
                    <h1 class="fw-bold m-0 tracking-tight">🎯Commerce_RAGAS_Report</h1>
                    <p class="text-white-50 m-0 mt-1">Automated LLM & RAG performance diagnostics</p>
                </div>
                <div class="text-md-end">
                    <span class="badge bg-secondary py-2 px-3 fs-7">Generated: {generated}</span>
                </div>
            </div>
        </div>
    </div>

    <div class="container">
        
        <div class="row g-4">
            <div class="col-6 col-lg-3">
                <div class="card metric-card h-100 shadow-sm border-start border-4 border-primary">
                    <div class="card-body">
                        <div class="text-muted small text-uppercase fw-bold">Total Tests</div>
                        <div class="display-6 fw-bold text-dark mt-1">{total}</div>
                    </div>
                </div>
            </div>
            <div class="col-6 col-lg-3">
                <div class="card metric-card h-100 shadow-sm border-start border-4 border-success">
                    <div class="card-body">
                        <div class="text-muted small text-uppercase fw-bold">Passed ✅</div>
                        <div class="display-6 fw-bold text-success mt-1">{passed}</div>
                    </div>
                </div>
            </div>
            <div class="col-6 col-lg-3">
                <div class="card metric-card h-100 shadow-sm border-start border-4 border-danger">
                    <div class="card-body">
                        <div class="text-muted small text-uppercase fw-bold">Failed ❌</div>
                        <div class="display-6 fw-bold text-danger mt-1">{failed}</div>
                    </div>
                </div>
            </div>
            <div class="col-6 col-lg-3">
                <div class="card metric-card h-100 shadow-sm border-start border-4 border-warning">
                    <div class="card-body">
                        <div class="text-muted small text-uppercase fw-bold">Avg Quality Score</div>
                        <div class="display-6 fw-bold text-dark mt-1">{avg_score}</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="row mt-4 g-4">
            <div class="col-md-6">
                <div class="p-4 bg-white rounded-3 shadow-sm border h-100">
                    <div class="d-flex justify-content-between align-items-center mb-2">
                        <h6 class="m-0 text-muted text-uppercase small fw-bold">Test Pass Rate</h6>
                        <span class="fw-bold text-success fs-5">{pass_rate}%</span>
                    </div>
                    <div class="progress rounded-pill" style="height:20px">
                        <div class="progress-bar bg-success progress-bar-striped" role="progressbar" style="width: {pass_rate}%"></div>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="p-4 bg-white rounded-3 shadow-sm border h-100 d-flex align-items-center justify-content-between">
                    <div>
                        <h6 class="m-0 text-muted text-uppercase small fw-bold mb-1">Average Faithfulness</h6>
                        <p class="m-0 text-secondary small">RAG Groundedness Context Score</p>
                    </div>
                    <div class="bg-light px-4 py-2 rounded-3 border">
                        <span class="fs-3 fw-bold text-dark">{avg_faithfulness}</span>
                    </div>
                </div>
            </div>
        </div>

        <div class="table-container mb-5 border">
            <h4 class="mb-4 fw-bold text-dark text-opacity-75">Test Execution Records</h4>
            <div class="table-responsive">
                <table class="table table-hover align-middle">
                    <thead class="table-light border-bottom text-secondary">
                        <tr>
                            <th scope="col" style="width: 10%">TC ID</th>
                            <th scope="col" style="width: 45%">Query</th>
                            <th scope="col" style="width: 15%">Final Score</th>
                            <th scope="col" style="width: 15%">Status</th>
                            <th scope="col" style="width: 15%">Details</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_joined}
                    </tbody>
                </table>
            </div>
        </div>

    </div>

</body>
</html>
"""

with open("../reports/Commerce_RAGAS_Report.html", "w", encoding="utf-8") as f:
    f.write(html)

print("Saved reports/Commerce_RAGAS_Report.html")