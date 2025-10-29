import requests, json

QUERIES = [
  "What are the projects in progress?",
  "List all completed projects.",
  "Why were the halted projects stopped?",
  "Who is the Product Owner for the Loan Eligibility Predictor?",
  "What are the masking techniques used by the Data Masking Tool?",
  "What is the value proposition of the Fraud Detection System?",
  "Who is the point of contact (Product Owner)?",
  "What is Jennifer Chang's project?",
  "How many projects are in the document?",
  "List the names of the completed projects.",
  "group the stuff by where they stand right now",
  "who owns loan thing",
  "masking ideas used?"
]

for q in QUERIES:
    r = requests.post("http://127.0.0.1:8008/api/chat", json={"message": q}, timeout=60)
    r.raise_for_status()
    data = r.json()
    print("\n=== QUERY ===\n", q)
    print("=== ANSWER (first 600 chars) ===\n", data["answer"][:600])
    print("=== NUM CONTEXTS ===", len(data.get("contexts", [])))
