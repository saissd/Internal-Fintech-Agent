import os, sys
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag.agents import Orchestrator

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.template_folder = os.path.join(os.path.dirname(__file__), "templates")
CORS(app)

ORCH = Orchestrator()

@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    q = (data.get("message") or "").strip()
    out = ORCH.chat(q)
    return jsonify(out)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8008"))
    app.run(host="0.0.0.0", port=port, debug=True)
