from flask import Flask, request, jsonify, render_template
import os
import json
import openai

app = Flask(__name__, static_folder='static', template_folder='.')

# ✅ Load OpenAI key from environment variable
openai.api_key = os.getenv("OPENAI_API_KEY")

@app.route('/')
def home():
    return render_template('index.html')

# ---------- Tumor Origin Classifier ----------
@app.route('/tumor', methods=['POST'])
def tumor_classifier():
    try:
        from TumorOriginClassifier import predict_tumor_origin
        data = request.json

        # Accept either "genes" list or comma-separated string
        genes = data.get('genes') or data.get('query') or ''
        result = predict_tumor_origin(genes)

        # ✅ wrap in {"result": ...} for front-end compatibility
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)})

# ---------- Workup Agent ----------
@app.route('/workup', methods=['POST'])
def workup_agent():
    try:
        from workup_agent import run_workup_agent
        data = request.json
        query = data.get('query', '')
        result = run_workup_agent(query)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)})

# ---------- Therapy Agent ----------
@app.route('/therapy', methods=['POST'])
def therapy_agent():
    try:
        from therapy_agent import run_therapy_agent
        data = request.json
        query = data.get('query', '')
        result = run_therapy_agent(query)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)})

# ---------- Entry Point ----------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)