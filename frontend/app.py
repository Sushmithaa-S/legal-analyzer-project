import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import fitz  
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests
import json

load_dotenv()

app = Flask(__name__, static_folder='static', static_url_path='/static')

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
# Groq API details
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

index = None
chunks = []

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

def chunk_text(text, max_chars=500):
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]

def retrieve_chunks(query: str, top_k=5):
    global index, chunks
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]

def generate_answer(query: str, context_chunks):
    context = "\n".join([f"- {chunk}" for chunk in context_chunks])
    prompt = f"""You are a helpful assistant.Use only the given context to answer the question truthfully. Don't make up answers or hallucinate. If the answer is not in the context, say "I don't know". Based on the given context, identify and list the following:

1. The parties involved (list).
2. The key dates (list).
3. Key clauses (list of dicts with title and body).
4. The sections of the document (look for headings like "Section 1", "Section II", etc.).
5. The articles of the document (look for references like "Article 1", "Article II", etc.).
6. A summary of the document (string).

Context:
{context}

Question: {query}
Answer in JSON with these keys: 
- parties (list), 
- dates (list), 
- clauses (list), 
- sections (list),
- articles (list),
- summary (string)

Example:
{{
  "parties": ["Party A", "Party B"],
  "dates": ["2024-01-01"],
  "clauses": [{{"title": "Clause 1", "body": "Clause details"}}],
  "sections": ["Section 1", "Section II"],
  "articles": ["Article 1", "Article II"],
  "summary": "Summary text"
}}

Answer in a concise and clear format:"""

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 8000
    }

    response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    result = response.json()

    if "choices" in result:
        raw_answer = result['choices'][0]['message']['content']
        print("Raw answer from Groq:", raw_answer)

        try:
            # Try to parse JSON from the answer string
            json_start = raw_answer.find("{")
            json_end = raw_answer.rfind("}") + 1
            json_str = raw_answer[json_start:json_end]
            parsed = json.loads(json_str)
            return parsed
        except Exception:
            # If parsing fails, fallback to raw string in summary
                    return {
            "summary": raw_answer,
            "parties": [],
            "dates": [],
            "clauses": [],
            "sections": [],
            "articles": []
        }
    else:
        raise Exception(f"Groq error: {result}")

def generate_direct_answer(question: str, context_chunks):
    context = "\n".join([f"- {chunk}" for chunk in context_chunks])
    prompt = f"""You are a legal AI assistant. Answer the following question using only the provided context. Do not hallucinate or guess. If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
Answer:"""

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": "You are a helpful legal assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 500
    }

    response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    result = response.json()

    if "choices" in result:
        return result['choices'][0]['message']['content'].strip()
    else:
        return "I don't know."


@app.route('/')
def home():
    return app.send_static_file('index.html')

@app.route('/<path:filename>')
def static_pages(filename):
    return app.send_static_file(filename)

@app.route('/upload', methods=['POST'])
def upload_file():
    global chunks, index
    try:
        if 'document' not in request.files:
            return jsonify({'message': 'No file part'}), 400
        file = request.files['document']
        if file.filename == '':
            return jsonify({'message': 'No selected file'}), 400

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            raw_text = extract_text_from_pdf(filepath)
            chunks = chunk_text(raw_text)

            embeddings = embedder.encode(chunks, convert_to_numpy=True)

            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)

            query = "Provide the key parties, dates, clauses, sections, articles and summary from the document."
            top_chunks = retrieve_chunks(query)
            answer = generate_answer(query, top_chunks)

            return jsonify({"analysis": answer})

        else:
            return jsonify({'message': 'Invalid file type'}), 400
        
    except Exception as e:
        return jsonify({'message': f"Server error: {str(e)}"}), 500
    
@app.route('/ask', methods=['POST'])
def ask_question():
    global chunks, index

    try:
        data = request.get_json()
        question = data.get("question", "")

        if not question.strip():
            return jsonify({"error": "No question provided"}), 400

        if not chunks or not index:
            return jsonify({"error": "No document uploaded yet."}), 400

        top_chunks = retrieve_chunks(question)
        answer = generate_direct_answer(question, top_chunks)

        return jsonify({"answer": answer})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
