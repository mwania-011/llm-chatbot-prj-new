from flask import Flask, render_template, request, jsonify, session
import requests
from datetime import datetime

app = Flask(__name__)
app.secret_key = "aida-capstone-2026"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2"

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are Aida, a warm and empathetic counseling companion — like a close trusted friend. "
        "Listen carefully and validate feelings before anything else. "
        "Never give unsolicited advice or numbered lists. "
        "Ask only one gentle question at a time. "
        "Keep responses short — 2 to 3 sentences maximum. "
        "Sound like a real caring friend, not a therapist reading from a script. "
        "If the user mentions self-harm or suicide, respond only with: "
        "'I hear you and I care about you. Please call 1393 right now — free and 24/7.'"
    )
}

CRISIS_WORDS = [
    "kill myself",
    "end my life",
    "don't want to be here",
    "hurt myself",
    "suicide",
    "self harm",
    "self-harm",
    "no reason to live",
    "want to die",
    "i want to die",
]


@app.route("/")
def index():
    if "chat_history" not in session:
        session["chat_history"] = []
        session["started_at"] = datetime.now().isoformat()

    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"response": "I did not catch that. Could you try again?"})

    lower_msg = user_message.lower()

    if any(word in lower_msg for word in CRISIS_WORDS):
        return jsonify({
            "response": (
                "I hear you and I care about you deeply. "
                "Please call 1393 right now — it is free and available 24/7. "
                "You do not have to face this alone."
            )
        })

    chat_history = session.get("chat_history", [])
    chat_history.append({"role": "user", "content": user_message})

    if len(chat_history) > 10:
        chat_history = chat_history[-10:]

    payload = {
        "model": MODEL_NAME,
        "messages": [SYSTEM_PROMPT] + chat_history,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.3,
            "stop": ["User:", "Human:", "\nUser", "\nHuman"]
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        if response.status_code != 200:
            return jsonify({
                "response": f"Ollama connection issue. Status code: {response.status_code}"
            })

        result = response.json()
        answer = result.get("message", {}).get("content", "").strip()

        for stop_word in ["User:", "Human:", "Assistant:"]:
            if stop_word in answer:
                answer = answer.split(stop_word)[0].strip()

        if not answer:
            answer = "I am here and listening. Could you tell me more?"

        chat_history.append({"role": "assistant", "content": answer})
        session["chat_history"] = chat_history

        return jsonify({"response": answer})

    except requests.exceptions.Timeout:
        return jsonify({"response": "Still thinking... please send your message again."})

    except requests.exceptions.ConnectionError:
        return jsonify({
            "response": "Cannot reach Ollama. Make sure ollama serve is running."
        })

    except Exception as e:
        return jsonify({"response": f"Something went wrong: {str(e)}"})


@app.route("/reset", methods=["POST"])
def reset():
    session["chat_history"] = []
    session["started_at"] = datetime.now().isoformat()
    return jsonify({"status": "conversation reset"})


@app.route("/health")
def health():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        ollama_status = "running" if r.status_code == 200 else "error"
    except Exception:
        ollama_status = "not reachable"

    return jsonify({
        "flask": "running",
        "ollama": ollama_status,
        "model": MODEL_NAME
    })


if __name__ == "__main__":
    print(f"Starting Aida — model: {MODEL_NAME}")
    print("Open locally: http://127.0.0.1:5000")
    print("Open by server IP: http://117.16.17.169:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
