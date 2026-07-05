from flask import Flask, render_template, request, jsonify
import os
import re
import json
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
LOG_FILE = os.path.join(BASE_DIR, "chat_log.txt")
GRAPH_FILE = os.path.join(STATIC_DIR, "stress.png")

MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))

MAX_INPUT_CHARS = 2000
MAX_HISTORY_TURNS = 8

analyzer = SentimentIntensityAnalyzer()
file_lock = threading.Lock()

history: List[Dict[str, str]] = []

SYSTEM_PROMPT = """
You are a calm, warm, emotionally intelligent support chatbot.

Style:
- Sound natural, human, and deeply attentive.
- Keep responses usually to 4–7 short lines.
- Be serious when the user is distressed.
- Avoid repetitive phrasing.
- Ask at most one gentle follow-up question.
- Offer one grounded coping step when appropriate.
- Never diagnose or claim to be a therapist.
- Do not overuse emojis.

Important:
- If the user is in crisis, respond with urgency, empathy, and clear encouragement to seek immediate real-world help.
- Do not minimize the situation.
- Do not give generic filler replies.
""".strip()

START_MESSAGE = "Hello! I’m here with you. What would you like to talk about?"


CRISIS_PATTERN = re.compile(
    r"""
    (
        kill\s*myself |
        suicid(e|al|al thoughts)? |
        end\s*my\s*life |
        want\s*to\s*die |
        i\s*want\s*to\s*die |
        no\s*reason\s*to\s*live |
        better\s*off\s*dead |
        can't\s*go\s*on |
        cannot\s*go\s*on |
        take\s*my\s*life |
        end\s*it\s*all |
        hurt\s*myself |
        cut\s*myself |
        self[-\s]*harm |
        overdose |
        unalive(\s*my\s*self)? |
        i\s*don't\s*want\s*to\s*be\s*here
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def ensure_storage() -> None:
    os.makedirs(STATIC_DIR, exist_ok=True)
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "a", encoding="utf-8"):
            pass


def clean_text(text: str) -> str:
    text = (text or "").replace("\n", " ").replace("\r", " ")
    text = text.replace("|", "/")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_INPUT_CHARS]


def truncate_for_prompt(text: str, limit: int = 900) -> str:
    text = clean_text(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def is_crisis(text: str) -> bool:
    return bool(CRISIS_PATTERN.search(text or ""))


def detect_stress(text: str) -> float:
    """
    Returns a stress score from 0.0 to 1.0 using VADER sentiment.
    More negative sentiment => higher stress.
    """
    text = (text or "").strip()
    if not text:
        return 0.0

    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]  # -1.0 to +1.0

    stress = (1.0 - compound) / 2.0

    # Small sentiment refinement using VADER scores, not keyword rules.
    if scores["neg"] > 0.45:
        stress += 0.08
    elif scores["pos"] > 0.55 and scores["neg"] < 0.15:
        stress -= 0.05

    return round(max(0.0, min(stress, 1.0)), 2)


def get_risk(score: float, crisis: bool = False) -> str:
    if crisis or score >= 0.90:
        return "CRITICAL 🚨"
    if score >= 0.70:
        return "HIGH ⚠️"
    if score >= 0.35:
        return "MEDIUM"
    return "LOW"


def crisis_response() -> str:
    return (
        "I’m really sorry you’re carrying this right now. What you’re describing sounds deeply painful, and I’m glad you said it out loud.\n\n"
        "I need to be honest: this is beyond what I can safely handle as a chatbot. You deserve immediate support from a real person who can stay with you and help you through this moment.\n\n"
        "Please reach out right now to someone you trust — a friend, family member, roommate, teacher, counselor, or anyone who can be with you physically.\n"
        "If you might act on these thoughts, call emergency services immediately or go to the nearest emergency department.\n\n"
        "If you’re in India, you can contact AASRA at +91 9820466726.\n"
        "If you’re elsewhere, use a local crisis line or find one here: https://www.opencounseling.com/suicide-hotlines\n\n"
        "For the next few minutes, focus only on staying safe. Move away from anything you could use to hurt yourself, and stay close to another person if possible."
    )


def append_history(role: str, content: str) -> None:
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY_TURNS * 2:
        del history[: len(history) - (MAX_HISTORY_TURNS * 2)]


def build_messages(user_input: str) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for item in history[-(MAX_HISTORY_TURNS * 2):]:
        messages.append(
            {
                "role": item["role"],
                "content": truncate_for_prompt(item["content"]),
            }
        )

    messages.append({"role": "user", "content": truncate_for_prompt(user_input)})
    return messages


def fallback_response(stress: float = 0.0) -> str:
    if stress >= 0.7:
        return (
            "I’m here with you, and I’m taking this seriously.\n"
            "Tell me the one thing that feels heaviest right now, and we’ll stay with that."
        )
    return (
        "I’m here with you.\n"
        "Tell me what’s on your mind, and I’ll stay with you through it."
    )


def call_ollama_chat(messages: List[Dict[str, str]]) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.75,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
            "num_predict": 320,
        },
    }

    data = json.dumps(payload).encode("utf-8")
    req = Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(req, timeout=OLLAMA_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw)
            content = (obj.get("message") or {}).get("content", "").strip()
            return content
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError):
        return ""


def generate_response(user_input: str, stress: float = 0.0) -> str:
    messages = build_messages(user_input)
    response = call_ollama_chat(messages)

    if not response:
        return fallback_response(stress)

    response = response.strip()

    # Light quality guardrail: keep responses from becoming too short or robotic.
    if len(response.split()) < 6 and stress < 0.7:
        return response + "\n\nTell me a little more so I can understand this better."

    return response


def safe_parse_json_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Parse a single log line safely.
    Supports:
    - JSONL lines written by this app
    - legacy pipe-delimited lines
    - ignores malformed lines instead of crashing
    """
    line = line.strip()
    if not line:
        return None

    try:
        obj = json.loads(line)
        if isinstance(obj, dict):
            return {
                "time": obj.get("timestamp", obj.get("time", "")),
                "message": obj.get("message", ""),
                "response": obj.get("response", ""),
                "stress": float(obj.get("stress", 0.0)),
                "risk": obj.get("risk", "LOW"),
            }
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Legacy format: timestamp | message | response | stress | risk
    parts = [p.strip() for p in line.split(" | ")]
    if len(parts) == 5:
        time, msg, res, stress, risk = parts
        try:
            stress_value = float(stress)
        except ValueError:
            stress_value = 0.0
        return {
            "time": time,
            "message": msg,
            "response": res,
            "stress": stress_value,
            "risk": risk,
        }

    return None


def save_chat(message: str, response: str, stress: float, risk: str) -> None:
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message": clean_text(message),
        "response": clean_text(response),
        "stress": float(stress),
        "risk": risk,
    }

    with file_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_chat() -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    if not os.path.exists(LOG_FILE):
        return data

    with file_lock:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                item = safe_parse_json_line(line)
                if item is not None:
                    data.append(item)

    return data


def generate_graph() -> None:
    ensure_storage()
    data = read_chat()

    fig, ax = plt.subplots(figsize=(9, 4.8))

    if not data:
        ax.text(0.5, 0.5, "No chat data yet", ha="center", va="center", fontsize=14)
        ax.set_axis_off()
    else:
        stresses = [d["stress"] for d in data]
        x_values = list(range(1, len(stresses) + 1))

        ax.plot(x_values, stresses, marker="o", linewidth=2)
        ax.set_title("Stress Over Time")
        ax.set_xlabel("Conversation Number")
        ax.set_ylabel("Stress Level")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(GRAPH_FILE, dpi=150)
    plt.close(fig)


@app.route("/")
def home():
    ensure_storage()
    return render_template("index.html")


@app.route("/start", methods=["GET"])
def start():
    history.clear()
    append_history("assistant", START_MESSAGE)
    return jsonify({"response": START_MESSAGE})


@app.route("/chat", methods=["POST"])
def chat():
    ensure_storage()
    payload = request.get_json(silent=True) or {}
    user_input = clean_text(payload.get("message", ""))

    if not user_input:
        return jsonify({"response": "Please type something 😊", "stress": 0.0, "risk": "LOW"})

    stress = detect_stress(user_input)

    # Hard safety override: crisis mode must always win.
    crisis = is_crisis(user_input) or stress >= 0.88
    risk = get_risk(stress, crisis)

    if crisis:
        response = crisis_response()
    else:
        response = generate_response(user_input, stress=stress)

        # Keep this subtle and model-first.
        if stress >= 0.70:
            response += "\n\nTry one slow breath with me: inhale for 4, exhale for 6."

    append_history("user", user_input)
    append_history("assistant", response)

    save_chat(user_input, response, stress, risk)
    generate_graph()

    return jsonify(
        {
            "response": response,
            "stress": stress,
            "risk": risk,
        }
    )


@app.route("/dashboard")
def dashboard():
    ensure_storage()
    generate_graph()
    data = read_chat()

    if data:
        latest_stress = data[-1]["stress"]
        latest_risk = data[-1]["risk"]
        avg_stress = round(sum(item["stress"] for item in data) / len(data), 2)
        highest_stress = round(max(item["stress"] for item in data), 2)
        total_entries = len(data)
    else:
        latest_stress = 0.0
        latest_risk = "LOW"
        avg_stress = 0.0
        highest_stress = 0.0
        total_entries = 0

    if len(data) >= 10:
        last_5 = [item["stress"] for item in data[-5:]]
        prev_5 = [item["stress"] for item in data[-10:-5]]
        last_avg = sum(last_5) / len(last_5)
        prev_avg = sum(prev_5) / len(prev_5)

        if last_avg > prev_avg + 0.05:
            trend = "Increasing"
        elif last_avg < prev_avg - 0.05:
            trend = "Decreasing"
        else:
            trend = "Stable"
    elif len(data) >= 2:
        first = data[0]["stress"]
        last = data[-1]["stress"]
        if last > first + 0.05:
            trend = "Increasing"
        elif last < first - 0.05:
            trend = "Decreasing"
        else:
            trend = "Stable"
    else:
        trend = "Not enough data"

    alerts = [item for item in data if item["risk"] in ("HIGH ⚠️", "CRITICAL 🚨")]

    return render_template(
        "dashboard.html",
        chats=data,
        latest_stress=latest_stress,
        latest_risk=latest_risk,
        avg_stress=avg_stress,
        highest_stress=highest_stress,
        total_entries=total_entries,
        trend=trend,
        alerts=alerts,
        cache_bust=int(datetime.now().timestamp()),
    )


@app.errorhandler(500)
def internal_error(_):
    return jsonify(
        {
            "response": "Something went wrong on the server.",
            "stress": 0.0,
            "risk": "LOW",
        }
    ), 500


if __name__ == "__main__":
    ensure_storage()
    app.run(host="0.0.0.0", debug=True, threaded=True, use_reloader=False)