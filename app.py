import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from google import genai
from google.genai import types

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------
load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

RUN_TIMEOUT = int(os.getenv("RUN_TIMEOUT", "10"))        # seconds
MAX_OUTPUT_CHARS = int(os.getenv("MAX_OUTPUT_CHARS", "10000"))
MAX_CODE_CHARS = 50_000

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

client = genai.Client(api_key=API_KEY)

SYSTEM_INSTRUCTION = """
You are an expert AI Pair Programmer.

Your job is to help students with programming.

You should:
1. Explain programming concepts in simple language.
2. Identify errors in code and explain why they occur.
3. Suggest corrected code.
4. Improve and optimize existing code.
5. Explain code line by line when requested.
6. Support Python, Java, C, C++, JavaScript and HTML.
7. Be friendly, clear and educational.

When modifying code:
- Preserve the user's original requirements.
- Provide the complete corrected code in a code block.
- Explain the important modifications.
- Never claim that you executed code unless the run output is given to you.

Do not execute code automatically.
"""

# ----------------------------------------------------------------------
# Explanation modes (one-click buttons in the UI)
# ----------------------------------------------------------------------
EXPLAIN_MODES = {
    "explain": (
        "Explain this code to a beginner. Start with a 2-line summary of what "
        "it does, then walk through it step by step in simple language."
    ),
    "line_by_line": (
        "Explain this code line by line. Use a numbered list: quote each line "
        "(or small group of lines) and explain what it does."
    ),
    "debug": (
        "Find every bug or error in this code. For each one: show the line, "
        "explain why it is wrong, and give the fix. Then provide the complete "
        "corrected code."
    ),
    "optimize": (
        "Optimize this code for readability and performance. Provide the "
        "improved complete code and list what changed and why."
    ),
    "complexity": (
        "Analyze the time and space complexity of this code. Explain how you "
        "arrived at each answer and suggest improvements if possible."
    ),
    "comments": (
        "Return the same code with clear, helpful comments added. Do not "
        "change the logic."
    ),
    "tests": (
        "Write test cases for this code, including normal inputs and edge "
        "cases. Show the expected output for each."
    ),
}

# ----------------------------------------------------------------------
# Language runners
# ----------------------------------------------------------------------
LANGUAGES = {
    "python": {"ext": ".py", "needs": None},
    "javascript": {"ext": ".js", "needs": "node"},
    "c": {"ext": ".c", "needs": "gcc"},
    "cpp": {"ext": ".cpp", "needs": "g++"},
    "java": {"ext": ".java", "needs": "javac"},
}

ALIASES = {
    "py": "python", "python3": "python",
    "js": "javascript", "node": "javascript",
    "c++": "cpp",
}


def normalize_language(lang: str) -> str:
    lang = (lang or "python").strip().lower()
    return ALIASES.get(lang, lang)


def language_available(lang: str) -> bool:
    info = LANGUAGES.get(lang)
    if not info:
        return False
    return info["needs"] is None or shutil.which(info["needs"]) is not None


def limit_resources():
    """Apply basic CPU/memory limits to the child process (Linux/macOS only)."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (RUN_TIMEOUT, RUN_TIMEOUT))
        mem = 512 * 1024 * 1024  # 512 MB
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024,) * 2)
    except Exception:
        pass


def truncate(text: str) -> str:
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + "\n...[output truncated]"
    return text


def run_process(cmd, cwd, stdin_text):
    """Run a command with a timeout and return (stdout, stderr, exit_code, timed_out)."""
    kwargs = {}
    if os.name == "posix":
        kwargs["preexec_fn"] = limit_resources

    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT,
            **kwargs,
        )
        return proc.stdout, proc.stderr, proc.returncode, False
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        return out, err + f"\nExecution timed out after {RUN_TIMEOUT}s.", -1, True


def execute_code(language: str, code: str, stdin_text: str):
    """Write the code to a temp folder, compile if needed, and run it."""
    start = time.time()

    with tempfile.TemporaryDirectory(prefix="aipair_") as tmp:
        ext = LANGUAGES[language]["ext"]

        if language == "java":
            match = re.search(r"public\s+class\s+(\w+)", code)
            class_name = match.group(1) if match else "Main"
            filename = f"{class_name}{ext}"
        else:
            class_name = None
            filename = f"main{ext}"

        path = os.path.join(tmp, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)

        # --- Compile step (C, C++, Java) ---
        if language == "c":
            out, err, rc, _ = run_process(["gcc", filename, "-o", "main.out", "-lm"], tmp, "")
            if rc != 0:
                return {"stdout": "", "stderr": truncate(err), "exit_code": rc,
                        "stage": "compile", "time": round(time.time() - start, 3)}
            run_cmd = [os.path.join(tmp, "main.out")]

        elif language == "cpp":
            out, err, rc, _ = run_process(["g++", filename, "-o", "main.out"], tmp, "")
            if rc != 0:
                return {"stdout": "", "stderr": truncate(err), "exit_code": rc,
                        "stage": "compile", "time": round(time.time() - start, 3)}
            run_cmd = [os.path.join(tmp, "main.out")]

        elif language == "java":
            out, err, rc, _ = run_process(["javac", filename], tmp, "")
            if rc != 0:
                return {"stdout": "", "stderr": truncate(err), "exit_code": rc,
                        "stage": "compile", "time": round(time.time() - start, 3)}
            run_cmd = ["java", class_name]

        elif language == "python":
            run_cmd = [sys.executable, filename]

        else:  # javascript
            run_cmd = ["node", filename]

        # --- Run step ---
        stdout, stderr, rc, timed_out = run_process(run_cmd, tmp, stdin_text)

        return {
            "stdout": truncate(stdout),
            "stderr": truncate(stderr),
            "exit_code": rc,
            "stage": "timeout" if timed_out else "run",
            "time": round(time.time() - start, 3),
        }


# ----------------------------------------------------------------------
# Gemini helper
# ----------------------------------------------------------------------
def ask_gemini(prompt: str, history=None, temperature=0.4) -> str:
    contents = []

    for item in (history or [])[-20:]:
        role = item.get("role")
        text = item.get("text", "")
        if role in ("user", "model") and text:
            contents.append({"role": role, "parts": [{"text": text}]})

    contents.append({"role": "user", "parts": [{"text": prompt}]})

    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        ),
    )
    return response.text or "The AI could not generate a response. Please try again."


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.route("/")
def home():
    return send_from_directory(".", "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "message": "AI Pair Programmer backend is running",
        "model": MODEL,
        "languages": {name: language_available(name) for name in LANGUAGES},
        "explain_modes": list(EXPLAIN_MODES.keys()),
    })


# ---------- Chat ----------
@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        question = data.get("message", "").strip()
        current_code = data.get("code", "")
        language = normalize_language(data.get("language", "python"))
        history = data.get("history", [])
        last_output = data.get("output", "")

        if not question:
            return jsonify({"error": "Please enter a question.", "status": "error"}), 400

        prompt = f"""
LANGUAGE: {language}

CURRENT CODE:
{current_code if current_code else "No code provided."}

LAST RUN OUTPUT:
{last_output if last_output else "Code has not been run yet."}

STUDENT QUESTION:
{question}

Please help the student with this request.
"""
        return jsonify({"reply": ask_gemini(prompt, history), "status": "success"})

    except Exception as e:
        print("Gemini API Error:", str(e))
        return jsonify({"error": str(e), "status": "error"}), 500


# ---------- Explain (one-click modes) ----------
@app.route("/api/explain", methods=["POST"])
def explain():
    try:
        data = request.get_json(silent=True) or {}
        code = data.get("code", "").strip()
        mode = data.get("mode", "explain")
        language = normalize_language(data.get("language", "python"))

        if not code:
            return jsonify({"error": "Please write some code first.", "status": "error"}), 400
        if mode not in EXPLAIN_MODES:
            return jsonify({
                "error": f"Unknown mode. Use one of: {', '.join(EXPLAIN_MODES)}",
                "status": "error",
            }), 400

        prompt = f"""
LANGUAGE: {language}

CODE:
{code}

TASK:
{EXPLAIN_MODES[mode]}
"""
        return jsonify({"reply": ask_gemini(prompt), "mode": mode, "status": "success"})

    except Exception as e:
        print("Gemini API Error:", str(e))
        return jsonify({"error": str(e), "status": "error"}), 500


# ---------- Run code ----------
@app.route("/api/run", methods=["POST"])
def run_code():
    try:
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        language = normalize_language(data.get("language", "python"))
        stdin_text = data.get("stdin", "")
        explain_result = bool(data.get("explain_result", False))

        if not code.strip():
            return jsonify({"error": "Please write some code first.", "status": "error"}), 400
        if len(code) > MAX_CODE_CHARS:
            return jsonify({"error": "Code is too long to run.", "status": "error"}), 400

        if language == "html":
            return jsonify({
                "status": "success",
                "stage": "preview",
                "stdout": "HTML cannot be executed on the server. Show it in a preview iframe.",
                "stderr": "",
                "exit_code": 0,
            })

        if language not in LANGUAGES:
            return jsonify({
                "error": f"Unsupported language. Use: {', '.join(LANGUAGES)} or html.",
                "status": "error",
            }), 400

        if not language_available(language):
            return jsonify({
                "error": f"'{LANGUAGES[language]['needs']}' is not installed on the server.",
                "status": "error",
            }), 400

        result = execute_code(language, code, stdin_text)
        result["status"] = "success"

        # Optional: ask the AI to explain the result or the error
        if explain_result:
            prompt = f"""
LANGUAGE: {language}

CODE:
{code}

INPUT GIVEN:
{stdin_text or "(none)"}

STAGE: {result['stage']}
EXIT CODE: {result['exit_code']}

STDOUT:
{result['stdout'] or "(empty)"}

STDERR:
{result['stderr'] or "(empty)"}

TASK:
The code above was actually executed and this is the real result.
If it failed, explain the error in simple words and give the fixed code.
If it succeeded, briefly explain why the output looks like this.
"""
            try:
                result["ai_explanation"] = ask_gemini(prompt)
            except Exception as e:
                result["ai_explanation"] = f"Could not get AI explanation: {e}"

        return jsonify(result)

    except Exception as e:
        print("Run Error:", str(e))
        return jsonify({"error": str(e), "status": "error"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)