"""Standalone FastAPI app for the research_agent_reflection.ipynb workflow."""

import os
from typing import Optional

import aisuite as ai
from aisuite.provider import LLMError
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = "openai:gemini-3.5-flash-lite"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

app = FastAPI(
    title="Research Agent Reflection API",
    description="Generate an essay draft, reflect on it, and produce a revised final essay.",
    version="1.0.0",
)

_client: Optional[ai.Client] = None


def get_client() -> ai.Client:
    """Lazily initialize and return the aisuite Client."""
    global _client
    if _client is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set in .env or environment variables.")
        _client = ai.Client(
            {
                "openai": {
                    "api_key": api_key,
                    "base_url": GEMINI_OPENAI_BASE_URL,
                }
            }
        )
    return _client


def _complete(content: str, model: str) -> str:
    """Send a single user message to the configured model and return text content."""
    response = get_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
    )
    return response.choices[0].message.content


def generate_draft(prompt: str, model: str = DEFAULT_MODEL) -> str:
    instructions = f"""
    - You are a helpful assistant.
    - The essay structure be like Introduction, Body and Conclusion.
    - Do the deep research and write essay.

    Prompt: {prompt}
    Model: {model}
    """
    return _complete(instructions, model)


def reflect_on_draft(draft: str, model: str = DEFAULT_MODEL) -> str:
    instruction = f"""
    - Read the essay draft.
    - Review the generated essay *draft* and provide constructive feedback on areas of improvement.

    Draft: {draft}
    Model: {model}
    """
    return _complete(instruction, model)


def revised_draft(draft: str, feedback: str, model: str = DEFAULT_MODEL) -> str:
    instruction = f"""
    - Read the *draft* clearly.
    - Read the *feedback* on draft clearly.
    - Now generate the revised draft taking above two into consideration.

    Draft: {draft}
    Feedback: {feedback}
    Model: {model}
    """
    return _complete(instruction, model)


@app.exception_handler(LLMError)
def handle_llm_error(_request: Request, exc: LLMError) -> JSONResponse:
    message = str(exc)
    status_code = 429 if "429" in message else 503 if "503" in message else 502
    return JSONResponse(status_code=status_code, content={"detail": message})


@app.exception_handler(RuntimeError)
def handle_runtime_error(_request: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


class DraftRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(default=DEFAULT_MODEL, min_length=1)


class ReflectRequest(BaseModel):
    draft: str = Field(..., min_length=1)
    model: str = Field(default=DEFAULT_MODEL, min_length=1)


class ReviseRequest(BaseModel):
    draft: str = Field(..., min_length=1)
    feedback: str = Field(..., min_length=1)
    model: str = Field(default=DEFAULT_MODEL, min_length=1)


class ResearchRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(default=DEFAULT_MODEL, min_length=1)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Research Agent Reflection</title>
  <style>
    :root { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color: #1f2937; background: #f8fafc; }
    body { max-width: 960px; margin: 2rem auto; padding: 0 1rem; }
    h1 { margin-bottom: 0.25rem; }
    .subtitle { color: #4b5563; margin-top: 0; margin-bottom: 1.5rem; }
    .card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    label { display: block; font-weight: 600; margin-bottom: 0.35rem; }
    input, textarea { width: 100%; box-sizing: border-box; padding: 0.65rem 0.75rem; border: 1px solid #d1d5db; border-radius: 8px; font: inherit; background: #fff; }
    textarea { min-height: 110px; resize: vertical; }
    .row { display: flex; gap: 0.75rem; flex-wrap: wrap; align-items: center; margin-top: 0.85rem; }
    button { border: none; border-radius: 8px; padding: 0.6rem 1rem; font: inherit; font-weight: 600; cursor: pointer; background: #2563eb; color: #fff; }
    button.secondary { background: #0f766e; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .status { margin-top: 0.75rem; font-size: 0.95rem; color: #374151; }
    .error { color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; padding: 0.65rem 0.85rem; border-radius: 8px; margin-top: 0.75rem; display: none; }
    .output { white-space: pre-wrap; line-height: 1.55; background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.85rem; min-height: 70px; margin-top: 0.5rem; }
    .links { font-size: 0.9rem; margin-left: auto; }
    a { color: #2563eb; }
  </style>
</head>
<body>
  <h1>Research Agent Reflection</h1>
  <p class="subtitle">Generate an essay draft, reflect on it, and revise it using FastAPI + Gemini.</p>

  <div class="card">
    <label for="prompt">Essay Prompt</label>
    <textarea id="prompt">Write an essay about *Road map to become an agentic ai engineer*.</textarea>

    <div style="margin-top: 0.75rem;">
      <label for="model">Model</label>
      <input id="model" type="text" value="openai:gemini-3.5-flash-lite" />
    </div>

    <div class="row">
      <button id="btn-run" onclick="runFullPipeline()">Run Full Pipeline</button>
      <button id="btn-draft" class="secondary" onclick="runDraftOnly()">1. Draft</button>
      <button id="btn-reflect" class="secondary" onclick="runReflectOnly()">2. Reflect</button>
      <button id="btn-revise" class="secondary" onclick="runReviseOnly()">3. Revise</button>
      <span class="links"><a href="/docs" target="_blank">Swagger Docs (/docs)</a></span>
    </div>

    <div id="status" class="status"></div>
    <div id="error" class="error"></div>
  </div>

  <div class="card">
    <label>1. Initial Draft</label>
    <div id="draft-out" class="output"></div>
  </div>

  <div class="card">
    <label>2. Reflection Feedback</label>
    <div id="feedback-out" class="output"></div>
  </div>

  <div class="card">
    <label>3. Final Revised Essay</label>
    <div id="final-out" class="output"></div>
  </div>

  <script>
    const buttons = ["btn-run", "btn-draft", "btn-reflect", "btn-revise"].map(id => document.getElementById(id));
    const statusEl = document.getElementById("status");
    const errorEl = document.getElementById("error");
    const draftEl = document.getElementById("draft-out");
    const feedbackEl = document.getElementById("feedback-out");
    const finalEl = document.getElementById("final-out");

    function setBusy(busy, message = "") {
      buttons.forEach(btn => { btn.disabled = busy; });
      statusEl.textContent = message;
      if (busy) {
        errorEl.style.display = "none";
        errorEl.textContent = "";
      }
    }

    function showError(msg) {
      errorEl.textContent = msg;
      errorEl.style.display = "block";
    }

    async function postJson(path, body, loadingMsg) {
      setBusy(true, loadingMsg);
      try {
        const res = await fetch(path, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || `Request failed (${res.status})`);
        }
        return data;
      } catch (err) {
        showError(err.message);
        return null;
      } finally {
        setBusy(false, "");
      }
    }

    async function runFullPipeline() {
      const prompt = document.getElementById("prompt").value.trim();
      const model = document.getElementById("model").value.trim();
      if (!prompt) return showError("Please enter a prompt.");
      draftEl.textContent = "";
      feedbackEl.textContent = "";
      finalEl.textContent = "";
      const data = await postJson("/research", { prompt, model }, "Running draft -> reflect -> revise...");
      if (data) {
        draftEl.textContent = data.draft;
        feedbackEl.textContent = data.feedback;
        finalEl.textContent = data.final_essay;
        statusEl.textContent = "Completed full reflection pipeline.";
      }
    }

    async function runDraftOnly() {
      const prompt = document.getElementById("prompt").value.trim();
      const model = document.getElementById("model").value.trim();
      if (!prompt) return showError("Please enter a prompt.");
      const data = await postJson("/draft", { prompt, model }, "Generating draft...");
      if (data) {
        draftEl.textContent = data.draft;
        statusEl.textContent = "Draft generated.";
      }
    }

    async function runReflectOnly() {
      const draft = draftEl.textContent.trim();
      const model = document.getElementById("model").value.trim();
      if (!draft) return showError("Generate a draft first.");
      const data = await postJson("/reflect", { draft, model }, "Reflecting on draft...");
      if (data) {
        feedbackEl.textContent = data.feedback;
        statusEl.textContent = "Reflection complete.";
      }
    }

    async function runReviseOnly() {
      const draft = draftEl.textContent.trim();
      const feedback = feedbackEl.textContent.trim();
      const model = document.getElementById("model").value.trim();
      if (!draft || !feedback) return showError("Generate both a draft and feedback first.");
      const data = await postJson("/revise", { draft, feedback, model }, "Revising essay...");
      if (data) {
        finalEl.textContent = data.final_essay;
        statusEl.textContent = "Revision complete.";
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "docs": "/docs"}


@app.post("/draft")
def create_draft(payload: DraftRequest) -> dict[str, str]:
    draft = generate_draft(payload.prompt, payload.model)
    return {"model": payload.model, "draft": draft}


@app.post("/reflect")
def reflect(payload: ReflectRequest) -> dict[str, str]:
    feedback = reflect_on_draft(payload.draft, payload.model)
    return {"model": payload.model, "feedback": feedback}


@app.post("/revise")
def revise(payload: ReviseRequest) -> dict[str, str]:
    final_essay = revised_draft(payload.draft, payload.feedback, payload.model)
    return {"model": payload.model, "final_essay": final_essay}


@app.post("/research")
def run_research(payload: ResearchRequest) -> dict[str, str]:
    draft = generate_draft(payload.prompt, payload.model)
    feedback = reflect_on_draft(draft, payload.model)
    final_essay = revised_draft(draft, feedback, payload.model)
    return {
        "prompt": payload.prompt,
        "model": payload.model,
        "draft": draft,
        "feedback": feedback,
        "final_essay": final_essay,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
