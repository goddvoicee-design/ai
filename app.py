"""
Omni-AGI: a single-file Streamlit meta‑agent you can run locally.

Features (MVP):
- Unified chat UI (left sidebar = settings, model selector, API keys)
- Router that picks a tool based on your request: Chat, Image Gen, or Doc Q&A (stub)
- Memory: saves chat history per session to a local JSONL file
- "Think" mode: simple task decomposer (no background work)
- Extensible plugin system (stubs for future Sora/Veo hooks)

IMPORTANT: This MVP uses OpenAI for text+image. You can plug others in the provider registry below.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List

import streamlit as st

# ===== Optional imports that won't crash if missing =====
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# ----------------------
# Config & Paths
# ----------------------
APP_NAME = "Omni-AGI"
MEMORY_DIR = Path("./memory"); MEMORY_DIR.mkdir(exist_ok=True)
SESSIONS_DIR = MEMORY_DIR / "sessions"; SESSIONS_DIR.mkdir(exist_ok=True)

# ----------------------
# Helpers
# ----------------------

def save_chat(session_id: str, role: str, content: str, meta: Dict[str, Any] = None):
    """Append a message to a session-local JSONL log."""
    log_path = SESSIONS_DIR / f"{session_id}.jsonl"
    rec = {"role": role, "content": content}
    if meta: rec["meta"] = meta
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_chat(session_id: str) -> List[Dict[str, Any]]:
    log_path = SESSIONS_DIR / f"{session_id}.jsonl"
    if not log_path.exists():
        return []
    msgs = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                msgs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return msgs


# ----------------------
# Provider registry (extensible)
# ----------------------
class Provider:
    name: str
    def chat(self, messages: List[Dict[str, str]], model: str, **kwargs) -> str:
        raise NotImplementedError
    def image(self, prompt: str, **kwargs) -> bytes:
        raise NotImplementedError


class OpenAIProvider(Provider):
    name = "OpenAI"
    def __init__(self, api_key: str):
        if not OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed. Run: pip install openai")
        self.client = OpenAI(api_key=api_key) if api_key else None

    def chat(self, messages: List[Dict[str, str]], model: str = "gpt-4o-mini", **kwargs) -> str:
        if not self.client:
            raise RuntimeError("OpenAI API key missing. Add it in the sidebar.")
        resp = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.6),
            max_tokens=kwargs.get("max_tokens", 800)
        )
        return resp.choices[0].message.content

    def image(self, prompt: str, **kwargs) -> bytes:
        if not self.client:
            raise RuntimeError("OpenAI API key missing. Add it in the sidebar.")
        # Uses Images API; returns PNG bytes
        img = self.client.images.generate(
            model=kwargs.get("image_model", "gpt-image-1"),
            prompt=prompt,
            size=kwargs.get("size", "1024x1024")
        )
        # The SDK returns base64 data
        import base64
        b64 = img.data[0].b64_json
        return base64.b64decode(b64)


# ---- Stubs for future video providers ----
class SoraProvider(Provider):
    name = "Sora (stub)"
    def __init__(self, api_key: str | None):
        self.api_key = api_key
    def chat(self, messages, model: str, **kwargs):
        raise NotImplementedError("Sora is video-first; integrate when API access is granted.")
    def image(self, prompt: str, **kwargs):
        raise NotImplementedError("Use when API access is granted.")

class VeoProvider(Provider):
    name = "Veo (stub)"
    def __init__(self, api_key: str | None):
        self.api_key = api_key
    def chat(self, messages, model: str, **kwargs):
        raise NotImplementedError("Veo is video-first; integrate when API access is granted.")
    def image(self, prompt: str, **kwargs):
        raise NotImplementedError("Use when API access is granted.")


# ----------------------
# Tool routing
# ----------------------
TOOLS = ["Chat", "Image Generation", "Think (decompose)"]


def route(user_input: str) -> str:
    """Very simple intent router based on keywords. Replace with LLM-router later."""
    ui = user_input.lower()
    if any(k in ui for k in ["image", "logo", "icon", "poster", "thumbnail", "picture"]):
        return "Image Generation"
    if any(k in ui for k in ["plan", "steps", "how do i", "break down", "roadmap", "strategy"]):
        return "Think (decompose)"
    return "Chat"


def decompose_task(goal: str) -> List[str]:
    """Rule-based decomposer for beginners."""
    steps = []
    steps.append("Clarify the goal and constraints (time, budget, tools).")
    steps.append("List inputs you have and outputs you want.")
    steps.append("Identify 2–4 milestones.")
    steps.append("Draft a minimal test to prove each milestone works.")
    steps.append("Execute Milestone 1 today with smallest demo.")
    return steps


# ----------------------
# UI
# ----------------------
st.set_page_config(page_title=APP_NAME, page_icon="🤖", layout="wide")
st.title("🤖 Omni‑AGI — your meta‑agent (MVP)")

with st.sidebar:
    st.header("Settings")
    session_id = st.text_input("Session name", value="default")

    st.subheader("Providers")
    provider_name = st.selectbox("Provider", ["OpenAI", "Sora (stub)", "Veo (stub)"])

    st.caption("Add any keys you have. Only OpenAI is active in this MVP.")
    openai_key = st.text_input("OpenAI API Key", type="password")
    sora_key = st.text_input("Sora Key (stub)", type="password")
    veo_key = st.text_input("Veo Key (stub)", type="password")

    st.subheader("Models")
    model_text = st.text_input("Text model", value="gpt-4o-mini")
    image_model = st.text_input("Image model", value="gpt-image-1")

    st.subheader("Parameters")
    temperature = st.slider("Creativity (temperature)", 0.0, 1.2, 0.6, 0.1)
    max_tokens = st.slider("Max tokens", 64, 2048, 800, 64)

    st.markdown("---")
    st.caption("Chat is saved to ./memory/sessions/<session>.jsonl")

# Initialize provider
if provider_name == "OpenAI":
    try:
        provider = OpenAIProvider(openai_key)
    except Exception as e:
        provider = None
        st.warning(str(e))
elif provider_name == "Sora (stub)":
    provider = SoraProvider(sora_key)
else:
    provider = VeoProvider(veo_key)


# Main input
col1, col2 = st.columns([2,1])
with col1:
    user_input = st.text_area("Type what you want your AI to do:", height=120, placeholder="e.g., Plan a 30‑day gym routine for me")
with col2:
    st.write("Suggested intents:")
    st.button("Chat", key="intent_chat")
    st.button("Image Generation", key="intent_img")
    st.button("Think (decompose)", key="intent_decomp")

intent = route(user_input) if user_input else "Chat"
st.badge(intent)

# History display
history = load_chat(session_id)
if history:
    with st.expander("History", expanded=False):
        for m in history[-20:]:
            who = "🧑" if m["role"] == "user" else "🤖"
            st.markdown(f"{who} **{m['role']}**: {m['content']}")

# Action buttons
colA, colB = st.columns([1,1])
run = colA.button("Run", use_container_width=True)
clear = colB.button("Clear History", use_container_width=True)

if clear:
    (SESSIONS_DIR / f"{session_id}.jsonl").unlink(missing_ok=True)
    st.success("Cleared chat history for this session.")

# Execution
if run and user_input.strip():
    save_chat(session_id, "user", user_input)
    try:
        if intent == "Chat":
            if not provider or not isinstance(provider, OpenAIProvider):
                st.error("For the MVP, select OpenAI and provide your API key in the sidebar.")
            else:
                msgs = [{"role": "system", "content": "You are a helpful, concise meta‑agent."},
                        {"role": "user", "content": user_input}]
                answer = provider.chat(msgs, model=model_text, temperature=temperature, max_tokens=max_tokens)
                st.markdown(f"**Assistant:**\n\n{answer}")
                save_chat(session_id, "assistant", answer, {"tool": "chat", "model": model_text})

        elif intent == "Image Generation":
            if not provider or not isinstance(provider, OpenAIProvider):
                st.error("For the MVP, select OpenAI and provide your API key in the sidebar.")
            else:
                img_bytes = provider.image(user_input, image_model=image_model, size="1024x1024")
                st.image(img_bytes, caption="Generated image")
                save_chat(session_id, "assistant", "[image generated]", {"tool": "image", "model": image_model})

        elif intent == "Think (decompose)":
            steps = decompose_task(user_input)
            st.markdown("### Suggested plan")
            for i, s in enumerate(steps, 1):
                st.markdown(f"**{i}.** {s}")
            save_chat(session_id, "assistant", "\n".join(steps), {"tool": "think"})
    except Exception as e:
        st.error(f"Error: {e}")

# Footer
st.markdown("---")
st.markdown(
    "**Next upgrades**: (1) add a real LLM router, (2) plug a vector DB for memory, (3) add web search & YouTube QA, (4) integrate video models when access available."
)
