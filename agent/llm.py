import json
import re
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import GOOGLE_API_KEY

client = genai.Client(api_key=GOOGLE_API_KEY)

def _thinking_config(model: str):
    # Flash allows fully disabling thinking (budget=0).
    # Pro requires a minimum non-zero budget — it cannot be disabled outright.
    if "flash" in model:
        return types.ThinkingConfig(thinking_budget=0)
    return types.ThinkingConfig(thinking_budget=128)  # smallest allowed for pro

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=20),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _generate(model, contents, config):
    return client.models.generate_content(model=model, contents=contents, config=config)

def call_llm(prompt: str, model: str, json_mode: bool = False, max_tokens: int = 1500) -> str:
    config = types.GenerateContentConfig(
        max_output_tokens=max_tokens,
        thinking_config=_thinking_config(model),
    )
    if json_mode:
        config.response_mime_type = "application/json"
    resp = _generate(model, prompt, config)
    return (resp.text or "").strip()

def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    return {}

def call_llm_json(prompt: str, model: str, max_tokens: int = 1500) -> dict:
    text = call_llm(prompt, model=model, json_mode=True, max_tokens=max_tokens)
    parsed = _extract_json(text)
    if not parsed:
        print(f"[WARN] JSON parse failed for model={model}. Raw output:\n{text[:300]}")
    return parsed