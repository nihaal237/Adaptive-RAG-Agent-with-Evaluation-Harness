import json
from google import genai
from google.genai import types
from config import GOOGLE_API_KEY

client = genai.Client(api_key=GOOGLE_API_KEY)

def call_llm(prompt: str, model: str, json_mode: bool = False, max_tokens: int = 500) -> str:
    config = types.GenerateContentConfig(max_output_tokens=max_tokens)
    if json_mode:
        config.response_mime_type = "application/json"
    resp = client.models.generate_content(model=model, contents=prompt, config=config)
    return (resp.text or "").strip()

def call_llm_json(prompt: str, model: str, max_tokens: int = 300) -> dict:
    text = call_llm(prompt, model=model, json_mode=True, max_tokens=max_tokens)
    try:
        return json.loads(text)
    except Exception:
        return {}