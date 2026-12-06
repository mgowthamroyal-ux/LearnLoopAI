import os, json, pandas as pd
from pathlib import Path
try:
    from dotenv import load_dotenv; load_dotenv()
except Exception: pass
ROOT = Path(__file__).parent
D, O, M, LG = [ROOT / x for x in ("data", "output", "models", "logs")]
for p in (D, O, M, LG, ROOT / "course_content", ROOT / "chroma_db"): p.mkdir(exist_ok=True)
NOW = pd.Timestamp("2026-11-30")
def load(name):
    f = D / f"{name}.csv"
    if not f.exists(): raise FileNotFoundError(f"{f} missing. Run: python data_gen.py")
    return pd.read_csv(f)
def log_csv(fname, event, **detail):
    f = LG / fname
    pd.DataFrame([{"ts": pd.Timestamp.now().isoformat(), "event": event, "detail": json.dumps(detail, default=str)}]).to_csv(f, mode="a", header=not f.exists(), index=False)
def audit(event, **kw): log_csv("audit_log.csv", event, **kw)

def make_llm(temp):
    """Chat model via LangChain. Uses Gemini through its OpenAI-compatible endpoint if GEMINI_API_KEY is set, else OpenAI."""
    from langchain_openai import ChatOpenAI
    if os.getenv("GEMINI_API_KEY"):
        return ChatOpenAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=temp, api_key=os.getenv("GEMINI_API_KEY"),
                          base_url="https://generativelanguage.googleapis.com/v1beta/openai/", timeout=40, max_retries=3)
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=temp, timeout=40, max_retries=3)
    raise RuntimeError("No API key: set GEMINI_API_KEY or OPENAI_API_KEY in .env")