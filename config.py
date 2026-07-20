import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

ROUTER_MODEL = "gemini-2.5-flash"
GRADER_MODEL = "gemini-2.5-flash"
GENERATOR_MODEL = "gemini-2.5-pro"
JUDGE_MODEL = "gemini-2.5-pro"

SQLITE_PATH = "data/orders.db"
CHROMA_PATH = "data/chroma_store"
CHROMA_COLLECTION = "docs"

MAX_RETRIES = 2
GRADE_THRESHOLD = 0.6

RESULTS_PATH = "eval/results.json"
CALIBRATION_LABELS_PATH = "eval/human_labels.json"