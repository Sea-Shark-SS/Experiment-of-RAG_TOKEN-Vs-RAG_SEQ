import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "active_dense")

OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "active_sparse")

HF_CACHE_DIR = Path(os.getenv("HF_CACHE_DIR", ROOT_DIR / "hf_cache"))
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

LLM_BACKEND = os.getenv("LLM_BACKEND", "local").lower()
LOCAL_QWEN_MODEL = os.getenv("LOCAL_QWEN_MODEL", "Qwen/Qwen3.5-0.8B")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
QWEN_FLASH_MODEL = os.getenv("QWEN_FLASH_MODEL", "qwen3.5-flash")