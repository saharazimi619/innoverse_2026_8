"""Hard-offline environment setup for the meeting pipeline.

Import this module FIRST — before any third-party library that pulls in
huggingface_hub (gradio does). huggingface_hub reads HF_HUB_OFFLINE /
TRANSFORMERS_OFFLINE at import time and caches the result, so the flags
must be set before that library is first imported, not after.
"""
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE  # models_cache is created next to the app (by setup.py)

MODELS_DIR = _PROJECT_ROOT / "models_cache"
HF_DIR = MODELS_DIR / "huggingface"
HF_HUB_DIR = HF_DIR / "hub"

os.environ.setdefault("HF_HOME", str(HF_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HUB_DIR))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_DIR / "transformers"))
os.environ.setdefault("HF_DATASETS_CACHE", str(MODELS_DIR / "datasets"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
