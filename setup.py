"""
Meeting AI Analyzer — Stage 1: one-time setup.

Run this ONCE on a machine WITH internet BEFORE launching the app:

    python setup.py

What it does:
  1. Installs all Python libraries from requirements.txt
  2. Installs the spaCy English model (en_core_web_sm)
  3. Downloads the Hugging Face models into ./models_cache
     (whisper-large-v3 ~3 GB, roberta-large-ner ~1.3 GB, t5-small, MiniLM)

The app itself always runs fully offline afterwards.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

MODELS_DIR = HERE / "models_cache"
HF_DIR = MODELS_DIR / "huggingface"
HF_HUB_DIR = HF_DIR / "hub"
HF_TRANSFORMERS_DIR = HF_DIR / "transformers"
DATASETS_DIR = MODELS_DIR / "datasets"

# (repo id, what it is used for)
MODELS = [
    ("openai/whisper-large-v3", "audio transcription (ASR)"),
    ("t5-small", "meeting summarizer (base fallback)"),
    ("Jean-Baptiste/roberta-large-ner-english", "people / org / location extraction"),
    ("sentence-transformers/all-MiniLM-L6-v2", "semantic deduplication of action items"),
]


def run(cmd):
    print("\n>> " + " ".join(cmd) + "\n")
    subprocess.check_call(cmd)


def main():
    print("=" * 70)
    print("  MEETING AI ANALYZER — SETUP (stage 1 of 2)")
    print("=" * 70)

    print("\n[1/4] Installing Python libraries (takes a few minutes)...")
    run([sys.executable, "-m", "pip", "install", "-r", str(HERE / "requirements.txt")])

    print("\n[2/4] Installing the spaCy English model...")
    run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

    print("\n[3/4] Creating the local model cache folders...")
    for folder in (MODELS_DIR, HF_DIR, HF_HUB_DIR, HF_TRANSFORMERS_DIR, DATASETS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("\n[4/4] Downloading Hugging Face models into ./models_cache ...")
    print("NOTE: total download is about 5 GB (whisper-large-v3 is ~3 GB).")
    print("Keep the internet connection on until this finishes.\n")
    from huggingface_hub import snapshot_download

    for repo_id, purpose in MODELS:
        print(f"--- {repo_id}  ({purpose}) ---")
        snapshot_download(repo_id=repo_id, cache_dir=str(HF_HUB_DIR))
        print(f"    OK\n")

    print("=" * 70)
    print("  SETUP COMPLETE")
    print("=" * 70)
    print("Next step (works offline):")
    print("    python app.py")
    print("Then open http://127.0.0.1:7860 in your browser.")
    print("=" * 70)


if __name__ == "__main__":
    main()
