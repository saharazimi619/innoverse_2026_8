import threading
import math
import gc
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Set
from datetime import datetime, date, timedelta
from collections import defaultdict
from pathlib import Path
import re
import json
import numpy as np
import torch

# ── Configuration constants ──
ACTION_MIN_CONFIDENCE = 3          # Minimum confidence score to emit an action
ACTION_SIMILARITY_THRESHOLD = 0.78 # Cosine similarity threshold for merging
MERGE_TURN_WINDOW = 3              # Max turns apart for merge consideration
ROBERTA_CONFIDENCE_THRESHOLD = 0.7 # Minimum RoBERTa NER confidence score

# ── Task 16: Configurable thresholds for evaluation ──
# These can be overridden at runtime for threshold tuning
THRESHOLD_CONFIG = {
    "action_confidence": ACTION_MIN_CONFIDENCE,
    "minilm_similarity": ACTION_SIMILARITY_THRESHOLD,
    "roberta_confidence": ROBERTA_CONFIDENCE_THRESHOLD,
}

# spaCy Matcher pattern labels
MATCHER_LABEL_REQUEST = "request"
MATCHER_LABEL_COMMITMENT = "commitment"
MATCHER_LABEL_ASSIGNMENT = "assignment"
MATCHER_LABEL_DECISION = "decision_cue"
MATCHER_LABEL_DEADLINE = "deadline_cue"

def clean_text(text):
    """Normalise whitespace in text (shared by the whole pipeline).

    Also maps typographic quotes/apostrophes to ASCII so patterns like
    `I'll` / `don't` match transcripts written with curly quotes (I'll, don't).
    """
    if not text:
        return ""
    t = str(text)
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(t.split())


print("Configuration constants loaded.")
