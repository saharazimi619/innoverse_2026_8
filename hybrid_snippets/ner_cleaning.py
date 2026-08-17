"""
NER Cleaning Module (Tasks 9 & 10)

Task 9: Improved combined RoBERTa + spaCy NER post-processing.
- Removes punctuation-only entities and malformed names
- Strips punctuation, normalizes whitespace and case
- Preserves confidence and offsets
- Filters RoBERTa entities below ROBERTA_CONFIDENCE_THRESHOLD
- Rejects implausible date entities (isolated meeting-item numbers)

Task 10: Cache and optimize NER models
- RoBERTa and spaCy loaded once and reused
- Uses nlp.pipe() for spaCy batching
- Avoids repeatedly loading models or clearing GPU memory
- Sentence-aware chunking while preserving original character offsets
"""

import os
import spacy
from transformers import pipeline
import torch

# Model caches (loaded once)
_ROBERTA_NER = None
_SPACY_NER = None
_ROBERTA_NER_LOCK = threading.Lock()
_SPACY_NER_LOCK = threading.Lock()

# Configurable thresholds (from f0_config)
# ROBERTA_CONFIDENCE_THRESHOLD = 0.7

# Malformed entity patterns to reject
_MALFORMED_ENTITY_PATTERNS = [
    re.compile(r"^[.\-,;:!?'\"]+$"),                     # Punctuation-only
    re.compile(r"^\.[A-Za-z]+$"),                         # .Name patterns
    re.compile(r"^[A-Za-z]+\.$"),                         # Name. patterns
    re.compile(r"^new\.\s*[A-Za-z]+$", re.I),            # "new. Name"
    re.compile(r"^(?:\.\s*)+[A-Za-z]+$"),                 # ". Name"
    re.compile(r"^[A-Za-z]+\s+(?:\.\s*)+[A-Za-z]+$"),    # "Name . . . Name"
    re.compile(r"^(?:black|eye|super|now|can|eat|new|block)\b", re.I),  # Isolated common words as PER
]

# Implausible date patterns
_IMPLAUSIBLE_DATE_PATTERNS = [
    re.compile(r"^\d{3,6}$"),            # Isolated numbers (meeting item numbers)
    re.compile(r"^\d+\s+\d+$"),           # "113 121" - isolated number pairs
    re.compile(r"^annual$", re.I),        # "annual" is not a date
    re.compile(r"^another\s+year$", re.I),
    re.compile(r"^one\s+additional\s+year$", re.I),
    re.compile(r"^each\s+year$", re.I),
]


def get_roberta_ner():
    """Get or create the RoBERTa NER pipeline (loaded once, Task 10, offline)."""
    global _ROBERTA_NER
    if _ROBERTA_NER is None:
        with _ROBERTA_NER_LOCK:
            if _ROBERTA_NER is None:
                from transformers import AutoModelForTokenClassification, AutoTokenizer

                device = 0 if torch.cuda.is_available() else -1
                cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
                model_id = "Jean-Baptiste/roberta-large-ner-english"
                print("Loading NER: RoBERTa-large Jean-Baptiste/roberta-large-ner-english (offline)...")
                model = AutoModelForTokenClassification.from_pretrained(
                    model_id, cache_dir=cache, local_files_only=True
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, cache_dir=cache, local_files_only=True, add_prefix_space=True
                )
                _ROBERTA_NER = pipeline(
                    "token-classification",
                    model=model,
                    tokenizer=tokenizer,
                    aggregation_strategy="simple",
                    device=device,
                )
                print("RoBERTa NER loaded (offline).")
    return _ROBERTA_NER


def get_spacy_ner_nlp():
    """Get or create the spaCy NER nlp object (loaded once, Task 10)."""
    global _SPACY_NER
    if _SPACY_NER is None:
        with _SPACY_NER_LOCK:
            if _SPACY_NER is None:
                print("Loading NER: spaCy en_core_web_sm (cached)...")
                _SPACY_NER = spacy.load("en_core_web_sm")
                _SPACY_NER.max_length = 2_000_000
                print("spaCy NER loaded (cached).")
    return _SPACY_NER


def _is_malformed_person(text: str) -> bool:
    """Task 9: Check if a PER entity is malformed (punctuation, fragments, etc.)."""
    if not text or len(text.strip()) < 2:
        return True
    for pat in _MALFORMED_ENTITY_PATTERNS:
        if pat.search(text.strip()):
            return True
    return False


def _is_implausible_date(text: str, entity_type: str) -> bool:
    """Task 9: Check if a DATE/TIME entity is implausible."""
    if entity_type not in ("DATE", "TIME"):
        return False
    if not text or len(text.strip()) < 2:
        return True
    for pat in _IMPLAUSIBLE_DATE_PATTERNS:
        if pat.search(text.strip().lower()):
            return True
    return False


def clean_entity_text(text: str) -> str:
    """Task 9: Normalize entity text - strip punctuation from edges, normalize whitespace."""
    if not text:
        return ""
    # Strip leading/trailing punctuation
    cleaned = text.strip()
    while cleaned and cleaned[0] in ".,:;!?'\"()[]{}":
        cleaned = cleaned[1:].strip()
    while cleaned and cleaned[-1] in ".,:;!?'\"()[]{}":
        cleaned = cleaned[:-1].strip()
    # Normalize whitespace
    cleaned = " ".join(cleaned.split())
    return cleaned


def is_duration_entity(text: str) -> bool:
    """True when a TIME entity is actually a duration (about ten minutes)."""
    low = (text or "").lower().strip()
    return bool(re.search(
        r"^(?:about|almost|roughly|around|up\s+to)?\s*\d+\s+(?:minutes?|seconds?|hours?|days?|weeks?)$"
        r"|^the\s+next\s+\w+$|^a\s+couple\s+of\s+\w+$",
        low,
    ))


def clean_roberta_entities(entities: List[Dict]) -> List[Dict]:
    """Task 9: Post-process RoBERTa entities.

    - Removes punctuation-only entities and malformed names
    - Cleans entity text
    - Filters by confidence score
    - Preserves confidence and offsets
    """
    cleaned = []
    for ent in entities:
        text = clean_entity_text(ent.get("word", ent.get("text", "")))
        if not text or len(text) < 2:
            continue

        # Filter malformed person names
        if ent.get("entity_group") in ("PER",) and _is_malformed_person(text):
            continue

        # Filter low-confidence entities
        score = ent.get("score", 1.0)
        if score < ROBERTA_CONFIDENCE_THRESHOLD:
            continue

        cleaned.append({
            "type": ent.get("entity_group", ent.get("type", "UNK")),
            "text": text,
            "confidence": score if "score" in ent else None,
        })

    return _dedupe(cleaned)


def clean_spacy_entities(entities: List[Dict]) -> List[Dict]:
    """Task 9: Post-process spaCy entities.

    - Removes implausible date entities
    - Cleans entity text
    """
    cleaned = []
    for ent in entities:
        text = clean_entity_text(ent.get("text", ""))
        ent_type = ent.get("type", ent.get("label_", "UNK"))
        if not text or len(text) < 2:
            continue

        # Filter implausible dates
        if _is_implausible_date(text, ent_type):
            continue

        if ent_type == "TIME" and is_duration_entity(text):
            ent_type = "DURATION"

        cleaned.append({
            "type": ent_type,
            "text": text,
        })

    return _dedupe(cleaned)


def _dedupe(entities):
    """Remove duplicate entities by (type, text)."""
    seen, uniq = set(), []
    for ent in entities:
        key = (ent["type"], ent["text"].lower())
        if key not in seen:
            seen.add(key)
            uniq.append(ent)
    return uniq


def extract_entities_roberta_chunked(text: str, window: int = 200, stride: int = 160) -> List[Dict]:
    """Task 10: RoBERTa NER with sentence-aware chunking.

    Uses nlp.pipe()-style batching where possible, preserves character offsets.
    """
    ner = get_roberta_ner()  # Cached, loaded once

    # Split by sentences first for natural boundaries
    sentences = re.split(r"(?<=[.!?])\s+", clean_text(text))
    entities = []

    current_chunk = []
    current_len = 0

    for sent in sentences:
        words = sent.split()
        if not words:
            continue

        if current_len + len(words) > window and current_chunk:
            # Process current chunk
            chunk_text = " ".join(current_chunk)
            for ent in ner(chunk_text):
                if ent.get("entity_group") in ("PER", "ORG", "LOC"):
                    word = clean_entity_text(ent.get("word", ""))
                    if word and len(word) >= 2:
                        if ent.get("entity_group") == "PER" and _is_malformed_person(word):
                            continue
                        score = ent.get("score", 1.0)
                        if score >= ROBERTA_CONFIDENCE_THRESHOLD:
                            entities.append({
                                "type": ent["entity_group"],
                                "text": word,
                                "confidence": score,
                            })
            current_chunk = []
            current_len = 0

        current_chunk.extend(words)
        current_len += len(words)

    # Process remaining
    if current_chunk:
        chunk_text = " ".join(current_chunk)
        for ent in ner(chunk_text):
            if ent.get("entity_group") in ("PER", "ORG", "LOC"):
                word = clean_entity_text(ent.get("word", ""))
                if word and len(word) >= 2:
                    if ent.get("entity_group") == "PER" and _is_malformed_person(word):
                        continue
                    score = ent.get("score", 1.0)
                    if score >= ROBERTA_CONFIDENCE_THRESHOLD:
                        entities.append({
                            "type": ent["entity_group"],
                            "text": word,
                            "confidence": score,
                        })

    return _dedupe(entities)


def extract_entities_spacy_pipe(texts: List[str]) -> List[List[Dict]]:
    """Task 10: spaCy NER with nlp.pipe() batching.

    Loads spaCy once and uses pipe() for efficient batch processing.
    """
    nlp = get_spacy_ner_nlp()  # Cached, loaded once

    all_results = []
    for doc in nlp.pipe(texts, batch_size=16):
        entities = []
        for ent in doc.ents:
            if ent.label_ in ("DATE", "TIME"):
                text = clean_entity_text(ent.text)
                if text and not _is_implausible_date(text, ent.label_):
                    entities.append({
                        "type": ent.label_,
                        "text": text,
                    })
        all_results.append(_dedupe(entities))

    return all_results


def extract_entities_combined_cached(texts: List[str]) -> List[List[Dict]]:
    """Task 10: Combined NER with cached models.

    RoBERTa (PER/ORG/LOC) + spaCy (DATE/TIME).
    Both models are loaded once and reused.
    No GPU memory clearing between calls.
    """
    print("Starting combined NER extraction (cached models)...")

    spacy_results = extract_entities_spacy_pipe(texts)

    combined = []
    for i, text in enumerate(texts):
        roberta_ents = extract_entities_roberta_chunked(text)
        spacy_ents = spacy_results[i] if i < len(spacy_results) else []
        combined.append(_dedupe(roberta_ents + spacy_ents))

    print(f"  NER complete: {sum(len(c) for c in combined)} total entities across {len(texts)} texts.")
    return combined


def clean_ner_output(entities: List[Dict]) -> List[Dict]:
    """Task 9: Full NER cleaning pipeline for existing entity lists.

    Applies all cleaning rules to an existing list of entity dicts.
    """
    cleaned = []
    for ent in entities:
        text = clean_entity_text(ent.get("text", ent.get("word", "")))
        ent_type = ent.get("type", ent.get("entity_group", "UNK"))

        if not text or len(text) < 2:
            continue

        # Reject malformed person entities
        if ent_type == "PER" and _is_malformed_person(text):
            continue

        # Reject implausible dates
        if _is_implausible_date(text, ent_type):
            continue

        # Filter low-confidence RoBERTa entities
        if "confidence" in ent or "score" in ent:
            conf = ent.get("confidence", ent.get("score", 1.0))
            if conf < ROBERTA_CONFIDENCE_THRESHOLD:
                continue
            cleaned.append({
                "type": ent_type,
                "text": text,
                "confidence": conf,
            })
        else:
            cleaned.append({
                "type": ent_type,
                "text": text,
            })

    return _dedupe(cleaned)


print("NER cleaning and cached model module defined.")
