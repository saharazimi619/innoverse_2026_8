"""
Meeting AI Pipeline — offline inference wrappers.

Matches the hybrid.ipynb cache layout exactly. All models load from the
existing models_cache/ in the project root. No internet required.
"""
from __future__ import annotations

import gc
import re
import sys
import threading
from datetime import date, datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

# ── Ensure hybrid_snippets is importable ──
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE  # models_cache and t5_meetingbank_finetuned sit inside this shared folder
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ═══════════════════════════════════════════════════════════════════
# Cache + hard offline — MUST run before torch / transformers / HF hub
# ═══════════════════════════════════════════════════════════════════
import offline_env  # noqa: E402 — sets HF cache + offline env vars (see file)

MODELS_DIR = offline_env.MODELS_DIR
HF_DIR = offline_env.HF_DIR
HF_HUB_DIR = offline_env.HF_HUB_DIR

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSpeechSeq2Seq,
    AutoModelForTokenClassification,
    AutoProcessor,
    AutoTokenizer,
    pipeline,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Fine-tuned T5 — from Innoverse 3/t5_meetingbank_finetuned/
_FT_PATH = _PROJECT_ROOT / "t5_meetingbank_finetuned"
FINETUNED_T5_PATH = _FT_PATH if _FT_PATH.exists() else None
BASE_T5_MODEL = "t5-small"

# Model IDs
WHISPER_MODEL_ID = "openai/whisper-large-v3"
ROBERTA_NER_MODEL = "Jean-Baptiste/roberta-large-ner-english"
SPACY_NER_MODEL = "en_core_web_sm"

ROBERTA_KEEP = {"PER", "ORG", "LOC"}
SPACY_KEEP = {"DATE", "TIME"}
ROBERTA_CONFIDENCE = 0.7

print(f"Cache folder: {MODELS_DIR}")
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ═══════════════════════════════════════════════════════════════════
# Helpers (match notebook patterns)
# ═══════════════════════════════════════════════════════════════════
def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _clean(text: str) -> str:
    if not text:
        return ""
    return " ".join(str(text).split())


def _dedupe(entities: List[Dict]) -> List[Dict]:
    seen, uniq = set(), []
    for ent in entities:
        key = (ent["type"], ent.get("text", "").lower())
        if key not in seen:
            seen.add(key)
            uniq.append(ent)
    return uniq


def _resolve_hf_snapshot(repo_cache_folder: str) -> Optional[str]:
    """Return the local snapshot directory of a cached HF repo, or None."""
    repo = HF_HUB_DIR / repo_cache_folder
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        return None
    ref_file = repo / "refs" / "main"
    if ref_file.is_file():
        rev = ref_file.read_text(encoding="utf-8").strip()
        candidate = snapshots / rev
        if candidate.is_dir():
            return str(candidate)
    for child in sorted(snapshots.iterdir()):
        if child.is_dir():
            return str(child)
    return None


# ═══════════════════════════════════════════════════════════════════
# Cached model globals + locks
# ═══════════════════════════════════════════════════════════════════
_summarizer_model = None
_summarizer_tokenizer = None
_summarizer_using_ft = False
_summarizer_lock = threading.Lock()

_whisper_asr = None
_whisper_model = None
_whisper_processor = None
_whisper_lock = threading.Lock()

_roberta_ner = None
_roberta_lock = threading.Lock()

_spacy_ner = None
_spacy_ner_lock = threading.Lock()

_loaded = False
_loaded_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════════
# 1. T5 Summarizer — fine-tuned with repetition guard + base fallback
# ═══════════════════════════════════════════════════════════════════
def get_summarizer():
    global _summarizer_model, _summarizer_tokenizer, _summarizer_using_ft
    if _summarizer_model is not None:
        return _summarizer_model, _summarizer_tokenizer

    with _summarizer_lock:
        if _summarizer_model is not None:
            return _summarizer_model, _summarizer_tokenizer

        if FINETUNED_T5_PATH and FINETUNED_T5_PATH.exists():
            model_id = str(FINETUNED_T5_PATH)
            _summarizer_using_ft = True
        else:
            model_id = BASE_T5_MODEL
            _summarizer_using_ft = False

        label = "fine-tuned" if _summarizer_using_ft else "base t5-small"
        print(f"Loading T5 summarizer ({label})...")

        _summarizer_tokenizer = AutoTokenizer.from_pretrained(
            model_id, cache_dir=str(HF_HUB_DIR), local_files_only=True
        )
        _summarizer_model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, cache_dir=str(HF_HUB_DIR), local_files_only=True
        )
        _summarizer_model = _summarizer_model.to(DEVICE)
        _summarizer_model.eval()
        print(f"T5 summarizer loaded ({label}).")
        return _summarizer_model, _summarizer_tokenizer


def _has_repetition(text: str, n_gram: int = 3, threshold: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n_gram * threshold:
        return False
    from collections import Counter
    ngrams = [" ".join(words[i:i + n_gram]) for i in range(len(words) - n_gram + 1)]
    return any(c >= threshold for c in Counter(ngrams).values())


_HALLUCINATION_MARKERS = [
    "an ordinance", "not supported by the", "unsupported information",
    "mentioned a mobile app", "repetition check", "a sentence that was not",
    "that only catches", "mobile application", "mobile app",
]


def _ground_summary(summary: str, source_text: str, extracted: Dict) -> str:
    """Remove hallucinated / conflicting segments and correct clock times
    against the transcript's own time mentions."""
    if not summary:
        return summary
    source_lower = (source_text or "").lower()
    people = {p.lower() for p in (extracted.get("people") or [])}

    # Times actually present in the transcript (normalized to minutes)
    transcript_times = []
    try:
        for sent in iter_speaker_sentences(source_text):
            ti = extract_time_expression(sent.body)
            if ti:
                h, m = ti["time"].split(":")
                transcript_times.append(int(h) * 60 + int(m))
    except Exception:
        transcript_times = []

    def _fix_time(match):
        frac = match.group(0).strip()
        try:
            t = extract_time_expression(frac)
        except Exception:
            return frac
        if not t or not transcript_times:
            return frac
        h, m = t["time"].split(":")
        mins = int(h) * 60 + int(m)
        if mins in transcript_times:
            return frac
        # Replace with the nearest transcript time (prefer the grounded value)
        nearest = min(transcript_times, key=lambda x: abs(x - mins))
        if abs(nearest - mins) <= 180:
            nh, nm = divmod(nearest, 60)
            mer = "a.m." if nh < 12 else "p.m."
            hh = nh % 12 or 12
            return f"{hh}:{nm:02d} {mer}"
        return frac

    # Split into sentences, keeping trailing punctuation (a.m./p.m. safe)
    seps = re.findall(r"[.!?](?:\s+|$)", summary)
    raws = re.split(r"[.!?](?:\s+|$)", summary)
    kept = []
    for idx, raw in enumerate(raws):
        if not raw.strip():
            continue
        sent = raw.strip() + (seps[idx] if idx < len(seps) else "")
        low = sent.lower()
        if any(marker in low for marker in _HALLUCINATION_MARKERS):
            continue
        # Reject invented person names inside attribution contexts
        invented = re.findall(r"\b([A-Z][a-z]{2,})\b", sent)
        if any(w.lower() not in people and w.lower() not in source_lower for w in invented) \
                and re.search(r"\b(?:said|says|wants?|decided|agreed|recommend)\b", low):
            continue
        sent = re.sub(
            r"\b\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?)?\b|\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)\b",
            _fix_time, sent, flags=re.I,
        )
        kept.append(sent)

    grounded = " ".join(k.strip() for k in kept if k.strip())
    if not grounded:
        return _clean(summary)
    return grounded.replace("..", ".")


def summarize(text: str, max_input_tokens: int = 768, max_new_tokens: int = 128) -> str:
    """Summarise with fine-tuned T5. Falls back to base t5-small if output loops."""
    model, tokenizer = get_summarizer()
    text = _clean(text)
    prompt = "summarize: " + text

    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=15,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
        )
    summary = _clean(tokenizer.decode(outputs[0], skip_special_tokens=True))

    if _summarizer_using_ft and _has_repetition(summary):
        print("Repetition in fine-tuned output → falling back to base t5-small.")
        try:
            bt = AutoTokenizer.from_pretrained(
                BASE_T5_MODEL, cache_dir=str(HF_HUB_DIR), local_files_only=True
            )
            bm = AutoModelForSeq2SeqLM.from_pretrained(
                BASE_T5_MODEL, cache_dir=str(HF_HUB_DIR), local_files_only=True
            ).to(DEVICE)
            bm.eval()
            bi = bt("summarize: " + text, return_tensors="pt", truncation=True,
                     max_length=max_input_tokens).to(DEVICE)
            with torch.no_grad():
                bo = bm.generate(**bi, max_new_tokens=max_new_tokens, min_new_tokens=15,
                                 num_beams=4, early_stopping=True,
                                 no_repeat_ngram_size=3, repetition_penalty=1.2)
            del bm, bt
            return _ground_summary(_clean(tokenizer.decode(bo[0], skip_special_tokens=True)), text, {})
        except Exception:
            pass
    return _ground_summary(summary, text, {})


def summarize_long(text: str, max_words_per_chunk: int = 250) -> str:
    """Chunked summarisation for long transcripts."""
    text = _clean(text)
    words = text.split()
    if len(words) <= max_words_per_chunk:
        return _ground_summary(summarize(text), text, {})

    chunks = [
        " ".join(words[i:i + max_words_per_chunk])
        for i in range(0, len(words), max_words_per_chunk)
        if words[i:i + max_words_per_chunk]
    ]
    model, tokenizer = get_summarizer()
    summaries = []
    for chunk in chunks:
        if len(chunk.split()) < 20:
            summaries.append(chunk)
            continue
        inputs = tokenizer(
            "summarize: " + chunk, return_tensors="pt", truncation=True, max_length=768
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=120, min_new_tokens=15,
                num_beams=4, early_stopping=True,
                no_repeat_ngram_size=3, repetition_penalty=1.2,
            )
        summaries.append(_clean(tokenizer.decode(outputs[0], skip_special_tokens=True)))

    if len(summaries) == 1:
        return _ground_summary(summaries[0], text, {})
    combined = " ".join(summaries)
    if len(combined.split()) <= max_words_per_chunk:
        return _ground_summary(combined, text, {})
    return _ground_summary(summarize(combined), text, {})


# ═══════════════════════════════════════════════════════════════════
# 2. Whisper ASR — lazy-loaded (only on first transcription request)
# ═══════════════════════════════════════════════════════════════════
def get_whisper():
    global _whisper_model, _whisper_processor, _whisper_asr
    if _whisper_asr is not None:
        return _whisper_asr

    with _whisper_lock:
        if _whisper_asr is not None:
            return _whisper_asr

        _free_gpu()
        print("Loading Whisper large-v3...")
        torch_dtype = torch.float16 if DEVICE == "cuda" else torch.float32

        # Load from the local cache snapshot path directly — this bypasses all
        # hub resolution, so no network probe can ever happen, even offline.
        whisper_repo_folder = "models--" + WHISPER_MODEL_ID.replace("/", "--")
        whisper_path = _resolve_hf_snapshot(whisper_repo_folder)
        if whisper_path is None:
            raise RuntimeError(
                f"{WHISPER_MODEL_ID} is not in the local cache "
                f"({HF_HUB_DIR / whisper_repo_folder}). Run once with internet "
                "so the model can be downloaded."
            )
        print(f"Whisper local snapshot: {whisper_path}")

        _whisper_processor = AutoProcessor.from_pretrained(
            whisper_path, cache_dir=str(HF_HUB_DIR), local_files_only=True
        )
        _whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            whisper_path, torch_dtype=torch_dtype, low_cpu_mem_usage=True,
            cache_dir=str(HF_HUB_DIR), local_files_only=True,
        )
        _whisper_model = _whisper_model.to(DEVICE)
        _whisper_model.eval()

        _whisper_asr = pipeline(
            "automatic-speech-recognition",
            model=_whisper_model,
            tokenizer=_whisper_processor.tokenizer,
            feature_extractor=_whisper_processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=0 if DEVICE == "cuda" else -1,
        )
        print("Whisper large-v3 loaded.")
        return _whisper_asr


def transcribe_audio(audio_path: str) -> Dict:
    import time
    asr = get_whisper()
    t0 = time.time()
    result = asr(str(audio_path), chunk_length_s=30, batch_size=1,
                 return_timestamps=True, generate_kwargs={"task": "transcribe"})
    text = _clean(result.get("text", ""))
    return {"text": text, "elapsed_sec": round(time.time() - t0, 1)}


# ═══════════════════════════════════════════════════════════════════
# 3. Combined NER — RoBERTa (PER/ORG/LOC) + spaCy (DATE/TIME)
# ═══════════════════════════════════════════════════════════════════
_MALFORMED_PATS = [
    re.compile(r"^[.\-,;:!?'\"]+$"),
    re.compile(r"^\.[A-Za-z]+$"),
    re.compile(r"^[A-Za-z]+\.$"),
    re.compile(r"^new\.\s*[A-Za-z]+$", re.I),
    re.compile(r"^(?:\.\s*)+[A-Za-z]+$"),
    re.compile(r"^[A-Za-z]+\s+(?:\.\s*)+[A-Za-z]+$"),
    re.compile(r"^(?:black|eye|super|now|can|eat|new|block)\b", re.I),
]
_IMPLAUSIBLE_DATES = [
    re.compile(r"^\d{3,6}$"),
    re.compile(r"^\d+\s+\d+$"),
    re.compile(r"^annual$", re.I),
    re.compile(r"^another\s+year$", re.I),
    re.compile(r"^one\s+additional\s+year$", re.I),
    re.compile(r"^each\s+year$", re.I),
]


def _clean_ent(text: str) -> str:
    if not text:
        return ""
    c = text.strip()
    while c and c[0] in ".,:;!?'\"()[]{}":
        c = c[1:].strip()
    while c and c[-1] in ".,:;!?'\"()[]{}":
        c = c[:-1].strip()
    return " ".join(c.split())


def _is_malformed(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    for pat in _MALFORMED_PATS:
        if pat.search(text.strip()):
            return True
    return False


def _is_implausible_date(text: str) -> bool:
    if not text:
        return True
    for pat in _IMPLAUSIBLE_DATES:
        if pat.search(text.strip().lower()):
            return True
    return False


def get_roberta_ner():
    global _roberta_ner
    if _roberta_ner is not None:
        return _roberta_ner
    with _roberta_lock:
        if _roberta_ner is not None:
            return _roberta_ner
        print("Loading RoBERTa-large NER...")
        _free_gpu()
        device = 0 if DEVICE == "cuda" else -1
        model = AutoModelForTokenClassification.from_pretrained(
            ROBERTA_NER_MODEL, cache_dir=str(HF_HUB_DIR), local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            ROBERTA_NER_MODEL, cache_dir=str(HF_HUB_DIR), local_files_only=True,
            add_prefix_space=True,
        )
        _roberta_ner = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=device,
        )
        print("RoBERTa NER loaded.")
        return _roberta_ner


def get_spacy_ner():
    global _spacy_ner
    if _spacy_ner is not None:
        return _spacy_ner
    with _spacy_ner_lock:
        if _spacy_ner is not None:
            return _spacy_ner
        import spacy
        print("Loading spaCy NER...")
        _spacy_ner = spacy.load(SPACY_NER_MODEL)
        _spacy_ner.max_length = 2_000_000
        print("spaCy NER loaded.")
        return _spacy_ner


def _clean_entity_conflicts(entities: List[Dict], people_hint=()) -> List[Dict]:
    """Resolve NER conflicts: known people must not also appear as ORG/LOC,
    durations are relabelled TIME->DURATION, and substring duplicates removed."""
    people = {e["text"].lower() for e in entities if e.get("type") == "PER"}
    people |= {p.lower() for p in people_hint}

    out = []
    for ent in entities:
        etype = ent.get("type")
        text = ent.get("text", "")
        low = text.lower()

        # A known person must not be an organization / location
        if etype in ("ORG", "LOC") and low in people:
            continue

        # Durations are not clock times
        if etype == "TIME" and re.search(
            r"\b(?:about\s+|almost\s+|roughly\s+)?\d+\s+(?:minutes?|seconds?|hours?|days?|weeks?)\b"
            r"|the\s+next\s+\w+\b|a\s+couple\s+of\s+\w+\b", low, re.I
        ):
            etype = "DURATION"

        out.append({**ent, "type": etype})

    # Drop substring duplicates within the same type (keep the longest)
    result = []
    for ent in out:
        dup = False
        for other in out:
            if other is ent:
                continue
            if other.get("type") == ent.get("type") and ent["text"] != other["text"] \
                    and ent["text"].lower() in other["text"].lower():
                dup = True
                break
        if not dup:
            result.append(ent)
    return result


def extract_entities(texts: List[str], people_hint=()) -> List[List[Dict]]:
    if isinstance(texts, str):
        texts = [texts]

    # RoBERTa
    ner = get_roberta_ner()
    roberta_results = []
    for text in texts:
        words = _clean(text).split()
        entities = []
        for start in range(0, max(len(words), 1), 160):
            chunk_words = words[start:start + 200]
            if not chunk_words:
                break
            chunk = " ".join(chunk_words)
            for ent in ner(chunk):
                if ent.get("entity_group") in ROBERTA_KEEP:
                    w = _clean_ent(ent.get("word", ""))
                    if not w or len(w) < 2:
                        continue
                    if ent.get("entity_group") == "PER" and _is_malformed(w):
                        continue
                    if ent.get("score", 1.0) >= ROBERTA_CONFIDENCE:
                        entities.append({"type": ent["entity_group"], "text": w})
        roberta_results.append(_dedupe(entities))

    # spaCy
    nlp = get_spacy_ner()
    spacy_results = []
    for text in texts:
        words = _clean(text).split()
        entities = []
        for start in range(0, max(len(words), 1), 300):
            chunk_words = words[start:start + 350]
            if not chunk_words:
                break
            chunk = " ".join(chunk_words)
            for ent in nlp(chunk).ents:
                if ent.label_ in SPACY_KEEP:
                    t = _clean_ent(ent.text)
                    if t and not _is_implausible_date(t):
                        entities.append({"type": ent.label_, "text": t})
        spacy_results.append(_dedupe(entities))

    return [_clean_entity_conflicts(_dedupe(r + s), people_hint=people_hint)
            for r, s in zip(roberta_results, spacy_results)]


# ═══════════════════════════════════════════════════════════════════
# 4. Full meeting analysis
# ═══════════════════════════════════════════════════════════════════
from hybrid_snippets import (
    extract_meeting_bundle, clean_ner_output,
    people_from_entities, people_from_speakers, normalize_people,
    get_spacy_nlp, get_minilm,
    extract_time_expression, iter_speaker_sentences,
)


def analyze_meeting(transcript: str, base_date: date = None) -> Dict:
    if base_date is None:
        base_date = date.today()

    _ = get_minilm()
    _ = get_spacy_nlp()

    speakers = people_from_speakers(transcript)
    entities = extract_entities([transcript], people_hint=speakers)[0]
    cleaned = clean_ner_output(entities) if entities else []

    people = people_from_entities(cleaned, {"PER"})
    all_people = normalize_people(list(people) + list(speakers))

    summary_text = summarize_long(transcript)
    summary_text = _ground_summary(summary_text, transcript, {"people": all_people})

    bundle = extract_meeting_bundle(
        transcript, people_hint=all_people,
        meeting_id=None, base_date=base_date, base_date_source="user_input",
    )

    result = {
        "created_at": datetime.now().isoformat(),
        "summary": summary_text,
        "people": bundle["people"],
        "entities": cleaned,
        "decisions": bundle["decisions"],
        "action_items": bundle["action_items"],
        "deadlines": bundle["deadlines"],
        "summarizer": "T5-small (fine-tuned)" if _summarizer_using_ft else "T5-small (base)",
        "ner_model": "RoBERTa-large (PER/ORG/LOC) + spaCy (DATE/TIME)",
        "base_date": base_date.strftime("%Y-%m-%d") if isinstance(base_date, (date, datetime)) else str(base_date),
    }
    for key in ["proposals", "issues_or_requirements", "decision_dates",
                 "event_dates", "effective_periods"]:
        if key in bundle and bundle[key]:
            result[key] = bundle[key]

    return result


def load_all_models():
    global _loaded
    if _loaded:
        return
    with _loaded_lock:
        if _loaded:
            return
        print("Loading models (offline, one-time)...")
        try:
            get_summarizer()
            get_roberta_ner()
            get_spacy_ner()
            get_minilm()
            get_spacy_nlp()
            _loaded = True
            print("All models loaded and ready.")
        except Exception as e:
            print(f"FATAL — model load failed: {e}")
            import traceback
            traceback.print_exc()
            raise SystemExit(1)
