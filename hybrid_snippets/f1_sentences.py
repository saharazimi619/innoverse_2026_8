@dataclass
class SpeakerSentence:
    """Structured representation of one sentence with speaker context."""
    speaker: Optional[str]  # None when no speaker info available
    body: str               # Cleaned sentence text
    source: str             # Original source (e.g. "Alice: body")
    turn_index: int         # Index of speaker turn
    sentence_index: int     # Index within turn
    char_start: int = 0     # Character offset in original text
    char_end: int = 0
    doc: Any = None         # spaCy Doc (populated during batch processing)


@dataclass
class CanonicalAction:
    """Normalized internal action representation."""
    action_verb: Optional[str] = None
    object_text: Optional[str] = None
    canonical_task: Optional[str] = None
    responsible: Optional[str] = None
    requested_by: Optional[str] = None


def get_sentences(text: str) -> List[str]:
    """Split text into sentences on .!? boundaries."""
    text = clean_text(text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in parts if s.strip() and len(s.strip()) > 1]


def iter_speaker_sentences(text: str) -> List[SpeakerSentence]:
    """Parse text into structured SpeakerSentence list.

    Supports:
    1. Speaker-labelled transcripts ("Alice: ... Bob: ...")
    2. Continuous transcripts without speaker labels (speaker=None)

    Task 7: Uses actual transcript turn_index values consistently.
    Each sentence remembers its turn_index for correct proximity matching.
    """
    raw = str(text or "")
    results = []
    char_offset = 0

    turn_re = re.compile(
        r"(?m)^\s*([A-Z][a-zA-Z.\- ]{1,40})\s*:\s*(.*?)(?=^\s*[A-Z][a-zA-Z.\- ]{1,40}\s*:|\Z)",
        re.S,
    )
    turns = turn_re.findall(raw)

    if turns:
        for turn_idx, (speaker, body) in enumerate(turns):
            speaker = speaker.strip()
            sents = get_sentences(body)
            for sent_idx, sent in enumerate(sents):
                results.append(SpeakerSentence(
                    speaker=speaker,
                    body=sent,
                    source=f"{speaker}: {sent}",
                    turn_index=turn_idx,  # Task 7: actual turn index
                    sentence_index=sent_idx,
                    char_start=char_offset,
                    char_end=char_offset + len(sent),
                ))
        return results

    # Continuous speech (no speaker labels)
    sents = get_sentences(raw)
    # Group consecutive sentences as pseudo-turns (heuristic: every ~3 sentences)
    pseudo_turn_size = 3
    for sent_idx, sent in enumerate(sents):
        results.append(SpeakerSentence(
            speaker=None,
            body=sent,
            source=sent,
            turn_index=sent_idx // pseudo_turn_size,  # Task 7: consistent turn_index
            sentence_index=sent_idx,
            char_start=0,
            char_end=len(sent),
        ))
    return results


# People normalization
PERSON_STOP = {
    "i", "me", "my", "we", "us", "our", "you", "he", "she", "they", "them", "it",
    "yes", "no", "ok", "okay", "mayor", "council", "staff", "public", "motion",
    "item", "madam", "mister", "mr", "mrs", "ms", "president", "secretary",
    "this", "that", "these", "those", "one", "two", "three",
}


def normalize_people(people: List[str]) -> List[str]:
    """Deduplicate and clean person names. Longest-first ordering."""
    out, seen = [], set()
    for name in (people or []):
        name = clean_text(name)
        if not name or len(name) < 2:
            continue
        key = name.lower()
        if key in PERSON_STOP or key in seen:
            continue
        if re.fullmatch(r"[a-z]", key):
            continue
        # Filter clearly malformed entities (punctuation-heavy)
        if re.match(r"^[.\-,;:!?'\"]+$", name.strip()):
            continue
        seen.add(key)
        out.append(name)
    out.sort(key=lambda x: len(x), reverse=True)
    return out


def people_from_speakers(text: str) -> List[str]:
    """Extract speaker names from 'Name: ...' patterns."""
    names = re.findall(r"(?m)^\s*([A-Z][a-zA-Z.\-]{1,30})\s*:", text)
    return normalize_people(names)


def people_from_entities(entities: List[Dict], person_labels: Set[str] = {"PER"}) -> List[str]:
    """Extract person names from NER entities."""
    names = [ent["text"] for ent in (entities or []) if ent.get("type") in person_labels]
    return normalize_people(names)


print("Sentence representation and people helpers defined.")
