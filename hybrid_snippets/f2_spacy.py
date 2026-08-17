import spacy
from spacy.matcher import Matcher
from spacy.tokens import Doc

_NLP_INSTANCE = None
_NLP_LOCK = threading.Lock()
_MATCHER_INSTANCE = None  # Task 15: cached matcher


def get_spacy_nlp():
    """Get or create the spaCy pipeline (loads once). Parser must be enabled."""
    global _NLP_INSTANCE
    if _NLP_INSTANCE is None:
        with _NLP_LOCK:
            if _NLP_INSTANCE is None:
                print("Loading spaCy model: en_core_web_sm (with parser)...")
                try:
                    _NLP_INSTANCE = spacy.load("en_core_web_sm")
                    _NLP_INSTANCE.max_length = 2_000_000
                    if "parser" not in _NLP_INSTANCE.pipe_names:
                        print("WARNING: Parser not in pipeline! Dependency analysis will be limited.")
                    else:
                        print("spaCy loaded successfully (parser available).")
                except Exception as e:
                    print(f"ERROR loading spaCy: {e}")
                    raise
    return _NLP_INSTANCE


def build_spacy_matcher(nlp) -> Matcher:
    """Build spaCy Matcher with token-aware patterns for actions and decisions.

    Task 15: Caches the matcher to avoid rebuilding for every call.
    """
    global _MATCHER_INSTANCE
    if _MATCHER_INSTANCE is not None:
        return _MATCHER_INSTANCE

    matcher = Matcher(nlp.vocab)

    # Request patterns (imperative/ask structures)
    action_verbs = ["send", "share", "prepare", "update", "review", "check",
                    "forward", "make", "finish", "complete", "clean", "start",
                    "test", "submit", "provide", "draft", "create", "write",
                    "compile", "organize", "schedule", "call", "contact", "email"]
    for verb in action_verbs:
        matcher.add(f"{MATCHER_LABEL_REQUEST}_{verb}", [
            [{"LOWER": "please"}, {"POS": {"IN": ["VERB", "AUX"]}, "OP": "?"},
             {"LEMMA": verb}],
            [{"LEMMA": verb}, {"OP": "*"}, {"LOWER": "please"}],
        ])

    # Commitment patterns
    matcher.add(f"{MATCHER_LABEL_COMMITMENT}_i_will", [
        [{"LOWER": "i"}, {"LOWER": {"IN": ["will", "'ll", "can", "shall"]}}],
        [{"LOWER": "i"}, {"LOWER": "am"}, {"LOWER": "going"}, {"LOWER": "to"}],
        [{"LOWER": "i"}, {"LOWER": "need"}, {"LOWER": "to"}],
    ])

    matcher.add(f"{MATCHER_LABEL_COMMITMENT}_we", [
        [{"LOWER": "we"}, {"LOWER": {"IN": ["will", "'ll", "can", "need"]}}],
        [{"LOWER": "we"}, {"LOWER": "are"}, {"LOWER": "going"}, {"LOWER": "to"}],
    ])

    # Assignment patterns
    matcher.add(f"{MATCHER_LABEL_ASSIGNMENT}_assigned", [
        [{"LEMMA": {"IN": ["assign", "delegate"]}}, {"LOWER": "to"}],
    ])
    matcher.add(f"{MATCHER_LABEL_ASSIGNMENT}_responsible", [
        [{"LOWER": "responsible"}, {"LOWER": "for"}],
    ])
    matcher.add(f"{MATCHER_LABEL_ASSIGNMENT}_ownership", [
        [{"LEMMA": "take"}, {"LEMMA": "ownership"}],
    ])

    # Decision cue patterns (lemmas) - Task 3: "conclude" removed
    decision_verbs = ["decide", "agree", "approve", "adopt", "authorize",
                      "accept", "pass", "carry", "reject", "deny",
                      "defer", "postpone", "recommend", "propose", "suggest",
                      "consider", "request", "plan", "decline", "disapprove",
                      "resolve"]
    for verb in decision_verbs:
        matcher.add(f"{MATCHER_LABEL_DECISION}_{verb}", [
            [{"LEMMA": verb}],
        ])

    # Deadline cue patterns
    deadline_preps = ["by", "before", "until", "within"]
    for prep in deadline_preps:
        matcher.add(f"{MATCHER_LABEL_DEADLINE}_{prep}", [
            [{"LOWER": prep}],
        ])
    matcher.add(f"{MATCHER_LABEL_DEADLINE}_due", [
        [{"LOWER": {"IN": ["due", "deadline"]}}],
    ])
    matcher.add(f"{MATCHER_LABEL_DEADLINE}_no_later", [
        [{"LOWER": "no"}, {"LOWER": "later"}, {"LOWER": "than"}],
    ])

    _MATCHER_INSTANCE = matcher
    return matcher


def batch_spacy_parse(sentences: List[SpeakerSentence]) -> None:
    """Run spaCy nlp.pipe() on all sentences, store doc in sentence objects."""
    nlp = get_spacy_nlp()
    texts = [s.body for s in sentences]
    for sent, doc in zip(sentences, nlp.pipe(texts, batch_size=32)):
        sent.doc = doc
    print(f"  spaCy parsed {len(sentences)} sentences.")


print("spaCy service, Matcher builder, and batch parser defined.")
