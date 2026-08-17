# Action cue regex patterns (strong cues only)
ACTION_CUE_PATTERNS = [
    re.compile(r"\baction\s*item\b", re.I),
    re.compile(r"\bfollow[- ]?up\b", re.I),
    re.compile(r"\btake\s+ownership\b", re.I),
    re.compile(r"\bassigned\s+to\b", re.I),
    re.compile(r"\bresponsible\s+for\b", re.I),
    re.compile(r"\bplease\s+(?:send|share|prepare|update|review|finish|complete|clean|start|test|forward|make|submit|provide|draft|check|call|compile|organize|schedule)\b", re.I),
    re.compile(r"\bneed(?:s)?\s+to\b", re.I),
    re.compile(r"\bmust\b", re.I),
    re.compile(r"\bshould\b", re.I),
    re.compile(r"\bi(?:'ll|\s+will|\s+can|\s+need\s+to|\s+am\s+going\s+to|\s+shall)\b", re.I),
    re.compile(r"\bwe(?:'ll|\s+will|\s+need\s+to|\s+are\s+going\s+to)\b", re.I),
]

# Named-owner commitment regex
OWNER_COMMIT_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:will|should|must|needs?\s+to|is\s+going\s+to|shall)\s+"
    r"(?!be\b)([a-z]+)",
)

# Procedural phrase detector — only for ACTION filtering, not decision detection
PROCEDURAL_PHRASES = [
    "will be given", "will be made", "the presentation will",
    "the staff report will", "the hearing will", "the item will",
    "will be held", "will now", "will call the vote",
    "will bring it back", "public comment will", "will move to the next",
    "will introduce", "we will bring it", "we'll bring it",
    "the report will be", "will close public",
    # Kept: these indicate agenda items, not actions
    "hearing item number", "agenda item number",
    "report from",  # "Report from economic development" is a heading
    "conclude the public hearing", "that concludes",
]

# Vague pronoun objects
VAGUE_OBJECT_RE = re.compile(r"\b(?:it|this|that|them|those|these|something|everything|anything|nothing|stuff|things)\b", re.I)

# Question without assignment
QUESTION_RE = re.compile(
    r"(?:\?$|\b(?:can\s+(?:you|we|they|someone|anyone|anybody)|could\s+(?:you|we)|will\s+(?:you|they))\b)", re.I
)

# Completed past event markers
PAST_EVENT_RE = re.compile(
    r"\b(?:was\s+(?:made|given|held|approved|adopted|sent|completed|finished|done|reported)|"
    r"has\s+been\s+(?:made|given|held|approved|sent|completed)|already\s+(?:made|sent|done)|"
    r"\bon\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+(?:19|20)\d{2}\b"
    r".*(?:approved|adopted|passed|decided|agreed|resolved|authorized))\b",
    re.I,
)

# Decision sentence patterns (should not be action candidates but CAN be decision candidates)
COMPLETED_DECISION_PATTERNS = [
    re.compile(
        r"\b(?:the\s+)?(?:council|staff|committee|board)\s+(?:approved|adopted|passed|decided|authorized|resolved)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:was|were|has\s+been|have\s+been)\s+(?:approved|adopted|passed|decided|authorized|resolved|accepted)\b",
        re.I,
    ),
]

# Phrases that should NOT be filtered as procedural when they contain decision context
DECISION_ONLY_CONTEXT = [
    "recommendation to", "motion to", "i move that",
    "staff recommends", "is recommended",
]


def is_procedural(text: str) -> bool:
    """Check if sentence is a procedural meeting phrase (not a real action).
    Does NOT filter out decision-related procedural phrases."""
    lower = text.lower()

    # Don't filter if it has decision/proposal context
    for ctx in DECISION_ONLY_CONTEXT:
        if ctx in lower:
            return False

    return any(p in lower for p in PROCEDURAL_PHRASES)


def is_vague_object(text: str, deps: Dict) -> bool:
    """Check if the action object is a vague pronoun."""
    obj_text = deps.get("dobj", "") or deps.get("pobj", "")
    if obj_text and VAGUE_OBJECT_RE.match(obj_text.lower()):
        return True
    obj_span = (deps.get("dobj_span", "") or deps.get("pobj_span", "") or "").lower()
    if obj_span in ("it", "this", "that", "them", "those", "these"):
        return True
    return False


def is_question(text: str) -> bool:
    """Check if the sentence is a question without assignment."""
    return bool(QUESTION_RE.search(text.lower()))


def is_past_event(text: str) -> bool:
    """Check if the sentence describes a completed past event."""
    return bool(PAST_EVENT_RE.search(text.lower()))


def is_completed_decision(text: str) -> bool:
    """Check if text is a completed decision that should not be extracted as an action."""
    return any(pat.search(text) for pat in COMPLETED_DECISION_PATTERNS)


def detect_candidates(sentences: List[SpeakerSentence], nlp_for_matcher=None) -> Dict[int, Set[str]]:
    """First-stage filter: identify candidate sentences using regex and spaCy Matcher.

    Always runs spaCy Matcher first so decision cues are detected even for
    sentences that would otherwise be filtered as non-action candidates.
    """
    nlp = nlp_for_matcher or get_spacy_nlp()
    matcher = build_spacy_matcher(nlp)
    candidates = {}

    for i, sent in enumerate(sentences):
        text = sent.body
        lower = text.lower()
        labels = set()

        # ── Agenda / meeting-goal framing: not an action item ──
        if re.search(
            r"\b(?:the\s+)?(?:main\s+)?(?:goal|purpose|focus)\s+(?:today|of|is)\b"
            r"|\btoday(?:'s)?\s+(?:goal|agenda|meeting)\b"
            r"|\bwhat\s+needs?\s+to\s+be\s+(?:completed|done)\b"
            r"|\b(?:let's|lets|we're|we are)\s+(?:review|discuss|talk|go\s+over)\b"
            r"|\bwe'?re\s+here\s+to\b",
            lower,
        ):
            labels.add("agenda_discussion")

        # ── Capability statements ("we can provide...") are not commitments ──
        if re.search(r"\bwe\s+can\b", lower) and not re.search(r"\b(?:by|before|due|within|tomorrow|next)\b", lower):
            labels.add("capability_statement")

        # ── Negated intents ("I don't want to...") are not actions ──
        if re.search(
            r"\b(?:don'?t\s+want|do\s+not\s+want|won'?t|can'?t\s+do|cannot\s+do|"
            r"wouldn'?t\s+want|not\s+(?:going\s+to|planning\s+to))\b",
            lower,
        ):
            labels.add("negated_intent")

        # ── Decision recaps ("and the decisions are: ...") are not actions ──
        if re.search(
            r"\b(?:and\s+)?the\s+decisions?\s+are\b"
            r"|\bto\s+(?:recap|summarize|wrap\s+up)\b"
            r"|\bso\s+(?:to\s+)?(?:summarize|recap)\b",
            lower,
        ):
            labels.add("decision_recap")

        # Skip negation-only patterns
        if re.search(r"\b(?:none\s+will)\b", lower):
            continue

        # ── ALWAYS run spaCy matcher for decision detection ──
        if sent.doc is not None:
            matches = matcher(sent.doc)
            for match_id, start, end in matches:
                rule_id = nlp.vocab.strings[match_id]
                if rule_id.startswith(MATCHER_LABEL_REQUEST):
                    labels.add("spacy_request")
                elif rule_id.startswith(MATCHER_LABEL_COMMITMENT):
                    labels.add("spacy_commitment")
                elif rule_id.startswith(MATCHER_LABEL_ASSIGNMENT):
                    labels.add("spacy_assignment")
                elif rule_id.startswith(MATCHER_LABEL_DECISION):
                    labels.add("spacy_decision_cue")
                elif rule_id.startswith(MATCHER_LABEL_DEADLINE):
                    labels.add("spacy_deadline_cue")

        # ── Regex-based decision/proposal detection for noun forms ──
        # Catches "Recommendation to adopt...", "Motion to approve...", etc.
        if re.search(r"\b(?:recommendation|motion|proposal)\s+to\b", lower):
            labels.add("spacy_decision_cue")
        if re.search(r"\brecommendation\s+from\b", lower):
            labels.add("spacy_decision_cue")

        # ── Only skip action detection for procedural phrases ──
        # But preserve decision detection
        is_proc = is_procedural(text)
        is_comp_dec = is_completed_decision(text)

        # Historical approval with date — only skip action labels, keep decision cue
        has_historical_approval = False
        if re.search(r"\bon\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+(?:19|20)\d{2}\b", lower):
            if re.search(r"\b(?:approved|adopted|passed|decided|agreed|resolved)\b", lower):
                has_historical_approval = True

        # For action detection: skip procedural and completed decisions
        if is_proc and "spacy_decision_cue" not in labels:
            continue

        if is_comp_dec and "spacy_decision_cue" not in labels:
            continue

        if has_historical_approval and "spacy_decision_cue" not in labels:
            continue

        # Regex-based action cue detection (only for non-procedural, non-completed-decision)
        if not is_proc and not is_comp_dec and not has_historical_approval:
            for pat in ACTION_CUE_PATTERNS:
                if pat.search(text):
                    labels.add("regex_action_cue")
                    break

            # Named owner commitment
            if OWNER_COMMIT_RE.search(text):
                labels.add("regex_owner_commit")
        elif "spacy_decision_cue" in labels:
            # Still add a minimal label so it passes through as a candidate
            labels.add("decision_only")

        if labels:
            candidates[i] = labels

    return candidates


print("Candidate generation functions defined.")
