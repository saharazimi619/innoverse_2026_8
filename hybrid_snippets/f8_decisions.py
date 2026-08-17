COMPLETED_DECISION_LEMMAS = {
    "decide", "agree", "approve", "adopt", "authorize", "accept",
    "pass", "carry", "resolve",
}

# Standalone agreement phrases that are not decisions
STANDALONE_AGREEMENTS = {
    "i agree", "i concur", "agreed", "okay", "ok", "sure",
    "got it", "will do", "sounds good",
}

PROPOSAL_LEMMAS = {
    "recommend", "propose", "consider", "suggest", "request", "plan",
}

REJECTED_LEMMAS = {
    "reject", "deny", "disapprove", "decline",
}

DEFERRED_LEMMAS = {
    "defer", "postpone", "table",
}

# ── Task 3: "conclude" removed from completed decision lemmas ──
# "conclude the public hearing" is procedural, not a completed decision.
# "That concludes my report." is a report-ending phrase, not a decision.
# "Motion carries" is a completed carried decision.
PROCEDURAL_CONCLUDE_PATTERNS = [
    re.compile(r"\bconclude\s+the\s+public\s+hearing\b", re.I),
    re.compile(r"\bthat\s+concludes\s+my\b", re.I),
    re.compile(r"\bconcludes\s+(?:my|the)\s+(?:report|staff\s+report|presentation)\b", re.I),
]

MOTION_CARRIES_PATTERN = re.compile(r"\bmotion\s+carries\b", re.I)


def extract_decisions(
    sentences: List[SpeakerSentence],
    candidates: Dict[int, Set[str]],
    base_date: datetime = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Extract decisions and proposals from candidate sentences.

    Returns (decisions, proposals).

    Task 3 improvements:
    - Uses spaCy lemmas, dependency relations, negation, tense, modality
    - "conclude" removed from completed-decision cues
    - "Motion carries" recognized as completed carried decision
    - "That concludes my report" ignored
    - Recommendations, motions, future decisions, requests → proposals or pending
    """
    decisions = []
    proposals = []
    dt = base_date or datetime.now()

    for i, sent in enumerate(sentences):
        labels = candidates.get(i, set())
        if not any(lbl.startswith("spacy_decision_") for lbl in labels):
            continue

        text = sent.body
        lower = text.lower()
        doc = sent.doc
        deps = analyze_sentence_deps(sent) if doc else {}

        # Agenda / goal framing is not a decision
        if re.search(
            r"\b(?:the\s+)?(?:main\s+)?(?:goal|purpose|focus)\s+(?:today|of|is)\b"
            r"|\bwhat\s+needs?\s+to\s+be\s+(?:completed|done)\b",
            lower,
        ):
            continue

        # Only treat as a decision when a decision verb is really used as a
        # verb, or a decision/proposal noun phrase is present
        # ("the approved file" is an adjective, not a decision)
        if doc is not None:
            decision_verb_found = any(
                tok.pos_ == "VERB" and tok.lemma_ in
                (COMPLETED_DECISION_LEMMAS | PROPOSAL_LEMMAS | REJECTED_LEMMAS | DEFERRED_LEMMAS)
                for tok in doc
            )
        else:
            decision_verb_found = bool(re.search(
                r"\b(?:decid|agre|approv|adopt|authoriz|accept|resolv|reject|deny|defer|postpon)\w*",
                lower,
            ))
        # "the approved file" is an adjective, not a decision
        participial_adj = bool(
            re.search(r"\b(?:the|a|an|this|that|our|their)\s+(?:approved|adopted|accepted|authorized|passed)\s+\w+", lower)
            and not re.search(r"\b(?:was|were|is|are|has\s+been|have\s+been|we|they|the\s+(?:team|council|board|group))\s+(?:approved|adopted|accepted|authorized|passed)", lower)
        )
        if (not decision_verb_found or participial_adj) and not re.search(
            r"\b(?:decision|recommendation|motion|proposal|i\s+move\s+that)\b", lower
        ):
            continue

        # ── Task 3: Reject procedural "conclude" patterns ──
        if any(pat.search(text) for pat in PROCEDURAL_CONCLUDE_PATTERNS):
            continue

        # ── Task 3: Reject standalone agreement phrases ──
        if lower.strip().rstrip(".") in STANDALONE_AGREEMENTS:
            continue

        # ── Task 3: "Motion carries" is a completed carried decision ──
        if MOTION_CARRIES_PATTERN.search(text):
            decisions.append({
                "decision": text,
                "status": "carried",
                "evidence": sent.source,
                "date": None,
                "detection_method": ["spacy_decision_cue", "motion_carries"],
            })
            continue

        # ── Task 3: "I move that..." is a motion (proposal until voted on) ──
        if re.search(r"\bi\s+move\s+that\b", lower):
            proposals.append({
                "decision": text,
                "status": "proposed",
                "evidence": sent.source,
                "date": extract_date_expression(text, dt, prefer_future=True),
                "detection_method": ["spacy_decision_cue", "motion_proposed"],
            })
            continue

        # Check negation
        has_neg = deps.get("has_negation", False) or bool(re.search(
            r"\b(?:not\s+approved|not\s+adopted|do\s+not\s+agree|failed\s+to|did\s+not\s+approve|was\s+not|did\s+not)\b",
            lower
        ))

        # Check deferred
        deferred_words = {"defer", "deferred", "postpone", "postponed", "tabled"}
        is_deferred = any(w in lower for w in deferred_words)

        # Determine decision/proposal status using spaCy analysis
        status = None
        proposal_cue = False

        # ── Task 3: Enhanced proposal detection using dependency analysis ──
        predicate = deps.get("predicate", "")
        auxiliaries = deps.get("auxiliaries", [])

        # Check for proposal/recommendation cues
        for lemma in PROPOSAL_LEMMAS:
            if lemma in lower:
                proposal_cue = True
                if re.search(rf"(?:{lemma})\s+that", lower):
                    status = "proposed"
                break

        if re.search(r"\brecommendation\s+to\s+(?:adopt|approve|pass)\b", lower):
            proposal_cue = True

        # ── Task 3: Future/conditional decisions are proposals, not completed ──
        is_future = _has_future_modality(deps, lower)

        # ── Task 3: Completed decision detection (without "conclude") ──
        if not proposal_cue and not has_neg and not is_deferred and not is_future:
            for lemma in COMPLETED_DECISION_LEMMAS:
                # The word must be used as a verb ("the approved file" is an
                # adjective and must NOT create a decision)
                is_real_verb = (doc is not None and any(
                    tok.lemma_ == lemma and tok.pos_ == "VERB" for tok in doc
                ))
                construction = re.search(
                    rf"\b(?:we|the\s+(?:team|council|board|group|company|committee)|[A-Z][a-z]+)\s+"
                    rf"(?:have\s+|has\s+)?(?:{lemma}d?|{lemma})\b",
                    lower,
                )
                if lemma in lower and is_real_verb and re.search(rf"\b{lemma}d?\b", lower):
                    past_variants = [lemma, lemma + "d", lemma + "ed"]
                    for variant in past_variants:
                        if re.search(rf"\b{variant}\b", lower):
                            if variant in ("pass", "carry"):
                                status = variant
                            elif lemma in ("approve", "adopt", "accept"):
                                status = "approved"
                            elif lemma in ("authorize",):
                                status = "authorized"
                            elif variant != lemma:  # has a past suffix
                                status = variant
                            break
                    if not status:
                        status = "approved" if lemma in ("approve", "adopt", "accept") else lemma
                    break
                if construction and lemma in COMPLETED_DECISION_LEMMAS:
                    status = "approved" if lemma in ("approve", "adopt", "accept") else lemma
                    break

        if is_deferred:
            status = "deferred"
        elif has_neg:
            status = "not_approved"

        # Extract date
        date_info = extract_date_expression(text, dt, prefer_future=True)

        methods = ["spacy_decision_cue"]
        if deps.get("is_passive"):
            methods.append("passive_construction")
        if is_future:
            methods.append("future_decision")

        entry = {
            "decision": text,
            "status": status or "unknown",
            "evidence": sent.source,
            "date": date_info,
            "detection_method": methods,
        }

        if proposal_cue or status == "proposed":
            proposals.append(entry)
        elif status in ("approved", "adopted", "accepted", "passed", "carried",
                        "authorized", "resolved", "decided", "agreed"):
            decisions.append(entry)
        elif is_future and not is_deferred and not has_neg:
            # Future decisions are proposals, not completed decisions
            proposals.append(entry)
        else:
            decisions.append(entry)

    return decisions, proposals


def _has_future_modality(deps: Dict, lower: str) -> bool:
    """Check if a decision sentence has future modality (will, shall, going to, etc.)."""
    auxs = deps.get("auxiliaries", [])
    future_aux = {"will", "shall", "'ll", "going"}
    if any(a in future_aux for a in auxs):
        return True
    if re.search(r"\b(?:will|shall|'ll|going\s+to)\s+(?:decide|agree|approve|adopt|accept)\b", lower):
        return True
    if re.search(r"\b(?:at\s+(?:their|the|our)\s+next\s+meeting|in\s+the\s+future|going\s+forward)\b", lower):
        return True
    return False


print("Decision and proposal extraction defined.")
