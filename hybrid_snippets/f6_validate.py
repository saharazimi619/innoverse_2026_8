# Confidence scoring weights
CONFIDENCE_WEIGHTS = {
    "strong_commitment_cue": 3,
    "request_cue": 2,
    "explicit_assignment": 2,
    "actionable_verb": 2,
    "concrete_object": 2,
    "explicit_owner": 2,
    "speaker_commitment": 3,
    "deadline_present": 1,
    "passive_structure": -2,
    "procedural_language": -4,
    "vague_object": -1,
    "question_no_assignment": -3,
    "completed_past_event": -3,
}


def has_object(deps: Dict) -> bool:
    """Check if the predicate has a meaningful object."""
    return bool(deps.get("dobj") or deps.get("pobj"))


def validate_action(
    sent: SpeakerSentence,
    deps: Dict,
    candidate_labels: Set[str],
    owner: Optional[str],
    deadline: Optional[Dict],
) -> Tuple[int, List[str], Dict]:
    """Compute confidence score and collect detection reasons.

    Returns (confidence_score, detection_methods, feature_dict).

    Task 11: Deduplicates detection methods, keeps score as explainable heuristic
    (not probability), and stores unique reasons in deterministic order.
    """
    score = 0
    methods = []
    features = {}
    text = sent.body
    lower = text.lower()

    # ── Task 11: Tracks which feature categories have been counted to prevent double-counting ──
    counted_commitment = False

    # Positive features

    # Strong commitment cue
    if "spacy_commitment" in candidate_labels:
        score += CONFIDENCE_WEIGHTS["strong_commitment_cue"]
        methods.append("commitment_cue")
        features["commitment_cue"] = True
        counted_commitment = True

    # First-person commitment (only if not already counted via spacy_commitment)
    if re.search(r"\bi(?:'ll|\s+will|\s+can|\s+need\s+to|\s+am\s+going\s+to|\s+shall)\b", lower):
        if not counted_commitment:
            score += CONFIDENCE_WEIGHTS["strong_commitment_cue"]
        methods.append("first_person_commitment")
        features["first_person_commitment"] = True

    # Request cue
    if "spacy_request" in candidate_labels or re.search(r"\bplease\s+", lower):
        score += CONFIDENCE_WEIGHTS["request_cue"]
        methods.append("request_cue")
        features["request"] = True

    # Explicit assignment
    if "spacy_assignment" in candidate_labels:
        score += CONFIDENCE_WEIGHTS["explicit_assignment"]
        methods.append("assignment_cue")
        features["has_assignment"] = True

    # Actionable verb
    predicate = deps.get("predicate")
    active_verbs = {"send", "prepare", "update", "review", "finish", "complete",
                     "clean", "start", "test", "submit", "provide", "draft", "create",
                     "write", "compile", "organize", "schedule", "call", "contact",
                     "email", "make", "share", "forward", "check", "build", "fix",
                     "implement", "launch", "deploy", "deliver", "publish", "revise"}
    if predicate and predicate in active_verbs:
        score += CONFIDENCE_WEIGHTS["actionable_verb"]
        methods.append("action_predicate")
        features["actionable_verb"] = predicate

    # Concrete object
    if has_object(deps) and not is_vague_object(text, deps):
        score += CONFIDENCE_WEIGHTS["concrete_object"]
        methods.append("concrete_object")
        features["has_object"] = True

    # Explicit owner
    if owner:
        score += CONFIDENCE_WEIGHTS["explicit_owner"]
        methods.append("explicit_owner")

    # Speaker commitment (only once)
    if sent.speaker and owner == sent.speaker:
        methods.append("speaker_resolution")
        # Don't double-count if already counted as first_person_commitment
        if not counted_commitment:
            score += CONFIDENCE_WEIGHTS["speaker_commitment"]

    # Deadline present
    if deadline:
        score += CONFIDENCE_WEIGHTS["deadline_present"]
        methods.append("deadline_expression")
        features["has_deadline"] = True

    # Negative features

    # Passive voice
    if deps.get("is_passive"):
        score += CONFIDENCE_WEIGHTS["passive_structure"]
        features["passive"] = True

    # Procedural language
    if is_procedural(text):
        score += CONFIDENCE_WEIGHTS["procedural_language"]
        features["procedural"] = True

    # Vague object
    if is_vague_object(text, deps):
        score += CONFIDENCE_WEIGHTS["vague_object"]
        features["vague_object"] = True

    # Question
    if is_question(text):
        score += CONFIDENCE_WEIGHTS["question_no_assignment"]
        features["is_question"] = True

    # Past event
    if is_past_event(text):
        score += CONFIDENCE_WEIGHTS["completed_past_event"]
        features["is_past"] = True

    return score, methods, features


def derive_canonical_form(
    sent: SpeakerSentence,
    deps: Dict,
) -> CanonicalAction:
    """Derive a canonical action representation from dependency parse.

    Task 4: Uses the embedded action verb from xcomp/ccomp chains.
    For 'need to finish preprocessing' → 'Finish preprocessing'.
    For 'ask you to revise the definition' → 'Revise the definition'.
    For 'start testing the dataset' → 'Testing the dataset'.
    """
    ca = CanonicalAction()

    predicate = deps.get("predicate")
    obj_span = deps.get("dobj_span") or deps.get("pobj_span") or ""

    # ── Task 4: Use the embedded action verb ──
    # get_main_predicate already follows xcomp/ccomp chains,
    # so predicate here is the actual action verb, not the modal/auxiliary

    if predicate:
        ca.action_verb = predicate

    if obj_span:
        obj_span = re.sub(r"\s+-\s+", "-", obj_span).strip()
        ca.object_text = obj_span

    # "make sure X" -> use the embedded clause verb for a useful canonical form
    make_sure = re.search(r"\bmake\s+sure\b", sent.body, re.I)
    if make_sure:
        rest = sent.body[make_sure.end():].strip()
        rest = re.sub(r"^that\s+", "", rest, flags=re.I)
        ca.canonical_task = ("Make sure " + rest)[:120]
        if not ca.object_text:
            ca.object_text = rest[:80]
        return ca

    # ── Task 4: Build canonical task from embedded verb ──
    # Try to include modifiers from the obj_span for richer representation
    if predicate and obj_span:
        # Capitalize verb + object
        ca.canonical_task = f"{predicate.capitalize()} {obj_span}"
    elif predicate:
        # If no object found, look for the predicate's text span as context
        pred_text = deps.get("predicate_text", "")
        if pred_text and pred_text.lower() != predicate.lower():
            # Different form (e.g., "testing" vs "test"), use original text
            # Build a phrase from the predicate and its subtree
            ca.canonical_task = _build_verb_phrase(sent.doc, predicate, pred_text)
        else:
            ca.canonical_task = predicate.capitalize()
    else:
        body = sent.body
        body = re.sub(r"^(?:yes|sure|okay|ok|great|right|all right)\s*,\s*", "", body, flags=re.I)
        body = re.sub(r"\s+-\s+", "-", body).strip()
        ca.canonical_task = body[:100].strip()

    return ca


def _build_verb_phrase(doc, lemma: str, text: str) -> str:
    """Build a verb phrase from the predicate token's subtree for cases
    where the simple obj_span isn't enough (e.g., 'start testing it').

    Task 4: For gerund verbs like 'testing', preserves the action form.
    """
    if doc is None:
        return lemma.capitalize() if lemma else text[:100].strip()

    # Find the predicate token
    pred_token = None
    for token in doc:
        if token.lemma_ == lemma:
            pred_token = token
            break

    if pred_token is None:
        return text.capitalize() if text else lemma.capitalize()

    # Collect the verb and its direct objects/modifiers
    tokens = [pred_token.text]
    for child in pred_token.children:
        if child.dep_ in ("dobj", "pobj", "attr", "oprd"):
            tokens.append(child.text)
            for grandchild in child.children:
                if grandchild.dep_ in ("amod", "compound", "det", "poss"):
                    tokens.append(grandchild.text)

    phrase = " ".join(tokens).strip()
    if phrase:
        return phrase[0].upper() + phrase[1:] if len(phrase) > 1 else phrase.upper()
    return lemma.capitalize()


print("Action validation and canonical form functions defined.")
