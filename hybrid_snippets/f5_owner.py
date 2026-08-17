def resolve_owner(
    sent: SpeakerSentence,
    deps: Dict,
    people_hint: List[str] = None,
) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Apply the owner detection hierarchy.

    Returns (responsible, requested_by, detection_methods).

    Hierarchy:
    1. Explicit grammatical subject (named person)
    2. First-person commitment (I will...) -> speaker
    3. Explicit assignment (assigned to NAME)
    4. Imperative request (Please VERB)
    5. Request followed by acceptance (handled at merge stage)
    6. Team-level statements (We need to...) -> null owner
    7. Unknown ownership -> null
    """
    responsible = None
    requested_by = None
    methods = []

    text = sent.body
    lower = text.lower()
    speaker = sent.speaker
    people = people_hint or []

    # Negated intent never creates an owner/commitment
    if re.search(r"\b(?:don'?t\s+want|do\s+not\s+want|won'?t\s+want)\b", lower):
        return None, None, ["negated_intent"]

    # 7.1 Explicit grammatical subject
    subject_span = deps.get("subject_span", "")
    if subject_span:
        subj_lower = subject_span.lower()
        if subj_lower not in PERSON_STOP and subj_lower not in ("i", "we", "you", "he", "she", "they"):
            for name in people:
                if name.lower() in subj_lower or subj_lower in name.lower():
                    responsible = name
                    methods.append("explicit_subject")
                    break
            if not responsible and re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$", subject_span):
                responsible = subject_span
                methods.append("explicit_subject_proper")

    # 7.2 First-person commitment
    if not responsible and speaker:
        if re.search(r"\bi(?:'ll|'d|\s+will|\s+would|\s+can|\s+need\s+to|\s+am\s+going\s+to|\s+shall)\b", lower):
            responsible = speaker
            methods.append("first_person_commitment")
            methods.append("speaker_resolution")

    # 7.3 Explicit assignment
    if not responsible:
        assign_match = re.search(
            r"(?:assign(?:ed)?\s+to|ask\s+)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
            text, re.I
        )
        if assign_match:
            assignee = assign_match.group(1)
            if assignee and assignee.lower() not in PERSON_STOP:
                responsible = assignee
                methods.append("explicit_assignment")
                if speaker:
                    requested_by = speaker
                    methods.append("assignment_by_speaker")

    # "NAME is responsible for X"
    if not responsible:
        resp_match = re.search(
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+is\s+responsible\s+for\b",
            text
        )
        if resp_match:
            candidate = resp_match.group(1)
            if candidate.lower() not in PERSON_STOP:
                responsible = candidate
                methods.append("explicit_responsibility")

    # 7.4 Imperative request
    is_req = deps.get("is_imperative") or re.search(r"\bplease\s+", lower)
    if is_req:
        if speaker:
            requested_by = speaker
            methods.append("imperative_request")
        # Check for explicit addressee: "NAME, please VERB"
        addressee_match = re.match(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*[,:]\s*please", text)
        if addressee_match:
            addressee = addressee_match.group(1)
            if addressee.lower() not in PERSON_STOP:
                responsible = addressee
                methods.append("explicit_addressee")

    # 7.6 Team-level statements
    team_match = re.search(r"\bwe\s+(?:need\s+to|'ll|will|are\s+going\s+to|should|must)\b", lower)
    if team_match and not responsible:
        methods.append("team_statement")

    # NER-based validation/expansion
    if responsible:
        resp_lower = responsible.lower()
        for name in people:
            if resp_lower in name.lower() and name.lower() != resp_lower:
                responsible = name
                break

    return responsible, requested_by, methods


print("Owner detection hierarchy defined.")
