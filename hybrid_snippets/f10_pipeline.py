NEGATIVE_ACTION_LABELS = {"agenda_discussion", "capability_statement", "negated_intent", "decision_recap"}


def _is_negative_action_context(labels: Set[str]) -> bool:
    """True when a candidate sentence must not become an action item."""
    return bool(labels & NEGATIVE_ACTION_LABELS)


# Recent concrete objects for pronoun resolution (turn_index, speaker, object)
_recent_objects: List[tuple] = []


def _split_action_units(sent: SpeakerSentence, deps: Dict) -> List[Dict]:
    """Split a multi-action sentence into clause units.

    Handles "add X and finish Y", "review it ... and send the demo file",
    "Maya will update X, add Y, support Z, and add W".
    Returns a list of unit dicts; a single-element list when no split applies.
    """
    text = clean_text(sent.body)

    def _unit(clause: str) -> Dict:
        clause = clause.strip().strip(".,;")
        return {"clause": clause, "task": clause}

    # Only split when the sentence has >=2 verbs (avoids "X and Y" noun splits)
    n_verbs = sum(1 for tok in sent.doc if tok.pos_ == "VERB") if sent.doc is not None else 0
    if n_verbs < 2:
        return [_unit(text)]

    parts = re.split(r"\s*,\s*|\s+and\s+", text)
    units = []
    for p in parts:
        p = p.strip()
        if p:
            units.append(_unit(p))
    if len(units) < 2:
        return [_unit(text)]

    # Merge a leading vocative ("Bob, please add X ...") into the next clause
    final_units = []
    pending = ""
    for u in units:
        clause = u["clause"]
        if len(clause.split()) == 1 and not pending and not final_units:
            pending = clause
            continue
        if pending:
            clause = pending + ", " + clause
            pending = ""
        final_units.append({"clause": clause, "task": clause})
    if pending and final_units:
        final_units[-1]["clause"] += ", " + pending
        final_units[-1]["task"] = final_units[-1]["clause"]

    return final_units if len(final_units) > 1 else [_unit(text)]


def extract_action_items(
    text: str,
    people_hint: List[str] = None,
    base_date=None,
    base_date_source: str = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Extract action items from transcript using the hybrid system.

    Returns (action_items, issues_or_requirements).
    """
    people = normalize_people(people_hint)
    bd, bd_source = resolve_base_date(base_date, base_date_source)

    # Step 1: Segment into structured sentences
    sentences = iter_speaker_sentences(text)
    print(f"  Segmented {len(sentences)} speaker sentences.")

    # Step 2: Batch spaCy parse
    nlp = get_spacy_nlp()
    batch_spacy_parse(sentences)

    # Step 3: Candidate generation
    candidates = detect_candidates(sentences, nlp)
    print(f"  Candidates detected: {len(candidates)} sentences.")

    return _extract_actions_from_cached(sentences, candidates, people, bd, bd_source)


def _is_completed_decision_sentence(sent: SpeakerSentence) -> bool:
    """Check if a sentence describes a completed/historical decision that should not become an action."""
    lower = sent.body.lower()
    doc = sent.doc

    # Past tense decision verbs with date context
    if re.search(
        r"\bon\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        lower
    ) and re.search(r"\b(?:approved|adopted|passed|decided|agreed|resolved|authorized|concluded)\b", lower):
        return True

    # Completed action descriptions
    if re.search(r"\b(?:was|were|has\s+been|have\s+been)\s+(?:approved|adopted|passed|decided|made|given|held|sent|completed|finished|done)\b", lower):
        return True

    # "The council/staff/committee approved/adopted X"
    if re.search(r"\b(?:the\s+)?(?:council|staff|committee|board)\s+(?:approved|adopted|passed|decided|authorized)\b", lower):
        return True

    return False


def _is_past_tense_action(text: str) -> bool:
    """Check if text describes a completed past action."""
    return bool(re.search(
        r"\b(?:already\s+(?:sent|done|completed|finished|made|submitted|shared))"
        r"|\b(?:was\s+(?:sent|done|completed|finished|made|submitted|shared))\b",
        text
    ))


def _assign_status(sent: SpeakerSentence, owner: Optional[str], requester: Optional[str],
                   deps: Dict, labels: Set[str]) -> str:
    """Assign the correct status to an action item.

    - 'requested': An unaccepted request (has requester but no commitment from owner)
    - 'accepted': Another speaker committed to it (set during merge)
    - 'pending': Direct commitment without completion evidence
    - 'completed': Completion is explicitly stated
    """
    lower = sent.body.lower()

    # Check for explicit completion
    if re.search(r"\b(?:already\s+(?:sent|done|completed|finished)|have\s+(?:sent|done|completed))\b", lower):
        return "completed"

    # If it's a request without an assigned owner
    if requester and not owner:
        # Check if immediately followed by acceptance (handled by merge)
        return "requested"

    # Direct commitment
    if owner and "speaker_resolution" in str(labels) or "first_person_commitment" in str(labels):
        return "pending"

    return "pending"


def _match_request_acceptance_deterministic(actions: List[Dict]) -> List[Dict]:
    """Deterministic matching of request-acceptance pairs before MiniLM.

    A request like 'Alice: Please send X by Thursday' followed by
    'Bob: I will send it by Thursday' should merge into one action.
    """
    if len(actions) <= 1:
        return actions

    n = len(actions)
    merged = [False] * n
    result = []

    for i in range(n):
        if merged[i]:
            continue

        base = dict(actions[i])
        base["evidence"] = [actions[i].get("source", actions[i].get("task", ""))]
        base["turn_indexes"] = [actions[i].get("turn_index", i)]

        merged_any = False

        # Look for nearby acceptance (within 2 turns)
        for j in range(i + 1, min(i + 3, n)):
            if merged[j]:
                continue

            a_req = base.get("requested_by")
            a_resp = base.get("responsible")
            b_req = actions[j].get("requested_by")
            b_resp = actions[j].get("responsible")

            # Pattern: A requests, B commits
            is_request_then_accept = (
                (a_req and not a_resp and b_resp) or
                (b_req and not b_resp and a_resp)
            )

            # Pattern: A asks B, B commits and B is the speaker
            if not is_request_then_accept:
                a_speaker = actions[i].get("speaker")
                b_speaker = actions[j].get("speaker")
                if (a_req and b_resp and b_resp != a_req and b_speaker == b_resp):
                    is_request_then_accept = True

            if is_request_then_accept:
                # Check verb compatibility
                a_verb = actions[i].get("action_verb", "")
                b_verb = actions[j].get("action_verb", "")
                verb_groups = [
                    {"send", "share", "forward", "email", "submit"},
                    {"review", "check", "inspect", "examine"},
                    {"prepare", "draft", "create", "make", "compile"},
                    {"update", "fix", "modify", "change"},
                    {"finish", "complete", "finalize"},
                    {"clean", "clear", "tidy"},
                ]
                verbs_compatible = (a_verb == b_verb) or any(
                    a_verb in group and b_verb in group for group in verb_groups
                )

                if verbs_compatible:
                    # ── Task 7: Pronoun inheritance ──
                    b_obj = actions[j].get("object_text", "")
                    b_canonical = actions[j].get("canonical_task", "")
                    if _is_pronoun_object(b_obj) and base.get("object_text"):
                        # Inherit object from request
                        # Replace pronoun in canonical task
                        if b_canonical and base.get("canonical_task"):
                            b_canonical = re.sub(
                                r"\b(it|this|that|them|those|these)\b",
                                base["object_text"],
                                b_canonical,
                                count=1,
                                flags=re.I,
                            )
                            actions[j]["canonical_task"] = b_canonical
                            actions[j]["object_text"] = base["object_text"]

                    merged[j] = False
                    merged_any = True

                    # Merge evidence and turn indexes
                    base["evidence"].append(actions[j].get("source", actions[j].get("task", "")))
                    base["turn_indexes"].append(actions[j].get("turn_index", j))

                    # Transfer ownership
                    if not base.get("responsible") and actions[j].get("responsible"):
                        base["responsible"] = actions[j]["responsible"]
                    if not base.get("requested_by") and actions[j].get("requested_by"):
                        base["requested_by"] = actions[j]["requested_by"]

                    # Transfer deadline
                    if not base.get("deadline") and actions[j].get("deadline"):
                        base["deadline"] = actions[j]["deadline"]

                    # Use better canonical task (longer one with more context)
                    b_ct = actions[j].get("canonical_task", "")
                    base_ct = base.get("canonical_task", "")
                    if b_ct and len(b_ct) > len(base_ct):
                        base["canonical_task"] = b_ct

                    # Status: accepted
                    base["status"] = "accepted"
                    base["_merge_reason"] = "deterministic_request_acceptance"

                    # Don't look further
                    break

        result.append(base)

    return result


def _is_pronoun_object(obj_text: str) -> bool:
    """Check if an object is a pronoun that needs resolution."""
    if not obj_text:
        return False
    return obj_text.lower().strip() in ("it", "this", "that", "them", "those", "these")
def extract_meeting_bundle(
    text: str,
    people_hint: List[str] = None,
    meeting_id: str = None,
    base_date=None,
    base_date_source: str = None,
    nlp_services=None,
) -> Dict:
    """Extract the full meeting bundle: actions, decisions, deadlines, proposals, issues."""
    people = normalize_people(people_hint)
    bd, bd_source = resolve_base_date(base_date, base_date_source)

    # ── Task 15: Parse each transcript only once ──
    sentences = iter_speaker_sentences(text)
    nlp = get_spacy_nlp()
    batch_spacy_parse(sentences)
    candidates = detect_candidates(sentences, nlp)

    # Extract actions using the cached sentences and candidates
    actions, issues = _extract_actions_from_cached(sentences, candidates, people, bd, bd_source)

    # Extract decisions using the cached sentences and candidates
    decisions, proposals = extract_decisions(sentences, candidates, bd)

    # Collect genuine action deadlines
    deadlines = []
    seen = set()
    for item in actions:
        if item.get("deadline"):
            key = (item["deadline"].get("text"), item["deadline"].get("date"), item["task"])
            if key not in seen:
                seen.add(key)
                deadlines.append({
                    "deadline": item["deadline"],
                    "context": item["task"],
                    "kind": "action",
                })

    # Collect decision dates, event dates, effective periods
    decision_dates = []
    event_dates = []
    effective_periods = []

    for d in decisions:
        if d.get("date"):
            dt_entry = dict(d["date"])
            dt_entry["category"] = "decision_date"
            decision_dates.append(dt_entry)

    for sent in sentences:
        date_range = extract_date_range(sent.body, bd)
        if date_range:
            effective_periods.append(date_range)

        # Check for event dates
        doc = sent.doc
        if doc:
            found_date = extract_date_expression(sent.body, bd, prefer_future=False)
            if found_date:
                try:
                    sent_idx = sentences.index(sent)
                except ValueError:
                    sent_idx = 0
                cat = classify_date(sent.body, {},
                                    candidates.get(sent_idx, set()), False, bd)
                if cat == "event_date":
                    found_date["category"] = "event_date"
                    event_dates.append(found_date)

    result = {
        "meeting_id": meeting_id,
        "people": people,
        "decisions": decisions,
        "action_items": actions,
        "deadlines": deadlines,
        "base_date": bd.strftime("%Y-%m-%d"),
        "base_date_source": bd_source,
    }

    if proposals:
        result["proposals"] = proposals
    if issues:
        result["issues_or_requirements"] = issues
    if decision_dates:
        result["decision_dates"] = decision_dates
    if event_dates:
        result["event_dates"] = event_dates
    if effective_periods:
        result["effective_periods"] = effective_periods

    return result


def _extract_actions_from_cached(
    sentences: List[SpeakerSentence],
    candidates: Dict[int, Set[str]],
    people: List[str],
    bd: datetime,
    bd_source: str,
) -> Tuple[List[Dict], List[Dict]]:
    """Extract actions from already-parsed sentences (Task 15 reuse)."""
    actions = []
    issues = []
    _recent_objects.clear()

    for i, sent in enumerate(sentences):
        labels = candidates.get(i, set())

        has_owner_commit = bool(OWNER_COMMIT_RE.search(sent.body))
        if not labels and not has_owner_commit:
            continue

        if _is_negative_action_context(labels):
            continue

        if is_procedural(sent.body):
            continue

        lower = sent.body.lower()

        if _is_completed_decision_sentence(sent):
            continue

        if re.search(r"\bi\s+move\s+that\b", lower) or re.search(r"\bmotion\s+(?:carries|passed|approved|made)\b", lower):
            continue

        if re.search(r"\b(?:hearing\s+item\s+number|next\s+item|agenda\s+item|call\s+(?:the|this)\s+(?:meeting|item|vote)|roll\s+call)\b", lower):
            continue

        if re.search(r"\b(?:recommend(?:ation|ed)?\s+(?:that|to)|staff\s+recommends?)\b", lower):
            continue

        if _is_past_tense_action(lower):
            continue

        if re.search(r"\b(?:don'?t\s+want|do\s+not\s+want|won'?t\s+want)\b", lower):
            continue

        deps = analyze_sentence_deps(sent)
        owner, requester, owner_methods = resolve_owner(sent, deps, people)
        if "negated_intent" in owner_methods:
            continue

        raw_deadline = extract_date_expression(sent.body, bd, prefer_future=True)
        deadline = raw_deadline if (raw_deadline and is_action_deadline(
            raw_deadline, sent.body, deps, labels, bd
        )) else None

        units = _split_action_units(sent, deps)
        prev_obj_in_sentence = None
        for ui, unit in enumerate(units):
            unit_text = unit["clause"]
            if not unit_text:
                continue

            if ui > 0:
                sub_sent = SpeakerSentence(
                    speaker=sent.speaker, body=unit_text, source=sent.source,
                    turn_index=sent.turn_index, sentence_index=sent.sentence_index,
                    char_start=sent.char_start, char_end=sent.char_end,
                )
                sub_sent.doc = get_spacy_nlp()(unit_text)
                clause_deps = _analyze_single_doc(sub_sent)
                canonical = derive_canonical_form(sub_sent, clause_deps)
            else:
                clause_deps = deps
                canonical = derive_canonical_form(sent, deps)

            # Quoted phrase as object ("I can use \"Mixed or uncertain\"...")
            if not canonical.object_text:
                q = re.search(r"[\"\u201c]([^\"\u201d]+)[\"\u201d]", unit_text)
                if q:
                    canonical.object_text = q.group(1).strip()
                    if canonical.canonical_task:
                        canonical.canonical_task = (
                            f"{canonical.action_verb.capitalize() if canonical.action_verb else 'Handle'} {canonical.object_text}"
                        )

            # Pronoun resolution: first the previous clause in THIS sentence,
            # then a nearby concrete object (<=2 turns back); never an old task
            obj_text = canonical.object_text or ""
            if _is_pronoun_object(obj_text):
                if prev_obj_in_sentence:
                    canonical.object_text = prev_obj_in_sentence
                    if canonical.canonical_task:
                        canonical.canonical_task = re.sub(
                            r"\b(it|this|that|them|those|these)\b",
                            prev_obj_in_sentence, canonical.canonical_task, count=1, flags=re.I,
                        )
                else:
                    for prev_turn, prev_speaker, prev_obj in reversed(_recent_objects):
                        if abs(sent.turn_index - prev_turn) <= 2 and prev_obj:
                            canonical.object_text = prev_obj
                            if canonical.canonical_task:
                                canonical.canonical_task = re.sub(
                                    r"\b(it|this|that|them|those|these)\b",
                                    prev_obj, canonical.canonical_task, count=1, flags=re.I,
                                )
                            break

            canonical.responsible = owner
            canonical.requested_by = requester

            if ui > 0:
                score, methods, features = validate_action(
                    sub_sent, clause_deps, labels, owner, deadline
                )
            else:
                score, methods, features = validate_action(sent, deps, labels, owner, deadline)
            all_methods = owner_methods + methods

            seen_methods = set()
            deduped_methods = []
            for m in all_methods:
                if m not in seen_methods:
                    seen_methods.add(m)
                    deduped_methods.append(m)
            all_methods = deduped_methods

            status = _assign_status(sent, owner, requester, deps, labels)

            ownership_scope = None
            if "team_statement" in all_methods:
                ownership_scope = "team"

            action = {
                "task": unit_text if ui > 0 else sent.body,
                "responsible": owner,
                "deadline": deadline,
                "status": status,
                "source": sent.source,
                "canonical_task": canonical.canonical_task,
                "requested_by": requester,
                "action_verb": canonical.action_verb,
                "object_text": canonical.object_text,
                "ownership_scope": ownership_scope,
                "confidence_score": score,
                "detection_method": all_methods,
                "turn_index": sent.turn_index,
                "speaker": sent.speaker,
            }

            if score >= ACTION_MIN_CONFIDENCE:
                actions.append(action)
            elif score > 0 and not _is_negative_action_context(labels):
                if ("team_statement" in all_methods or features.get("has_object")) and \
                        not any(lbl.startswith("spacy_decision_") for lbl in labels):
                    issues.append({
                        "issue": sent.body,
                        "source": sent.source,
                        "score": score,
                        "detection_method": all_methods,
                    })

            if canonical.object_text and not _is_pronoun_object(canonical.object_text):
                prev_obj_in_sentence = canonical.object_text
                _recent_objects.append((sent.turn_index, sent.speaker, canonical.object_text))
                if len(_recent_objects) > 8:
                    _recent_objects.pop(0)

    if len(actions) > 1:
        actions = _match_request_acceptance_deterministic(actions)
        canonical_texts = [a.get("canonical_task", a["task"]) for a in actions]
        try:
            embeddings = encode_action_texts(canonical_texts)
            actions = merge_actions(actions, embeddings)
            print(f"  After deduplication: {len(actions)} actions.")
        except Exception as e:
            print(f"  MiniLM dedup skipped (error): {e}")

    for a in actions:
        a.pop("_merge_reason", None)
        a.pop("turn_index", None)
        a.pop("speaker", None)

    return actions, issues


print("Main extraction pipeline defined.")
