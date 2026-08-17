def get_main_predicate(doc) -> Any:
    """Find the main action predicate (root verb) of a sentence.

    Task 4: Follows xcomp/ccomp chains to find the embedded action verb.
    For 'need to finish preprocessing', returns the 'finish' token.
    For 'ask you to revise the definition', returns the 'revise' token.
    For 'start testing the dataset', returns the 'testing' token.
    """
    if doc is None:
        return None

    # Find the ROOT verb/aux
    root_token = None
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ in ("VERB", "AUX"):
            root_token = token
            break

    if root_token is None:
        for token in doc:
            if token.pos_ == "VERB":
                root_token = token
                break

    if root_token is None:
        return None

    # ── Task 4: Follow xcomp and ccomp chains to find embedded action verb ──
    # xcomp: "need to finish" → finish (open clausal complement)
    # ccomp: "ask you to revise" → revise (clausal complement)
    # Also follow conj for coordinated verbs

    current = root_token
    for _ in range(3):  # Max 3 levels of embedding
        # Check for xcomp children (the actual action verb)
        xcomp_token = None
        for child in current.children:
            if child.dep_ == "xcomp" and child.pos_ == "VERB":
                xcomp_token = child
                break

        if xcomp_token:
            current = xcomp_token
            continue

        # Check for ccomp children
        ccomp_token = None
        for child in current.children:
            if child.dep_ == "ccomp" and child.pos_ == "VERB":
                ccomp_token = child
                break

        if ccomp_token:
            current = ccomp_token
            continue

        break

    return current


def get_grammatical_subject(doc, predicate) -> Any:
    """Find the grammatical subject of a predicate token."""
    if doc is None or predicate is None:
        return None
    for token in doc:
        if token.dep_ in ("nsubj", "nsubjpass") and token.head == predicate:
            return token
    for child in predicate.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child
    return None


def get_direct_object(doc, predicate) -> Any:
    """Find the direct object of a predicate."""
    if doc is None or predicate is None:
        return None
    for token in doc:
        if token.dep_ == "dobj" and token.head == predicate:
            return token
    for child in predicate.children:
        if child.dep_ == "dobj":
            return child
    return None


def get_prep_object(doc, predicate) -> Any:
    """Find a prepositional object of a predicate."""
    if doc is None or predicate is None:
        return None
    for token in doc:
        if token.dep_ == "pobj" and token.head.head == predicate:
            return token
    for child in predicate.children:
        if child.dep_ == "prep":
            for grandchild in child.children:
                if grandchild.dep_ == "pobj":
                    return grandchild
    return None


def is_passive(doc, predicate) -> bool:
    """Check if the predicate is in passive voice."""
    if doc is None or predicate is None:
        return False
    for token in doc:
        if token.dep_ == "nsubjpass" and token.head == predicate:
            return True
    if predicate.tag_ == "VBN":
        for child in predicate.children:
            if child.dep_ == "auxpass":
                return True
    return False


def has_negation(doc) -> bool:
    """Check if the sentence contains negation."""
    if doc is None:
        return False
    for token in doc:
        if token.dep_ == "neg" or token.lemma_ in ("not", "never", "no"):
            return True
    return False


def get_auxiliaries(doc, predicate) -> List[str]:
    """Get auxiliary and modal verbs attached to the predicate."""
    if doc is None or predicate is None:
        return []
    auxs = []
    for child in predicate.children:
        if child.dep_ in ("aux", "auxpass") and child.pos_ == "AUX":
            auxs.append(child.lemma_)
    return auxs


def expand_span(doc, token) -> str:
    """Expand a token to its full noun phrase span using dependency tree and noun chunks."""
    if doc is None or token is None:
        return ""
    span_tokens = {token.i}
    for child in token.children:
        if child.dep_ in ("compound", "amod", "nn", "det", "poss", "nummod", "appos"):
            span_tokens.add(child.i)
            for grandchild in child.children:
                if grandchild.dep_ in ("compound", "amod", "advmod"):
                    span_tokens.add(grandchild.i)
    for other in doc:
        if other.dep_ in ("compound", "nn") and other.head.i == token.i:
            span_tokens.add(other.i)
    for chunk in doc.noun_chunks:
        if token.i >= chunk.start and token.i < chunk.end:
            for t in chunk:
                span_tokens.add(t.i)
            break
    sorted_indices = sorted(span_tokens)
    return " ".join(doc[i].text for i in sorted_indices).strip()


# ── Task 5: Multi-clause splitting helpers ──
MULTI_CLAUSE_SPLITTERS = re.compile(
    r"\b(?:but|however|whereas)\b",
    re.I,
)

FUTURE_COMMITMENT_PATTERNS = re.compile(
    r"\b(?:we'll|i'll|i\s+will|we\s+will|i\s+can|we\s+can|"
    r"i\s+am\s+going\s+to|we\s+are\s+going\s+to|i\s+need\s+to|we\s+need\s+to)\b",
    re.I,
)


def _split_multi_clause(text: str) -> List[str]:
    """Split a sentence on coordinating conjunctions (but, however, whereas).

    Task 5: For sentences like 'X usually sends an email, but we'll get the details',
    we need to select the clause with the actual future commitment.
    """
    parts = [text]
    for splitter_re in [re.compile(r"\bbut\b", re.I), re.compile(r"\bhowever\b", re.I),
                         re.compile(r"\bwhereas\b", re.I), re.compile(r"\balthough\b", re.I)]:
        new_parts = []
        for part in parts:
            splits = splitter_re.split(part, maxsplit=1)
            if len(splits) > 1:
                new_parts.extend(s.strip() for s in splits if s.strip())
            else:
                new_parts.append(part)
        parts = new_parts
    return parts


def _select_action_clause(clauses: List[str]) -> Optional[str]:
    """Select the clause that contains the actual future commitment/action.

    Task 5: In multi-clause sentences, select the clause with the owner, modal,
    or deadline rather than the habitual/descriptive clause.
    """
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]

    # Prioritize clauses with future commitment patterns
    for clause in clauses:
        if FUTURE_COMMITMENT_PATTERNS.search(clause):
            return clause

    # Prioritize clauses with deadlines
    for clause in clauses:
        if re.search(r"\b(?:by|before|due|within|deadline|tomorrow|next)\b", clause, re.I):
            return clause

    # Prioritize clauses with explicit owners
    for clause in clauses:
        if re.search(r"\b(?:[A-Z][a-z]+\s+will|[A-Z][a-z]+\s+is\s+going|[A-Z][a-z]+\s+needs?\s+to)\b", clause):
            return clause

    # Fall back to last clause (often the action clause after 'but')
    return clauses[-1]


def analyze_sentence_deps(sent: SpeakerSentence) -> Dict[str, Any]:
    """Run full dependency analysis on a single sentence.

    Task 5: For multi-clause sentences, selects the correct action clause first.
    """
    doc = sent.doc
    if doc is None:
        return {}

    # ── Task 5: Multi-clause handling ──
    clauses = _split_multi_clause(sent.body)
    if len(clauses) > 1:
        selected_clause = _select_action_clause(clauses)
        if selected_clause and selected_clause != sent.body:
            # Create a temporary sentence with the selected clause for analysis
            selected_sent = SpeakerSentence(
                speaker=sent.speaker,
                body=selected_clause,
                source=sent.source,
                turn_index=sent.turn_index,
                sentence_index=sent.sentence_index,
                char_start=sent.char_start,
                char_end=sent.char_end,
            )
            # Parse the selected clause independently
            nlp = get_spacy_nlp()
            selected_sent.doc = nlp(selected_clause)
            return _analyze_single_doc(selected_sent)

    return _analyze_single_doc(sent)


def _analyze_single_doc(sent: SpeakerSentence) -> Dict[str, Any]:
    """Analyze deps for a single doc (already parsed)."""
    doc = sent.doc
    if doc is None:
        return {}

    pred = get_main_predicate(doc)
    subj = get_grammatical_subject(doc, pred)
    dobj = get_direct_object(doc, pred)
    pobj = get_prep_object(doc, pred)
    passive = is_passive(doc, pred)
    neg = has_negation(doc)
    auxs = get_auxiliaries(doc, pred)

    return {
        "predicate": pred.lemma_ if pred else None,
        "predicate_text": pred.text if pred else None,
        "predicate_pos": pred.pos_ if pred else None,
        "subject": subj.text if subj else None,
        "subject_span": expand_span(doc, subj) if subj else None,
        "dobj": dobj.text if dobj else None,
        "dobj_span": expand_span(doc, dobj) if dobj else None,
        "pobj": pobj.text if pobj else None,
        "pobj_span": expand_span(doc, pobj) if pobj else None,
        "is_passive": passive,
        "has_negation": neg,
        "auxiliaries": auxs,
        "is_imperative": pred is not None and subj is None and pred.pos_ == "VERB" and not passive,
    }


print("Dependency analysis functions defined.")
