import os
from sentence_transformers import SentenceTransformer

_MINILM_MODEL = None
_MINILM_LOCK = threading.Lock()

_MINILM_SHORT_ID = "all-MiniLM-L6-v2"
_MINILM_HUB_FOLDER = "models--sentence-transformers--all-MiniLM-L6-v2"


def _hub_cache_dir() -> Path:
    raw = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or ""
    return Path(raw) if raw else Path()


def _resolve_minilm_local_path() -> Optional[str]:
    """Prefer a local snapshot under the project HF hub cache (fully offline)."""
    hub = _hub_cache_dir()
    repo = hub / _MINILM_HUB_FOLDER
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        return None

    ref_file = repo / "refs" / "main"
    if ref_file.is_file():
        rev = ref_file.read_text(encoding="utf-8").strip()
        candidate = snaps / rev
        if candidate.is_dir():
            return str(candidate)

    for child in sorted(snaps.iterdir()):
        if child.is_dir():
            return str(child)
    return None


def get_minilm():
    """Get or create MiniLM model (loaded once, local files only)."""
    global _MINILM_MODEL
    if _MINILM_MODEL is None:
        with _MINILM_LOCK:
            if _MINILM_MODEL is None:
                print("Loading sentence-transformers/all-MiniLM-L6-v2 (offline)...")
                try:
                    local_path = _resolve_minilm_local_path()
                    if local_path:
                        _MINILM_MODEL = SentenceTransformer(
                            local_path, local_files_only=True
                        )
                    else:
                        cache = str(_hub_cache_dir()) if _hub_cache_dir().exists() else None
                        kwargs = {"local_files_only": True}
                        if cache:
                            kwargs["cache_folder"] = cache
                        _MINILM_MODEL = SentenceTransformer(_MINILM_SHORT_ID, **kwargs)
                    print("MiniLM loaded successfully (offline).")
                except Exception as e:
                    print(f"ERROR loading MiniLM: {e}")
                    raise
    return _MINILM_MODEL


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def encode_action_texts(action_texts: List[str]):
    """Batch-encode action texts using MiniLM. Returns numpy array of embeddings.

    Task 8: Batch-encodes all canonical texts at once for efficiency.
    """
    if not action_texts:
        return np.array([])
    model = get_minilm()
    return model.encode(action_texts, show_progress_bar=False, batch_size=32)


def should_merge_actions(
    a: Dict, b: Dict,
    a_idx: int, b_idx: int,
    a_emb=None, b_emb=None,
    verbose: bool = False,
) -> Tuple[bool, str]:
    """Determine if two candidate actions should be merged.

    Returns (should_merge, reason).

    Task 8 improvements:
    - Uses MiniLM only after deterministic matching (already done in pipeline)
    - Batch-encodes canonical action texts
    - Merges only when semantic similarity, verbs, objects, deadlines, owners,
      and turn proximity are all compatible
    - Does NOT merge 'send the report' and 'send the invoice'
    - Prints similarity values during testing
    - Threshold is configurable via ACTION_SIMILARITY_THRESHOLD
    """
    reasons = []

    # Turn window check
    a_turn = a.get("turn_indexes", [a_idx])
    b_turn = b.get("turn_indexes", [b_idx])
    if isinstance(a_turn, list):
        a_turn = a_turn[0] if a_turn else a_idx
    if isinstance(b_turn, list):
        b_turn = b_turn[0] if b_turn else b_idx
    turn_dist = abs(a_turn - b_turn)

    same_owner = (a.get("responsible") and b.get("responsible") and
                  a["responsible"] == b["responsible"])

    if turn_dist > MERGE_TURN_WINDOW and not same_owner:
        return False, "too_far"

    # ── Task 8: Semantic similarity with verbose output ──
    if a_emb is not None and b_emb is not None:
        sim = cosine_similarity(a_emb, b_emb)
        if verbose:
            print(f"    MiniLM sim: {sim:.4f} (threshold: {ACTION_SIMILARITY_THRESHOLD}) "
                  f"between '{a.get('canonical_task','')}' and '{b.get('canonical_task','')}'")
        if sim < ACTION_SIMILARITY_THRESHOLD:
            return False, f"low_similarity_{sim:.2f}"
        reasons.append(f"semantic_{sim:.2f}")
    elif verbose:
        print(f"    No embeddings available for similarity check")

    # ── Task 8: Verb compatibility (stricter) ──
    a_verb = a.get("action_verb", "")
    b_verb = b.get("action_verb", "")
    if a_verb and b_verb and a_verb != b_verb:
        verb_groups = [
            {"send", "share", "forward", "email", "submit"},
            {"review", "check", "inspect", "examine"},
            {"prepare", "draft", "create", "make", "compile"},
            {"update", "fix", "modify", "change"},
            {"finish", "complete", "finalize"},
            {"clean", "clear", "tidy"},
        ]
        compatible = any(a_verb in group and b_verb in group for group in verb_groups)
        if not compatible:
            return False, "incompatible_verbs"

    # ── Task 8: Object overlap (must share at least one non-pronoun key word) ──
    a_obj = a.get("object_text", "")
    b_obj = b.get("object_text", "")
    if a_obj and b_obj:
        a_words = set(re.findall(r"\w+", a_obj.lower())) - {"it", "this", "that", "them", "the", "a", "an"}
        b_words = set(re.findall(r"\w+", b_obj.lower())) - {"it", "this", "that", "them", "the", "a", "an"}
        if a_words and b_words and not (a_words & b_words):
            if verbose:
                print(f"    Objects don't overlap: {a_words} vs {b_words}")
            return False, "different_objects"

    # Request + acceptance pattern (deterministic matching already handles this,
    # but this is a fallback for MiniLM-detected pairs)
    a_req = a.get("requested_by")
    a_resp = a.get("responsible")
    b_req = b.get("requested_by")
    b_resp = b.get("responsible")

    is_req_accept = (
        (a_req and b_resp and a_req == b_resp) or
        (b_req and a_resp and b_req == a_resp) or
        (a_req and not a_resp and b_resp) or
        (b_req and not b_resp and a_resp)
    )
    if is_req_accept:
        reasons.append("request_acceptance")

    # Deadline compatibility
    a_date = (a.get("deadline") or {}).get("date")
    b_date = (b.get("deadline") or {}).get("date")
    if a_date and b_date and a_date != b_date:
        return False, "incompatible_deadlines"

    reasons.append("merge_criteria_met")
    return True, "+".join(reasons)


def merge_actions(actions: List[Dict], embeddings=None, verbose: bool = False) -> List[Dict]:
    """Merge semantically similar actions using MiniLM embeddings.

    Task 8: Merges near-duplicates only when all criteria are compatible.
    Does NOT merge 'send the report' and 'send the invoice'.
    """
    if len(actions) <= 1:
        return actions

    n = len(actions)
    merged = [True] * n
    final = []

    for i in range(n):
        if not merged[i]:
            continue

        base = dict(actions[i])
        base["evidence"] = [actions[i].get("source", actions[i].get("task", ""))]
        base["turn_indexes"] = [actions[i].get("turn_index", i)]

        for j in range(i + 1, n):
            if not merged[j]:
                continue

            emb_i = embeddings[i] if embeddings is not None and len(embeddings) > i else None
            emb_j = embeddings[j] if embeddings is not None and len(embeddings) > j else None

            should_merge, reason = should_merge_actions(
                actions[i], actions[j], i, j, emb_i, emb_j, verbose=verbose
            )

            if should_merge:
                merged[j] = False
                base["evidence"].append(actions[j].get("source", actions[j].get("task", "")))
                base["turn_indexes"].append(actions[j].get("turn_index", j))

                if not base.get("responsible") and actions[j].get("responsible"):
                    base["responsible"] = actions[j]["responsible"]
                if not base.get("requested_by") and actions[j].get("requested_by"):
                    base["requested_by"] = actions[j]["requested_by"]
                if (actions[j].get("canonical_task") and
                    (not base.get("canonical_task") or
                     len(actions[j]["canonical_task"]) > len(base["canonical_task"]))):
                    base["canonical_task"] = actions[j]["canonical_task"]

                # Status to accepted if request-acceptance pair
                if ((actions[j].get("requested_by") and actions[i].get("responsible") and
                     actions[j]["requested_by"] == actions[i]["responsible"]) or
                    (actions[i].get("requested_by") and actions[j].get("responsible") and
                     actions[i]["requested_by"] == actions[j]["responsible"])):
                    base["status"] = "accepted"

                if not base.get("deadline") and actions[j].get("deadline"):
                    base["deadline"] = actions[j]["deadline"]

                base["_merge_reason"] = reason

                if verbose:
                    print(f"    Merged actions {i} and {j}: {reason}")

        final.append(base)

    return final


print("MiniLM semantic deduplication defined.")
