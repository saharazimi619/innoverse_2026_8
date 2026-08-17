"""
hybrid_snippets — Modular hybrid extraction pipeline for meeting transcripts.

Import usage:
    from hybrid_snippets import *
    # or
    import hybrid_snippets

This package uses exec-based loading (shared namespace) because the module files
were designed to share definitions across module boundaries. Each .py file is
executed in the package's namespace in dependency order, so later files can
reference names defined in earlier files.

If any module fails to load, this raises an ImportError with a clear message.
There is no silent fallback to inline notebook code.
"""

import sys as _sys
from pathlib import Path as _Path
from typing import Dict

# Track which source file each function/class came from for verification
_SOURCE_FILES: Dict[str, str] = {}


def _exec_module(name: str):
    """Execute a hybrid_snippets submodule in the package namespace and
    record which source file each exported name came from."""
    fpath = _Path(__file__).resolve().parent / f"{name}.py"
    if not fpath.exists():
        raise ImportError(
            f"Module file not found: {fpath}\n"
            f"The modular pipeline in hybrid_snippets/ is the only authoritative implementation.\n"
            f"There is no fallback to inline notebook code. Fix the error above."
        )

    fpath_str = str(fpath)

    # Remember existing names so we can track newly defined ones
    existing = set(globals().keys())

    try:
        source = fpath.read_text(encoding="utf-8")
        exec(compile(source, fpath_str, "exec"), globals())
    except Exception as e:
        raise ImportError(
            f"Failed to load hybrid_snippets.{name}: {e}\n"
            f"File: {fpath_str}\n"
            f"The modular pipeline in hybrid_snippets/ is the only authoritative implementation.\n"
            f"There is no fallback to inline notebook code. Fix the error above."
        ) from e

    # Record source file for newly defined callables and classes
    current = set(globals().keys())
    new_names = current - existing
    for attr in new_names:
        if not attr.startswith("_"):
            _SOURCE_FILES.setdefault(attr, fpath_str)


# ================================================================
# Load modules in dependency order (shared namespace via exec)
# ================================================================

_MODULE_ORDER = [
    "f0_config",
    "f1_sentences",
    "f2_spacy",
    "f3_candidates",
    "f4_deps",
    "f5_owner",
    "f6_validate",
    "f7_dates",
    "f8_decisions",
    "f9_minilm",
    "f10_pipeline",
    "ner_cleaning",
]

_loaded = False
_load_errors = []

if not _loaded:
    for _mod_name in _MODULE_ORDER:
        try:
            _exec_module(_mod_name)
        except ImportError as e:
            _load_errors.append(str(e))
    _loaded = True

if _load_errors:
    raise ImportError(
        "Failed to load one or more hybrid_snippets modules:\n\n"
        + "\n\n".join(_load_errors)
        + "\n\nThe modular pipeline in hybrid_snippets/ is the only authoritative implementation."
    )


# ================================================================
# Utility functions
# ================================================================

def get_source_location(func) -> str:
    """Return the source file of a function/class, for verification."""
    name = getattr(func, "__name__", str(func))
    return _SOURCE_FILES.get(name, "unknown")


def verify_imports():
    """Print which files the key functions came from."""
    key_funcs = [
        "extract_action_items", "extract_meeting_bundle", "extract_decisions",
        "clean_ner_output", "get_spacy_nlp", "get_minilm",
        "classify_date", "is_action_deadline",
        "validate_action", "derive_canonical_form",
        "analyze_sentence_deps", "resolve_owner",
    ]
    print("\n" + "=" * 70)
    print("HYBRID PIPELINE — SOURCE VERIFICATION")
    print("=" * 70)
    for name in key_funcs:
        source = _SOURCE_FILES.get(name, "NOT FOUND")
        print(f"  {name:40s} <- {source}")
    print("=" * 70 + "\n")


# Do verification on import
verify_imports()
