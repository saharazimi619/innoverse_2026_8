import dateparser
from dateparser.search import search_dates

# ── Configurable thresholds ──
DATE_CLASSIFIER_HISTORICAL_YEARS_BACK = 1  # Dates more than N years before base are historical

WEAK_DATE_FRAGMENTS = {
    "time", "times", "first", "second", "third", "a", "the", "of", "on", "in",
    "today", "day", "days", "week", "month", "year", "now", "then",
    "annual", "each", "every", "one", "two", "three", "another",
}


def resolve_base_date(
    base_date=None,
    base_date_source=None,
    file_mtime=None,
) -> Tuple[datetime, str]:
    """Resolve the base date for relative date parsing.

    Priority:
    1. User-supplied meeting date
    2. Meeting metadata date
    3. File metadata date
    4. Processing date (documented fallback)
    """
    if base_date is not None:
        if isinstance(base_date, datetime):
            return base_date, base_date_source or "user_input"
        if isinstance(base_date, date):
            return datetime(base_date.year, base_date.month, base_date.day), base_date_source or "user_input"
        if isinstance(base_date, str):
            parsed = dateparser.parse(base_date)
            if parsed:
                return parsed, base_date_source or "user_input"

    if file_mtime is not None:
        return file_mtime, "file_metadata"

    return datetime.now(), "processing_date_fallback"


def parse_date_fragment(date_text: str, base_date: datetime, prefer_future: bool = True) -> Optional[datetime]:
    """Parse a date fragment using dateparser with explicit base_date.

    Month/day and weekday fragments without a year are forced to the
    meeting/base year when dateparser returns a stale (previous-year) date.
    """
    if not date_text or not date_text.strip():
        return None
    settings = {
        "PREFER_DATES_FROM": "future" if prefer_future else "past",
        "RETURN_AS_TIMEZONE_AWARE": False,
        "RELATIVE_BASE": base_date,
    }
    frag = date_text.strip()
    # Drop trailing connectors dateparser may over-capture ("... and then ...") and
    # clock-time tails ("thursday at three") that confuse dateparser
    frag = re.sub(r"\s+(?:and|then|but)\b.*$", "", frag, flags=re.I).strip()
    frag = re.sub(r"\s*,?\s+at\s+[\w:.,\u2019' ]+$", "", frag, flags=re.I).strip()
    dt = dateparser.parse(frag, settings=settings)
    if dt is None:
        stripped = re.sub(
            r"^(?:by|before|due(?:\s+by|\s+on)?|until|on|next|no\s+later\s+than|after|from)\s+",
            "",
            frag,
            flags=re.I,
        )
        if stripped != frag:
            dt = dateparser.parse(stripped, settings=settings)
    if dt is not None and base_date is not None:
        has_explicit_year = bool(re.search(r"(?:19|20)\d{2}", frag))
        if not has_explicit_year and dt < base_date:
            for _ in range(3):
                dt = dt.replace(year=dt.year + 1)
                if dt >= base_date:
                    break
    return dt


def extract_date_expression(
    text: str,
    base_date: datetime,
    prefer_future: bool = True,
) -> Optional[Dict]:
    """Extract a date expression from text with operator classification.

    Returns {"text": ..., "date": "YYYY-MM-DD", "operator": ...} or None.
    """
    text = clean_text(text)
    if not text:
        return None
    lower = text.lower()

    # "the end of today" / "by the end of today"
    m = re.search(r"\b(by\s+)?(?:the\s+)?end\s+of\s+(?:the\s+)?(?:day|today)\b", lower)
    if m:
        return {
            "text": m.group(0),
            "date": base_date.strftime("%Y-%m-%d"),
            "operator": "by" if m.group(1) else None,
        }

    # Shared suffix: optional clock time ("at 5", "at five") or time-of-day
    # ("afternoon", "evening", "morning") after a date, plus a boundary guard
    # that stops before trailing connectors ("... and then ...")
    t_suffix = r"(?:\s*,?\s+(?:at\s+[\w:.,\u2019']+(?:\s+[\w:.,\u2019']+)?|morning|afternoon|evening|night))?"
    t_end = r"(?=\s*(?:and|,|\.|;|$))"

    patterns = [
        (r"\b(by)\s+(tomorrow|today|eod|eow|(?:the\s+)?(?:end\s+of\s+(?:the\s+)?(?:day|week|month|today)|monday|tuesday|wednesday|thursday|friday|saturday|sunday))" + t_suffix + t_end, "by"),
        (r"\b(by)\s+(?:[A-Z][a-z]+\s+)?\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?" + t_suffix + t_end, "by"),
        (r"\b(before)\s+(?:the\s+)?(tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}(?:st|nd|rd|th)?)" + t_suffix + t_end, "before"),
        (r"\b(due|deadline)(?:\s+(?:by|on|before))?\s+[A-Za-z0-9 ,/\-\u2019']+(?=\s*(?:and|,|\.|;|$))", "due"),
        (r"\b(within)\s+\d+\s+(?:day|days|week|weeks|month|months)\b", "within"),
        (r"\b(within)\s+the\s+next\s+(hour|hours|day|days|week|weeks|month|months)\b", "within"),
        (r"\b(next)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month)\b", "next"),
        (r"\b(no\s+later\s+than)\s+[A-Za-z0-9 ,/\-\u2019']+(?=\s*(?:and|,|\.|;|$))", "no_later_than"),
        (r"\b(until)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today)" + t_suffix + t_end, "until"),
        (r"\b(on)\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?" + t_suffix + t_end, "on"),
        (r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?" + t_suffix + t_end, None),
    ]

    for pat_str, operator in patterns:
        match = re.search(pat_str, lower)
        if not match:
            continue
        date_text = match.group(0)
        dt = parse_date_fragment(date_text, base_date, prefer_future=prefer_future)
        if dt is None and "within" in date_text:
            m_rel = re.search(r"within\s+(\d+)\s+(day|days|week|weeks|month|months)", date_text)
            if m_rel:
                n = int(m_rel.group(1))
                unit = m_rel.group(2)
                if unit.startswith("day"):
                    dt = base_date + timedelta(days=n)
                elif unit.startswith("week"):
                    dt = base_date + timedelta(weeks=n)
                else:
                    dt = base_date + timedelta(days=30 * n)
            elif re.search(r"within\s+the\s+next\s+hour", date_text):
                dt = base_date
        if dt is None and re.search(r"end\s+of\s+(?:the\s+)?(?:day|today)", date_text):
            dt = base_date
        elif dt is None and re.search(r"end\s+of\s+(?:the\s+)?week", date_text):
            dt = base_date + timedelta(days=(6 - base_date.weekday()))
        if dt:
            time_info = extract_time_expression(date_text)
            result = {"text": date_text, "date": dt.strftime("%Y-%m-%d"), "operator": operator}
            if time_info:
                result["time"] = time_info["time"]
            return result

    # Fallback: cue-gated search_dates
    cue = re.search(r"\b(?:by|before|due|until|within|deadline|tomorrow|next)\b", lower)
    found = search_dates(
        text,
        settings={
            "PREFER_DATES_FROM": "future" if prefer_future else "past",
            "RETURN_AS_TIMEZONE_AWARE": False,
            "RELATIVE_BASE": base_date,
        },
    ) or []

    for frag, dt in found:
        frag = re.sub(r"\s+(?:and|then|but|,)\b.*$", "", frag, flags=re.I).strip()
        frag = re.sub(r"^(?:of|for)\s+", "", frag, flags=re.I).strip()
        frag_l = frag.lower().strip()
        if frag_l in WEAK_DATE_FRAGMENTS:
            continue
        if len(frag_l) < 4 or re.fullmatch(r"\d{1,4}", frag_l):
            if re.fullmatch(r"\d{4}", frag_l) and 1900 <= int(frag_l) <= 2100:
                # Allow standalone years
                pass
            else:
                continue
        strong = bool(
            re.search(
                r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
                r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                r"tomorrow|today|\d{4})\b",
                frag_l,
            )
        )
        if cue or strong:
            time_info = extract_time_expression(frag)
            op_match = re.match(r"^(by|before|due|until|within)\s+", frag_l)
            result = {
                "text": frag.strip(),
                "date": dt.strftime("%Y-%m-%d") if dt else None,
                "operator": op_match.group(1) if op_match else None,
            }
            if time_info:
                result["time"] = time_info["time"]
            return result
    return None


def extract_time_expression(text: str) -> Optional[Dict]:
    """Extract a clock time (9:30, 2:00 PM, noon, 5, three o'clock, nine thirty).

    Returns {"text": ..., "time": "HH:MM"} or None.
    """
    if not text:
        return None
    lower = clean_text(text).lower()

    # 24h / 12h digital: 9:30, 14:00, 2:00 PM, 5 p.m.
    m = re.search(r"\b(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)?\b", lower)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        meridiem = m.group(3) or ""
        if meridiem.startswith("p") and hour < 12:
            hour += 12
        elif meridiem.startswith("a") and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return {"text": m.group(0).strip(), "time": f"{hour:02d}:{minute:02d}"}

    # 12h with meridiem but no colon: 5 p.m., 9 am
    m = re.search(r"\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)\b", lower)
    if m:
        hour = int(m.group(1))
        meridiem = m.group(2)
        if meridiem.startswith("p") and hour < 12:
            hour += 12
        elif meridiem.startswith("a") and hour == 12:
            hour = 0
        if 0 <= hour <= 23:
            return {"text": m.group(0).strip(), "time": f"{hour:02d}:00"}

    # "at 5", "at five", "by three" (hour only, in a time-of-day context)
    m = re.search(r"\b(?:at|by|before|after)\s+(\d{1,2})\b", lower)
    if m:
        hour = int(m.group(1))
        if 1 <= hour <= 12:
            return {"text": m.group(0).strip(), "time": f"{hour:02d}:00"}

    # word numbers: three o'clock, nine thirty, two p.m.
    word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                   "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
    m = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"(?:\s+(thirty|fifteen|forty-five|forty five|forty|twenty-five|twenty five|twenty))?"
        r"(?:\s*(?:o['\u2019]?clock|a\.?m\.?|p\.?m\.?|am|pm))?\b",
        lower,
    )
    if m:
        hour = word_to_num.get(m.group(1))
        if hour is None:
            return None
        minute = {"thirty": 30, "fifteen": 15, "forty-five": 45, "forty five": 45,
                  "forty": 40, "twenty-five": 25, "twenty five": 25, "twenty": 20}.get(m.group(2) or "", 0)
        if "pm" in m.group(0) and hour < 12:
            hour += 12
        return {"text": m.group(0).strip(), "time": f"{hour:02d}:{minute:02d}"}

    # noon / midnight
    if re.search(r"\bnoon\b", lower):
        return {"text": "noon", "time": "12:00"}
    if re.search(r"\bmidnight\b", lower):
        return {"text": "midnight", "time": "00:00"}
    return None


def extract_date_range(
    text: str,
    base_date: datetime,
) -> Optional[Dict]:
    """Extract date ranges: 'from X through Y', 'between X and Y', 'X to Y'."""
    lower = text.lower()

    m = re.search(
        r"\bfrom\s+((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4})"
        r"\s+(?:through|to|until)\s+((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4})",
        lower
    )
    if m:
        start_dt = parse_date_fragment(m.group(1), base_date, prefer_future=False)
        end_dt = parse_date_fragment(m.group(2), base_date, prefer_future=True)
        return {
            "text": m.group(0),
            "start": start_dt.strftime("%Y-%m-%d") if start_dt else None,
            "end": end_dt.strftime("%Y-%m-%d") if end_dt else None,
            "type": "effective_period",
        }

    m = re.search(r"\bbetween\s+(\w+)\s+and\s+(\w+)\b", lower)
    if m:
        start_dt = parse_date_fragment(m.group(1), base_date, prefer_future=False)
        end_dt = parse_date_fragment(m.group(2), base_date, prefer_future=True)
        return {
            "text": m.group(0),
            "start": start_dt.strftime("%Y-%m-%d") if start_dt else None,
            "end": end_dt.strftime("%Y-%m-%d") if end_dt else None,
            "type": "effective_period",
        }
    return None


def _is_historical_date(parsed_dt: datetime, base_date: datetime, years_back: int = None) -> bool:
    """Check if a parsed date is historical (before the meeting by more than threshold)."""
    if parsed_dt is None or base_date is None:
        return False
    threshold_years = years_back if years_back is not None else DATE_CLASSIFIER_HISTORICAL_YEARS_BACK
    cutoff = base_date - timedelta(days=int(365.25 * threshold_years))
    return parsed_dt < cutoff


def _is_past_tense_context(text: str, deps: Dict) -> bool:
    """Check if a sentence describes a completed past action."""
    lower = text.lower()
    if deps.get("is_passive"):
        return True

    # Adjectival participles ("the approved file") are not past-tense events
    adjectival = bool(
        re.search(r"\b(?:the|a|an|this|that|our|their)\s+(?:approved|adopted|passed|accepted|authorized)\s+\w+", lower)
        and not re.search(r"\b(?:was|were|is|are|has\s+been|have\s+been|we|they|the\s+(?:team|council|board|group))\s+(?:approved|adopted|passed|accepted|authorized)", lower)
    )

    past_patterns = [
        r"\b(?:decided|agreed|concluded|denied|rejected|deferred|resolved|accepted)\b",
        r"\b(?:approved|adopted|passed|authorized)\b",
        r"\b(?:was|were|has\s+been|have\s+been)\s+(?:approved|adopted|passed|made|given|held|sent)",
        r"\bon\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
    ]
    if adjectival:
        # The bare past-verb pattern would mis-flag the adjectival participle
        past_patterns = [p for p in past_patterns if "approved|adopted|passed|authorized" not in p]
    return any(re.search(p, lower) for p in past_patterns)


def classify_date(
    text: str,
    deps: Dict,
    candidate_labels: Set[str],
    deadline_cue_present: bool = False,
    base_date: datetime = None,
) -> str:
    """Classify a detected date into: deadline, decision_date, event_date, effective_period, mentioned_date.

    Args:
        text: Full sentence text containing the date
        deps: Dependency parse results
        candidate_labels: Set of detection labels for the sentence
        deadline_cue_present: Whether an explicit deadline cue (by/before/due/within) is in the text
        base_date: Reference date for determining historical vs future
    """
    lower = text.lower()

    # 1. Effective period: date ranges with "from...through/to/until" or "between...and"
    if re.search(r"\b(?:from|between)\s+.+(?:through|to|until|and)\s+.+\d{4}", lower):
        return "effective_period"

    # 2. Decision date: dates associated with completed/approved decisions
    # Check if sentence is about a past decision (approval, adoption, etc.)
    if _is_past_tense_context(text, deps):
        # Historical approval dates are decision_dates, never deadlines
        return "decision_date"

    # Check for decision cues
    if any(lbl.startswith("spacy_decision_") for lbl in candidate_labels):
        if re.search(r"\b(?:approved|adopted|passed|decided|agreed|concluded|denied|rejected|deferred)\b", lower):
            return "decision_date"
        # Proposals with dates are not deadlines
        if re.search(r"\b(?:recommend|propose|suggest|request|consider)\b", lower):
            return "mentioned_date"

    # 3. Event date: workshop, conference, scheduled events (not bare "meeting"/"event")
    if re.search(r"\b(?:will\s+be\s+held|scheduled|workshop|conference|hold\s+the\s+\w+\s+session)\b", lower):
        return "event_date"

    # 4. Deadline: Future dates with explicit deadline cues (by, before, due, within)
    if deadline_cue_present:
        return "deadline"

    # 5. Fallback: mentioned_date (ordinary date not tied to an action)
    return "mentioned_date"


def is_action_deadline(
    date_info: Dict,
    text: str,
    deps: Dict,
    candidate_labels: Set[str],
    base_date: datetime,
) -> bool:
    """Determine if a date should be treated as an action deadline.

    Returns False for historical dates, decision dates, and effective periods
    that should not appear as action deadlines.

    Bare relative dates like 'tomorrow' and 'today' are treated as deadlines
    if the context contains future commitment or action patterns.
    """
    if date_info is None:
        return False

    date_str = date_info.get("date")
    if not date_str:
        return False

    lower = text.lower()

    # ── Bare relative dates (tomorrow, today, next week) in action context ──
    bare_relative = (
        date_info.get("text", "").lower().strip() in ("tomorrow", "today") or
        re.search(r"\b(?:tomorrow|today|next\s+\w+)\b", lower)
    )
    if bare_relative:
        # Only treat as deadline if in an action context
        has_action_context = (
            "regex_action_cue" in str(candidate_labels) or
            "regex_owner_commit" in str(candidate_labels) or
            "spacy_request" in str(candidate_labels) or
            "spacy_commitment" in str(candidate_labels) or
            "first_person_commitment" in str(candidate_labels) or
            re.search(r"\b(?:i|we|you|he|she|they|someone|[A-Z][a-z]+)\s+(?:will|'ll|can|need|must|should|shall)\b", lower)
        )
        if has_action_context:
            return True

    # Parse the date to check if it's historical
    try:
        parsed_dt = datetime.strptime(date_str, "%Y-%m-%d")
    except (ValueError, TypeError):
        return bool(date_info.get("operator") is not None)

    # Historical dates are never action deadlines
    if _is_historical_date(parsed_dt, base_date):
        return False

    # Past tense context means it's not a future deadline
    if _is_past_tense_context(text, deps):
        return False

    # Check the classification
    cat = classify_date(text, deps, candidate_labels,
                        deadline_cue_present=date_info.get("operator") is not None,
                        base_date=base_date)

    # Only genuine deadlines should appear as action deadlines
    if cat in ("decision_date", "effective_period", "event_date"):
        return False

    # Must have an operator or be clearly a future deadline
    if date_info.get("operator") is not None:
        return True

    # Without an operator, only treat as deadline if context suggests it
    if "deadline_cue" in str(candidate_labels) or "spacy_deadline" in str(candidate_labels):
        return True

    if _is_past_tense_context(text, deps):
        return False

    return cat == "deadline"


print("Deadline extraction and date classification defined.")
