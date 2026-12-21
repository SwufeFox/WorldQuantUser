#!/usr/bin/env python3
"""Ranked text search over catalog records, with no built-in vocabulary.

Substring matching is the wrong primitive for this catalog. ``--search cfps
count`` should find the field that counts CFPS estimates even though those two
words never appear next to each other in the id; ``--search perc`` should find
``percent``; and a one-letter typo should not return nothing. So this ranks
instead of filtering: every query term must match somewhere, and the score says
how well.

There is deliberately no synonym table, no abbreviation map, and no stopword
list here. Each of those would encode one snapshot of someone's naming and then
rot silently. The matching rules below are mechanical:

* an exact token match beats a prefix match, which beats a substring match;
* a token match in the id beats the same match in the description;
* ``-term`` excludes instead of requiring;
* ``--fuzzy`` allows one edit for longer tokens, which covers typos.

Callers that know the domain can still narrow results themselves; the tool just
refuses to pretend it knows which words mean the same thing.
"""

from __future__ import annotations

import re

__all__ = ["parse_query", "score_record", "search_records", "absent_terms",
           "edit_distance"]

_SPLIT = re.compile(r"[^a-z0-9]+")

# Weights are relative, not calibrated. The ordering they encode is the part
# that matters: exact > prefix > substring, and id > description.
_W_EXACT_ID = 6
_W_PREFIX_ID = 4
_W_REVERSE_PREFIX = 3
_W_SUBSTRING_ID = 2
_W_EXACT_DESC = 3
_W_PREFIX_DESC = 2
_W_SUBSTRING_DESC = 1
_W_FUZZY_ID = 2
_W_FUZZY_DESC = 1
_MIN_FUZZY_LENGTH = 4
# Reverse prefix means "the query spells out what the id abbreviates", as in
# cashflow vs cash. Below four characters the id token is usually a fragment
# ("per" in "percent"), and letting it match invents results that look like hits.
_MIN_REVERSE_PREFIX_TOKEN = 4


def _tokens(text):
    if not text:
        return []
    return [token for token in _SPLIT.split(str(text).lower()) if token]


def parse_query(text):
    """Split a query into ``(required, excluded)`` token lists.

    ``-term`` means "must not appear". Everything else must appear. Multi-word
    queries are AND by construction; callers that want OR can lower the
    requirement themselves.
    """
    required, excluded = [], []
    for raw in str(text or "").split():
        negated = raw.startswith("-") and len(raw) > 1
        term = raw[1:] if negated else raw
        for token in _tokens(term):
            (excluded if negated else required).append(token)
    return required, excluded


def edit_distance(left, right):
    """Levenshtein distance, iteratively, single row."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lch in enumerate(left, start=1):
        current = [i]
        for j, rch in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (lch != rch)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def _within_one_edit(left, right):
    """True when Levenshtein distance between ``left`` and ``right`` is <= 1."""
    if left == right:
        return True
    len_left = len(left)
    len_right = len(right)
    if abs(len_left - len_right) > 1:
        return False
    if len_left > len_right:
        left, right = right, left
        len_left, len_right = len_right, len_left
    i = 0
    while i < len_left and left[i] == right[i]:
        i += 1
    if len_left == len_right:
        return left[i + 1:] == right[i + 1:]
    return left[i:] == right[i + 1:]


def _term_score_id(term, id_tokens, fuzzy):
    """Best score for one term against id tokens, 0 meaning no match."""
    best = 0
    term_len = len(term)
    can_fuzzy = fuzzy and term_len >= _MIN_FUZZY_LENGTH
    for token in id_tokens:
        if token == term:
            return _W_EXACT_ID
        if token.startswith(term):
            if _W_PREFIX_ID > best:
                best = _W_PREFIX_ID
        elif term.startswith(token) and len(token) >= _MIN_REVERSE_PREFIX_TOKEN:
            # Query spelled out what the id abbreviates ("cashflow" vs "cash").
            if _W_REVERSE_PREFIX > best:
                best = _W_REVERSE_PREFIX
        elif term in token:
            if _W_SUBSTRING_ID > best:
                best = _W_SUBSTRING_ID
        elif (can_fuzzy and best < _W_FUZZY_ID
              and len(token) >= _MIN_FUZZY_LENGTH
              and abs(term_len - len(token)) <= 1
              and _within_one_edit(term, token)):
            best = _W_FUZZY_ID
    return best


def _term_score_desc(term, desc_tokens, best, fuzzy):
    """Best score for one term after checking description tokens."""
    if best >= _W_EXACT_DESC:
        return best
    term_len = len(term)
    can_fuzzy = fuzzy and term_len >= _MIN_FUZZY_LENGTH
    for token in desc_tokens:
        if token == term:
            return _W_EXACT_DESC
        if token.startswith(term):
            if _W_PREFIX_DESC > best:
                best = _W_PREFIX_DESC
        elif best < _W_SUBSTRING_DESC and term in token:
            best = _W_SUBSTRING_DESC
        elif (can_fuzzy and best < _W_FUZZY_DESC
              and len(token) >= _MIN_FUZZY_LENGTH
              and abs(term_len - len(token)) <= 1
              and _within_one_edit(term, token)):
            best = _W_FUZZY_DESC
    return best


def _term_score(term, id_tokens, desc_tokens, fuzzy):
    """Best score for one term against one record, 0 meaning no match."""
    best = _term_score_id(term, id_tokens, fuzzy)
    if best >= _W_EXACT_DESC:
        return best
    return _term_score_desc(term, desc_tokens, best, fuzzy)


def _has_excluded(id_tokens, description_lower, excluded):
    """True when an excluded term appears in precomputed id tokens or description."""
    if not excluded:
        return False
    for term in excluded:
        if any(term in token for token in id_tokens) or term in description_lower:
            return True
    return False


def _is_excluded(record, excluded):
    """True when an excluded term appears in the id or description."""
    if not excluded:
        return False
    field_id = record.get("id") or record.get("name") or ""
    description_lower = str(record.get("description") or "").lower()
    return _has_excluded(_tokens(field_id), description_lower, excluded)


def _score_prepared(id_tokens, description_lower, required, fuzzy=False,
                    match_all=True):
    """Score one pre-tokenized record, tokenizing description lazily on demand."""
    if not required:
        return 0, []
    desc_tokens = None
    total = 0
    matched = []
    for term in required:
        score = _term_score_id(term, id_tokens, fuzzy)
        if score < _W_EXACT_DESC:
            if desc_tokens is None:
                desc_tokens = _tokens(description_lower)
            score = _term_score_desc(term, desc_tokens, score, fuzzy)
        if score:
            total += score
            matched.append(term)
        elif match_all:
            return 0, []
    return total, matched


def score_record(record, required, excluded, fuzzy=False, match_all=True):
    """Return ``(score, matched_terms)`` for one record; score 0 means filtered out.

    ``match_all`` is the AND/OR switch: with it, every required term must match
    somewhere; without it, one match is enough and the score is the sum of what
    did match.
    """
    if not required:
        return 0, []
    field_id = record.get("id") or record.get("name") or ""
    description_lower = str(record.get("description") or "").lower()
    id_tokens = _tokens(field_id)

    if _has_excluded(id_tokens, description_lower, excluded):
        return 0, []

    return _score_prepared(
        id_tokens, description_lower, required, fuzzy=fuzzy, match_all=match_all
    )


def search_records(records, query, limit=None, fuzzy=False, match_all=True,
                   rank_by_coverage=True):
    """Rank ``records`` against ``query`` and return annotated copies.

    Each hit carries ``score`` and ``matched_terms`` so a caller can see *why*
    something ranked where it did instead of trusting an opaque order. An empty
    query returns the input order untouched, which keeps ``--search`` optional.
    """
    required, excluded = parse_query(query)
    if not required and not excluded:
        hits = [dict(record) for record in records or []]
        for hit in hits:
            hit["score"] = 0
            hit["matched_terms"] = []
        return hits[:limit] if limit else hits

    hits = []
    for record in records or []:
        field_id = record.get("id") or record.get("name") or ""
        description_lower = str(record.get("description") or "").lower()
        id_tokens = _tokens(field_id)
        if _has_excluded(id_tokens, description_lower, excluded):
            continue
        if required:
            score, matched = _score_prepared(
                id_tokens, description_lower, required,
                fuzzy=fuzzy, match_all=match_all,
            )
            if not score:
                continue
        else:
            # Exclusion-only query: a filter, not a ranking. Everything that
            # survived is kept and nothing is ordered by relevance.
            score, matched = 0, []
        item = dict(record)
        item["score"] = score
        item["matched_terms"] = matched
        hits.append(item)

    def sort_key(item):
        coverage = item.get("coverage")
        try:
            coverage = float(coverage)
        except (TypeError, ValueError):
            coverage = -1.0
        if rank_by_coverage:
            return (-item["score"], -coverage, str(item.get("id") or ""))
        return (-item["score"], str(item.get("id") or ""))

    hits.sort(key=sort_key)
    return hits[:limit] if limit else hits


def absent_terms(records, query, fuzzy=False):
    """Required terms that match nothing anywhere in ``records``.

    Exists so an empty result can explain itself. The usual cause is a word the
    catalog does not use -- asking for "count" when every field spells it
    "number" -- and the honest answer is to name the term, not to quietly treat
    it as a synonym and return something that merely looks close.
    """
    required, _ = parse_query(query)
    if not required:
        return []
    remaining = set(required)
    for record in records or []:
        field_id = record.get("id") or record.get("name") or ""
        id_tokens = _tokens(field_id)
        desc_tokens = None
        matched_now = []
        for term in remaining:
            if _term_score_id(term, id_tokens, fuzzy):
                matched_now.append(term)
                continue
            if desc_tokens is None:
                desc_tokens = _tokens(record.get("description"))
            if _term_score_desc(term, desc_tokens, 0, fuzzy):
                matched_now.append(term)
        if matched_now:
            remaining.difference_update(matched_now)
            if not remaining:
                return []
    return [term for term in required if term in remaining]
