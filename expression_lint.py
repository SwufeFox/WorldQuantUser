"""Pre-flight linting for FASTEXPR expressions.

The expensive failure mode this module removes: an expression passes
``simulate --dry-run`` (which only checks payload shape), gets submitted, and
only then does BRAIN reject it -- after the submit quota is spent and after the
polling wait. That is exactly what happened with ``regression_neut``, which has
a documentation page but is *not* one of the 66 operators in ``GET /operators``.

So the lint compares every operator name in the expression against the
authoritative operator list, and additionally against a small learned denylist
of operators the simulator has rejected in this config. The denylist is written
by :func:`record_rejection`, which the simulation loop calls when BRAIN returns
an operator-level error, so the same trap cannot be stepped in twice.

Checks, in the order they run:

``empty``              expression is blank
``unbalanced_parens``  parentheses do not balance
``unbalanced_string``  a quoted string literal is not closed
``unknown_operator``   identifier called as a function is not a real operator
``operator_rejected``  operator is on the learned denylist
``arity_suspicious``   argument count is outside the documented signature
``named_parameter_required``  the simulator requires the option by name
``named_parameter_recommended``  the catalog documents a named option
``unknown_identifier`` bare identifier is neither a known field nor a literal
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re

import expression_types
import expression_units
import fastexpr_ast
import operator_semantics

import research_paths
import cache_store

__all__ = [
    "LintCatalog",
    "PARSE_FAILED",
    "build_operator_index",
    "lint_all",
    "extract_calls",
    "format_fastexpr",
    "lint_expression",
    "load_denylist",
    "prepare_catalog",
    "record_rejection",
    "default_denylist_path",
]

#: Sentinel passed as ``program`` when a caller already attempted
#: ``fastexpr_ast.parse`` and caught ``ParseError``, avoiding a duplicate parse.
PARSE_FAILED = object()


@dataclass(frozen=True)
class LintCatalog:
    """Immutable precomputed catalog sets shared across a batch of expressions."""

    operator_index: dict | None = None
    denylist: dict | None = None
    known_fields: frozenset | None = None
    field_types: dict | None = None
    vector_fields: frozenset = frozenset()
    market_fields: frozenset | None = None
    field_units: dict | None = None
    crowded_fields: dict | None = None
    operator_rules: operator_semantics.IndexedOperatorRules | dict | None = None


def prepare_catalog(operator_index=None, denylist=None, known_fields=None,
                    field_types=None, market_fields=None, field_units=None,
                    crowded_fields=None, operator_rules=None):
    """Build an immutable :class:`LintCatalog` once for reuse across a batch.

    Converts ``known_fields`` and ``market_fields`` to ``frozenset`` once,
    extracts uppercase ``VECTOR`` field names from ``field_types`` once, and
    preloads indexed ``operator_rules`` once.
    """
    known = (
        None if known_fields is None
        else known_fields if isinstance(known_fields, frozenset)
        else frozenset(known_fields)
    )
    market = (
        None if market_fields is None
        else market_fields if isinstance(market_fields, frozenset)
        else frozenset(market_fields)
    )
    vectors = (
        frozenset(
            name for name, kind in field_types.items()
            if str(kind).upper() == "VECTOR"
        )
        if field_types else frozenset()
    )
    rules = (
        operator_semantics.index_rules(operator_semantics.load_rules())
        if operator_rules is None
        else operator_semantics.index_rules(operator_rules)
    )
    return LintCatalog(
        operator_index=operator_index,
        denylist=denylist,
        known_fields=known,
        field_types=field_types,
        vector_fields=vectors,
        market_fields=market,
        field_units=field_units,
        crowded_fields=crowded_fields,
        operator_rules=rules,
    )

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAMED_ARG = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
# Only platform-confirmed constraints may reject a call, even offline.
_CONFIRMED_NAMED_OPTIONS = {"hump": (1, ("hump",))}
# The catalog writes lookback=d, but live calls supply the lookback positionally.
_CONFIRMED_POSITIONAL_OPTIONS = {"ts_backfill": {"lookback"}}

# These names were rejected as assignment targets by live simulations.
# User log is ours, not the platform's: every name here came from a live
# "Variable <name> is reserved and cannot be assigned" rejection. Keep adding.
_RESERVED_IDENTIFIERS = frozenset({"assets", "eps", "sales", "tail", "ebit"})

_ASSIGNMENT_TARGET = re.compile(
    r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)"
)


def _assignment_targets(masked):
    """Return assignment targets in order, without duplicates."""
    seen = []
    for match in _ASSIGNMENT_TARGET.finditer(masked or ""):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def _mask_strings(expression):
    """Blank out string literals so commas/parens inside them are ignored.

    Character positions are preserved so reported offsets stay meaningful.
    """
    characters = list(expression)
    inside = False
    quote = ""
    for index, char in enumerate(expression):
        if inside:
            if char == quote:
                inside = False
            characters[index] = " "
        elif char in {'"', "'"}:
            inside = True
            quote = char
            characters[index] = " "
    return "".join(characters), inside


def _argument_spans(text, open_index):
    """Find top-level argument spans in source with quoted strings masked."""
    depth = 0
    start = open_index + 1
    spans = []
    for position in range(start, len(text)):
        char = text[position]
        if char in "([":
            depth += 1
        elif char in ")]":
            if char == ")" and depth == 0:
                spans.append((start, position))
                return spans, position
            depth -= 1
        elif char == "," and depth == 0:
            spans.append((start, position))
            start = position + 1
    return spans, None


def _parse_signature(definition):
    """Extract arity and documented options from an operator definition.

    Definitions look like ``add(x, y, filter = false), x + y`` -- the parameter
    list is the first balanced parenthesised group. Parameters carrying ``=`` are
    optional; a trailing variadic marker means "more arguments allowed".

    The variadic marker is spelled ``..`` in some catalogue records (``max(x, y,
    ..)``) and ``...`` in others, so treat any run of two or more dots as the
    marker rather than only the three-dot form.
    """
    if not isinstance(definition, str) or "(" not in definition:
        return None, None, None, ()
    start = definition.index("(")
    spans, end = _argument_spans(_mask_strings(definition)[0], start)
    if end is None:
        return None, None, None, ()
    signature = definition[:end + 1]
    params = [definition[start:stop].strip() for start, stop in spans if definition[start:stop].strip()]
    required = 0
    variadic = False
    optional = []
    for param in params:
        if param in {"...", "..", "*args", "*"} or (set(param) == {"."} and len(param) >= 2):
            variadic = True
            continue
        if named := _NAMED_ARG.match(param):
            optional.append(named.group(1))
        else:
            required += 1
    maximum = None if variadic else len(params)
    return required, maximum, signature, tuple(optional)


def build_operator_index(operator_records):
    """Index ``GET /operators`` records by name with parsed arity.

    Each entry carries the documented optional names as well as arity.

    Some arithmetic records omit the variadic marker from their signature but
    explicitly describe "two or more inputs" (notably ``add``). Honour that
    declaration without relaxing fixed signatures or the two-input minimum.
    """
    index = {}
    for record in operator_records or []:
        name = record.get("name")
        if not name:
            continue
        min_arity, max_arity, signature, optional = _parse_signature(record.get("definition"))
        if (min_arity == 2 and record.get("category") == "Arithmetic"
                and re.search(r"\b(?:two|2)\s+or\s+more\s+inputs?\b",
                              str(record.get("description") or ""), re.I)):
            max_arity = None
        index[name] = {
            "category": record.get("category"),
            "signature": signature,
            "definition": record.get("definition"),
            "min_arity": min_arity,
            "max_arity": max_arity,
            "optional_parameters": optional,
        }
    return index


def extract_calls(expression, masked=None):
    """Return every function call in the expression as ``{name, arg_count, offset}``.

    Named arguments such as ``filter=true`` or ``range="0.1,1,0.1"`` are not
    calls and are skipped, as are bare literal identifiers.
    """
    if masked is None:
        masked, _ = _mask_strings(expression)
    calls = []
    for match in _IDENT.finditer(masked):
        name = match.group(0)
        position = match.end()
        while position < len(masked) and masked[position].isspace():
            position += 1
        if position >= len(masked) or masked[position] != "(":
            continue
        spans, close_index = _argument_spans(masked, position)
        positional = []
        keywords = []
        for start, stop in spans:
            raw = expression[start:stop].strip()
            if named := _NAMED_ARG.match(masked, start, stop):
                keywords.append(named.group(1))
            elif raw:
                positional.append(raw)
        calls.append({
            "name": name,
            "arg_count": len(positional) + len(keywords),
            "kwarg_count": len(keywords),
            "positional_args": positional,
            "keyword_names": keywords,
            "closed": close_index is not None,
            "offset": match.start(),
        })
    return calls


def _named_parameter_finding(call, meta):
    name = call["name"]
    confirmed = _CONFIRMED_NAMED_OPTIONS.get(name)
    if confirmed:
        positional_limit, options = confirmed
    elif meta and meta.get("max_arity") is not None:
        positional_limit, options = meta.get("min_arity"), meta.get("optional_parameters", ())
        if positional_limit is not None:
            supported = _CONFIRMED_POSITIONAL_OPTIONS.get(name, ())
            positional_limit += sum(option in supported for option in options)
            options = tuple(option for option in options if option not in supported)
    else:
        return None
    positional = call["positional_args"]
    if not call["closed"] or not options or positional_limit is None or len(positional) <= positional_limit:
        return None
    available = [option for option in options if option not in call["keyword_names"]]
    bindings = ", ".join(f"{option}={value}" for option, value in
                         zip(available, positional[positional_limit:]))
    if confirmed:
        message = f"{name} takes {positional_limit} positional argument."
        message += f" Pass the threshold as {bindings}." if bindings else " Remove the extra positional argument."
        code = "named_parameter_required"
    else:
        message = f"{name} documents named options after the first {positional_limit} positional inputs."
        message += f" Prefer the named form {bindings}." if bindings else " Check the extra positional arguments."
        code = "named_parameter_recommended"
    return {"code": code, "operator": name, "offset": call["offset"], "message": message}


def extract_identifiers(expression, masked=None):
    """Return bare (non-called, non-assigned) identifiers with their offsets."""
    if masked is None:
        masked, _ = _mask_strings(expression)
    identifiers = []
    for match in _IDENT.finditer(masked):
        name = match.group(0)
        position = match.end()
        while position < len(masked) and masked[position].isspace():
            position += 1
        if position < len(masked) and masked[position] in "(=":
            continue
        identifiers.append({"name": name, "offset": match.start()})
    return identifiers


def default_denylist_path():
    """Denylist location: ``<research_dir>/operator-denylist.json``."""
    return research_paths.resolve("operator-denylist.json")


def load_denylist(path=None):
    """Load the learned denylist as ``{operator: {reason, ...}}``."""
    path = path or default_denylist_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        # A corrupt denylist must not block research; degrade to empty.
        return {}
    entries = payload.get("operators") if isinstance(payload, dict) else None
    return entries or {}


#: The simulator names the *field type* it refused, e.g. "Operator ts_backfill
#: does not support event inputs". That is a statement about the input, not a
#: verdict on the operator: the same operator accepts MATRIX fields happily.
_INPUT_KIND = re.compile(r"does not support\s+([A-Za-z_]+)\s+inputs", re.I)


def rejection_input_kind(message):
    """The field type named in a rejection message, uppercased, or ``None``."""
    match = _INPUT_KIND.search(message or "")
    return match.group(1).upper() if match else None


def scoped_denylist_record(record, expression, field_types):
    """Decide whether a learned rejection binds *this* expression.

    Returns ``(record, reason)`` where ``reason`` is one of ``applies``,
    ``type_mismatch``, ``type_unknown`` or ``none``.

    A recorded rejection that names an input type only binds expressions that
    actually read a field of that type. Without this, one EVENT-type mistake
    turned ``ts_backfill`` into a permanent warning on every MATRIX expression
    (236 warnings in a single batch, none of them about the arms at hand).

    ``type_unknown`` means the expression was linted without a field table, so
    the scope cannot be evaluated. A soft (``warn``) record is then not
    reported at all and the operator is listed under ``denylist_unverified``:
    a warning whose whole meaning is "this input kind was refused" is not
    evidence when the input kind is unknown, and repeating it on every use is
    how a warning banner becomes wallpaper. Hard (``block``) records ignore the
    scope question entirely and always fire.
    """
    if not record:
        return None, "none"
    if record.get("severity", "block") == "block":
        return record, "applies"
    kind = str(record.get("input_kind") or "").upper()
    if not kind:
        return record, "applies"
    if not field_types:
        return None, "type_unknown"
    present = {str(field_types[name]).upper()
               for name in _IDENT.findall(expression or "")
               if name in field_types}
    return (record, "applies") if kind in present else (None, "type_mismatch")


def record_rejection(operator, message, context=None, path=None, severity="block"):
    """Persist an operator rejection so future lints flag it immediately.

    Called when BRAIN rejects a submitted expression with an operator-level
    error. Appends a timestamp and the rejection message; repeat rejections bump
    a counter instead of duplicating the entry.

    ``severity`` is ``block`` when the operator itself is unknown or unavailable
    (lint fails), and ``warn`` when the operator is real but rejected this
    particular input kind (lint warns). Defaulting to ``block`` is deliberate:
    silently downgrading an unknown operator is the failure this module exists
    to prevent.

    For ``warn`` records the field type named in the message is stored as
    ``input_kind``, so :func:`scoped_denylist_record` can keep the warning off
    expressions that never touch that type.
    """
    import datetime

    if severity not in {"block", "warn"}:
        raise ValueError("severity must be 'block' or 'warn', got %r" % (severity,))
    path = path or default_denylist_path()
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    input_kind = rejection_input_kind(message) if severity == "warn" else None

    # Read-modify-write under a lock, and replace atomically. Two concurrent
    # CLI calls used to share one fixed ".tmp" name, which lost the counter bump
    # (or worse, one writer's os.replace failing after the other moved the file).
    with cache_store.file_lock(path + ".lock", timeout=30):
        entries = load_denylist(path)
        existing = entries.get(operator)
        if existing:
            existing["count"] = int(existing.get("count", 1)) + 1
            existing["last_seen"] = stamp
            existing["message"] = message
            if input_kind and existing.get("severity", "block") == "warn":
                existing["input_kind"] = input_kind
            # A hard rejection outranks a soft one; never soften an existing block.
            if severity == "block":
                existing["severity"] = "block"
        else:
            entries[operator] = {
                "reason": "rejected by the BRAIN simulator",
                "message": message,
                "severity": severity,
                "context": context or {},
                "first_seen": stamp,
                "last_seen": stamp,
                "count": 1,
            }
            if input_kind:
                entries[operator]["input_kind"] = input_kind
        document = {
            "_comment": "Learned operator denylist. Written by expression_lint."
                        "record_rejection when the simulator rejects an operator.",
            "operators": entries,
        }
        cache_store.write_json_atomic(path, document, mode=0o644, indent=2)
    return entries[operator]


#: The simulator rejects anything above this many operator instances.
OPERATOR_LIMIT = 64
#: Warn before the wall rather than at it.
OPERATOR_WARN = 50

_CALL = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_OPERATOR_SYMBOL = re.compile(r"[<>!=]=|&&|\|\||[+\-*/<>^?!]")


def estimate_operator_count(expression):
    """Approximate the total number of operators, as the simulator counts them.

    ``operator_count`` elsewhere in this module is the number of *distinct*
    operators, which says nothing about the platform's limit: two alphas can use
    the same nine operators and one of them is rejected for using them ninety-five
    times. This estimate counts call sites plus operator symbols, including unary
    negation, and deliberately over-counts rather than under-counts, so a warning
    arrives early instead of a failed simulation arriving after the quota is spent.
    """
    text = expression or ""
    calls = [name for name in _CALL.findall(text)
             if name.lower() not in {"if", "else"}]
    symbols = _OPERATOR_SYMBOL.findall(text)
    return len(calls) + len(symbols)


def operator_budget_findings(expression, limit=OPERATOR_LIMIT, warn=OPERATOR_WARN,
                             estimated=None):
    """Findings for an expression that is likely to exceed the operator limit."""
    if estimated is None:
        estimated = estimate_operator_count(expression)
    if estimated > limit:
        return [{
            "code": "operator_budget",
            "severity": "error",
            "message": "about %d operator instances, above the simulator limit of %d; "
                       "merge or drop legs before submitting" % (estimated, limit),
        }]
    if estimated > warn:
        return [{
            "code": "operator_budget",
            "severity": "warning",
            "message": "about %d operator instances, approaching the limit of %d"
                       % (estimated, limit),
        }]
    return []


#: Operators reported to reject VECTOR ("event-driven") fields outright. A forum
#: report on the platform documents rank() and ts_backfill() failing with
#: "event input" on such a field while ts_sum() works, and this account has hit
#: "Operator multiply does not support event inputs" independently. A third of the
#: field catalogue is VECTOR, so a template batch can fail en masse and silently.
VECTOR_REJECTING = frozenset({
    "rank", "ts_rank", "ts_backfill", "ts_mean", "ts_std_dev", "ts_delta",
    "ts_delay", "ts_zscore", "ts_scale", "ts_decay_linear", "ts_corr",
    "ts_regression", "zscore", "scale", "winsorize", "normalize", "quantile",
    "group_rank", "group_neutralize", "group_zscore", "group_scale",
    "group_mean", "multiply", "divide", "subtract", "add",
})
#: Operators that aggregate a vector instead, which is the documented workaround.
VECTOR_ACCEPTING = frozenset({"ts_sum", "vec_avg", "vec_sum", "ts_count_nans"})


def _call_arguments(expression):
    """Yield ``(operator, argument_text, offset)`` for every call, innermost first."""
    text = expression or ""
    found = []
    for match in _CALL.finditer(text):
        name = match.group(1)
        open_at = match.end() - 1
        depth = 0
        for index in range(open_at, len(text)):
            if text[index] == "(":
                depth += 1
            elif text[index] == ")":
                depth -= 1
                if depth == 0:
                    found.append((name, text[open_at + 1:index], match.start()))
                    break
    return found


_TRAILING = re.compile(r"\)\s*([0-9A-Za-z_])")


def trailing_token_findings(expression):
    """Flag a token sitting immediately after a closing parenthesis.

    A PDF extraction glued page numbers onto eight of the 101 formulas, producing
    ``(if_else(...)) 9``. Nothing else objected: the parentheses balance, every
    operator is known, and a bare digit is not an unknown identifier, so the
    expression reached the simulator and came back as "Unexpected character '9'".

    The test is deliberately narrow - a closing parenthesis followed by whitespace
    and then a digit or letter - because that position requires an operator. An
    earlier version cut at the first balanced group and therefore flagged the
    perfectly valid ``rank(close) - 0.5``, which its own unit test caught.
    """
    found = []
    for match in _TRAILING.finditer(expression or ""):
        found.append({
            "code": "trailing_token",
            "severity": "error",
            "offset": match.start(),
            "message": ("%r follows a closing parenthesis with no operator between "
                        "them" % match.group(1)),
        })
    return found


#: The platform's turnover floor.
TURNOVER_FLOOR = 0.01


#: `name = expression;` at the start of a statement. FASTEXPR variables are assignments
#: separated by semicolons; the final statement is the returned expression.
_ASSIGNMENT = re.compile(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


def unused_variable_findings(expression):
    """Report variables that are declared and never read.

    The simulator rejects those outright - "Found unused variables" - and only after a
    submission has been accepted, so a shared preamble that declares two variants' worth of
    helpers costs four failed simulations before the message appears.

    Counting occurrences is enough here: a name that appears once in the whole expression
    is its own declaration.
    """
    text = expression or ""
    declared = []
    for match in _ASSIGNMENT.finditer(text):
        name = match.group(1)
        if name not in declared:
            declared.append(name)
    findings = []
    for name in declared:
        if len(re.findall(r"\b%s\b" % re.escape(name), text)) <= 1:
            findings.append({
                "code": "unused_variable",
                "severity": "error",
                "variable": name,
                "message": "variable %r is declared but never read; the simulator rejects "
                           "the whole expression for that alone" % name,
            })
    return findings


def turnover_findings(expression, market_fields=None, program=None,
                      referenced_fields=None):
    """Warn when the expression has no leg that moves daily.

    The subject is the construct, not the fields. A ranking based only on disclosure
    fields may change only when filings change, putting turnover below the platform
    floor. Pairing it with a leg that reprices daily can change that behaviour.
    This warning identifies a construction risk; it does not reject the dataset.

    ``market_fields`` is the set of field ids whose catalogue category carries market data,
    supplied by the caller from the catalogue. Deriving it here would mean encoding which
    datasets are slow, which is the assumption this project keeps out of the code. When the
    set is absent the check is silent, because it has nothing to compare against.
    """
    if market_fields is None:
        return []
    if referenced_fields is not None:
        referenced = referenced_fields
    elif program is not None:
        referenced = set(fastexpr_ast.field_names(program))
    else:
        try:
            referenced = set(fastexpr_ast.field_names(fastexpr_ast.parse(expression or "")))
        except fastexpr_ast.ParseError:
            return []
    # An expression with no field at all (a constant ladder) is not what this is about.
    if not referenced:
        return []
    market_set = (
        market_fields if isinstance(market_fields, (set, frozenset))
        else set(market_fields)
    )
    if not referenced.isdisjoint(market_set):
        return []
    return [{
        "code": "turnover_floor_risk",
        "severity": "warning",
        "message": "no leg that moves daily: a ranking of disclosure fields may only "
                   "reorder when a filing changes, creating a risk of turnover below "
                   "the %.2f platform floor. Consider adding a daily leg (a reversal, "
                   "position or pressure term) rather than discarding the idea."
                   % TURNOVER_FLOOR,
    }]


def vector_findings(expression, field_types, strict=False, vector_fields=None):
    """Flag VECTOR fields read directly by an operator that cannot take them.

    The check is on the *innermost* enclosing call. An earlier version scanned the
    whole argument text of every call, so ``rank(vec_avg(vector_field))`` was flagged
    for the outer ``rank`` even though the aggregation in between is exactly the
    documented workaround, and four legitimate expressions were blocked.
    """
    if vector_fields is None:
        if not field_types:
            return []
        vectors = {name for name, kind in field_types.items()
                   if str(kind).upper() == "VECTOR"}
    else:
        vectors = vector_fields
    if not vectors:
        return []
    calls = _call_arguments(expression)
    findings = []
    for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", expression or ""):
        token = match.group(0)
        if token not in vectors:
            continue
        # Innermost call whose argument span contains this occurrence.
        best = None
        for operator, arguments, offset in calls:
            open_at = expression.find("(", offset)
            if open_at < 0:
                continue
            close_at = open_at + 1 + len(arguments)
            if open_at < match.start() < close_at:
                if best is None or open_at > best[1]:
                    best = (operator, open_at)
        if best is None or best[0] in VECTOR_ACCEPTING:
            continue
        operator = best[0]
        severity = "error" if (strict and operator in VECTOR_REJECTING) else "warning"
        findings.append({
            "code": "vector_field_input",
            "severity": severity,
            "operator": operator,
            "identifier": token,
            "offset": match.start(),
            "message": ("%s reads VECTOR field %s; aggregate first (ts_sum, vec_avg, "
                        "vec_sum), the platform rejects event inputs here"
                        % (operator, token)),
        })
    return findings


_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.S)
_COMMENT_LINE = re.compile(r"//[^\n]*")
_COMMENT_HASH = re.compile(r"#[^\n]*")


def strip_comments(expression):
    """Remove FASTEXPR comments before any name or type check.

    The platform accepts `/* ... */` blocks inside an expression - two alphas in the
    ledger carry a written hypothesis that way and were scored normally - but a name scan
    reads the prose as identifiers and reports every capitalised word as an unknown field.
    """
    text = _COMMENT_BLOCK.sub(" ", expression or "")
    text = _COMMENT_LINE.sub(" ", text)
    # `#` starts a line comment too: an alpha in the ledger opens with `# day1` and was
    # scored normally, so the marker is data to the platform and prose to a name scan.
    return _COMMENT_HASH.sub(" ", text)


_GROUP_PRODUCERS = ("bucket", "densify")
_GROUP_USE = re.compile(r"group_[a-z_]+\s*\(")


def group_product_findings(expression, stripped=False):
    """Warn when `bucket`/`densify` output is not fed into a ``group_*`` operator.

    `bucket(rank(x), range=...)` does not return a number - it returns a *group label*,
    which the catalog describes as "these buckets can then be used with group...".
    Arithmetic on it fails at simulation time with a unit error:

        Incompatible unit for input of "multiply" ... expected "Unit[]", found
        "Unit[Group:1]"

    Local lint cannot see units, so three arms of the 2026-11-08 calendar probe were
    written, linted clean, and rejected one by one by the simulator. The name is the
    only signal available offline, and this rule is what would have caught it.
    """
    text = (expression or "") if stripped else strip_comments(expression or "")
    present = [name for name in _GROUP_PRODUCERS
               if re.search(r"\b%s\s*\(" % name, text)]
    if not present:
        return []
    if _GROUP_USE.search(text):
        return []
    return [{"code": "group_value_misused", "operators": present,
             "message": "%s returns a group label, not a number; it is only usable as "
                        "the group argument of a group_* operator"
                        % ", ".join(present)}]


_NEG_RANK_RE = re.compile(
    r"(?:^|[=(,;+*/\s])-\s*(rank|group_rank)\s*\("
)


def uncentered_neg_rank_findings(expression, stripped=False, masked=None):
    """Warn when unary ``-rank(...)`` or ``-group_rank(...)`` is not centered.

    ``rank`` and ``group_rank`` emit values in ``[0, 1]``. Negating them directly
    shifts the output into ``[-1, 0]``, where missing values (filled as ``0`` after
    neutralization or arithmetic) sit at the very TOP of the cross-section instead
    of neutral ``0``. Prefer ``0.5 - group_rank(...)`` or ``-(group_rank(...) - 0.5)``.
    """
    text = (expression or "") if stripped else strip_comments(expression or "")
    if masked is None:
        masked, _ = _mask_strings(text)
    findings = []
    seen = set()
    for match in _NEG_RANK_RE.finditer(masked):
        op_name = match.group(1)
        open_idx = masked.find("(", match.start(1))
        if open_idx < 0:
            continue
        # Find the matching closing paren for this rank/group_rank call.
        depth = 0
        close_idx = -1
        for pos in range(open_idx, len(masked)):
            ch = masked[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_idx = pos
                    break
        if close_idx < 0:
            continue
        # If immediately followed by `+ 0.5` or `+ 1`, it is already centered/shifted.
        tail = masked[close_idx + 1:].lstrip()
        if re.match(r"^\+\s*(?:0?\.\d+|1(?:\.0*)?)\b", tail):
            continue
        # If preceded by a numeric literal like `0.5 - group_rank(...)` or `1 - rank(...)`,
        # the regex only fires on non-digit/identifier boundaries, so double-check char before `-`.
        minus_pos = masked.find("-", match.start(), match.start(1))
        if minus_pos > 0:
            prev = masked[:minus_pos].rstrip()
            if prev and (prev[-1].isalnum() or prev[-1] in ")._"):
                continue
        key = (op_name, minus_pos)
        if key in seen:
            continue
        seen.add(key)
        findings.append({
            "code": "uncentered_neg_rank",
            "operator": op_name,
            "offset": minus_pos,
            "message": (
                f"unary -{op_name}(...) maps [0, 1] into [-1, 0] so missing/zero stocks "
                f"rank at the top; center with `0.5 - {op_name}(...)` or `1 - {op_name}(...)`"
            ),
        })
    return findings


def crowded_backbone_findings(expression, crowded_fields=None, stripped=False,
                              masked=None, assigned=None, identifiers=None):
    """Flag expressions referencing region-marked crowded fields/backbones.

    Returns ``(errors, warnings)`` based on each entry's ``severity`` (``warn`` or ``block``).
    """
    if not crowded_fields:
        return [], []
    text = (expression or "") if stripped else strip_comments(expression or "")
    if masked is None:
        masked, _ = _mask_strings(text)
    if assigned is None:
        assigned = set(_assignment_targets(masked))
    if identifiers is None:
        identifiers = extract_identifiers(text, masked=masked)
    raw_ids = [
        (item["name"] if isinstance(item, dict) else item)
        for item in identifiers
    ]
    used_ids = [ident for ident in raw_ids if isinstance(ident, str) and ident not in assigned]
    errs, warns = [], []
    seen = set()
    for ident in used_ids:
        if ident in seen or ident not in crowded_fields:
            continue
        seen.add(ident)
        meta = crowded_fields.get(ident) or {}
        prod = meta.get("prod")
        reason = meta.get("reason") or "empirically crowded backbone"
        prod_txt = f" (observed PROD={prod:.4f})" if isinstance(prod, (int, float)) else ""
        item = {
            "code": "crowded_backbone",
            "field": ident,
            "region": meta.get("region"),
            "observed_prod": prod,
            "message": f"field {ident!r} is marked crowded{prod_txt}: {reason}",
        }
        if str(meta.get("severity") or "warn").lower() == "block":
            errs.append(item)
        else:
            warns.append(item)
    return errs, warns


def _split_statements(text):
    """Split an expression on top-level ``;`` while respecting parens and quotes."""
    parts, depth, quote, current = [], 0, None, []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == ";" and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return [part for part in parts if part]


def _wrap_chain(statement, indent="      ", width=88):
    """Break a long ``+``/``-`` chain at operator boundaries.

    Placing one leg per line keeps long composites readable without touching their
    semantics: a line break inside a call is whitespace to the parser.
    """
    if len(statement) <= width or "(" not in statement:
        return [statement]
    head, _, rest = statement.partition("(")
    if not rest:
        return [statement]
    depth, quote, marks = 1, None, []
    for index, char in enumerate(rest):
        if quote:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                inner, tail = rest[:index], rest[index:]
                break
    else:
        return [statement]
    pieces, depth, quote, current = [], 0, None, []
    for index, char in enumerate(inner):
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if depth == 0 and char in "+-" and index > 0 and not inner[index - 1] in "*/+-(":
            pieces.append("".join(current).strip())
            current = [char]
            continue
        current.append(char)
    pieces.append("".join(current).strip())
    pieces = [piece for piece in pieces if piece]
    if len(pieces) <= 1:
        return [statement]
    lines = ["%s(" % head]
    for position, piece in enumerate(pieces):
        prefix = indent if position == 0 else indent + "  "
        lines.append(prefix + piece)
    lines[-1] = lines[-1] + tail
    return lines


def pretty_expression(expression, indent="      ", width=88):
    """Format an alpha expression the way the book writes them: one statement per line.

    The platform accepts newlines (every stored expression in the book has them, with
    hand-aligned continuations), but everything written here - spec files, one-off
    commands - ends up as a single line, which makes a six-leg composite unreadable and
    unreviewable. This is idempotent: formatting a formatted expression changes nothing.
    """
    # `#` runs to end of line: flattening the whole text would swallow the newline after a
    # comment and comment out the statement that followed it. Keep leading comments
    # such as `# day1` separate from the first assignment to preserve the AST.
    raw_lines = (expression or "").replace("\r\n", "\n").split("\n")
    comments = [line.strip() for line in raw_lines if line.strip().startswith("#")]
    code_lines = [line for line in raw_lines if not line.strip().startswith("#")]
    # Flatten the code so re-running on already formatted text is a no-op: the wrap is
    # recomputed from a single line, never from the previous layout.
    flat = " ".join(" ".join(code_lines).split())
    statements = _split_statements(flat)
    lines = []
    for position, statement in enumerate(statements):
        # `;` terminates every statement except the last one, which is the output. Dropping
        # them would silently turn assignments into one long bare expression.
        terminator = ";" if position < len(statements) - 1 else ""
        wrapped = _wrap_chain(statement, indent=indent, width=width)
        wrapped[-1] = wrapped[-1] + terminator
        lines.extend(wrapped)
    return "\n".join(comments + lines)


def format_fastexpr(expression, *, strict=False):
    """Return safe formatted source and an optional reason for preserving it.

    Platform-bound calls keep source as written when the local grammar cannot
    verify a change. Explicit formatting validates even when it is a no-op.
    """
    formatted = pretty_expression(expression)
    if formatted == expression and not strict:
        return expression, None
    try:
        original = fastexpr_ast.parse(expression)
        if original.signal is None:
            raise fastexpr_ast.ParseError("FASTEXPR has no final expression", expression, len(expression))
    except (fastexpr_ast.ParseError, RecursionError):
        if strict:
            raise
        return expression, "unsupported_fastexpr"
    if formatted == expression:
        return expression, None
    if (any(marker in expression for marker in ("#", "//", "/*"))
            and fastexpr_ast._strip_comments(expression) != expression):
        return expression, "formatting_would_change_comments"
    try:
        if fastexpr_ast.parse(formatted) == original:
            return formatted, None
    except (fastexpr_ast.ParseError, RecursionError):
        pass
    return expression, "formatting_would_change_expression"


def lint_expression(expression, operator_index=None, denylist=None,
                    known_fields=None, strict_fields=False, field_types=None,
                    market_fields=None, field_units=None, crowded_fields=None,
                    catalog=None, program=None, operator_rules=None):
    """Lint one expression. Returns ``{ok, errors, warnings, ...}``.

    ``operator_index`` comes from :func:`build_operator_index`; when omitted the
    operator-name check is skipped (offline use). ``known_fields`` enables the
    unknown-identifier check.
    ``field_types`` maps field id to catalog type and enables the VECTOR check.
    ``market_fields`` is the set of fields whose category carries market data, and
    enables the turnover-floor check. ``field_units`` maps field id to a unit measured by
    the simulator, and enables the dimensional check.
    ``catalog`` is an optional :class:`LintCatalog` prepared once per batch.
    ``program`` is an optional pre-parsed :class:`fastexpr_ast.Program` (or
    :data:`PARSE_FAILED`) to avoid re-parsing the expression.
    ``operator_rules`` is an optional preloaded operator semantics rule mapping
    or :class:`operator_semantics.IndexedOperatorRules`.
    """
    vector_fields = None
    if catalog is not None:
        if operator_index is None:
            operator_index = catalog.operator_index
        if denylist is None:
            denylist = catalog.denylist
        if known_fields is None:
            known_fields = catalog.known_fields
        if field_types is None:
            field_types = catalog.field_types
            vector_fields = catalog.vector_fields
        if market_fields is None:
            market_fields = catalog.market_fields
        if field_units is None:
            field_units = catalog.field_units
        if crowded_fields is None:
            crowded_fields = catalog.crowded_fields
        if operator_rules is None:
            operator_rules = catalog.operator_rules

    expression = strip_comments(expression)
    errors = []
    warnings = []
    expression = expression or ""

    if not expression.strip():
        errors.append({"code": "empty", "message": "expression is blank"})
        return {
            "ok": False,
            "operator_count": 0,
            "operators": [],
            "errors": errors,
            "warnings": warnings,
        }

    masked, unterminated = _mask_strings(expression)
    assignment_targets = _assignment_targets(masked)
    locals_ = set(assignment_targets)
    identifiers = None

    warnings.extend(group_product_findings(expression, stripped=True))
    warnings.extend(uncentered_neg_rank_findings(expression, stripped=True, masked=masked))
    if crowded_fields:
        identifiers = extract_identifiers(expression, masked=masked)
        c_errs, c_warns = crowded_backbone_findings(
            expression, crowded_fields, stripped=True, masked=masked,
            assigned=locals_, identifiers=identifiers,
        )
        errors.extend(c_errs)
        warnings.extend(c_warns)
    if unterminated:
        errors.append({"code": "unbalanced_string",
                       "message": "a quoted string literal is never closed"})

    # Assignment targets that the simulator reserves for itself. Learned from
    # a live rejection: ``eps=ts_backfill(...)`` fails with "Variable eps is
    # reserved and cannot be assigned". Nothing in the catalog says so, so the
    # list has to be carried here.
    for name in assignment_targets:
        if name.lower() in _RESERVED_IDENTIFIERS:
            errors.append({
                "code": "reserved_identifier",
                "identifier": name,
                "message": "%r is reserved by the simulator; rename the variable"
                           % name,
            })

    depth = 0
    for char in masked:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                break
    if depth != 0:
        errors.append({"code": "unbalanced_parens",
                       "message": "parentheses do not balance (net %+d)" % depth})

    calls = extract_calls(expression, masked=masked)
    used = []
    unverified = []
    for call in calls:
        name = call["name"]
        meta = operator_index.get(name) if operator_index is not None else None
        used.append(name)
        entry = {"name": name, "arg_count": call["arg_count"],
                 "offset": call["offset"]}
        record = None
        if denylist and name in denylist:
            record, scope = scoped_denylist_record(denylist[name] or {},
                                                   expression, field_types)
            if scope == "type_unknown":
                unverified.append(name)
        if record is not None:
            reason = record.get("message") or record.get("reason") or \
                "previously rejected"
            severity = record.get("severity", "block")
            item = {
                "code": "operator_rejected",
                "operator": name,
                "offset": call["offset"],
                "message": "operator %r was rejected by the simulator before: %s"
                           % (name, reason),
            }
            if severity == "block":
                errors.append(item)
                entry["status"] = "denylisted"
            else:
                warnings.append(item)
                entry["status"] = "denylisted_soft"
        elif operator_index is not None:
            if meta is None:
                errors.append({
                    "code": "unknown_operator",
                    "operator": name,
                    "offset": call["offset"],
                    "message": "operator %r is not in the BRAIN operator list"
                               % name,
                })
                entry["status"] = "unknown"
            else:
                entry["status"] = "known"
                entry["category"] = meta.get("category")
                minimum = meta.get("min_arity")
                maximum = meta.get("max_arity")
                count = call["arg_count"]
                # The documented signature includes optional parameters, so a
                # call using keyword arguments (e.g. bucket(x, range=...)) has
                # fewer positional arguments than the parameter count without
                # being wrong. Only enforce the lower bound when no keywords
                # are present.
                if (
                    minimum is not None
                    and count < minimum
                    and not call.get("kwarg_count")
                ):
                    warnings.append({
                        "code": "arity_suspicious",
                        "operator": name,
                        "message": "%s expects at least %d argument(s) per "
                                   "`%s`, got %d"
                                   % (name, minimum, meta.get("signature"), count),
                    })
                if maximum is not None and count > maximum:
                    warnings.append({
                        "code": "arity_suspicious",
                        "operator": name,
                        "message": "%s expects at most %d argument(s) per `%s`, "
                                   "got %d"
                                   % (name, maximum, meta.get("signature"), count),
                    })
        else:
            entry["status"] = "unchecked"
        finding = _named_parameter_finding(call, meta)
        if finding:
            destination = errors if finding["code"] == "named_parameter_required" else warnings
            destination.append(finding)
        # Nested calls are visited by the same scan, so no recursion needed.

    # Parse once per expression and share the AST and referenced field set across
    # known-field checking, type inference, and turnover-floor checks.
    if program is PARSE_FAILED:
        parsed_program = None
    elif program is not None:
        parsed_program = program
    else:
        try:
            parsed_program = fastexpr_ast.parse(expression)
        except Exception:  # noqa: BLE001 - unparseable input keeps the fallback path
            parsed_program = None

    tree_fields = None
    if parsed_program is not None and (known_fields is not None or market_fields is not None):
        tree_fields = set(fastexpr_ast.field_names(parsed_program))

    if known_fields is not None:
        known = (
            known_fields if isinstance(known_fields, (set, frozenset))
            else set(known_fields)
        )
        # Variables assigned inside the expression are not datafields. Without
        # this, any multi-line expression that names its intermediate results --
        # which is the readable way to write a composite -- reports every local
        # name as an unknown field.
        if identifiers is None:
            identifiers = extract_identifiers(expression, masked=masked)
        seen = set()
        for identifier in identifiers:
            name = identifier["name"]
            if name in seen or fastexpr_ast.is_named_literal(name) or name in locals_:
                continue
            if tree_fields is not None and name not in tree_fields:
                continue
            seen.add(name)
            if name in known:
                continue
            # A short bare name with no underscore used to be skipped outright as
            # "probably a keyword we do not model". That is exactly how a one-letter
            # local slipped through: ``p`` appeared in the body, was never assigned,
            # and the simulator rejected three expressions before anyone noticed.
            #
            # Operators are excluded because a keyword we do not model is far more
            # likely to be a keyword; everything else short is checked for definedness.
            if "_" not in name and len(name) < 6:
                if operator_index and name in operator_index:
                    continue
                errors.append({
                    "code": "undefined_variable",
                    "identifier": name,
                    "offset": identifier["offset"],
                    "message": "%r is used but never assigned; the simulator rejects the "
                               "whole expression for that alone" % name,
                })
                continue
            item = {
                "code": "unknown_identifier",
                "identifier": name,
                "offset": identifier["offset"],
                "message": "%r is not a known datafield in this config" % name,
            }
            if strict_fields:
                errors.append(item)
            else:
                warnings.append(item)

    # The simulator's limit is on operator instances, not distinct operators, so a
    # composite that reuses a handful of functions many times can pass every other
    # check and still be rejected ("Expression with 78 operators exceeds limit of
    # 64"). Catching it here costs nothing; catching it at the simulator costs a
    # round of quota.
    operator_estimate = estimate_operator_count(expression)
    for finding in operator_budget_findings(expression, estimated=operator_estimate):
        if finding["severity"] == "error":
            errors.append(finding)
        else:
            warnings.append(finding)

    for finding in trailing_token_findings(expression):
        errors.append(finding)

    # Types first: the signature table derives which operators accept which field type,
    # including the VECTOR rule that used to be a hand-built denylist. The denylist is
    # kept only for operators the signature table does not cover, so the same problem is
    # never reported twice.
    if parsed_program is not None:
        for finding in expression_types.type_findings(expression, field_types,
                                                      strict=strict_fields,
                                                      program=parsed_program):
            if finding["severity"] == "error":
                errors.append(finding)
            else:
                warnings.append(finding)

    for finding in expression_units.infix_findings(expression, field_units):
        errors.append(finding)
    for finding in expression_units.unit_findings(expression, field_units):
        errors.append(finding)

    for finding in unused_variable_findings(expression):
        errors.append(finding)

    # Invariants the catalog does not publish: cross-argument constraints and
    # non-Matrix signal types. Kept in a curated data file so the operator and
    # field *catalogs* stay fetched-and-cached while this small, stable rule set
    # stays editable and attributable.
    rules = (
        operator_semantics.index_rules(operator_semantics.load_rules())
        if operator_rules is None
        else operator_rules
    )
    for finding in operator_semantics.rule_findings(expression, operator_index, rules=rules):
        errors.append(finding)
    for finding in operator_semantics.return_type_findings(expression, operator_index, rules=rules):
        errors.append(finding)

    if market_fields is not None and parsed_program is not None:
        for finding in turnover_findings(expression, market_fields,
                                         program=parsed_program,
                                         referenced_fields=tree_fields):
            warnings.append(finding)

    unsigned = [item for item in vector_findings(expression, field_types,
                                                 strict=strict_fields,
                                                 vector_fields=vector_fields)
                if item.get("operator") not in expression_types.SIGNATURES]
    for finding in unsigned:
        if finding["severity"] == "error":
            errors.append(finding)
        else:
            warnings.append(finding)

    return {
        "ok": not errors,
        "operator_count": len(used),
        "operator_estimate": operator_estimate,
        "operators": used,
        "calls": [call for call in calls],
        "details": None,
        "errors": errors,
        "warnings": warnings,
        "denylist_unverified": sorted(set(unverified)),
    }


def lint_all(pairs, operator_index=None, denylist=None, known_fields=None,
             strict_fields=False, field_types=None,
             market_fields=None, field_units=None, crowded_fields=None,
             catalog=None, programs=None, operator_rules=None):
    """Lint a batch of ``(expression, decay)`` pairs.

    Returns ``{ok, results, errors, warnings}`` where ``errors`` and
    ``warnings`` are flattened with the offending expression attached, which is
    the shape a CLI wants to report. Per-expression reports stay in ``results``.
    """
    if catalog is None:
        prepared = prepare_catalog(
            operator_index=operator_index,
            denylist=denylist,
            known_fields=known_fields,
            field_types=field_types,
            market_fields=market_fields,
            field_units=field_units,
            crowded_fields=crowded_fields,
            operator_rules=operator_rules,
        )
    elif catalog.operator_rules is None or any(
        arg is not None
        for arg in (operator_index, denylist, known_fields, field_types,
                    market_fields, field_units, crowded_fields, operator_rules)
    ):
        prepared = prepare_catalog(
            operator_index=catalog.operator_index if operator_index is None else operator_index,
            denylist=catalog.denylist if denylist is None else denylist,
            known_fields=catalog.known_fields if known_fields is None else known_fields,
            field_types=catalog.field_types if field_types is None else field_types,
            market_fields=catalog.market_fields if market_fields is None else market_fields,
            field_units=catalog.field_units if field_units is None else field_units,
            crowded_fields=catalog.crowded_fields if crowded_fields is None else crowded_fields,
            operator_rules=catalog.operator_rules if operator_rules is None else operator_rules,
        )
    else:
        prepared = catalog

    results = []
    errors = []
    warnings = []
    for index, pair in enumerate(pairs or []):
        expression = pair[0] if isinstance(pair, (tuple, list)) else pair
        if isinstance(programs, dict):
            program = programs.get(expression)
        elif programs is not None and index < len(programs):
            program = programs[index]
        else:
            program = None
        report = lint_expression(
            expression,
            strict_fields=strict_fields,
            catalog=prepared,
            program=program,
        )
        report["expression"] = expression
        results.append(report)
        for item in report["errors"]:
            errors.append(dict(item, expression=expression))
        for item in report["warnings"]:
            warnings.append(dict(item, expression=expression))
    return {
        "ok": not errors,
        "expressions": len(results),
        "results": results,
        "errors": errors,
        "warnings": warnings,
    }
