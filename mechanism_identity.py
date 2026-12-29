"""Structural identity shared by the ledger projection and research commands."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import re

import fastexpr_ast
import machine_lib as ml

#: Which information the expression reads, in the order that decides ties: the first rule
#: that matches wins, so the list runs from most specific to most generic.
#:
#: Token needles are matched only against identifiers that are **not** followed by
#: `(`, so a field fragment cannot accidentally classify an operator such as
#: `ts_std_dev`. Text needles match the raw expression and are used for shapes
#: (`open / ts_delay(close`), not for names.
BLOCK_RULES = (
    ("derivative_pricing", ("implied_volatility", "option", "straddle", "pcr_"), ()),
    ("analyst_dispersion", ("eps_high", "eps_low", "sales_high", "sales_low", "dts_spe"),
     ()),
    ("analyst_yield", ("eps_mean", "median_eps", "afv4_eps", "bvps", "cfps", "estimate"),
     ()),
    ("analyst_coverage", ("_number", "count"), ()),
    ("turnover_structure", ("sharesout", "volume"), ()),
    ("volatility_structure", ("historical_volatility",),
     ("ts_corr(abs(returns)", "ts_std_dev(ts_sum(returns", "ts_std_dev(returns",
      "ts_std_dev(if_else(returns")),
    ("price_path", ("ts_arg_max", "ts_arg_min", "close", "returns"),
     ("open / ts_delay(close", "close / open", "high / low")),
    ("debt_structure", ("debt_st", "debt_lt", "liabilities"), ()),
    ("value_quality", ("equity", "cap", "atq", "assets", "revenue", "cogs", "saleq",
                       "ebitda", "sales_growth"), ()),
    ("news_sentiment", ("news_", "scl12_", "sent"), ()),
)

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _field_tokens(text):
    """Identifiers that are used as data, not as operators: a field is never `name(`."""
    tokens = []
    for match in _TOKEN.finditer(text):
        rest = text[match.end():].lstrip()
        if rest.startswith("("):
            continue
        tokens.append(match.group(0))
    return tokens


def block_of(expression, language=None):
    """The information block an expression reads (``other`` when nothing matches)."""
    if ml.is_python_language(language):
        return "other"
    text = " ".join((expression or "").split())
    if not text:
        return "other"
    tokens = _field_tokens(text)
    for name, needles, text_needles in BLOCK_RULES:
        if any(needle in token for token in tokens for needle in needles):
            return name
        if any(needle in text for needle in text_needles):
            return name
    return "other"


def skeleton_of(expression, language=None):
    """AST skeleton with fields and literals blanked, or ``None`` when unparseable."""
    if ml.is_python_language(language):
        return None
    text = " ".join((expression or "").split())
    if not text:
        return None
    try:
        return fastexpr_ast.skeleton(fastexpr_ast.parse(text))
    except Exception:  # noqa: BLE001 - an unparseable row must not break the census
        return None


def skeleton_hash(expression, language=None):
    """Canonical ``skel1:<16-hex>`` digest of the AST skeleton, or ``None`` when unparseable."""
    skel = skeleton_of(expression, language)
    if not skel:
        return None
    return f"skel1:{hashlib.sha256(skel.encode('utf-8')).hexdigest()[:16]}"


def mechanism_key(expression, language=None):
    """``(block, skeleton)``: the unit the campaign counts as one bet."""
    skeleton = skeleton_of(expression, language)
    if skeleton is None:
        return None
    return (block_of(expression), skeleton[:200])


#: Expressions that read a *change* rather than a level. This is a textual test on
#: purpose: the point is which arms the campaign actually wrote, not a semantic parse.
CHANGE_MARKERS = ("ts_delta(", "ts_av_diff(", "ts_step(")


def expression_form(expression):
    """Classify a non-empty expression as ``'change'`` or ``'level'``, or ``None`` when empty."""
    if not isinstance(expression, str) or not expression:
        return None
    return "change" if any(marker in expression for marker in CHANGE_MARKERS) else "level"


# Keep the study's lexical identity. It is distinct from the mechanism and
# exact-request identities used elsewhere by the CLI.
_NON_FIELDS = set("""rank group_rank group_zscore group_neutralize group_scale group_backfill
ts_mean ts_delta ts_rank ts_zscore ts_backfill ts_corr ts_covariance ts_sum ts_std_dev
ts_decay_linear ts_arg_max ts_arg_min ts_max ts_min ts_delay delay delta sign abs sqrt log
exp min max vec_avg vec_sum vec_max vec_min vec_ir vec_stddev if_else bucket densify
trade_when ts_product ts_scale ts_returns ts_av_diff ts_step ts_count_nans ts_quantile
ts_regression ts_median ts_mode ts_skewness ts_kurtosis ts_entropy ts_min_max_cps
ts_min_max_diff ts_moment normalize winsorize zscore scale rank_by_side quantile hump
subtract divide multiply add power signed_power inverse arc_tan arc_sin arc_cos tanh
sigmoid softmax kth_element lower_tail_mean fraction positive_fraction mean std var corr
covariance last first group_mean pasteurize is_nan nan_mask
industry subindustry sector market country currency exchange
nan true false and or not if else in is None inf""".split())
_NUMBER = re.compile(r"(?<![A-Za-z_0-9])\d+(?:\.\d+)?")
_PY_DATA = re.compile(r"data=\[([^\]]*)\]")
_QUOTED_FIELD = re.compile(r"['\"]([A-Za-z0-9_]+)['\"]")

@lru_cache(maxsize=8192)
def prior_shape(expression):
    """Return the validated historical prior skeleton, field families and field count."""
    if "from brain.alphas" in expression:
        declaration = _PY_DATA.search(expression)
        fields = {f.lower() for f in _QUOTED_FIELD.findall(declaration[1])} if declaration else set()
    else:
        fields = {f.lower() for f in _TOKEN.findall(expression)} - _NON_FIELDS
    # Preserve the original first-field ordering for the comparison replay.
    families = tuple(dict.fromkeys(field.split("_", 1)[0] for field in sorted(fields))) or ("?",)
    shape = _TOKEN.sub(lambda m: "F" if m[0] in fields else m[0], expression)
    skeleton = "".join(_NUMBER.sub("N", shape).split())
    return skeleton, families, len(fields)
