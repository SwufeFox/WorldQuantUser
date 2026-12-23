"""Mechanism identity: what the book and the ledger actually bet on.

The campaign counts candidates by *independent economic mechanism*, not by expression
count. Two things were missing to make that countable offline:

* a mechanism key. Family labels can be too coarse, and PnL correlation needs a
  simulation. The key used here is
  ``(economic block, AST skeleton)``: the block says what information is being read, the
  skeleton says how. Fields and literals are blanked, so a window change or a field swap
  stays inside the same mechanism - which is exactly the rule "100 parameter variants
  count as one".
* a convergence signal. Structurally novel arms need not contribute independent
  returns. The monitor keys on outcomes, and this module reports both structural
  novelty and measured contributions so the gap stays visible.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import PurePosixPath

import alpha_registry
import ledger_analytics
import machine_lib as ml
from mechanism_identity import BLOCK_RULES, block_of, mechanism_key, skeleton_of


def summarise(entries, marginals=None):
    """Group entries by mechanism and report size, families and outcomes.

    ``marginals`` maps alpha id to its marginal contribution to the book; when given, the
    median per mechanism is reported. Without it the table still answers "how many
    mechanisms do we have", which is the number the registry exists to make visible.
    """
    groups = defaultdict(lambda: {"members": [], "families": set(), "fitness": []})
    skipped = []
    for entry in entries:
        key = mechanism_key(entry.get("expression"), alpha_registry.entry_language(entry))
        alpha_id = entry.get("alpha_id") or entry.get("key")
        if key is None:
            skipped.append(alpha_id)
            continue
        bucket = groups[key]
        bucket["members"].append(alpha_id)
        bucket["families"].add(entry.get("family") or "-")
        fitness = (entry.get("metrics") or {}).get("fitness")
        if isinstance(fitness, (int, float)):
            bucket["fitness"].append(fitness)

    grouped = [
        (block, skeleton, bucket["members"], bucket["families"], bucket["fitness"])
        for (block, skeleton), bucket in groups.items()
    ]
    return ledger_analytics.aggregate_mechanisms(grouped, skipped=skipped, marginals=marginals)


def convergence(entries, marginals=None, recent_batches=8):
    """Per-batch outcome signals, for deciding whether to widen the search.

    A batch is the ledger's ``idea`` label, ordered by first record. For each batch:
    how many arms, how many distinct mechanisms, how many mechanisms the book did not
    already hold, and how many members turned out additive (marginal >= threshold).
    Structural novelty alone does not establish that a batch produced additive arms.
    Report the outcome counts alongside it when deciding whether to widen the search.
    """
    records = (
        (
            entry.get("idea"),
            entry.get("status"),
            mechanism_key(entry.get("expression"), alpha_registry.entry_language(entry)),
            ((entry.get("out_of_sample") or {}).get("train") or {}).get("sharpe"),
            entry.get("recorded_at"),
            entry.get("alpha_id") or entry.get("key"),
        )
        for entry in entries
    )
    return ledger_analytics.aggregate_convergence(
        records,
        marginals=marginals,
        recent_batches=recent_batches,
    )


#: A card is the only shape external knowledge is allowed to enter the research in. The
#: required fields are the ones that make it checkable: without a falsification condition
#: it is a story, without a closest family it is not new, without a source it cannot be
#: verified. Everything else is optional.
CARD_REQUIRED = (
    ("mechanism_id",),
    ("source", "title"),
    ("hypothesis", "economic_mechanism"),
    ("hypothesis", "falsification"),
    ("novelty", "closest_existing_family"),
)
CARD_STATUSES = ("UNTESTED", "TESTING", "TESTED", "REFUTED", "BLOCKED")


def _dig(card, path):
    node = card
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def validate_card(card, known_fields=None):
    """Return ``(ok, problems)`` for one mechanism card.

    The rule that earns its keep is the field check: a card may *describe* a field that
    does not exist, but it may not claim it in ``verified_brain_fields``. Filling that
    list from memory is how a plausible-sounding mechanism turns into a wasted batch.
    """
    problems = []
    if not isinstance(card, dict):
        return False, ["card is not an object"]
    for path in CARD_REQUIRED:
        value = _dig(card, path)
        if value in (None, "", []):
            problems.append("missing %s" % ".".join(path))
    status = str(card.get("status") or "").upper()
    if status and status not in CARD_STATUSES:
        problems.append("status %r not in %s" % (card.get("status"), ", ".join(CARD_STATUSES)))
    implementation = card.get("implementation") or {}
    verified = implementation.get("verified_brain_fields") or []
    if not isinstance(verified, list):
        problems.append("implementation.verified_brain_fields must be a list")
    elif known_fields is not None:
        unknown = [field for field in verified if field not in known_fields]
        if unknown:
            problems.append("unverified field(s) in verified_brain_fields: %s"
                            % ", ".join(unknown[:5]))
    return not problems, problems


def load_cards(path):
    """Read the card store (JSON lines); a malformed line is skipped, not fatal."""
    from pathlib import Path
    import json

    path = Path(path)
    if not path.exists():
        return []
    cards = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            cards.append(json.loads(line))
        except ValueError:
            continue
    latest = {}
    for card in cards:
        key = card.get("mechanism_id")
        if key:
            latest[key] = card
    return list(latest.values())
