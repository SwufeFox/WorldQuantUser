"""Subparser registration groups for alpha, ledger, shelf, account, SuperAlpha, wave, and GM commands."""

from __future__ import annotations

import argparse

import alpha_registry
import machine_lib as ml

from .parser import (
    JsonArgumentParser,
    _add_cost_args,
    _add_max_wait_arg,
    _add_session_args,
    _non_negative_integer,
    _positive_count,
    _ra_worker_count,
)
from .stats import MIN_PORTFOLIO_OVERLAP


def add_alpha_commands(sub):
    """Register `alpha` subcommands on the root subparser."""
    alpha = sub.add_parser("alpha", help="Inspect and manage the account's alphas.")
    alpha_sub = alpha.add_subparsers(dest="subcommand", metavar="<action>",
                                     parser_class=JsonArgumentParser)

    a_get = alpha_sub.add_parser("get", help="Fetch one alpha's metrics and checks.")
    a_get.add_argument("alpha_id")
    a_get.add_argument("--performance", nargs="?", const="summary", choices=["summary", "full"],
                       help="Also read platform merged before/after performance; full includes all native series.")
    a_get.add_argument("--recordsets", nargs="*", metavar="NAME",
                       help="Discover native diagnostic recordsets and optionally read names such as yearly-stats.")
    a_get.add_argument("--correlations", nargs="*", choices=["self", "prod", "power-pool"],
                       default=None, metavar="KIND",
                       help="Also fetch correlation views (self, prod, power-pool; all three if passed without values).")
    a_get_scope = a_get.add_mutually_exclusive_group()
    a_get_scope.add_argument("--team", dest="team_id", help="Team scope for --performance; default is the current user.")
    a_get_scope.add_argument("--competition", dest="competition_id", help="Competition scope for --performance.")
    _add_max_wait_arg(
        a_get,
        default=180.0,
        help_text="Wait budget for each requested evidence view (performance or recordsets).",
    )
    _add_session_args(a_get)

    a_get.bind_handler("alphas.cmd_alpha_get")

    a_desc = alpha_sub.add_parser(
        "describe", help="Set an alpha's name, category, tags, colour or description.",
        description="Writes writable metadata and verifies it stuck. The change is also "
                    "appended to metadata-log.jsonl in the research directory, so a later "
                    "reader can tell who changed what and when.")
    a_desc.add_argument("alpha_id")
    a_desc.add_argument("--name")
    a_desc.add_argument("--category", choices=["ANALYST", "FUNDAMENTAL", "PRICE_VOLUME",
                                               "SENTIMENT", "VOLUME"])
    a_desc.add_argument("--tags", nargs="+",
                        help="Comma- or space-separated tags; replaces the stored list.")
    a_desc.add_argument("--description",
                        help="Official description: Idea: / Rationale for data used: / "
                             "Rationale for operators used:, each with '- ' bullets.")
    a_desc.add_argument("--selection-description",
                        help="SuperAlpha selection.description (>=100 chars required for submission).")
    a_desc.add_argument("--combo-description",
                        help="SuperAlpha combo.description (>=100 chars required for submission).")
    a_desc.add_argument("--color", choices=["RED", "YELLOW", "GREEN", "BLUE", "PURPLE", "NONE"])
    a_desc.add_argument("--osmosis-points",
                        help="Osmosis points allocation: positive integer (e.g. 10000) or NONE/NULL to clear.")
    a_desc_visibility = a_desc.add_mutually_exclusive_group()
    a_desc_visibility.add_argument("--hide", action="store_true")
    a_desc_visibility.add_argument("--unhide", action="store_true")
    _add_session_args(a_desc)
    a_desc.bind_handler("alphas.cmd_alpha_describe")

    a_near = alpha_sub.add_parser(
        "near", help="Book alphas closest in structure to an expression (offline).",
        description="Duplicate detection arrives too late by PnL (needs the simulation) "
                    "or by eye (unreliable at 55 alphas). This compares AST skeletons and "
                    "field sets instead: an identical skeleton means 'same construction, "
                    "different grid point'.")
    a_near.add_argument("target", nargs="?", metavar="ID_OR_EXPR",
                        help="Stored alpha id or inline FASTEXPR expression (shorthand for --alpha-id / --expression).")
    a_near.add_argument("--alpha-id", default=None, dest="alpha_id")
    a_near.add_argument("--expression", default=None)
    a_near.add_argument("--status", default=None, help="Filter candidates by status, e.g. ACTIVE.")
    a_near.add_argument("--limit", type=int, default=8)
    a_near.add_argument("--registry", default=None)
    a_near.bind_handler("alphas.cmd_alpha_near")

    a_chk = alpha_sub.add_parser(
        "check",
        help="Compute live checks for one or more alphas, preserving pending/error evidence.")
    a_chk.add_argument("alpha_ids", nargs="+", metavar="ALPHA_ID")
    a_chk.add_argument("--workers", type=int, choices=[1, 2, 3], default=1,
                       help="Concurrent alpha checks; each worker uses isolated authenticated session state.")
    _add_max_wait_arg(
        a_chk,
        default=180.0,
        help_text="Seconds to wait for each alpha's async check job (default 180).",
    )
    _add_session_args(a_chk)

    a_chk.bind_handler("alphas.cmd_alpha_check")

    a_submit = alpha_sub.add_parser("submit", help="Check or submit one alpha by ID, with or without a run.")
    a_submit.add_argument("alpha_id")
    a_submit.add_argument("--yes", action="store_true", help="Authorize submission after live checks pass.")
    a_submit.add_argument("--force", action="store_true",
                          help="Override blocking checks; unverified production correlation requires separate confirmation.")
    a_submit.add_argument("--confirm-unverified-prod", action="store_true",
                          help="With --yes --force, explicitly acknowledge that production correlation is unverified.")
    _add_max_wait_arg(
        a_submit,
        default=180.0,
        help_text="Wait budget for live platform checks and submission status reads.",
    )
    a_submit.add_argument("--selection", default=None, help="Optional frozen training-selection evidence.")
    a_submit.add_argument("--seeds", default=None, help="Optionally verify matching metadata from this seed file.")
    _add_session_args(a_submit)
    a_submit.bind_handler("alphas.cmd_alpha_submit")

    a_sc = alpha_sub.add_parser(
        "self-corr",
        help="The platform's own self-correlation, with the counterpart named.",
        description="A bare maximum says a submission will be refused; naming the "
                    "counterpart says whether the substitute route - Sharpe above the "
                    "margin of every correlated alpha - is arithmetically available.")
    a_sc.add_argument("alpha_id")
    a_sc.add_argument("--limit", type=float, default=0.7)
    a_sc.add_argument("--sharpe-margin", type=float, default=1.10)
    _add_max_wait_arg(
        a_sc,
        default=30.0,
        help_text="Wait budget for platform self-correlation (default 30).",
    )

    _add_session_args(a_sc)
    a_sc.bind_handler("alphas.cmd_alpha_self_corr")

    a_pc = alpha_sub.add_parser(
        "prod-corr",
        help="Production correlation histogram/detail via GET /alphas/{id}/correlations/prod.",
        description="Fetches the platform's production correlation distribution (when permitted by "
                    "account tier) and optionally writes a production correlation archive JSON.")
    a_pc.add_argument("alpha_id")
    a_pc.add_argument("--limit", type=float, default=0.7,
                      help="Formal production correlation ceiling (default 0.7).")
    a_pc.add_argument("--save-archive", default=None, metavar="PATH",
                      help="Save the production correlation distribution archive JSON.")
    _add_max_wait_arg(
        a_pc,
        default=60.0,
        help_text="Wait budget for the production correlation endpoint (default 60).",
    )
    _add_session_args(a_pc)
    a_pc.bind_handler("alphas.cmd_alpha_prod_corr")

    a_pp = alpha_sub.add_parser(
        "pp-corr",
        help="Power Pool correlation detail via GET /alphas/{id}/correlations/power-pool.",
        description="Fetches Power Pool correlation records/histogram and checks the strict < 0.5 ceiling.")
    a_pp.add_argument("alpha_id")
    a_pp.add_argument("--limit", type=float, default=0.5,
                      help="Power Pool correlation ceiling (< limit required, default 0.5).")
    _add_max_wait_arg(
        a_pp,
        default=60.0,
        help_text="Wait budget for the Power Pool correlation endpoint (default 60).",
    )
    _add_session_args(a_pp)
    a_pp.bind_handler("alphas.cmd_alpha_pp_corr")

    a_ready = alpha_sub.add_parser(
        "readiness",
        help="One-shot submission readiness check, Power Pool budget and catalog-backed description builder.",
        description="Runs live platform checks, resolves field/operator catalog metadata, evaluates "
                    "Regular or Power Pool gates, and optionally composes and applies a verified "
                    "official Power Pool description with Idea:, Rationale for data used: and "
                    "Rationale for operators used: sections.")
    a_ready.add_argument("alpha_id")
    a_ready.add_argument("--track", choices=["REGULAR", "POWER_POOL"], type=str.upper, default=None,
                         help="Target track (auto-detected from live checks when omitted).")
    a_ready.add_argument("--idea", default=None,
                         help="Economic hypothesis used to compose the verified official description.")
    a_ready.add_argument("--rationale", "--data-rationale", dest="rationale", default=None,
                         help="Optional custom data-rationale bullet when composing with --idea.")
    a_ready.add_argument("--operator-rationale", default=None,
                         help="Optional custom operator-rationale bullet when composing with --idea.")
    a_ready.add_argument("--apply-description", action="store_true",
                         help="Write the composed description to the alpha before running live checks.")
    a_ready.add_argument("--seeds", default=None,
                         help="Seed store path for duplicate-description check (default: seeds.jsonl).")
    _add_max_wait_arg(
        a_ready,
        default=180.0,
        help_text="Wait budget for live platform checks (default 180).",
    )
    _add_session_args(a_ready)
    a_ready.bind_handler("alpha_readiness.cmd_alpha_readiness")

    a_expl = alpha_sub.add_parser(
        "explain",
        help="Explain one alpha: what each leg computes, and what the evidence says.")
    a_expl.add_argument("alpha_id")
    a_expl.add_argument("--no-corr", action="store_true",
                        help="skip the local correlation against the book (reads "
                             "<research>/pnl, which is a few hundred small files)")
    _add_session_args(a_expl)

    a_expl.bind_handler("alphas.cmd_alpha_explain")

    a_list = alpha_sub.add_parser("list", help="List the account's alphas.")
    a_list.add_argument("--limit", type=int, default=20)
    a_list.add_argument("--offset", type=int, default=0)
    a_list.add_argument("--order", default="-is.sharpe",
                        help="API sort syntax, e.g. -is.sharpe or is.fitness.")
    a_list.add_argument("--status", default="UNSUBMITTED",
                        help="UNSUBMITTED, SUBMITTED, or '' for any.")
    a_list.add_argument("--region")
    a_list.add_argument("--universe")
    a_list.add_argument("--delay", type=_non_negative_integer, default=None,
                        help="Filter by settings.delay (e.g. 0 or 1).")
    a_list.add_argument("--instrument-type", type=str.upper, default=None,
                        help="Filter by settings.instrumentType (e.g. EQUITY).")
    a_list.add_argument("--category", choices=list(ml.ALPHA_CATEGORIES), type=str.upper, default=None)
    a_list.add_argument("--color", choices=list(ml.ALPHA_COLORS), type=str.upper, default=None)
    a_list.add_argument("--tag", default=None, help="Filter by tag.")
    a_list.add_argument("--min-sharpe", type=float)
    a_list.add_argument("--min-fitness", type=float)
    a_list.add_argument("--max-turnover", type=float, default=None,
                        help="Upper bound on in-sample turnover (is.turnover<).")
    a_list.add_argument("--since", default=None,
                        help="Minimum creation timestamp/date (dateCreated>=).")
    a_list.add_argument("--search")
    a_list.add_argument("--all", action="store_true",
                        help="Merge visible and hidden alphas, including SUPER; "
                             "offset/limit apply to the combined sorted page.")
    a_list.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                        help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    _add_session_args(a_list)

    a_list.bind_handler("alphas.cmd_alpha_list")

    a_self = alpha_sub.add_parser(
        "self-check",
        help="Reproduce the platform's self-correlation check locally (quota-free).",
        description="Daily Pearson against the book, calibrated against measured platform "
                    "values, with --as-of for reproducing a historical check and recent "
                    "submissions included because the platform's snapshot lags.")
    a_self.add_argument("alpha_id")
    a_self.add_argument("--as-of", default=None,
                        help="Only compare against peers submitted at or before this ISO "
                             "timestamp, which is how a historical platform value is "
                             "reproduced.")
    a_self.add_argument("--include-unsent-hours", type=float, default=24.0,
                        help="Also compare against UNSUBMITTED alphas created in the last "
                             "N hours, which the platform's snapshot misses (default 24; "
                             "0 disables).")
    a_self.add_argument("--threshold", type=float, default=0.7,
                        help="The platform's limit (default 0.7).")
    a_self.add_argument("--platform-bias", type=float, default=0.015,
                        help="Screening adjustment added to absolute daily Pearson "
                             "(default 0.015); does not replace a platform check.")
    a_self.add_argument("--top", type=int, default=3,
                        help="How many counterparts to list (default 3).")
    a_self.add_argument("--min-overlap", type=int, default=200,
                        help="Minimum shared trading days (default 200).")
    a_self.add_argument("--peer-limit", type=int, default=300,
                        help="How many peers to scan per status (default 300).")
    a_self.add_argument("--max-age-hours", type=float, default=168.0,
                        help="Trust a cached PnL series younger than this (default 168).")
    _add_session_args(a_self)
    a_self.bind_handler("alpha_book.cmd_alpha_self_check")

    a_corr = alpha_sub.add_parser(
        "corr",
        help="Daily-PnL correlation between alphas (quota-free).",
        description="Correlation on daily PnL, optionally against the submitted "
                    "book and optionally after removing a shared carrier. The "
                    "platform's SELF_CORRELATION check reports one opaque number "
                    "and never names the counterpart.")
    a_corr.add_argument("alpha_id", nargs="+",
                        help="Two or more alpha ids.")
    a_corr.add_argument("--vs-book", action="store_true",
                        help="Also report each alpha's maximum against ACTIVE alphas.")
    a_corr.add_argument("--control", default=None,
                        help="Regress this alpha's PnL out first, then correlate "
                             "the residuals.")
    a_corr.add_argument("--min-overlap", type=int, default=200,
                        help="Minimum shared trading days (default 200).")
    a_corr.add_argument("--threshold", type=float, default=0.7,
                        help="Flag pairs at or above this absolute value (default 0.7).")
    a_corr.add_argument("--max-age-hours", type=float, default=24.0,
                        help="Reuse cached PnL younger than this (default 24).")

    _add_session_args(a_corr)
    a_corr.bind_handler("alpha_book.cmd_alpha_corr")

    a_book = alpha_sub.add_parser(
        "book",
        help="Read what is actually submitted, with mechanism labels.",
        description="Lists ACTIVE alphas (the real book) joined with the "
                    "ledger, optionally reporting how a candidate would "
                    "correlate with it. `alpha list` hides this by default.")
    a_book.add_argument("--limit", type=int, default=50)
    a_book_mode = a_book.add_mutually_exclusive_group()
    a_book_mode.add_argument("--check", default=None, metavar="ALPHA_ID",
                             help="Also report this candidate's self-correlation against the whole book.")
    a_book_mode.add_argument("--income", action="store_true",
                             help="Count live active submission days and scope size for income prerequisites.")
    a_book.add_argument("--registry", default=None)
    a_book.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                        help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    _add_session_args(a_book)

    a_book.bind_handler("alpha_book.cmd_alpha_book")

    a_audit = alpha_sub.add_parser(
        "audit",
        help="Batch-audit IS metrics, 5/10/20 bps net Sharpe, and expected FAIL gates (no PROD/PP).",
        description="Fetches live alpha metrics and checks in parallel without querying "
                    "PROD or Power Pool correlation endpoints, separating submission "
                    "FAIL gates from informational HT_* checks.")
    a_audit.add_argument("alpha_id", nargs="+", help="One or more alpha ids.")
    a_audit.add_argument("--workers", type=_positive_count, default=4,
                         help="Parallel fetch workers (1..8, default 4).")
    _add_session_args(a_audit)
    a_audit.bind_handler("alpha_preflight.cmd_alpha_audit")

    a_preflight = alpha_sub.add_parser(
        "preflight",
        help="Concurrent pre-submit gate (`alpha get` + `check` + `self-corr` + `1pyr` + `delta_v_book`).",
        description="Runs static alpha read-back, live platform check, and quota-free self-correlation "
                    "concurrently in one session, plus official pyramid status, Power Pool 3-part "
                    "description validation, and Consultant-book marginal value (`delta_v_book`).")
    a_preflight.add_argument("alpha_id", nargs="+", help="One or more candidate alpha IDs.")
    a_preflight.add_argument("--high-turnover", action="store_true", dest="high_turnover",
                             help="Treat HT_* checks as blocking instead of informational.")
    a_preflight.add_argument("--require-cluster", action="store_true", dest="require_cluster",
                             help="Require CLUSTER_TEST PASS (e.g. for GLB PBVkxVD 3x theme targeting).")
    a_preflight.add_argument("--require-1pyr", action="store_true", dest="require_1pyr",
                             help="Fail candidates with broken cross-dataset pyramid (`effective == 0`).")
    a_preflight.add_argument("--require-description", action="store_true", dest="require_description",
                             help="Fail candidates lacking a valid 3-part Power Pool description.")
    _add_max_wait_arg(a_preflight, default=180.0,
                      help_text="Maximum wait seconds for live platform checks (default 180s).")
    _add_session_args(a_preflight)
    a_preflight.bind_handler("alpha_preflight.cmd_alpha_preflight")

    a_impact = alpha_sub.add_parser(
        "book-impact",
        help="Compute marginal Sharpe (dS_vol, dS_raw) and peer correlations vs the ACTIVE book.",
        description="Measures each candidate's marginal vol-weighted and raw-weighted Sharpe "
                    "contribution against the ACTIVE book using cached Parquet daily PnL.")
    a_impact.add_argument("alpha_id", nargs="+", help="One or more candidate alpha ids.")
    a_impact.add_argument("--exclude-challenge", action="store_true",
                          help="Exclude Challenge alphas from the book baseline.")
    a_impact.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                          help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    a_impact.add_argument("--min-book-days", type=_positive_count, default=None,
                          help="Minimum daily PnL points required for book inclusion "
                               "(default 1800 with --exclude-challenge, else 200).")
    a_impact.add_argument("--book-ids", nargs="+", default=None,
                          help="Explicit book alpha ids instead of querying live ACTIVE alphas.")
    a_impact.add_argument("--vs-ids", nargs="+", default=None,
                          help="Reference alpha ids (e.g. vRZ3WpzA) to report explicit pairwise r against.")
    a_impact.add_argument("--joint", action="store_true",
                          help="Also compute joint portfolio Sharpe when adding all valid candidates together.")
    a_impact.add_argument("--min-overlap", type=_positive_count, default=200,
                          help="Minimum shared trading days (default 200).")
    a_impact.add_argument("--max-age-hours", type=float, default=720.0,
                          help="Reuse cached PnL younger than this (default 720).")
    _add_session_args(a_impact)
    a_impact.bind_handler("alpha_book.cmd_alpha_book_impact")

    a_crowd = alpha_sub.add_parser(
        "crowd-proxy",
        help="Offline PROD-crowding proxy using regional PnL PCA + recorded PROD anchors.",
        description="Scores candidates against the local regional Top-K PnL PCA subspace "
                    "and user-observed PROD anchors (prod-anchors.json), and suggests "
                    "orthogonal low-crowding de-crowding partners. Never calls PROD API.")
    a_crowd.add_argument("alpha_id", nargs="*",
                         help="Candidate alpha ids to score (omit to list/record anchors only).")
    a_crowd.add_argument("--region", type=str.upper, default="GLB",
                         help="Target region for the local PnL PCA subspace (default GLB).")
    a_crowd.add_argument("--min-days", type=_positive_count, default=1800,
                         help="Minimum cached daily PnL points per alpha (default 1800).")
    a_crowd.add_argument("--pcs", type=_positive_count, default=10,
                         help="Number of top principal components for R^2 crowding (default 10).")
    a_crowd.add_argument("--record", action="append", default=[], metavar="ID=PROD",
                         help="Record an observed UI PROD correlation anchor, e.g. RR92rlvz=0.8424 (repeatable).")
    a_crowd.add_argument("--note", default=None,
                         help="Optional note stored with --record entries.")
    a_crowd.add_argument("--import-archive", default=None, metavar="PATH",
                         help="Import a JSON archive produced by `alpha prod-corr --save-archive`.")
    a_crowd.add_argument("--fetch-missing", action="store_true",
                         help="Fetch missing candidate/anchor daily PnL from BRAIN (default offline-only).")
    a_crowd.add_argument("--no-partners", action="store_true",
                         help="Skip scanning local low-crowding de-crowding partner suggestions.")
    _add_session_args(a_crowd)
    a_crowd.bind_handler("crowd_proxy.cmd_alpha_crowd_proxy")

    a_res = alpha_sub.add_parser(
        "resurrect",
        help="Mine low-crowding dead/weak/flipped signals and orthogonal pairs from local PnL.",
        description="Turns the 90%+ historical non-submittable alphas in local PnL cache into "
                    "low-crowding upgrade candidates (including sign-flips) and orthogonal pairs.")
    a_res.add_argument("--region", type=str.upper, default="GLB",
                       help="Target region (default GLB).")
    a_res.add_argument("--min-days", type=_positive_count, default=1800,
                       help="Minimum cached daily PnL points (default 1800).")
    a_res.add_argument("--pcs", type=_positive_count, default=10,
                       help="Top PCA components for crowding R^2 (default 10).")
    a_res.add_argument("--min-abs-sharpe", type=float, default=0.7,
                       help="Minimum |Sharpe| to consider (default 0.7).")
    a_res.add_argument("--max-abs-sharpe", type=float, default=1.9,
                       help="Maximum |Sharpe| for the dead/mid pool (default 1.9).")
    a_res.add_argument("--max-r2", type=float, default=0.20,
                       help="Maximum regional PCA R^2 crowding ceiling (default 0.20).")
    a_res.add_argument("--max-clones", type=_non_negative_integer, default=5,
                       help="Maximum local |r|>=0.70 clones allowed (default 5).")
    a_res.add_argument("--pairs", action="store_true",
                       help="Also scan orthogonal/negatively-correlated dead pairs.")
    a_res.add_argument("--min-combo-sharpe", type=float, default=1.90,
                       help="Minimum 50/50 equal-vol combo Sharpe for --pairs (default 1.90).")
    a_res.add_argument("--vs-ids", nargs="+", default=None,
                       help="Optional reference alpha ids to report pairwise r against.")
    a_res.add_argument("--limit", type=_positive_count, default=15,
                       help="Maximum solo candidates / pairs to return (default 15).")
    a_res.bind_handler("crowd_proxy.cmd_alpha_resurrect")


def add_ledger_and_shelf_commands(sub):
    """Register `ledger` and `shelf` subcommands on the root subparser."""
    ledger_parser = sub.add_parser(
        "ledger", help="Record and explore the durable local research ledger.",
        description="List, label and relate recorded research offline. Only record "
                    "contacts BRAIN: it logs in and fetches an alpha's current metrics "
                    "before appending them; it never runs a simulation.")
    ledger_sub = ledger_parser.add_subparsers(dest="subcommand", metavar="<action>",
                                        parser_class=JsonArgumentParser)

    l_probe = ledger_sub.add_parser("probe", help="Inspect tried research shells and cached field coverage.")
    l_probe.add_argument("--scope", help="Evaluator scope, for example HKG/TOP800/d1.")
    target = l_probe.add_mutually_exclusive_group()
    target.add_argument("--field", help="Report scopes and settings where a datafield was tried.")
    target.add_argument("--dataset", help="Use the local catalog inventory for this dataset.")
    l_probe.add_argument("--untried", action="store_true",
                         help="List cached dataset fields with no matching recorded attempt.")
    l_probe.add_argument("--registry", help="Override the workspace's JSONL ledger.")
    l_probe.bind_handler("ledger_probe.cmd_ledger_probe")

    l_rec = ledger_sub.add_parser(
        "record", help="Fetch one alpha from BRAIN and append it to the ledger (online).",
        description="Requires a BRAIN session and an existing alpha id. Fetches "
                    "current metrics without a new simulation. To change "
                    "judgement labels on a stored entry offline, use ledger label.")
    l_rec.add_argument("alpha_id")
    l_rec.add_argument("--idea", default=None, help="e.g. 'Idea 47'.")
    l_rec.add_argument("--mechanism", default=None)
    l_rec.add_argument("--verdict", choices=list(alpha_registry.VERDICTS),
                       default="watch")
    l_rec.add_argument("--note", default=None)
    l_rec.add_argument("--family", default=None, choices=list(alpha_registry.FAMILIES),
                       help="Return-source grouping; declared, never inferred.")
    l_rec.add_argument("--registry", default=None)
    _add_session_args(l_rec)
    l_rec.bind_handler("ledger.cmd_ledger_record")

    l_list = ledger_sub.add_parser(
        "list", help="List or search the durable ledger (offline).",
        description="Without filters, list every current ledger entry. Combine "
                    "filters to check prior field or mechanism research before "
                    "spending a simulation. Reads the latest record per key, "
                    "including submitted book alphas. No login or network.")
    l_list.add_argument("--verdict", action="append", default=[],
                        choices=list(alpha_registry.VERDICTS),
                        help="Keep any of these verdicts; repeatable.")
    l_list.add_argument("--idea", default=None,
                        help="Case-insensitive substring of the idea label.")
    l_list.add_argument("--min-sharpe", type=float, default=None)
    l_list.add_argument("--min-fitness", type=float, default=None)
    l_list.add_argument("--family", default=None,
                        choices=list(alpha_registry.FAMILIES),
                        help="Return-source grouping declared at record time.")
    l_list.add_argument("--field", default=None,
                        help="Datafield id substring inside recorded expressions.")
    l_list.add_argument("--mechanism", default=None,
                        help="Case-insensitive substring of the mechanism label.")
    l_list.add_argument("--expression", default=None,
                        help="Case-insensitive substring of a recorded expression.")
    l_list.add_argument("--regex", action="store_true",
                        help="Treat --expression as a regular expression.")
    l_list.add_argument("--all-fields", default=None, dest="all_fields",
                        help="Comma-separated field ids that must ALL appear, e.g. "
                             "debt_st,assets.")
    l_list.add_argument("--limit", type=int, default=0,
                        help="Maximum entries to show, ranked by fitness; 0 shows all (default).")
    l_list.add_argument("--format", choices=["json", "markdown"], default="json",
                        help="Markdown adds a table inside the JSON envelope.")
    l_list.add_argument("--registry", default=None)
    l_list.bind_handler("ledger.cmd_ledger_list")

    l_analysis = ledger_sub.add_parser(
        "analyze", help="Screen ledger cohorts and surface bounded research evidence (offline).",
        description="Aggregate indexed train metrics and stored checks, explain attrition, "
                    "and rank representative candidates. Optional annual checks use only "
                    "verified local training PnL.")
    l_analysis.add_argument("--registry")
    l_analysis.add_argument("--region")
    l_analysis.add_argument("--universe")
    l_analysis.add_argument("--delay", type=int)
    l_analysis.add_argument("--mode", choices=("QUICK", "FULL"))
    l_analysis.add_argument("--since", help="Minimum recorded date in YYYY-MM-DD.")
    l_analysis.add_argument("--group-by", choices=("family", "mechanism", "scope", "neutralization", "batch"),
                            default="family")
    l_analysis.add_argument("--cost-bps", type=float, default=10.0,
                            help="Assumed cost per traded notional, deducted from train margin in bps.")
    l_analysis.add_argument("--min-train-sharpe", type=float, default=1.0)
    l_analysis.add_argument("--max-turnover", type=float,
                            help="Optional upper bound on train turnover as a fraction.")
    l_analysis.add_argument("--limit", type=int, default=12, help="Maximum rows per report section (1–100).")
    l_analysis.add_argument("--yearly", action="store_true",
                            help="Read verified cached daily PnL for selected representatives only.")
    l_analysis.bind_handler("ledger_analysis.cmd_ledger_analyze")

    l_lbl = ledger_sub.add_parser(
        "label",
        help="Set family / verdict / mechanism on an existing ledger entry (offline).",
        description="Fill in the judgement columns without editing JSONL by hand. "
                    "A new record is appended under the same key, so history is kept.")
    l_lbl.add_argument("alpha_id")
    l_lbl.add_argument("--family", default=None, choices=list(alpha_registry.FAMILIES))
    l_lbl.add_argument("--verdict", default=None, choices=list(alpha_registry.VERDICTS))
    l_lbl.add_argument("--mechanism", default=None)
    l_lbl.add_argument("--idea", default=None)
    l_lbl.add_argument("--note", default=None)
    l_lbl.add_argument("--registry", default=None)
    l_lbl.bind_handler("ledger.cmd_ledger_label")

    l_imp = ledger_sub.add_parser(
        "impact",
        help="Which other alphas stand on the same legs (offline).",
        description="Leg names are positional, so exposure is matched on the leg "
                    "body: the same sub-expression, not the same letter.")
    l_imp.add_argument("alpha_id")
    l_imp.add_argument("--min-shared", type=int, default=1)
    l_imp.add_argument("--limit", type=int, default=25)
    l_imp.add_argument("--registry", default=None)
    l_imp.bind_handler("ledger.cmd_ledger_impact")

    l_lin = ledger_sub.add_parser(
        "lineage",
        help="Walk the parent edges of an alpha (offline).",
        description="Shows where a variant came from and by which operation.")
    l_lin.add_argument("alpha_id")
    l_lin.add_argument("--registry", default=None)
    l_lin.bind_handler("ledger.cmd_ledger_lineage")

    l_cov = ledger_sub.add_parser(
        "coverage",
        help="How much of the ledger still lacks labels (offline).",
        description="Independence is counted on the family column; this reports "
                    "how far that column is from being usable.")
    l_cov.add_argument("--registry", default=None)
    l_cov.add_argument("--list-missing", action="store_true",
                       help="Also list keys missing a family, most recent first.")
    l_cov.add_argument("--limit", type=int, default=40)
    l_cov.bind_handler("ledger.cmd_ledger_coverage")

    l_sync = ledger_sub.add_parser(
        "sync",
        help="Reconcile platform membership, local records and optional PnL evidence.",
        description="Read the complete requested platform scope before resolving reverse drift. "
                    "Report listing completeness, record limits, member identity and data coverage.")
    l_sync.add_argument("--platform-status", default="ACTIVE",
                        help="Status filter for the listing (default ACTIVE).")
    l_sync.add_argument("--status", default=None,
                        help="Only record alphas whose own status is in this list.")
    l_sync.add_argument("--limit", type=int, default=100, help="Page size for the listing.")
    l_sync.add_argument("--pages", type=int, default=10)
    l_sync.add_argument("--order", default="-dateCreated")
    l_sync.add_argument("--limit-record", type=int, default=25, dest="limit_record")
    _add_max_wait_arg(
        l_sync,
        default=300.0,
        help_text="Network wait budget shared by login, listing, metrics and PnL (default 300s).",
        dest="max_wait_seconds",
        arg_type=float,
    )
    l_sync.add_argument("--workers", type=_positive_count, default=8,
                        help="Concurrent metadata fetch workers (1-8, default 8).")
    l_sync.add_argument("--dry-run", action="store_true", dest="dry_run")
    l_sync.add_argument("--registry", default=None)
    l_sync.add_argument("--hidden", action="store_true", help="Select the platform's hidden-alpha scope.")
    l_sync.add_argument("--alpha-type-not", default=None, metavar="TYPE",
                        help="Explicit type exclusion; omitted means no type exclusion.")
    l_sync.add_argument("--pnl", action="store_true",
                        help="Refresh daily PnL and record pagination/coverage evidence.")
    l_sync.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                        help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    l_sync.bind_handler("ledger.cmd_ledger_sync")

    l_fmt = ledger_sub.add_parser(
        "fmt", help="Reformat stored expressions in the book's multi-line style.",
        description="The platform and the ledger both treat newlines as whitespace, so "
                    "this is presentational - but it refuses to write unless every row "
                    "keeps its canonical expression_hash, and it backs the file up first.")
    l_fmt.add_argument("--registry", default=None)
    l_fmt.add_argument("--dry-run", action="store_true", dest="dry_run")
    l_fmt.bind_handler("ledger.cmd_ledger_format")

    l_decay = ledger_sub.add_parser(
        "decay", help="How much train Sharpe survives to the full window, per block.")
    l_decay.add_argument("--min-train-sharpe", type=float, default=0.8,
                         dest="min_train_sharpe")
    l_decay.add_argument("--min-arms", type=int, default=15, dest="min_arms")
    l_decay.add_argument("--registry", default=None)
    l_decay.bind_handler("ledger.cmd_ledger_decay")

    l_form = ledger_sub.add_parser(
        "form", help="Level vs change construction, measured per information block.")
    l_form.add_argument("--min-arms", type=int, default=20, dest="min_arms")
    l_form.add_argument("--min-per-form", type=int, default=10, dest="min_per_form")
    l_form.add_argument("--include-book", action="store_true", dest="include_book")
    l_form.add_argument("--registry", default=None)
    l_form.bind_handler("ledger.cmd_ledger_form")

    l_cards = ledger_sub.add_parser(
        "cards", help="Mechanism cards: the queue of external knowledge (offline).",
        description="A card is the only shape external knowledge may enter in: source, "
                    "economic mechanism, falsification condition, closest existing family, "
                    "and fields split into conceptual vs verified. A card whose "
                    "verified_brain_fields names a field the catalog does not have is "
                    "reported and not stored.")
    l_cards.add_argument("--add", default=None, metavar="FILE",
                         help="Append cards from a JSON file (object or list).")
    l_cards.add_argument("--show", default=None, metavar="MECHANISM_ID")
    l_cards.add_argument("--status", default=None,
                         help="Filter by status, e.g. UNTESTED,TESTING.")
    l_cards.add_argument("--limit", type=int, default=20)
    l_cards.add_argument("--cards", default=None, help="Card store path.")
    l_cards.bind_handler("ledger.cmd_ledger_cards")

    l_mech = ledger_sub.add_parser(
        "mechanisms", help="Independent mechanisms and their outcomes (offline).",
        description="Groups by (economic block, AST skeleton): the campaign's rule that "
                    "parameter variants of one idea count as one bet, made countable "
                    "without a simulation.")
    l_mech.add_argument("--where", default=None)
    l_mech.add_argument("--status", default=None)
    l_mech.add_argument("--with-marginal", action="store_true", dest="with_marginal",
                        help="Also compute each book alpha's marginal contribution.")
    l_mech.add_argument("--list", action="store_true", help="Show every mechanism.")
    l_mech.add_argument("--limit", type=int, default=15)
    l_mech.add_argument("--registry", default=None)
    l_mech.bind_handler("ledger.cmd_ledger_mechanisms")

    l_conv = ledger_sub.add_parser(
        "convergence", help="Per-batch novelty and output, for divergence decisions.",
        description="Reports arms, distinct mechanisms, structural novelty and additive "
                    "output per batch. Structural novelty is a weak trigger: the last "
                    "hundred arms were 93% new skeletons and almost none were additive.")
    l_conv.add_argument("--batches", type=int, default=8)
    l_conv.add_argument("--no-marginal", action="store_true", dest="no_marginal")
    l_conv.add_argument("--registry", default=None)
    l_conv.bind_handler("ledger.cmd_ledger_convergence")

    l_stab = ledger_sub.add_parser(
        "stability",
        help="Train first-half vs second-half Sharpe per alpha; flags sign flips (offline).",
        description="A single train Sharpe can be the average of two opposite regimes. "
                    "The halves stay inside train, so this is evidence selection may use "
                    "before choosing rather than test data after the fact.")
    l_stab.add_argument("--registry", default=None)
    l_stab.add_argument("--where", default=None, help="Ledger filter, e.g. family=quality.")
    l_stab.add_argument("--status", default=None, help="Bare status filter, e.g. ACTIVE.")
    l_stab.add_argument("--min-move", type=float, default=0.3,
                        help="Both halves must exceed this |Sharpe| to count as a flip.")
    l_stab.add_argument("--limit", type=int, default=10)
    l_stab.add_argument("--list", action="store_true", help="Also list every flip.")
    l_stab.add_argument("--polars", action="store_true",
                        help="Use a rebuildable training PnL Parquet cache for bulk queries (optional Polars).")
    l_stab.bind_handler("ledger.cmd_ledger_stability")

    l_sty = ledger_sub.add_parser(
        "styles",
        help="Classify what each alpha compares against: history, peers, or nothing (offline).",
        description="Report each alpha's comparison set and identify variables that "
                    "have not been compared with their own history. This helps target "
                    "controlled re-estimation of the same input.")
    l_sty.add_argument("--registry", default=None)
    l_sty.add_argument("--where", default=None,
                       help="Ledger filter, e.g. status=ACTIVE or family=quality.")
    l_sty.add_argument("--status", default=None,
                       help="Bare status filter, e.g. ACTIVE (comma separated).")
    l_sty.add_argument("--list", action="store_true",
                       help="Also list the level-only alphas in full.")
    l_sty.bind_handler("ledger.cmd_ledger_styles")

    shelf_p = sub.add_parser("shelf", help="Inspect shelved candidates and plan independent submissions.")
    shelf_sub = shelf_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)
    s_list = shelf_sub.add_parser("list", help="Show shelved candidates and staleness.")
    s_list.add_argument("--buffer", default=None)
    s_list.add_argument("--registry", default=None)
    _add_cost_args(s_list)
    s_list.bind_handler("buffer_cmd.cmd_buffer_list")
    s_plan = shelf_sub.add_parser("plan", help="Plan a maximum-weight independent submission subset.")
    s_plan.add_argument("--buffer", default=None)
    s_plan.add_argument("--registry", default=None)
    s_plan.add_argument("--max-correlation", type=float, default=0.70,
                        help="Exclude pairs with absolute train correlation at or above this limit (0, 1].")
    s_plan.add_argument("--weight-basis", choices=["auto", "delta_v_book", "train_sharpe"], default="auto",
                        dest="weight_basis",
                        help="Candidate weight basis (`auto` uses `delta_v_book` when Consultant/pyramid state exists).")
    _add_cost_args(s_plan)
    s_plan.bind_handler("buffer_cmd.cmd_shelf_plan")
    s_sync = shelf_sub.add_parser("sync", help="Refresh shelf status from live platform alpha records.")
    s_sync.add_argument("--buffer", default=None)
    s_sync.add_argument("--all", action="store_true",
                        help="Also re-sync consumed and dropped shelf history.")
    s_sync.add_argument("--workers", type=_positive_count, default=4,
                        help="Parallel fetch workers (1..8, default 4).")
    _add_session_args(s_sync)
    s_sync.bind_handler("buffer_cmd.cmd_shelf_sync")


def add_account_and_superalpha_commands(sub):
    """Register account, incentives, pyramids, osmosis, SuperAlpha, and RA subcommands."""
    messages_p = sub.add_parser("messages", help="Read platform notices: themes, quotas, eligibility, Osmosis.")
    messages_p.add_argument("--limit", type=_non_negative_integer, default=50,
                            help="How many notices to read, newest first (1-100).")
    messages_p.add_argument("--since", default=None, help="Only notices on or after this YYYY-MM-DD date.")
    messages_p.add_argument("--unread", action="store_true", help="Only notices not yet marked read.")
    messages_p.add_argument("--full", action="store_true", help="Return the whole notice text, not a 240-character trim.")
    _add_session_args(messages_p)
    messages_p.bind_handler("account.cmd_messages")

    activities_p = sub.add_parser("activities", help="List the activity and payment categories on the account.")
    activities_p.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(activities_p)
    activities_p.bind_handler("account.cmd_activities")

    teams_p = sub.add_parser("teams", help="List the teams this account belongs to.")
    teams_p.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(teams_p)
    teams_p.bind_handler("account.cmd_teams")

    leaderboard_p = sub.add_parser("leaderboard", help="Read consultant correlations, counts, osmosis rank and factors.")
    _add_session_args(leaderboard_p)
    leaderboard_p.bind_handler("account.cmd_leaderboard")

    themes_p = sub.add_parser("themes", help="Inspect observed platform theme records.")
    themes_sub = themes_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)
    t_list = themes_sub.add_parser("list", help="List observed themes with regions, multipliers and freshness.")
    t_list.add_argument("--limit", type=_non_negative_integer, default=50,
                        help="Maximum themes to return; 0 returns none.")
    t_list.bind_handler("themes.cmd_themes_list")

    pyr_p = sub.add_parser(
        "pyramids",
        help="Sync and inspect official BRAIN pyramid counts, multipliers, and Consultant OS alpha scope.",
    )
    pyr_sub = pyr_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)
    pyr_sync = pyr_sub.add_parser(
        "sync",
        help="Pull official pyramid-alphas, pyramid-multipliers, diversity, and Consultant stage=OS active book.",
    )
    pyr_sync.add_argument("--start-date", default=None, help="Optional YYYY-MM-DD start date override.")
    pyr_sync.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD end date override.")
    pyr_sync.add_argument("--skip-consultant", action="store_true", help="Skip refreshing consultant-state.json.")
    _add_session_args(pyr_sync)
    pyr_sync.bind_handler("consultant_scope.cmd_pyramids_sync")

    pyr_status = pyr_sub.add_parser(
        "status",
        help="Read synced official pyramid gaps (LIT, 2/3, 1/3, BLANK) and multipliers.",
    )
    pyr_status.add_argument("--region", default=None, help="Filter pyramids by region (e.g. USA, EUR, CHN, GLB).")
    pyr_status.add_argument("--refresh", action="store_true", help="Sync live from BRAIN before reporting.")
    _add_session_args(pyr_status)
    pyr_status.bind_handler("consultant_scope.cmd_pyramids_status")

    osm_p = sub.add_parser(
        "osmosis",
        help="Audit, plan, and atomically apply Combined Osmosis Performance (COP) 100,000-point allocations.",
    )
    osm_p.add_argument("--text", action="store_true", help="Include human-readable tabular summary in `formatted_text`.")
    osm_sub = osm_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)

    osm_status = osm_sub.add_parser(
        "status",
        help="Inspect live `osmosisPoints` totals, IC retention, turnover, and Sunday COP lock readiness.",
    )
    osm_status.add_argument("--workers", type=_positive_count, default=8, help="Parallel alpha hydration workers (1..8).")
    osm_status.add_argument("--text", action="store_true", default=argparse.SUPPRESS,
                            help="Include tabular summary in `formatted_text`.")
    _add_session_args(osm_status)
    osm_status.bind_handler("osmosis.cmd_osmosis_status")

    osm_plan = osm_sub.add_parser(
        "plan",
        help="Compute return-and-post-cost-Sharpe optimal 100,000-point allocations per eligible Consultant scope.",
    )
    osm_plan.add_argument("--allow-super", action="store_true", dest="allow_super",
                          help="Allow SuperAlphas in scopes that already have >=10 Regulars (default Regular-first).")
    osm_plan.add_argument("--max-per-scope", type=_positive_count, default=12, dest="max_per_scope",
                          help="Target number of funded alphas per scope (10..20, default 12).")
    osm_plan.add_argument("--max-turnover", type=float, default=0.20, dest="max_turnover",
                          help="Preferred daily turnover ceiling (default 0.20).")
    osm_plan.add_argument("--dedup-corr", type=float, default=0.72, dest="dedup_corr",
                          help="Local PnL correlation deduplication threshold when pool > 10 (default 0.72).")
    osm_plan.add_argument("--workers", type=_positive_count, default=8)
    osm_plan.add_argument("--text", action="store_true", default=argparse.SUPPRESS,
                          help="Include tabular summary in `formatted_text`.")
    _add_session_args(osm_plan)
    osm_plan.bind_handler("osmosis.cmd_osmosis_plan")

    osm_apply = osm_sub.add_parser(
        "apply",
        help="Atomically apply planned Osmosis allocations (`null` clears first, then sets, then live verification).",
    )
    osm_apply.add_argument("--yes", action="store_true", help="Execute live PATCH updates (omit for dry-run preview).")
    osm_apply.add_argument("--allow-super", action="store_true", dest="allow_super")
    osm_apply.add_argument("--max-per-scope", type=_positive_count, default=12, dest="max_per_scope")
    osm_apply.add_argument("--max-turnover", type=float, default=0.20, dest="max_turnover")
    osm_apply.add_argument("--dedup-corr", type=float, default=0.72, dest="dedup_corr")
    osm_apply.add_argument("--workers", type=_positive_count, default=8)
    _add_session_args(osm_apply)
    osm_apply.bind_handler("osmosis.cmd_osmosis_apply")

    super_p = sub.add_parser(
        "super",
        help="Discover, simulate, dual-activation test, and audit SuperAlphas (type=SUPER).",
        description="End-to-end SuperAlpha workflow: list COMBO/SELECTION operators, emit starter templates, "
                    "simulate single or batch SuperAlphas (with optional IS vs OS Component Activation check), "
                    "and list or audit SuperAlphas on your account.",
    )
    super_sub = super_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)

    su_ops = super_sub.add_parser("ops", help="List official BRAIN COMBO and SELECTION operators.")
    su_ops.add_argument("--scope", choices=["COMBO", "SELECTION", "ALL"], default="ALL",
                        help="Filter operators by SuperAlpha scope (default ALL).")
    su_ops.add_argument("--search", default="", help="Case-insensitive substring filter.")
    su_ops.add_argument("--limit", type=_non_negative_integer, default=120)
    _add_session_args(su_ops)
    su_ops.bind_handler("superalpha.cmd_super_ops")

    su_tpl = super_sub.add_parser("templates", help="Emit starter Selection + Combo templates (offline).")
    su_tpl.add_argument("--region", default="USA", help="Target region (USA/EUR/GLB/CHN/ASI).")
    su_tpl.add_argument("--not-own", action="store_true", dest="not_own",
                        help="Use '!own' selection (platform pool) instead of 'own'.")
    su_tpl.bind_handler("superalpha.cmd_super_templates")

    su_sim = super_sub.add_parser(
        "simulate",
        help="Simulate one or a batch of SuperAlphas (type=SUPER) with optional IS vs OS activation check.",
    )
    su_sim.add_argument("--spec", default=None, help="JSON batch spec with 'arms': [{label, selection, combo, settings}].")
    su_sim.add_argument("--label", default="sa_0", help="Arm label for inline simulation.")
    su_sim.add_argument("--selection", default=None, help="Selection expression (required unless --spec).")
    su_sim.add_argument("--combo", default=None, help="Combo expression (required unless --spec).")
    su_sim.add_argument("--region", default="USA")
    su_sim.add_argument("--universe", default=None, help="Defaults to region standard universe.")
    su_sim.add_argument("--delay", type=int, default=1)
    su_sim.add_argument("--decay", type=int, default=0)
    su_sim.add_argument("--neutralization", default=None, help="Defaults to region standard neutralization.")
    su_sim.add_argument("--truncation", type=float, default=0.08)
    su_sim.add_argument("--selection-limit", type=int, default=100, dest="selection_limit",
                        help="Maximum component alphas selected (10..1000).")
    su_sim.add_argument("--selection-handling", choices=["POSITIVE", "NON_ZERO", "NON_NAN"],
                        default="POSITIVE", dest="selection_handling")
    su_sim.add_argument("--component-activation", choices=["IS", "OS"], default="IS",
                        dest="component_activation",
                        help="IS (10y research) or OS (reality check from each alpha's os_start_date).")
    su_sim.add_argument("--dual-activation", action="store_true", dest="dual_activation",
                        help="Run each SuperAlpha under BOTH IS and OS activation and report OS/IS Sharpe retention.")
    su_sim.add_argument("--max-trade", choices=["OFF", "ON"], default="OFF", dest="max_trade")
    su_sim.add_argument("--test-period", default="P0Y0M", dest="test_period")
    su_sim.add_argument("--max-wait-seconds", type=float, default=300.0, dest="max_wait_seconds")
    su_sim.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="Validate and emit POST /simulations payloads offline without touching BRAIN.")
    _add_session_args(su_sim)
    su_sim.bind_handler("superalpha.cmd_super_simulate")

    su_list = super_sub.add_parser("list", help="List SuperAlphas (type=SUPER) on your account.")
    su_list.add_argument("--status", default=None, help="Filter by status (e.g. ACTIVE, UNSUBMITTED).")
    su_list.add_argument("--region", default=None, help="Filter by region.")
    su_list.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(su_list)
    su_list.bind_handler("superalpha.cmd_super_list")

    su_sel = super_sub.add_parser("selection", help="Search the platform Alpha pool used for SuperAlpha selection.")
    su_sel.add_argument("--selection", default=None, help="Selection expression (optional).")
    su_sel.add_argument("--region", default=None, help="Filter by region, e.g. USA.")
    su_sel.add_argument("--delay", type=int, default=None, help="Filter by delay, e.g. 1.")
    su_sel.add_argument("--selection-limit", type=_non_negative_integer, default=None, dest="selection_limit")
    su_sel.add_argument("--selection-handling", default=None, dest="selection_handling",
                        help="How the selection is handled, e.g. POSITIVE.")
    su_sel.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(su_sel)
    su_sel.bind_handler("superalpha.cmd_super_selection")

    su_aud = super_sub.add_parser("audit", help="Batch-audit SuperAlpha IDs with Net 5/10/20 bp Sharpe and expected FAILs.")
    su_aud.add_argument("alpha_id", nargs="+", help="One or more SuperAlpha IDs.")
    su_aud.add_argument("--prod-corr", action="store_true", dest="prod_corr",
                        help="Also query live GET /alphas/{id}/correlations/prod.")
    su_aud.add_argument("--self-corr", action="store_true", dest="self_corr",
                        help="Also query live GET /alphas/{id}/correlations/self.")
    _add_session_args(su_aud)
    su_aud.bind_handler("superalpha.cmd_super_audit")

    su_rdy = super_sub.add_parser(
        "readiness",
        help="Offline zero-quota SuperAlpha readiness check (10-component floor + synthetic pool lPC forecast).",
    )
    su_rdy.add_argument("regions", nargs="*", default=["EUR", "CHN", "GLB"],
                        help="Regions to check (default: EUR CHN GLB).")
    su_rdy.add_argument("--min-days", type=int, default=60, dest="min_days",
                        help="Minimum overlapping daily PnL days required.")
    su_rdy.add_argument("--prod-threshold", type=float, default=0.70, dest="prod_threshold",
                        help="PROD correlation threshold used for pool-crowding verdict.")
    su_rdy.bind_handler("superalpha.cmd_super_readiness")

    ra_p = sub.add_parser(
        "ra",
        help="Simulate, triage, and audit native Region Agnostic Alphas (type=REGION_AGNOSTIC, region=ALL).",
        description="End-to-end Region Agnostic Alpha workflow: validate/simulate single or batch specs "
                    "(type=REGION_AGNOSTIC, region=ALL), triage RA JSONL ledgers by region/fitness/cluster, "
                    "and inspect RA parent/child check status.",
    )
    ra_sub = ra_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)

    ra_sim = ra_sub.add_parser(
        "simulate",
        help="Simulate one inline expression or a JSON batch spec as native REGION_AGNOSTIC.",
    )
    ra_sim.add_argument("--spec", default=None, help="JSON batch spec with 'arms': [{label, expression, settings}].")
    ra_sim.add_argument("--label", default="ra_0", help="Arm label for inline simulation.")
    ra_sim.add_argument("--expression", default=None, help="FASTEXPR expression (required unless --spec).")
    ra_sim.add_argument("--universe", choices=["SMALL", "MEDIUM", "LARGE"], default="LARGE")
    ra_sim.add_argument("--decay", type=int, default=6)
    ra_sim.add_argument("--neutralization", default="STATISTICAL")
    ra_sim.add_argument("--truncation", type=float, default=0.08)
    ra_sim.add_argument("--max-trade", choices=["OFF", "ON"], default="OFF", dest="max_trade")
    ra_sim.add_argument("--test-period", default="P0Y0M", dest="test_period")
    ra_sim.add_argument("--workers", type=_ra_worker_count, default=2, help="Concurrent RA worker threads (1..4).")
    ra_sim.add_argument("--ledger", default=None, help="JSONL ledger path (defaults to <research_dir>/ra-ledger.jsonl).")
    ra_sim.add_argument("--max-wait-seconds", type=float, default=900.0, dest="max_wait_seconds")
    ra_sim.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="Validate and emit POST /simulations payloads offline without touching BRAIN.")
    _add_session_args(ra_sim)
    ra_sim.bind_handler("region_agnostic.cmd_ra_simulate")

    ra_tri = ra_sub.add_parser(
        "triage",
        help="Filter and rank Region Agnostic parents from an RA JSONL ledger.",
    )
    ra_tri.add_argument("--ledger", default=None, help="RA JSONL ledger path.")
    ra_tri.add_argument("--prod-cache", default=None, dest="prod_cache", help="Optional JSON prod-corr cache path.")
    ra_tri.add_argument("--target-region", default="GLB", dest="target_region")
    ra_tri.add_argument("--min-fitness", type=float, default=1.0, dest="min_fitness")
    ra_tri.add_argument("--min-cluster", type=float, default=None, dest="min_cluster")
    ra_tri.add_argument("--min-pass-regions", type=int, default=2, dest="min_pass_regions")
    ra_tri.add_argument("--exclude-region", action="append", default=[], dest="exclude_region",
                        help="Exclude parents whose passing regions include this region (repeatable).")
    ra_tri.add_argument("--limit", type=_non_negative_integer, default=30)
    ra_tri.bind_handler("region_agnostic.cmd_ra_triage")

    ra_chk = ra_sub.add_parser(
        "check",
        help="Inspect one or more RA Parent Alphas and all their Child Alphas.",
    )
    ra_chk.add_argument("parent_id", nargs="+", help="One or more RA Parent Alpha IDs.")
    ra_chk.add_argument("--live-check", action="store_true", dest="live_check",
                        help="Also poll live GET /alphas/{parent_id}/check.")
    ra_chk.add_argument("--workers", type=_ra_worker_count, default=4,
                        help="Concurrent RA worker threads (1..4).")
    ra_chk.add_argument("--max-wait-seconds", type=float, default=45.0, dest="max_wait_seconds")
    _add_session_args(ra_chk)
    ra_chk.bind_handler("region_agnostic.cmd_ra_check")

    ra_res = ra_sub.add_parser(
        "resume",
        help="Resume polling SUBMITTED/TIMEOUT RA simulations from ledger or explicit simulation URLs/IDs without re-POSTing.",
    )
    ra_res.add_argument("simulation", nargs="*", help="Optional simulation IDs or full Location URLs (omit to resume pending ledger entries).")
    ra_res.add_argument("--ledger", default=None, help="RA JSONL ledger path (defaults to <research_dir>/ra-ledger.jsonl).")
    ra_res.add_argument("--workers", type=_ra_worker_count, default=4,
                        help="Concurrent RA worker threads (1..4).")
    ra_res.add_argument("--max-wait-seconds", type=float, default=900.0, dest="max_wait_seconds")
    ra_res.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="List pending simulation URLs that would be polled without contacting BRAIN.")
    _add_session_args(ra_res)
    ra_res.bind_handler("region_agnostic.cmd_ra_resume")

    fmt = sub.add_parser(
        "fmt", help="Preview review-friendly formatting of native FASTEXPR.",
        description="Format an expression or the FASTEXPR arms in a draft spec. "
                    "Changes are checked against the parsed expression. Python arms are skipped.")
    fmt.add_argument("target", help="A native FASTEXPR expression or a draft spec JSON.")
    fmt.add_argument("--write", action="store_true",
                     help="Write verified formatting changes to a draft spec in place.")
    fmt.bind_handler("exp_compare.cmd_fmt")

    health = sub.add_parser(
        "health",
        help="Per-member contribution to the book.",
        description="A book of 55 is not 55 bets, and equal weighting pays every member "
                    "the same. This reports each alpha's marginal contribution "
                    "S_i - rho_i * S_book from cached PnL, so dead weight is visible.")
    health.add_argument("--window", choices=["train", "full"], default="train",
                        help="Train window by default: selecting on the full window "
                             "means selecting on the test year.")
    health.add_argument("--train-end", default="2023-01-01", dest="train_end",
                        help="Upper bound on the exclusive train cutoff, further capped by recorded test starts.")
    health.add_argument("--pool", action="store_true",
                        help="Also score every non-book alpha with cached PnL against "
                             "this book, ranked by marginal contribution.")
    health.add_argument("--min-marginal", type=float, default=0.3, dest="min_marginal",
                        help="Marginal contribution a pool alpha must reach to pass.")
    health.add_argument("--gate", type=float, default=0.70,
                        help="Maximum absolute daily PnL correlation to one member in this local screen.")
    health.add_argument("--min-sharpe", type=float, default=1.0, dest="min_sharpe",
                        help="A negative-Sharpe alpha can post a big marginal; require a "
                             "real Sharpe for a pool alpha to pass.")
    health.add_argument("--limit", type=int, default=8)
    health.add_argument("--min-overlap", type=int, default=MIN_PORTFOLIO_OVERLAP, dest="min_overlap")
    health.add_argument("--registry", default=None)
    health.bind_handler("brief.cmd_health")


def add_wave_and_gm_commands(sub):
    """Register `wave`, `prior`, `gm`, and `app` subcommands on the root subparser."""
    harv = sub.add_parser(
        "harvest",
        help="Read workspace.db directly and parallel-audit completed alphas with 0-FAIL/Theme/Cluster filtering.")
    harv.add_argument("--prefix", default="",
                      help="Only scan runs whose run_id starts with PREFIX (e.g. d10-tb12).")
    harv.add_argument("--region", type=str.upper, default="",
                      help="Filter to a single region (e.g. GLB, CHN, EUR, USA).")
    harv.add_argument("--limit-runs", type=_positive_count, default=None,
                      help="Maximum number of most-recent matching runs to scan.")
    harv.add_argument("--exclude-seen", nargs="*", default=None,
                      help="Optional JSON file(s) from prior harvests whose alpha_ids should be skipped.")
    harv.add_argument("--min-fitness", type=float, default=2.0,
                      help="Minimum Fitness for the 0-FAIL hits list (default 2.0).")
    harv.add_argument("--abs-fitness", action="store_true",
                      help="Also collect negative-fitness flippable leads (fitness <= -min-fitness) for new-dataset exploration.")
    harv.add_argument("--min-glb-cluster", type=float, default=None,
                      help="Optional extra CLUSTER_TEST floor for GLB hits (default: rely on BRAIN's own check result).")
    harv.add_argument("--workers", type=_positive_count, default=12,
                      help="Parallel HTTP workers for fetching alpha details (default 12, max 24).")
    harv.add_argument("--include-cancelled", action="store_true",
                      help="Also include CANCELLED runs when scanning workspace.db.")
    harv.add_argument("--include-all", action="store_true",
                      help="Include the full audited array in addition to hits and best_per_run.")
    _add_session_args(harv)
    harv.bind_handler("harvest.cmd_harvest")

    wave_p = sub.add_parser(
        "wave",
        help="Run high-throughput homogeneous 10-arm multi-sim waves with forced local_corr callback.")
    wave_sub = wave_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)
    w_run = wave_sub.add_parser(
        "run",
        help="Execute or dry-run a JSON wave spec across up to 8 concurrent workers (10 arms/batch).")
    w_run.add_argument("spec", help="Path to JSON wave spec ({arms: [{label, expression, settings}]}).")
    w_run.add_argument("--ledger", default=None,
                       help="Optional JSONL ledger path for incremental persistence and resume dedup.")
    w_run.add_argument("--workers", type=int, default=8,
                       help="Concurrent worker threads (1..16, default 8).")
    w_run.add_argument("--quick", action="store_true", dest="quick",
                       help="Set simulationMode=QUICK on all arms for 5x-10x faster mass exploration screening.")
    w_run.add_argument("--corr-min-sharpe", type=float, default=None, dest="corr_min_sharpe",
                       help="Only fetch PnL + local_corr when |S| or |TE| >= threshold (default: 0.0 in FULL, 0.75 in --quick).")
    w_run.add_argument("--chunk-size", type=int, default=10, dest="chunk_size",
                       help="Arms per homogeneous multi-sim batch (1..10, default 10).")
    w_run.add_argument("--glb-chunk-size", type=int, default=10, dest="glb_chunk_size",
                       help="Max arms/batch for lean non-group GLB batches (default 10).")
    w_run.add_argument("--glb-risk-chunk", type=int, default=2, dest="glb_risk_chunk",
                       help="Max arms/batch for GLB risk-model neutralizations (CROWDING/STATISTICAL/FAST/SLOW, default 2).")
    w_run.add_argument("--glb-heavy-chunk", type=int, default=2, dest="glb_heavy_chunk",
                       help="Max arms/batch for heavy GLB multi-leg expressions (default 2).")
    w_run.add_argument("--glb-heavy-ops", type=int, default=24, dest="glb_heavy_ops",
                       help="Operator threshold marking a GLB arm as heavy (default 24).")
    w_run.add_argument("--max-glb-concurrent", type=int, default=4, dest="max_glb_concurrent",
                       help="Max concurrent GLB batches to avoid 429 storms and keep fast CHN/EUR slots busy (default 4; 0=unlimited).")
    w_run.add_argument("--ba-min-fitness", type=float, default=1.85, dest="ba_min_fitness",
                       help="Auto-fetch before-and-after-performance for 0-FAIL arms >= this fitness.")
    w_run.add_argument("--ba-min-sharpe", type=float, default=2.0, dest="ba_min_sharpe",
                       help="Auto-fetch before-and-after-performance for 0-FAIL arms >= this Sharpe.")
    w_run.add_argument("--no-dedup", action="store_true", dest="no_dedup",
                       help="Do not skip arms already present in --ledger.")
    w_run.add_argument("--show-test", action="store_true", dest="show_test",
                       help="Explicitly reveal holdout testPeriod Sharpe (TE/TE_pct) and log an immutable audit view.")
    w_run.add_argument("--dry-run", action="store_true", dest="dry_run",
                       help="Run offline lint, dedup, and batch packing without submitting simulations.")
    _add_session_args(w_run)
    w_run.bind_handler("fast_wave.cmd_wave_run")

    # Unified offline analytics & resident CLI app server
    prior_p = sub.add_parser(
        "prior",
        help="129k history feature store, UCB+70/30 spec scorer, cross-region recommender & gems.",
    )
    prior_p.add_argument("--text", action="store_true", help="Emit aligned ASCII table instead of JSON envelope.")
    prior_p.add_argument("prior_args", nargs=argparse.REMAINDER,
                         help="Subcommand and arguments (build|score-spec|recommend|gems|datasets ...).")
    prior_p.bind_handler("gm_suite.cmd_prior")

    svd_p = sub.add_parser(
        "svd",
        help="Active Book SVD effective dimension (N_eff) & Ridge orthogonal residual Sharpe auditor.",
    )
    svd_p.add_argument("--text", action="store_true", help="Emit aligned ASCII table instead of JSON envelope.")
    svd_p.add_argument("svd_args", nargs=argparse.REMAINDER,
                       help="Arguments (--book-svd | --ledger PATH --top 10 | ALPHA_ID ...).")
    svd_p.bind_handler("gm_suite.cmd_svd")

    rsm_p = sub.add_parser(
        "rsm",
        help="Ridge quadratic Response Surface (LOOCV) & constrained Pareto/LHS parameter optimizer.",
    )
    rsm_p.add_argument("--text", action="store_true", help="Emit aligned ASCII table instead of JSON envelope.")
    rsm_p.add_argument("rsm_args", nargs=argparse.REMAINDER,
                       help="Arguments (--ledgers ... --checks ... --filter ...).")
    rsm_p.bind_handler("gm_suite.cmd_rsm")

    gm_p = sub.add_parser(
        "gm",
        help="GrandMaster offline spec guard (<=6 ops + cached lint), Margin/BE ledger triage, and pyramid gap X-ray.",
    )
    gm_p.add_argument("--text", action="store_true", help="Emit aligned ASCII report instead of JSON envelope.")
    gm_p.add_argument("gm_args", nargs=argparse.REMAINDER,
                      help="Subcommand and arguments (spec SPEC.json | ledger LEDGER.jsonl | pyramids [--xray]).")
    gm_p.bind_handler("gm_suite.cmd_gm")

    app_p = sub.add_parser(
        "app",
        help="Manage the unified warm-memory resident CLI app process (10-40ms latency).",
    )
    app_sub = app_p.add_subparsers(dest="app_cmd", required=True)
    app_serve = app_sub.add_parser("serve", help="Run the unified resident Unix-socket CLI app server.")
    app_serve.bind_handler("gm_suite.cmd_app_serve")
    app_status = app_sub.add_parser("status", help="Inspect resident CLI app server health and stats.")
    app_status.bind_handler("gm_suite.cmd_app_status")
    app_ping = app_sub.add_parser("ping", help="Ping resident CLI app server.")
    app_ping.bind_handler("gm_suite.cmd_app_ping")
    app_reload = app_sub.add_parser("reload", help="Reload in-memory models, catalog and SVD caches.")
    app_reload.bind_handler("gm_suite.cmd_app_reload")

