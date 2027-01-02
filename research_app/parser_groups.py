"""Subparser registration groups for alpha, book, ledger, shelf, SuperAlpha, RA, wave, and GM commands."""

from __future__ import annotations

import argparse

import alpha_registry
import machine_lib as ml
import workspace_db

from .parser import (
    JsonArgumentParser,
    _add_cost_args,
    _add_max_wait_arg,
    _add_selection_args,
    _add_session_args,
    _add_settings_args,
    _non_negative_integer,
    _positive_count,
    _ra_worker_count,
)
from .stats import MIN_PORTFOLIO_OVERLAP


def add_alpha_commands(sub):
    """Register `alpha` subcommands on the root subparser."""
    alpha = sub.add_parser("alpha", help="Inspect, preflight, describe, and submit individual alphas.")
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
        help="Platform self-correlation with counterpart named (or quota-free local reproduction via --local).",
        description="Queries platform self-correlation and names the counterpart, or reproduces "
                    "self-correlation locally from cached daily PnL when `--local` is passed.")
    a_sc.add_argument("alpha_id")
    a_sc.add_argument("--limit", type=float, default=0.7)
    a_sc.add_argument("--sharpe-margin", type=float, default=1.10)
    a_sc.add_argument("--local", action="store_true",
                      help="Reproduce self-correlation locally against cached daily PnL instead of polling `/correlations/self`.")
    a_sc.add_argument("--as-of", default=None,
                      help="With --local, only compare against peers submitted at or before this ISO timestamp.")
    a_sc.add_argument("--include-unsent-hours", type=float, default=24.0,
                      help="With --local, also compare against UNSUBMITTED alphas created in the last N hours (default 24).")
    a_sc.add_argument("--threshold", type=float, default=0.7,
                      help="With --local, self-correlation ceiling (default 0.7).")
    a_sc.add_argument("--platform-bias", type=float, default=0.015,
                      help="With --local, screening adjustment added to absolute daily Pearson (default 0.015).")
    a_sc.add_argument("--top", type=int, default=3,
                      help="With --local, maximum counterparts to list (default 3).")
    a_sc.add_argument("--min-overlap", type=int, default=200,
                      help="With --local, minimum shared trading days (default 200).")
    a_sc.add_argument("--peer-limit", type=int, default=300,
                      help="With --local, peers to scan per status (default 300).")
    a_sc.add_argument("--max-age-hours", type=float, default=168.0,
                      help="With --local, reuse cached PnL younger than this (default 168).")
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

    a_preflight = alpha_sub.add_parser(
        "preflight",
        help="Unified pre-submit gate: live or `--offline` checks, self-corr, PP budget, description builder & delta_v_book.",
        description="One-step submission gate combining alpha read-back, live platform checks (or `--offline` "
                    "zero-HTTP local PnL/book/PROD-proxy screen, or `--audit-only` fast IS+5/10/20bp screen), "
                    "quota-free self-correlation, 1pyr purity, Power Pool budget, catalog-backed 3-part "
                    "description drafting/application, and Consultant-book marginal value (`delta_v_book`).")
    a_preflight.add_argument("alpha_id", nargs="+", help="One or more candidate alpha IDs.")
    a_preflight_mode = a_preflight.add_mutually_exclusive_group()
    a_preflight_mode.add_argument("--offline", action="store_true",
                                  help="Zero-HTTP local screen using ledger, cached Parquet PnL, active book, and PROD proxy.")
    a_preflight_mode.add_argument("--audit-only", action="store_true", dest="audit_only",
                                  help="Fast parallel live IS metrics + 5/10/20bp net Sharpe audit without correlation endpoints.")
    a_preflight.add_argument("--workers", type=_positive_count, default=4,
                             help="Parallel fetch workers for --audit-only (1..8, default 4).")
    a_preflight.add_argument("--track", choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS", "SUPER"],
                             type=str.upper, default=None,
                             help="Target track (auto-detected from checks when omitted).")
    a_preflight.add_argument("--idea", default=None,
                             help="Economic hypothesis used to compose a verified official Power Pool description.")
    a_preflight.add_argument("--rationale", "--data-rationale", dest="rationale", default=None,
                             help="Optional custom data-rationale bullet when composing with --idea.")
    a_preflight.add_argument("--operator-rationale", default=None, dest="operator_rationale",
                             help="Optional custom operator-rationale bullet when composing with --idea.")
    a_preflight.add_argument("--apply-description", action="store_true", dest="apply_description",
                             help="Write the composed description to a single candidate alpha before running live checks.")
    a_preflight.add_argument("--seeds", default=None,
                             help="Seed store path for duplicate-description check (default: seeds.jsonl).")
    a_preflight.add_argument("--registry", default=None,
                             help="Optional alpha-registry.jsonl override for --offline mode.")
    a_preflight.add_argument("--high-turnover", action="store_true", dest="high_turnover",
                             help="Treat HT_* checks as blocking instead of informational.")
    a_preflight.add_argument("--require-cluster", action="store_true", dest="require_cluster",
                             help="Require CLUSTER_TEST PASS (e.g. for GLB PBVkxVD 3x theme targeting).")
    a_preflight.add_argument("--require-1pyr", action="store_true", dest="require_1pyr",
                             help="Fail candidates with broken cross-dataset pyramid (`effective == 0`).")
    a_preflight.add_argument("--require-description", action="store_true", dest="require_description",
                             help="Fail candidates lacking a valid 3-part Power Pool description.")
    a_preflight.add_argument("--min-retention", type=float, default=None, dest="min_retention",
                             help="Minimum recent-year / prior-train Sharpe retention ratio (default 0.50 with --shelve; 0 disables).")
    a_preflight.add_argument("--shelve", action="store_true",
                             help="Atomically shelve passing GO candidates into SQLite workspace.db without re-simulating.")
    a_preflight.add_argument("--buffer", default=None,
                             help="Optional alternate shelf store path when --shelve is enabled.")
    a_preflight.add_argument("--name", default=None,
                             help="Optional candidate name written when --shelve is enabled.")
    a_preflight.add_argument("--category", choices=["ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME"],
                             type=str.upper, default=None,
                             help="Optional candidate category written when --shelve is enabled.")
    a_preflight.add_argument("--tags", nargs="+", default=None,
                             help="Optional candidate tags written when --shelve is enabled.")
    a_preflight.add_argument("--note", default=None,
                             help="Optional shelf note recorded when --shelve is enabled.")
    _add_max_wait_arg(
        a_preflight,
        default=180.0,
        help_text="Maximum wait seconds for live platform checks (default 180s).",
    )
    _add_session_args(a_preflight)
    a_preflight.bind_handler("alpha_preflight.cmd_alpha_preflight")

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


def add_book_commands(sub):
    """Register active portfolio and Consultant incentive (`book`) subcommands."""
    book_p = sub.add_parser(
        "book",
        help="Active portfolio book, marginal Sharpe impact, independence, official pyramids, and Osmosis.",
    )
    book_sub = book_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)

    b_list = book_sub.add_parser(
        "list",
        help="Read what is actually submitted in the ACTIVE book, with mechanism labels.",
        description="Lists ACTIVE alphas (the real book) joined with the ledger, or "
                    "counts active submission days and scope size for income prerequisites (`--income`).")
    b_list.add_argument("--limit", type=int, default=50)
    b_list.add_argument("--income", action="store_true",
                        help="Count live active submission days and scope size for income prerequisites.")
    b_list.add_argument("--registry", default=None)
    b_list.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                        help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    _add_session_args(b_list)
    b_list.bind_handler("alpha_book.cmd_alpha_book")

    b_impact = book_sub.add_parser(
        "impact",
        help="Compute marginal Sharpe (dS_vol, dS_raw) and peer correlations vs the ACTIVE book.",
        description="Measures each candidate's marginal vol-weighted and raw-weighted Sharpe "
                    "contribution against the ACTIVE book using cached Parquet daily PnL.")
    b_impact.add_argument("alpha_id", nargs="+", help="One or more candidate alpha ids.")
    b_impact.add_argument("--exclude-challenge", action="store_true",
                          help="Exclude Challenge alphas from the book baseline.")
    b_impact.add_argument("--include-non-consultant", action="store_true", dest="include_non_consultant",
                          help="Include pre-Consultant Challenge/IQC alphas when on a Consultant account.")
    b_impact.add_argument("--min-book-days", type=_positive_count, default=None,
                          help="Minimum daily PnL points required for book inclusion "
                               "(default 1800 with --exclude-challenge, else 200).")
    b_impact.add_argument("--book-ids", nargs="+", default=None,
                          help="Explicit book alpha ids instead of querying live ACTIVE alphas.")
    b_impact.add_argument("--vs-ids", nargs="+", default=None,
                          help="Reference alpha ids (e.g. vRZ3WpzA) to report explicit pairwise r against.")
    b_impact.add_argument("--joint", action="store_true",
                          help="Also compute joint portfolio Sharpe when adding all valid candidates together.")
    b_impact.add_argument("--min-overlap", type=_positive_count, default=200,
                          help="Minimum shared trading days (default 200).")
    b_impact.add_argument("--max-age-hours", type=float, default=720.0,
                          help="Reuse cached PnL younger than this (default 720).")
    _add_session_args(b_impact)
    b_impact.bind_handler("alpha_book.cmd_alpha_book_impact")

    b_health = book_sub.add_parser(
        "health",
        help="Per-member contribution to the book.",
        description="A book of 55 is not 55 bets, and equal weighting pays every member "
                    "the same. This reports each alpha's marginal contribution "
                    "S_i - rho_i * S_book from cached PnL, so dead weight is visible.")
    b_health.add_argument("--window", choices=["train", "full"], default="train",
                          help="Train window by default: selecting on the full window "
                               "means selecting on the test year.")
    b_health.add_argument("--train-end", default="2023-01-01", dest="train_end",
                          help="Upper bound on the exclusive train cutoff, further capped by recorded test starts.")
    b_health.add_argument("--pool", action="store_true",
                          help="Also score every non-book alpha with cached PnL against "
                               "this book, ranked by marginal contribution.")
    b_health.add_argument("--min-marginal", type=float, default=0.3, dest="min_marginal",
                          help="Marginal contribution a pool alpha must reach to pass.")
    b_health.add_argument("--gate", type=float, default=0.70,
                          help="Maximum absolute daily PnL correlation to one member in this local screen.")
    b_health.add_argument("--min-sharpe", type=float, default=1.0, dest="min_sharpe",
                          help="A negative-Sharpe alpha can post a big marginal; require a "
                               "real Sharpe for a pool alpha to pass.")
    b_health.add_argument("--limit", type=int, default=8)
    b_health.add_argument("--min-overlap", type=int, default=MIN_PORTFOLIO_OVERLAP, dest="min_overlap")
    b_health.add_argument("--registry", default=None)
    b_health.bind_handler("brief.cmd_health")

    b_indep = book_sub.add_parser(
        "independence",
        help="Are the book's alphas one bet or many, calm and stressed?",
        description="Pairwise correlations over the full sample, the worst decile of book "
                    "days and the best decile, plus an effective-bet count. Full-sample "
                    "independence is not independence when the book is losing.")
    b_indep.add_argument("--threshold", type=float, default=0.7)
    b_indep.add_argument("--registry", default=None)
    b_indep.bind_handler("independence.cmd_independence")

    b_marg = book_sub.add_parser(
        "marginal",
        help="Slope vs the book's actual change.",
        description="Reports the theoretical marginal S_a - rho*S_B next to the Sharpe the "
                    "book actually moves by when the alpha is added equal-weight. The two "
                    "differ, and only the second one happened.")
    b_marg.add_argument("alpha_id")
    b_marg.add_argument("--registry", default=None)
    b_marg.bind_handler("independence.cmd_marginal")

    pyr_p = book_sub.add_parser(
        "pyramids",
        help="Sync and inspect official BRAIN pyramid counts, multipliers, and Consultant OS alpha scope.",
    )
    pyr_sub = pyr_p.add_subparsers(dest="pyramids_action", required=True, parser_class=JsonArgumentParser)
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

    osm_p = book_sub.add_parser(
        "osmosis",
        help="Audit, plan, and atomically apply Combined Osmosis Performance (COP) 100,000-point allocations.",
    )
    osm_p.add_argument("--text", action="store_true", help="Include human-readable tabular summary in `formatted_text`.")
    osm_sub = osm_p.add_subparsers(dest="osmosis_action", required=True, parser_class=JsonArgumentParser)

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


def add_ledger_and_shelf_commands(sub):
    """Register `ledger` and `shelf` subcommands on the root subparser."""
    ledger_parser = sub.add_parser(
        "ledger", help="Record, query, compare, ablate, breed, and analyze the durable local research ledger.",
        description="List, label, query, compare, ablate, breed, and relate recorded research offline. "
                    "Only `record` and `sync` contact BRAIN; neither ever runs a simulation.")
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
        "fmt",
        help="Format a FASTEXPR expression/draft spec, or reformat stored ledger expressions.",
        description="Pass TARGET (a native FASTEXPR string or draft spec JSON, optionally with `--write`) "
                    "to format an expression/spec; omit TARGET to reformat `alpha-registry.jsonl` while "
                    "preserving canonical `expression_hash` identity.")
    l_fmt.add_argument("target", nargs="?", default=None,
                       help="Optional FASTEXPR expression or draft spec JSON (omit to format ledger).")
    l_fmt.add_argument("--write", action="store_true",
                       help="Write verified formatting changes to a draft spec JSON in place.")
    l_fmt.add_argument("--registry", default=None)
    l_fmt.add_argument("--dry-run", action="store_true", dest="dry_run",
                       help="Preview ledger formatting without writing `alpha-registry.jsonl`.")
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

    l_ask = ledger_sub.add_parser(
        "ask",
        help="Query the local ledger: filter, group, summarise, correlate.",
        description="Filter ledger entries, group statistics, measure within-panel slopes, "
                    "or correlate cached PnL without network requests.")
    l_ask.add_argument("--where", default="",
                       help="Comma list of field=value / field!=value; fields: " +
                            ", ".join(alpha_registry.QUERY_FIELDS) +
                            " plus check=NAME:RESULT and has=metrics|pnl|checks.")
    l_ask.add_argument("--by", default=None,
                       help="Grouping axis; one of " + ", ".join(alpha_registry.QUERY_FIELDS) + ".")
    l_ask.add_argument("--stat", default="n",
                       help="Comma list: n, floor_share, median:METRIC, mean:METRIC, "
                            "p25:METRIC, p75:METRIC, min:METRIC, max:METRIC.")
    l_ask.add_argument("--panel", default="",
                       help="Comma list of metrics whose within-panel slope against numeric --by is reported.")
    l_ask.add_argument("--factor-ids", default=None,
                       help="Comma-separated ids whose average PnL becomes a factor; every "
                            "matched entry is correlated against it.")
    l_ask.add_argument("--factor-where", default=None,
                       help="Build the factor from a ledger query instead of --factor-ids.")
    l_ask.add_argument("--factor-threshold", type=float, default=0.8,
                       help="|r| at or above this counts as a variant of the factor (default 0.8).")
    l_ask.add_argument("--matrix", default=None, choices=["corr"],
                       help="Pairwise correlation over cached PnL of matched entries.")
    l_ask.add_argument("--matrix-within", default="expr",
                       choices=["none", "expr", "family", "neutralization"],
                       help="Restrict matrix pairs to entries sharing this key.")
    l_ask.add_argument("--min-overlap", type=int, default=200,
                       help="Shared trading days required for each correlation pair.")
    l_ask.add_argument("--list", action="store_true",
                       help="Include one line per matched entry.")
    l_ask.add_argument("--limit", type=int, default=20,
                       help="Maximum listed entries or correlation pairs.")
    l_ask.add_argument("--registry", default=None)
    l_ask.bind_handler("ledger.cmd_ask")

    l_cmp = ledger_sub.add_parser(
        "compare",
        help="Find and compare saved research batches using training evidence.",
        description="Read explicit result files or discover matching batches in the research "
                    "directory. Select the latest files and inspect labelled train metrics "
                    "without globbing or parsing JSON in a separate script.")
    l_cmp.add_argument("files", nargs="*", help="Explicit result JSON paths, or - for stdin.")
    l_cmp.add_argument("--match", action="append", default=[], metavar="GLOB",
                       help="Find result files under the research directory; quote the glob. Repeatable.")
    l_cmp.add_argument("--latest", nargs="?", type=int, const=1, default=None, metavar="N",
                       help="Read only the newest N matching files by modification time (1 when omitted).")
    l_cmp.add_argument("--min-fitness", type=float, default=None)
    l_cmp.add_argument("--sort", default=None,
                       choices=["none", "fitness", "sharpe", "turnover", "returns", "id"],
                       help="Train sort (default fitness); frozen validation retains saved order.")
    l_cmp.add_argument("--frozen", action="store_true",
                       help="Validate --selection without filtering or reordering on test evidence.")
    l_cmp.add_argument("--contributions", action="store_true",
                       help="Also compute per-leg contributions from ablate labels.")
    l_cmp.add_argument("--per-file", action="store_true",
                       help="Report contributions per input file so identically named ablation arms stay separate.")
    _add_selection_args(l_cmp)
    _add_cost_args(l_cmp)
    l_cmp.add_argument("--summary", action="store_true",
                       help="Show bounded evidence rows with run identity, scope and missing evidence.")
    l_cmp.add_argument("--format", choices=("json", "markdown"), default="json",
                       help="Include a Markdown table inside the JSON result; missing evidence stays unknown.")
    l_cmp.bind_handler("exp_compare.cmd_compare")

    l_abl = ledger_sub.add_parser(
        "ablate",
        help="Generate leave-one-out and solo variants of a composite (no quota).",
        description="Answer 'does this leg earn its place?' with one batch "
                    "instead of hand-writing each variant. Writes a research "
                    "file; run it with `propose`, then read it back with "
                    "`ledger compare --contributions`.")
    l_abl.add_argument("file", nargs="?",
                       help="Research file (JSON) holding the composite. Omit with --expr.")
    l_abl.add_argument("--expr", default=None,
                       help="Composite expression: 'a = ...; b = ...; a + b'.")
    l_abl.add_argument("--ids", default=None,
                       help="Comma-separated ledger ids: write one ablation file per alpha.")
    l_abl.add_argument("--out-dir", default=None,
                       help="With --ids, write <id>.json here (default: the research dir).")
    l_abl.add_argument("--modes", default="full,loo,solo",
                       help="Comma list from full, loo, solo (default all three).")
    _add_settings_args(l_abl)
    l_abl.add_argument("--out", default=None,
                       help="Write the research file here instead of only reporting it.")
    l_abl.bind_handler("exp_compare.cmd_ablate")

    l_breed = ledger_sub.add_parser(
        "breed",
        help="Draft a paired offspring spec JSON from a completed run ID or batch file.")
    l_breed.add_argument("source", metavar="RUN_ID_OR_FILE")
    l_breed.add_argument("--out", required=True, metavar="SPEC", help="Output path for the draft spec.")
    l_breed.add_argument("--seed", required=True, type=int, help="Random seed for parent pairing.")
    l_breed.add_argument("--limit", required=True, type=_positive_count, help="Max offspring per stratum.")
    l_breed.bind_handler("brief.cmd_breed")

    l_pairs = ledger_sub.add_parser(
        "pairs", help="Screen cached alphas for a combination worth simulating.",
        description="For every pair of non-book alphas with cached PnL, builds the "
                    "equal-weight composite, and keeps it only if it stays under the "
                    "self-correlation gate against every book alpha. Offline.")
    l_pairs.add_argument("--min-leg-sharpe", type=float, default=0.7,
                         dest="min_leg_sharpe",
                         help="Ignore legs weaker than this in absolute Sharpe.")
    l_pairs.add_argument("--max-leg-sharpe", type=float, default=2.0,
                         dest="max_leg_sharpe",
                         help="Ignore legs above this: they do not need a partner.")
    l_pairs.add_argument("--max-book-rho", type=float, default=0.7, dest="max_book_rho",
                         help="Reject pairs whose composite correlates above this with any book alpha.")
    l_pairs.add_argument("--min-composite-sharpe", type=float, default=1.25,
                         dest="min_composite_sharpe")
    l_pairs.add_argument("--min-marginal", type=float, default=None, dest="min_marginal",
                         help="Keep only pairs whose composite beats the book as a whole.")
    l_pairs.add_argument("--min-support-ratio", type=float, default=None,
                         dest="min_support_ratio",
                         help="Keep pairs whose legs hold comparable numbers of names.")
    l_pairs.add_argument("--plain-legs", action="store_true", dest="plain_legs",
                         help="Keep only pairs whose legs are plain signals.")
    l_pairs.add_argument("--rank", choices=("sharpe", "marginal"), default="sharpe",
                         help="Order the kept pairs by their own Sharpe or by marginal value.")
    l_pairs.add_argument("--limit", type=int, default=12)
    l_pairs.add_argument("--registry", default=None)
    l_pairs.bind_handler("pairs.cmd_pairs")

    l_legs = ledger_sub.add_parser(
        "legs", help="Did a composite behave like the sum of its legs? (cached PnL only)",
        description="Sums the cached daily PnL of the legs with the given weights and "
                    "compares that Sharpe to the composite's.")
    l_legs.add_argument("--leg", action="append", metavar="ID[:WEIGHT]",
                        help="Leg alpha id with optional weight (default equal).")
    l_legs.add_argument("--residual", action="store_true",
                        help="Fit r_composite ~ a*r_leg1 + b*r_leg2 and report calibrated residual.")
    l_legs.add_argument("--composite", default=None, metavar="ID",
                        help="The simulated composite to compare against.")
    l_legs.add_argument("--registry", default=None)
    l_legs.bind_handler("legs.cmd_legs")

    l_prune = ledger_sub.add_parser(
        "prune", help="Drop cached results that fail today's bar (dry run by default).",
        description="Reads <research>/prune-criteria.json so a changed requirement is a "
                    "file edit, not a code change. Book members, submitted alphas and "
                    "anything listed in `protect` are never touched.")
    l_prune.add_argument("--apply", action="store_true",
                         help="Delete the files. Without this nothing is written.")
    l_prune.add_argument("--criteria", default=None, metavar="PATH",
                         help="Criteria file (default <research>/prune-criteria.json).")
    l_prune.add_argument("--set", action="append", metavar="KEY=VALUE",
                         help="Override one criterion, e.g. --set min_fitness=1.2.")
    l_prune.add_argument("--show-criteria", action="store_true", dest="show_criteria",
                         help="Print the criteria in force and stop.")
    l_prune.add_argument("--limit", type=int, default=20)
    l_prune.add_argument("--registry", default=None)
    l_prune.bind_handler("prune.cmd_prune")

    l_views = ledger_sub.add_parser(
        "views",
        help="Who looked at test-period numbers, when, and for which alphas.",
        description="Reads the append-only log of validation views and their frozen selection identity.")
    l_views.add_argument("--alpha", default=None, help="Only entries naming this alpha id.")
    l_views.add_argument("--limit", type=int, default=50)
    l_views.bind_handler("brief.cmd_views")

    l_bench = ledger_sub.add_parser(
        "benchmark",
        help="Internal fitness vs the platform's.",
        description="Discount platform Fitness using train-Sharpe priors, the book "
                    "delta and block retention, or pass `--replay-gates` to measure "
                    "zero-network survivor recall & false-rejection rates of `presim_gate`, "
                    "`prior_ranker`, and `crowd_proxy` on historical `alpha-registry.jsonl` samples.")
    l_bench.add_argument("--batch", default=None, metavar="BATCH_JSON")
    l_bench.add_argument("--ids", nargs="+", default=None, metavar="ID")
    l_bench.add_argument("--criteria", default=None,
                         help="Weights file (default: built-in priors).")
    l_bench.add_argument("--registry", default=None)
    l_bench.add_argument("--replay-gates", action="store_true", dest="replay_gates",
                         help="Run zero-network Replay Benchmark measuring recall & false-rejection on historical 0-FAIL + low-PROD alphas.")
    l_bench.add_argument("--asof", default=None,
                         help="Optional ISO-8601 cutoff timestamp for point-in-time replay.")
    l_bench.add_argument("--region", default=None,
                         help="Filter replay cohort to one region (e.g. USA, EUR, GLB).")
    l_bench.add_argument("--track", default=None, choices=["regular", "pyramid", "pp", "osmosis", "super"],
                         help="Track rules to test during `--replay-gates`.")
    l_bench.add_argument("--max-ops", type=int, default=8, dest="max_ops",
                         help="Maximum charged operator cap for `--replay-gates` (default 8).")
    l_bench.add_argument("--prod-max", type=float, default=0.70, dest="prod_max",
                         help="Observed PROD correlation threshold defining low-PROD survivors (default 0.70).")
    l_bench.add_argument("--include-beliefs", action="store_true", dest="include_beliefs",
                         help="Also apply current active SQLite `beliefs` during historical gate replay.")
    l_bench.add_argument("--limit", type=_positive_count, default=None,
                         help="Optional cap on most recent replay cohort entries.")
    l_bench.bind_handler("benchmark.cmd_benchmark")
    _add_selection_args(l_bench, freeze=False)
    _add_cost_args(l_bench)

    l_bel = ledger_sub.add_parser(
        "beliefs",
        help="Inspect, record, or reopen SQLite epistemic beliefs (`workspace.db` `beliefs`).",
        description="Track falsified/no_go/saturated (scope, dataset, skeleton_hash) directions and machine-verifiable reopen_when triggers.")
    bel_sub = l_bel.add_subparsers(dest="belief_action", required=True, parser_class=JsonArgumentParser)
    bel_list = bel_sub.add_parser("list", help="List epistemic beliefs and evaluate reopen_when triggers.")
    bel_list.add_argument("--status", default="ACTIVE", choices=["ACTIVE", "REOPENED", "SUPERSEDED", "ALL"])
    bel_list.add_argument("--region", default=None)
    bel_list.add_argument("--dataset", default=None)
    bel_list.add_argument("--family", default=None)
    bel_list.add_argument("--verdict", default=None, choices=sorted(workspace_db.VALID_BELIEF_VERDICTS))
    bel_list.add_argument("--limit", type=_positive_count, default=100)
    bel_list.bind_handler("epistemic.cmd_ledger_beliefs")

    bel_add = bel_sub.add_parser("add", help="Record or update an epistemic belief in `workspace.db`.")
    bel_add.add_argument("--scope", default=None, help="Canonical REGION/UNIVERSE/D{delay} scope.")
    bel_add.add_argument("--region", default="")
    bel_add.add_argument("--universe", default="")
    bel_add.add_argument("--delay", type=int, default=-1)
    bel_add.add_argument("--dataset", default="", help="Dataset ID (empty applies across datasets for skeleton/family).")
    bel_add.add_argument("--expression", default=None, help="Expression whose AST skeleton_hash should be bound.")
    bel_add.add_argument("--skeleton-hash", default="", dest="skeleton_hash")
    bel_add.add_argument("--family", default=None)
    bel_add.add_argument("--verdict", default="falsified", choices=sorted(workspace_db.VALID_BELIEF_VERDICTS))
    bel_add.add_argument("--reason", default=None)
    bel_add.add_argument("--run-ids", nargs="*", default=[], dest="run_ids")
    bel_add.add_argument("--alpha-ids", nargs="*", default=[], dest="alpha_ids")
    bel_add.add_argument("--reopen-when", default=None, dest="reopen_when",
                         help='JSON object of machine-verifiable reopen triggers, e.g. \'{"any_labs_resolved_for_dataset": true}\'.')
    bel_add.bind_handler("epistemic.cmd_ledger_beliefs")

    bel_reopen = bel_sub.add_parser("reopen", help="Mark an epistemic belief as REOPENED.")
    bel_reopen.add_argument("belief_id")
    bel_reopen.add_argument("--reason", default=None)
    bel_reopen.bind_handler("epistemic.cmd_ledger_beliefs")

    l_lease = ledger_sub.add_parser(
        "leases",
        help="Manage TTL multi-agent scope leases (`workspace.db` `scope_leases`).",
        description="Coordinate parallel Field Scout and Wave subagents so they do not collide on the same dataset scope.")
    lease_sub = l_lease.add_subparsers(dest="lease_action", required=True, parser_class=JsonArgumentParser)
    lease_list = lease_sub.add_parser("list", help="List active scope leases.")
    lease_list.add_argument("--region", default=None)
    lease_list.add_argument("--universe", default=None)
    lease_list.add_argument("--delay", type=int, default=None)
    lease_list.add_argument("--owner", default=None)
    lease_list.add_argument("--include-expired", action="store_true", dest="include_expired")
    lease_list.add_argument("--limit", type=_positive_count, default=100)
    lease_list.bind_handler("epistemic.cmd_ledger_leases")

    lease_acq = lease_sub.add_parser("acquire", help="Acquire or renew a TTL lease on (region, universe, delay, dataset).")
    lease_acq.add_argument("--region", required=True)
    lease_acq.add_argument("--universe", required=True)
    lease_acq.add_argument("--delay", type=int, default=1)
    lease_acq.add_argument("--dataset", required=True)
    lease_acq.add_argument("--owner", default=None, help="Owner identifier (default cli:<pid>).")
    lease_acq.add_argument("--ttl", type=float, default=1800.0, help="Lease TTL in seconds (default 1800).")
    lease_acq.add_argument("--run-id", default=None, dest="run_id")
    lease_acq.add_argument("--note", default=None)
    lease_acq.bind_handler("epistemic.cmd_ledger_leases")

    lease_rel = lease_sub.add_parser("release", help="Release scope leases by key, dataset, or owner.")
    lease_rel.add_argument("--lease-key", default=None, dest="lease_key")
    lease_rel.add_argument("--region", default=None)
    lease_rel.add_argument("--universe", default=None)
    lease_rel.add_argument("--delay", type=int, default=None)
    lease_rel.add_argument("--dataset", default=None)
    lease_rel.add_argument("--owner", default=None)
    lease_rel.bind_handler("epistemic.cmd_ledger_leases")

    shelf_p = sub.add_parser("shelf", help="Inspect, add, drop, or plan independent submissions from SQLite shelf.")
    shelf_sub = shelf_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)
    s_list = shelf_sub.add_parser("list", help="Show shelved candidates and staleness.")
    s_list.add_argument("--buffer", default=None)
    s_list.add_argument("--registry", default=None)
    s_list.add_argument("--alpha-type", choices=["REGULAR", "SUPER", "ALL"], type=str.upper, default="REGULAR",
                        dest="alpha_type",
                        help="Filter the embedded submission_plan by alpha type (default REGULAR).")
    s_list.add_argument("--exclude-datasets", nargs="+", default=None, dest="exclude_datasets",
                        help="Exclude shelved alphas referencing any of these dataset IDs (e.g. cn_stock_sentiment).")
    s_list.add_argument("--exclude-banned", action="store_true", dest="exclude_banned",
                        help="Exclude known banned/survivorship/discontinued datasets (cn_stock_sentiment, china_stock_funda, etc.).")
    s_list.add_argument("--only-open-pyramids", action="store_true", dest="only_open_pyramids",
                        help="Keep only shelved alphas targeting non-LIT (<3/3) pyramids.")
    s_list.add_argument("--max-ops", type=_positive_count, default=None, dest="max_ops",
                        help="Exclude shelved alphas exceeding this FASTEXPR operator count.")
    s_list.add_argument("--no-groups", action="store_true", dest="no_groups",
                        help="Exclude shelved alphas containing in-expression group_* operators or grouping fields (0G).")
    _add_cost_args(s_list)
    s_list.bind_handler("buffer_cmd.cmd_buffer_list")
    s_plan = shelf_sub.add_parser("plan", help="Plan a maximum-weight independent submission subset.")
    s_plan.add_argument("--buffer", default=None)
    s_plan.add_argument("--registry", default=None)
    s_plan.add_argument("--alpha-type", choices=["REGULAR", "SUPER", "ALL"], type=str.upper, default="REGULAR",
                        dest="alpha_type",
                        help="Candidate alpha type to schedule (`REGULAR` default, `SUPER`, or `ALL`).")
    s_plan.add_argument("--max-correlation", type=float, default=0.70,
                        help="Exclude pairs with absolute train correlation at or above this limit (0, 1].")
    s_plan.add_argument("--weight-basis", choices=["auto", "delta_v_book", "train_sharpe"], default="auto",
                        dest="weight_basis",
                        help="Candidate weight basis (`auto` uses `delta_v_book` when Consultant/pyramid state exists).")
    s_plan.add_argument("--daily-quota", type=_positive_count, default=None, dest="daily_quota",
                        help="Optional daily submission slot cap for submodular greedy sequencing.")
    s_plan.add_argument("--exclude-datasets", nargs="+", default=None, dest="exclude_datasets",
                        help="Exclude shelved alphas referencing any of these dataset IDs (e.g. cn_stock_sentiment).")
    s_plan.add_argument("--exclude-banned", action="store_true", dest="exclude_banned",
                        help="Exclude known banned/survivorship/discontinued datasets (cn_stock_sentiment, china_stock_funda, etc.).")
    s_plan.add_argument("--only-open-pyramids", action="store_true", dest="only_open_pyramids",
                        help="Keep only shelved alphas targeting non-LIT (<3/3) pyramids.")
    s_plan.add_argument("--max-ops", type=_positive_count, default=None, dest="max_ops",
                        help="Exclude shelved alphas exceeding this FASTEXPR operator count.")
    s_plan.add_argument("--no-groups", action="store_true", dest="no_groups",
                        help="Exclude shelved alphas containing in-expression group_* operators or grouping fields (0G).")
    _add_cost_args(s_plan)
    s_plan.bind_handler("buffer_cmd.cmd_shelf_plan")
    s_add = shelf_sub.add_parser(
        "add",
        help="Run live preflight + recency gate and shelve passing GO candidates directly into workspace.db.")
    s_add.add_argument("alpha_id", nargs="+", help="One or more completed FULL candidate alpha IDs.")
    s_add.add_argument("--track", choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS", "SUPER"],
                       type=str.upper, default=None)
    s_add.add_argument("--idea", default=None,
                       help="Economic hypothesis used to compose & apply the 3-part Power Pool description.")
    s_add.add_argument("--rationale", "--data-rationale", dest="rationale", default=None)
    s_add.add_argument("--operator-rationale", default=None, dest="operator_rationale")
    s_add.add_argument("--min-retention", type=float, default=0.50, dest="min_retention",
                       help="Minimum recent-year / prior-train Sharpe retention ratio (default 0.50; 0 disables).")
    s_add.add_argument("--require-cluster", action="store_true", dest="require_cluster")
    s_add.add_argument("--high-turnover", action="store_true", dest="high_turnover")
    s_add.add_argument("--name", default=None)
    s_add.add_argument("--category", choices=["ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME"],
                       type=str.upper, default=None)
    s_add.add_argument("--tags", nargs="+", default=None)
    s_add.add_argument("--note", default=None)
    s_add.add_argument("--buffer", default=None)
    s_add.add_argument("--seeds", default=None)
    _add_max_wait_arg(s_add, default=180.0, help_text="Maximum wait seconds for live platform checks.")
    _add_session_args(s_add)
    s_add.bind_handler("buffer_cmd.cmd_shelf_add")
    s_drop = shelf_sub.add_parser("drop", help="Drop one or more open candidates from the SQLite shelf.")
    s_drop.add_argument("alpha_id", nargs="+", help="Candidate alpha IDs to drop.")
    s_drop.add_argument("--reason", default=None, help="Audit reason recorded on the drop event.")
    s_drop.add_argument("--buffer", default=None)
    s_drop.bind_handler("buffer_cmd.cmd_shelf_drop")
    s_imp = shelf_sub.add_parser(
        "import-vault",
        help="Migrate legacy prize-pool-vault.json GO candidates into SQLite workspace.db.")
    s_imp.add_argument("vault", nargs="?", default=None,
                       help="Path to prize-pool-vault.json (default <research_dir>/prize-pool-vault.json).")
    s_imp.add_argument("--buffer", default=None)
    s_imp.add_argument("--registry", default=None)
    s_imp.add_argument("--fetch-missing-pnl", action="store_true", dest="fetch_missing_pnl",
                       help="Hydrate any missing daily PnL series from BRAIN read-only API before importing.")
    s_imp.add_argument("--archive", action="store_true",
                       help="Move migrated prize-pool-vault.json (and legacy JSONL shelf files) into <research_dir>/archive/.")
    _add_session_args(s_imp)
    s_imp.bind_handler("buffer_cmd.cmd_shelf_import_vault")
    s_sync = shelf_sub.add_parser("sync", help="Refresh shelf status from live platform alpha records.")
    s_sync.add_argument("--buffer", default=None)
    s_sync.add_argument("--all", action="store_true",
                        help="Also re-sync consumed and dropped shelf history.")
    s_sync.add_argument("--workers", type=_positive_count, default=4,
                        help="Parallel fetch workers (1..8, default 4).")
    _add_session_args(s_sync)
    s_sync.bind_handler("buffer_cmd.cmd_shelf_sync")


def add_superalpha_and_ra_commands(sub):
    """Register SuperAlpha (`super`) and Region Agnostic (`ra`) subcommands."""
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
    su_sel.add_argument("--optimize", action="store_true",
                        help="Run offline projected crowding-constrained combo solver over candidate PnLs.")
    su_sel.add_argument("--offline", action="store_true",
                        help="Use cached regional active Regulars / `--ids` without querying BRAIN.")
    su_sel.add_argument("--ids", default=None,
                        help="Comma-separated candidate Regular Alpha IDs to optimize offline.")
    su_sel.add_argument("--target-prod", type=float, default=0.65, dest="target_prod",
                        help="Target upper bound on predicted synthetic PROD correlation (default 0.65).")
    su_sel.add_argument("--max-turnover", type=float, default=0.25, dest="max_turnover",
                        help="Soft daily turnover ceiling (fraction, default 0.25 = 25%%).")
    su_sel.add_argument("--min-days", type=int, default=60, dest="min_days",
                        help="Minimum overlapping daily PnL observations required (default 60).")
    su_sel.add_argument("--apply-tag", nargs="?", const="AUTO", default=None, dest="apply_tag",
                        help="Sync tag onto optimized selected legs on BRAIN (default `sa_opt_<region>`) "
                             "for deterministic `own && in(tags, ...)` selection.")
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
    su_rdy.add_argument("--optimize", action="store_true",
                        help="Also run projected crowding-constrained combo solver on each region's Regular pool.")
    su_rdy.add_argument("--target-prod", type=float, default=0.65, dest="target_prod",
                        help="Target upper bound on predicted synthetic PROD correlation when `--optimize` is set.")
    su_rdy.add_argument("--max-turnover", type=float, default=0.25, dest="max_turnover",
                        help="Soft daily turnover ceiling (fraction) when `--optimize` is set.")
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


def add_wave_and_gm_commands(sub):
    """Register unified `wave` (`run`, `gate`, `harvest`) and `gm` suite subcommands."""
    wave_p = sub.add_parser(
        "wave",
        help="Gate, rank, execute, and harvest high-throughput 10-arm multi-sim waves.")
    wave_sub = wave_p.add_subparsers(dest="subcommand", required=True, parser_class=JsonArgumentParser)

    w_run = wave_sub.add_parser(
        "run",
        help="Optionally offline-gate & prior-rank, then execute (or dry-run) a JSON wave spec across up to 8 workers.")
    w_run.add_argument("spec", help="Path to JSON wave spec ({arms: [{label, expression, settings}]}).")
    w_run.add_argument("--track", type=str.upper, default=None,
                       choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS"],
                       help="Target track for Track-Aware Physics Lint IR & L2 promotion (default REGULAR).")
    w_run.add_argument("--gate", action="store_true",
                       help="Run built-in offline Physics/GM + beliefs + prior_gate + prior_ranker before batch packing.")
    w_run.add_argument("--top", type=_positive_count, default=None,
                       help="Keep top-N ranked arms (preserving control arms) after offline gating.")
    w_run.add_argument("--max-ops", type=_positive_count, default=8, dest="max_ops",
                       help="Maximum FASTEXPR operator count when --gate/--top is enabled (default 8).")
    w_run.add_argument("--max-clones", type=_non_negative_integer, default=3, dest="max_clones",
                       help="Maximum arms per (region, field_set, skeleton) mechanism in one wave when --gate is active (default 3; 0 disables).")
    w_run.add_argument("--max-cold-arms", type=_non_negative_integer, default=4, dest="max_cold_arms",
                       help="Maximum canary arms per unproven (region, dataset) scope when --gate is active (default 4; 0 disables).")
    w_run.add_argument("--require-econ", action="store_true", dest="require_econ",
                       help="Require explicit `economic_relation` on every arm when gating.")
    w_run.add_argument("--block-lit", action="store_true", dest="block_lit",
                       help="Drop arms targeting already-LIT (>=3/3) pyramids when gating.")
    w_run.add_argument("--ignore-beliefs", action="store_true", dest="ignore_beliefs",
                       help="Bypass active SQLite `beliefs` blocks (enforced by default even without `--gate`).")
    w_run.add_argument("--respect-leases", action="store_true", dest="respect_leases",
                       help="Drop arms whose datasets are actively leased by another agent in `scope_leases`.")
    w_run.add_argument("--lease-owner", default=None, dest="lease_owner",
                       help="Current agent owner ID when checking `scope_leases`.")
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
    w_run.add_argument("--promote-top", type=_non_negative_integer, default=0, dest="promote_top",
                       help="Auto-promote top-K qualifying L1 arms (by train dV_book) into L2 state-machine runs (0 disables).")
    w_run.add_argument("--promote-min-sharpe", type=float, default=1.0, dest="promote_min_sharpe",
                       help="Minimum train Sharpe required for L1 -> L2 state-machine promotion (default 1.0).")
    w_run.add_argument("--auto-approve-full", action="store_true", dest="auto_approve_full",
                       help="Freeze train-only selection manifest and enter AUTO_FULL_VALIDATE automatically when yearly_train passes.")
    w_run.add_argument("--dry-run", action="store_true", dest="dry_run",
                       help="Run offline lint, dedup, and batch packing without submitting simulations.")
    _add_session_args(w_run)
    w_run.bind_handler("fast_wave.cmd_wave_run")

    w_gate = wave_sub.add_parser(
        "gate",
        help="Offline Physics/GM guard + beliefs + prior_gate dedup + prior_ranker UCB/delta_v_book ranker (zero HTTP).",
    )
    w_gate.add_argument("spec", help="Path to JSON wave/campaign spec.")
    w_gate.add_argument("--track", type=str.upper, default=None,
                        choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS", "SUPER"],
                        help="Target track for Track-Aware Physics Lint IR.")
    w_gate.add_argument("--top", type=_positive_count, default=None,
                        help="Keep top-N ranked arms (preserving control arms).")
    w_gate.add_argument("--max-ops", type=_positive_count, default=8, dest="max_ops",
                        help="Maximum FASTEXPR operator count (default 8).")
    w_gate.add_argument("--max-clones", type=_non_negative_integer, default=3, dest="max_clones",
                        help="Maximum arms per (region, field_set, skeleton) mechanism in one wave (default 3; 0 disables).")
    w_gate.add_argument("--max-cold-arms", type=_non_negative_integer, default=4, dest="max_cold_arms",
                        help="Maximum canary arms per unproven (region, dataset) scope (default 4; 0 disables).")
    w_gate.add_argument("--no-econ", action="store_true", dest="no_econ",
                        help="Do not require explicit `economic_relation` on every arm.")
    w_gate.add_argument("--block-lit", action="store_true", dest="block_lit",
                        help="Drop arms targeting already-LIT (>=3/3) pyramids.")
    w_gate.add_argument("--ignore-beliefs", action="store_true", dest="ignore_beliefs",
                        help="Bypass active SQLite `beliefs` blocks.")
    w_gate.add_argument("--respect-leases", action="store_true", dest="respect_leases",
                        help="Drop arms whose datasets are actively leased by another agent in `scope_leases`.")
    w_gate.add_argument("--lease-owner", default=None, dest="lease_owner",
                        help="Current agent owner ID when checking `scope_leases`.")
    w_gate.add_argument("--allow-duplicate", action="store_true", dest="allow_duplicate",
                        help="Do not drop exact duplicates found in prior_gate.")
    w_gate.add_argument("--emit", default=None, metavar="OUT_JSON",
                        help="Optional path to write the gated & ranked spec JSON.")
    w_gate.bind_handler("presim_gate.cmd_wave_gate")

    w_pack = wave_sub.add_parser(
        "pack",
        help="Declaratively expand a compact hypothesis recipe into a gated, chunk-aligned wave spec (zero HTTP).",
    )
    w_pack.add_argument("recipe", help="Path to JSON wave recipe ({name, track, blocks: [...]}).")
    w_pack.add_argument("--emit", default=None, metavar="OUT_JSON",
                        help="Output path for the generated & gated wave spec JSON.")
    w_pack.add_argument("--track", type=str.upper, default=None,
                        choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS"],
                        help="Override target track (default from recipe or PYRAMID).")
    w_pack.add_argument("--top", type=_positive_count, default=None,
                        help="Keep top-N ranked arms across all blocks.")
    w_pack.add_argument("--max-ops", type=_positive_count, default=8, dest="max_ops",
                        help="Maximum FASTEXPR operator count (default 8).")
    w_pack.add_argument("--max-clones", type=_non_negative_integer, default=3, dest="max_clones",
                        help="Maximum arms per (region, field_set, skeleton) mechanism (default 3; 0 disables).")
    w_pack.add_argument("--max-cold-arms", type=_non_negative_integer, default=4, dest="max_cold_arms",
                        help="Maximum canary arms per unproven (region, dataset) scope (default 4; 0 disables).")
    w_pack.add_argument("--block-lit", action="store_true", dest="block_lit",
                        help="Drop arms targeting already-LIT (>=3/3) pyramids.")
    w_pack.add_argument("--ignore-beliefs", action="store_true", dest="ignore_beliefs",
                        help="Bypass active SQLite `beliefs` blocks.")
    w_pack.add_argument("--respect-leases", action="store_true", dest="respect_leases",
                        help="Drop arms whose datasets are actively leased by another agent.")
    w_pack.add_argument("--lease-owner", default=None, dest="lease_owner",
                        help="Current agent owner ID when checking `scope_leases`.")
    w_pack.add_argument("--no-rank", action="store_true", dest="no_rank",
                        help="Skip GBDT prior_ranker fit for sub-second packing when keeping all diversity-gated arms.")
    w_pack.bind_handler("wave_pack.cmd_wave_pack")

    w_audit = wave_sub.add_parser(
        "audit",
        help="One-shot post-wave triage: full expected_result checks, 2023 retention, vs-book, crowd-proxy & clone check (0 /check quota).",
    )
    w_audit.add_argument("ledger", nargs="?", default=None,
                         help="Path to *_ledger.jsonl produced by `wave run`.")
    w_audit.add_argument("--ids", nargs="+", default=None,
                         help="Optional explicit alpha IDs to audit alongside or instead of a ledger file.")
    w_audit.add_argument("--region", type=str.upper, default="",
                         help="Optional region filter when reading a wave ledger.")
    w_audit.add_argument("--max-fails", type=_non_negative_integer, default=1, dest="max_fails",
                         help="Maximum ledger fail count to select for full audit (default 1: 0F + near-miss 1F).")
    w_audit.add_argument("--min-sharpe", type=float, default=1.20, dest="min_sharpe",
                         help="Minimum absolute ledger Sharpe for non-0F near-misses (default 1.20).")
    w_audit.add_argument("--min-retention", type=float, default=0.60, dest="min_retention",
                         help="Minimum last-year/prior-train Sharpe retention ratio (default 0.60; 0 disables).")
    w_audit.add_argument("--unanchored-r", type=float, default=0.40, dest="unanchored_r",
                         help="Nearest live anchor |r| floor below which candidates are flagged READY_LIVE_CANARY (default 0.40).")
    w_audit.add_argument("--top", type=_positive_count, default=15,
                         help="Maximum number of ledger candidates to audit (default 15).")
    w_audit.add_argument("--offline", action="store_true",
                         help="Zero-HTTP audit using local alpha-registry.jsonl and cached Parquet PnL only.")
    w_audit.add_argument("--workers", type=_positive_count, default=6,
                         help="Parallel read workers when fetching full alpha payloads & daily PnL (default 6, max 8).")
    _add_session_args(w_audit)
    w_audit.bind_handler("wave_audit.cmd_wave_audit")

    harv = wave_sub.add_parser(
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

    gm_p = sub.add_parser(
        "gm",
        help="Unified GrandMaster offline suite (`spec | ledger | pyramids | prior | svd | rsm`).",
    )
    gm_p.add_argument("--text", action="store_true", help="Emit aligned ASCII report/table instead of JSON envelope.")
    gm_p.add_argument("gm_args", nargs=argparse.REMAINDER,
                      help="Subcommand and arguments (spec | ledger | pyramids | prior | svd | rsm ...).")
    gm_p.bind_handler("gm_suite.cmd_gm")
