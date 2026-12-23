"""Command parsing, terminal help, and the JSON command contract."""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
from functools import cache, partial
from importlib import import_module

import alpha_registry
import field_contract
import machine_lib as ml
import research_config as config_io
import research_paths
import simulation_multi

from .runtime import VERSION, EXIT_CODES, ERROR_CODES, CliError
from .stats import MIN_PORTFOLIO_OVERLAP


def _dispatch_handler(target, args, sink):
    module_name, handler_name = target.split(".")
    module = import_module(f".{module_name}", __package__)
    return getattr(module, handler_name)(args, sink)


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Readable examples together with command-specific defaults."""

    def _get_help_string(self, action):
        if action.default is None or action.default is False or action.default in ("", argparse.SUPPRESS, []):
            return action.help or ""
        return super()._get_help_string(action)


class JsonArgumentParser(argparse.ArgumentParser):
    """The same common options and contextual errors at every command level."""

    def __init__(self, *args, common=True, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("formatter_class", HelpFormatter)
        super().__init__(*args, **kwargs)
        self.set_defaults(_parser=self)
        if common:
            _add_common_args(self)

    def bind_handler(self, target):
        """Bind a command without importing its implementation while parsing."""
        self.set_defaults(func=partial(_dispatch_handler, target))

    def add_argument(self, *args, **kwargs):
        action = super().add_argument(*args, **kwargs)
        if action.help is None:
            action.help = action.dest.replace("_", " ").capitalize() + "."
        return action

    def parse_args(self, args=None, namespace=None):
        parsed, remaining = self.parse_known_args(args, namespace)
        if remaining:
            parsed._parser.error("unrecognized arguments: %s" % " ".join(remaining))
        # argparse shares mutable defaults with the parser when a flag is absent.
        for key, value in vars(parsed).items():
            if isinstance(value, list) and value is parsed._parser.get_default(key):
                setattr(parsed, key, value.copy())
        return parsed

    def _check_value(self, action, value):
        if isinstance(action, argparse._SubParsersAction) and value not in action.choices:
            suggestions = difflib.get_close_matches(value, action.choices, n=3, cutoff=0.6)
            self.error("unknown command %r" % value, suggestions=suggestions)
        super()._check_value(action, value)

    def error(self, message, suggestions=None):
        if suggestions is None and message.startswith("unrecognized arguments:"):
            token = message.partition(":")[2].strip().split()[0]
            suggestions = difflib.get_close_matches(token, self._option_string_actions,
                                                   n=3, cutoff=0.6)
        path = self.prog.split()[1:]
        command_ref = " ".join(path)
        help_cmd = f"python research_cli.py help {command_ref}".strip()
        schema_cmd = f"python research_cli.py schema {command_ref}".strip()
        hint = f"run `{self.prog} --help`, `{help_cmd}`, or `{schema_cmd}`"
        if suggestions:
            hint = "did you mean %s? %s" % (", ".join(suggestions), hint)
        error = CliError("USAGE", message, hint,
                         {"command_path": path, "usage": self.format_usage().strip(),
                          "suggestions": suggestions or []})
        error.command = path[0] if path else "help"
        raise error


def _add_common_args(parser):
    group = parser.add_argument_group("Output and workspace (accepted at every level)")
    group.add_argument("--save", metavar="PATH", default=argparse.SUPPRESS,
                       help="Atomically save the same JSON document as stdout; '-' means stdout only.")
    group.add_argument("--compact", action="store_true", default=argparse.SUPPRESS,
                       help="Write JSON on one line.")
    group.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS,
                       help="Suppress progress on stderr; errors are still reported.")
    group.add_argument("--research-dir", metavar="PATH", default=argparse.SUPPRESS,
                       help="Use this research directory for this invocation, overriding BRAIN_RESEARCH_DIR.")


def _add_session_args(parser, *, reference=False):
    parser.add_argument("--no-cache", action="store_true",
                        help=("Bypass the response cache and re-authenticate." if reference else
                              "Ignore the cached session and re-authenticate."))
    parser.add_argument("--relogin", action="store_true",
                        help=("Refresh the response with a fresh login." if reference else
                              "Force a fresh login even if the cache looks valid."))
    cached = "reference content" if reference else "catalog metadata"
    cache_name = "reference cache" if reference else "catalog cache"
    parser.add_argument("--meta-max-age", type=_non_negative_seconds, default=None,
                        metavar="SECONDS",
                        help=f"Accept cached {cached} up to this age "
                             f"(default 86400; 0 disables the {cache_name}).")
    parser.add_argument("--refresh-meta", action="store_true",
                        help=f"Ignore cached {cached} and refetch it.")


def _non_negative_seconds(value):
    """Seconds for TTL-style options, where 0 is meaningful (means "disabled")."""
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(
            "must be a finite number of seconds, zero or greater"
        )
    return seconds


def _cost_bps(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("cost must be a number of basis points") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("cost must be finite and non-negative")
    return number


def _add_cost_args(parser):
    parser.add_argument("--cost-bps", nargs="+", type=_cost_bps, default=None, metavar="BPS",
                        help="One-way cost scenarios per dollar traded; reports net margin, "
                             "not an inferred daily cost path or net Sharpe.")


def _add_selection_args(parser, freeze=True):
    if freeze:
        parser.add_argument("--freeze", default=None, metavar="PATH",
                            help="Save an immutable training selection and its evidence.")
    parser.add_argument("--selection", default=None, metavar="PATH",
                        help="Frozen training choice; validation preserves its candidates and order.")


def _positive_seconds(value):
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError(
            "must be a finite number of seconds greater than zero"
        )
    return seconds


def _non_negative_integer(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def _positive_count(value):
    number = _non_negative_integer(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _setting_assignment(value):
    key, separator, raw = value.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError("expected NAME=VALUE")

    def invalid_constant(token):
        raise ValueError("non-finite JSON constant %s" % token)

    try:
        parsed = json.loads(raw, parse_constant=invalid_constant)
        json.dumps(parsed, allow_nan=False)
    except json.JSONDecodeError as exc:
        if raw.lstrip().startswith(("{", "[", '"')):
            raise argparse.ArgumentTypeError("invalid JSON setting value") from exc
        parsed = raw
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return key.strip(), parsed


def _add_concurrency_args(parser, default=None):
    parser.add_argument("--batch-size", dest="concurrency", type=_positive_count, default=default,
                        help="Requested simulation concurrency. Published account limits take precedence; "
                             "unpublished capacity uses a reported local policy, not a claimed platform allowance.")


def _add_multi_size_arg(parser):
    parser.add_argument("--multi-size", type=int, choices=range(2, simulation_multi.MAX_CHILDREN + 1),
                        help="Opt in to native BRAIN Multi with up to this many Alphas per request. "
                             "Requires MULTI_SIMULATION; the size is kept for resume.")


def _add_settings_args(parser):
    parser.add_argument("--region", type=str.upper,
                        help="BRAIN region token; live account metadata determines availability.")
    parser.add_argument("--universe", type=str.upper, help="Universe, e.g. TOP3000.")
    parser.add_argument("--instrument-type", type=str.upper,
                        help="BRAIN instrument type.")
    parser.add_argument("--neutralization", type=str.upper,
                        help="Neutralization token; validated by machine_lib, with availability decided by BRAIN.")
    parser.add_argument("--decay", type=int,
                        help="Default decay for alphas that do not set their own.")
    parser.add_argument("--delay", type=_non_negative_integer,
                        help="Non-negative delay; allowed values come from the current account.")
    parser.add_argument("--truncation", type=float,
                        help="Truncation, e.g. 0.08.")
    parser.add_argument("--pasteurization", type=str.upper)
    parser.add_argument("--nan-handling", type=str.upper)
    parser.add_argument("--test-period", type=str.upper, help="e.g. P0Y, P1Y, P2Y.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", dest="quick_mode",
                            help="Shortcut for --setting simulationMode=QUICK.")
    mode_group.add_argument("--full", action="store_true", dest="full_mode",
                            help="Shortcut for --setting simulationMode=FULL.")
    parser.add_argument("--setting", action="append", type=_setting_assignment, default=None,
                        metavar="NAME=VALUE", help="Additional platform setting; repeatable. "
                        "Values accept JSON or unquoted text. Conflicting explicit flags are rejected.")


def _add_reference_commands(sub):
    def add(group, name, target, help_text):
        command = group.add_parser(name, help=help_text)
        _add_session_args(command, reference=True)
        command.add_argument("--offline", action="store_true",
                             help="Read only a fresh cache entry for the current account. "
                                  "A cache miss returns NOT_FOUND without a network request. "
                                  "Incompatible with --refresh-meta, --no-cache and --relogin.")
        command.bind_handler(target)
        return command

    def paginate(command, *, cursor=False):
        command.add_argument("--limit", type=int, default=10, help="Items per response.")
        if cursor:
            command.add_argument("--cursor", help="Continue from pagination.after_cursor.")
        else:
            command.add_argument("--page", type=int, default=1, help="Page number.")

    docs = sub.add_parser("docs", help="Read official BRAIN documentation and Help Center articles.")
    docs_sub = docs.add_subparsers(dest="subcommand", metavar="<action>", parser_class=JsonArgumentParser)
    docs_list = add(docs_sub, "list", "docs_reader.cmd_docs_list", "List BRAIN documentation by category.")
    docs_list.add_argument("--query", help="Filter category titles, page titles and IDs.")
    docs_list.add_argument("--summary", action="store_true", help="Return a flat list of page IDs, titles and links.")
    docs_get = add(docs_sub, "get", "docs_reader.cmd_docs_get", "Read a BRAIN documentation page by ID or keyword.")
    page = docs_get.add_mutually_exclusive_group(required=True)
    page.add_argument("slug", nargs="?", metavar="PAGE_ID", help="Page ID from docs list.")
    page.add_argument("--query", help="Read the unique page matching this title or keyword.")
    docs_get.add_argument("--text", action="store_true", help="Return readable text instead of original content blocks.")
    articles = add(docs_sub, "articles", "reference.cmd_docs_articles", "List English Help Center articles in a category.")
    articles.add_argument("category_id", help="Numeric ID from the Help Center category link.")
    paginate(articles)
    article = add(docs_sub, "article", "reference.cmd_docs_article", "Read a Help Center article's HTML body.")
    article.add_argument("article_id", help="Numeric ID from the Help Center article link.")
    docs_categories = add(docs_sub, "categories", "reference.cmd_docs_categories", "List Help Center categories.")
    paginate(docs_categories)
    docs_sections = add(docs_sub, "sections", "reference.cmd_docs_sections", "List Help Center sections.")
    paginate(docs_sections)
    docs_search = add(docs_sub, "search", "reference.cmd_docs_search", "Search every Help Center article by keyword.")
    docs_search.add_argument("query", help="Search phrase.")
    paginate(docs_search)

    forum = sub.add_parser("forum", help="Search and read the signed-in BRAIN community.")
    forum_sub = forum.add_subparsers(dest="subcommand", metavar="<action>", parser_class=JsonArgumentParser)
    topics = add(forum_sub, "topics", "reference.cmd_forum_topics", "List forum topics visible to this account.")
    paginate(topics, cursor=True)
    search = add(forum_sub, "search", "reference.cmd_forum_search", "Search forum posts by relevance.")
    search.add_argument("query", help="Search phrase.")
    paginate(search)
    post = add(forum_sub, "get", "reference.cmd_forum_get", "Read a forum post's HTML body.")
    post.add_argument("post_id", help="Numeric ID from the forum post link.")
    comments = add(forum_sub, "comments", "reference.cmd_forum_comments", "Read forum comments and their HTML bodies.")
    comments.add_argument("post_id", help="Numeric ID from the forum post link.")
    paginate(comments, cursor=True)
    publish = add(forum_sub, "publish", "reference.cmd_forum_publish",
                  "Publish one forum post from an HTML file (dry run unless --confirm).")
    publish.add_argument("--topic-id", required=True, help="Numeric topic ID from `forum topics`.")
    publish.add_argument("--title", required=True, help="Post title.")
    publish.add_argument("--html-file", required=True, help="UTF-8 file holding the HTML body.")
    publish.add_argument("--confirm", action="store_true",
                         help="Actually publish. Without it the payload is only summarised.")
    session = add(forum_sub, "session", "reference.cmd_forum_session",
                  "Check the Support session and CSRF token, redacted.")
    topic = add(forum_sub, "topic", "reference.cmd_forum_topic", "Read one forum topic's own record.")
    topic.add_argument("topic_id", help="Numeric topic ID from `forum topics`.")
    latest = add(forum_sub, "latest", "reference.cmd_forum_latest", "List the newest posts across every topic.")
    paginate(latest, cursor=True)
    posts = add(forum_sub, "posts", "reference.cmd_forum_posts", "List posts inside one forum topic.")
    posts.add_argument("topic_id", help="Numeric topic ID from `forum topics`.")
    paginate(posts, cursor=True)
    digest = add(forum_sub, "digest", "reference.cmd_forum_digest",
                 "Incrementally search/fetch forum posts and deduplicate into a local JSONL intel digest.")
    digest.add_argument("--queries", nargs="*", default=[],
                        help="Keyword queries to search (defaults to power pool / cluster / superalpha when omitted).")
    digest.add_argument("--latest", action="store_true",
                        help="Also pull newest posts across all forum topics.")
    digest.add_argument("--topic-id", default=None, dest="topic_id",
                        help="Optional numeric forum topic ID to scan.")
    digest.add_argument("--limit", type=_positive_count, default=15,
                        help="Posts per query/source (1..25, default 15).")
    digest.add_argument("--fetch-body", action="store_true", dest="fetch_body",
                        help="Fetch plain-text body for newly discovered posts.")
    digest.add_argument("--max-fetch", type=_non_negative_integer, default=5, dest="max_fetch",
                        help="Maximum new posts to fetch full body for (default 5).")
    digest.add_argument("--body-chars", type=_positive_count, default=1600, dest="body_chars",
                        help="Max plain-text characters stored per post body (default 1600).")
    digest.add_argument("--out", default=None,
                        help="Output JSONL path (default <research_dir>/intel/forum-digest.jsonl).")


def build_parser():
    """Build the complete CLI argument parser with subcommands, defaults and examples."""
    parser = JsonArgumentParser(
        prog="research_cli.py",
        description="WorldQuant research: discover data, check expressions, run experiments, "
                    "and keep the evidence. Results are JSON; progress goes to stderr.",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    sub = parser.add_subparsers(dest="command", metavar="<command>",
                                parser_class=JsonArgumentParser)

    schema = sub.add_parser(
        "schema", help="Print the full call contract as JSON (commands, "
                       "arguments, research-file format, error codes).")
    schema.add_argument("name", nargs="*", metavar="COMMAND",
                        help="Restrict to a command path, e.g. catalog fields or alpha get.")
    schema.set_defaults(func=partial(cmd_schema, parser))

    help_command = sub.add_parser("help", help="Show a concise guide or help for a command path.")
    help_command.add_argument("path", nargs="*", metavar="COMMAND",
                              help="Command path, e.g. help catalog fields.")
    help_command.set_defaults(func=partial(cmd_help, parser))

    auth = sub.add_parser("auth", help="Credential and session checks.")
    auth_sub = auth.add_subparsers(dest="subcommand", metavar="<check>",
                                   parser_class=JsonArgumentParser)
    auth_check = auth_sub.add_parser(
        "check", help="Verify credentials and report account permissions.")
    _add_session_args(auth_check)
    auth_check.bind_handler("account.cmd_auth_check")

    auth_logout = auth_sub.add_parser(
        "logout", help="Forget the cached session cookie (and optionally revoke on BRAIN).")
    auth_logout.add_argument("--remote", action="store_true",
                             help="Also revoke the session server-side via DELETE /authentication.")
    auth_logout.bind_handler("account.cmd_auth_logout")

    auth_profile = auth_sub.add_parser(
        "profile", help="Inspect the authenticated user's profile and optional consultant surfaces.")
    auth_profile.add_argument("--consultant", action="store_true",
                              help="Also inspect level-gated consultant, pyramid and activity surfaces.")
    _add_session_args(auth_profile)
    auth_profile.bind_handler("account.cmd_auth_profile")

    auth_comp = auth_sub.add_parser(
        "competitions", help="List enrolled competitions, all platform challenges, or one competition.")
    auth_comp_scope = auth_comp.add_mutually_exclusive_group()
    auth_comp_scope.add_argument("--all", action="store_true",
                                 help="List all platform competitions instead of only enrolled ones.")
    auth_comp_scope.add_argument("--id", dest="competition_id", metavar="COMPETITION_ID",
                                 help="Fetch details for one specific competition.")
    _add_session_args(auth_comp)
    auth_comp.bind_handler("account.cmd_auth_competitions")

    pairs_parser = sub.add_parser(
        "pairs", help="Screen cached alphas for a combination worth simulating.",
        description="For every pair of non-book alphas with cached PnL, builds the "
                    "equal-weight composite, and keeps it only if it stays under the "
                    "self-correlation gate against every book alpha. Offline.")
    pairs_parser.add_argument("--min-leg-sharpe", type=float, default=0.7,
                              dest="min_leg_sharpe",
                              help="Ignore legs weaker than this in absolute Sharpe.")
    pairs_parser.add_argument("--max-leg-sharpe", type=float, default=2.0,
                              dest="max_leg_sharpe",
                              help="Ignore legs above this: they do not need a partner.")
    pairs_parser.add_argument("--max-book-rho", type=float, default=0.7, dest="max_book_rho",
                              help="Reject pairs whose composite correlates above this with "
                                   "any book alpha (the platform gate is 0.7).")
    pairs_parser.add_argument("--min-composite-sharpe", type=float, default=1.25,
                              dest="min_composite_sharpe")
    pairs_parser.add_argument("--min-marginal", type=float, default=None, dest="min_marginal",
                              help="Keep only pairs whose composite beats the book as a "
                                   "whole: S_composite - rho(book) * S_book >= this.")
    pairs_parser.add_argument("--min-support-ratio", type=float, default=None,
                              dest="min_support_ratio",
                              help="Keep pairs whose legs hold comparable numbers of names "
                                   "(min/max of long+short). A 400-name leg next to a "
                                   "3000-name leg cannot be added as alphas.")
    pairs_parser.add_argument("--plain-legs", action="store_true", dest="plain_legs",
                              help="Keep only pairs whose legs are plain signals, where "
                                   "the leg-sum prediction is exact. Centred legs "
                                   "(group_rank minus its mean) overstate the composite.")
    pairs_parser.add_argument("--rank", choices=("sharpe", "marginal"), default="sharpe",
                              help="Order the kept pairs by their own Sharpe or by what "
                                   "they would add to the book.")
    pairs_parser.add_argument("--limit", type=int, default=12)
    pairs_parser.add_argument("--registry", default=None)
    pairs_parser.bind_handler("pairs.cmd_pairs")

    marginal_parser = sub.add_parser(
        "marginal",
        help="Slope vs the book's actual change.",
        description="Reports the theoretical marginal S_a - rho*S_B next to the Sharpe the "
                    "book actually moves by when the alpha is added equal-weight. The two "
                    "differ, and only the second one happened.")
    marginal_parser.add_argument("alpha_id")
    marginal_parser.add_argument("--registry", default=None)
    marginal_parser.bind_handler("independence.cmd_marginal")

    independence_parser = sub.add_parser(
        "independence", help="Are the book's alphas one bet or many, calm and stressed?",
        description="Pairwise correlations over the full sample, the worst decile of book "
                    "days and the best decile, plus an effective-bet count. Full-sample "
                    "independence is not independence when the book is losing.")
    independence_parser.add_argument("--threshold", type=float, default=0.7)
    independence_parser.add_argument("--registry", default=None)
    independence_parser.bind_handler("independence.cmd_independence")

    legs_parser = sub.add_parser(
        "legs", help="Did a composite behave like the sum of its legs? (cached PnL only)",
        description="Sums the cached daily PnL of the legs with the given weights and "
                    "compares that Sharpe to the composite's. Both are dollars on the same "
                    "book, so the sum is the leg model exactly; the ratio is what the "
                    "platform's per-expression re-neutralisation took away.")
    legs_parser.add_argument("--leg", action="append", metavar="ID[:WEIGHT]",
                             help="Leg alpha id with optional weight (default equal).")
    legs_parser.add_argument("--residual", action="store_true",
                             help="Fit r_composite ~ a*r_leg1 + b*r_leg2 and report the "
                                  "calibrated residual, coefficients and date coverage. "
                                  "Uncalibrated ratios confuse scale with structure.")
    legs_parser.add_argument("--composite", default=None, metavar="ID",
                             help="The simulated composite to compare against.")
    legs_parser.add_argument("--registry", default=None)
    legs_parser.bind_handler("legs.cmd_legs")

    mine_parser = sub.add_parser(
        "mine",
        help="Review cached fields, definition gaps and related ledger evidence.",
        description="Offline screening in the default simulation scope: separate numeric "
                    "fields from labels and VECTOR/EVENT reductions needing a definition. "
                    "Show cache provenance, same-description history and train-only dataset "
                    "turnover. Unused field ids are not new mechanisms. --emit drafts a "
                    "scan; it does not verify economic meaning, PIT or live availability. "
                    "When an offline family annotation cache sits in the research directory, "
                    "datasets are also grouped by economic mechanism: that count is what "
                    "covers distinct mechanisms, the dataset count is not.")
    mine_parser.add_argument("--dataset", default=None,
                             help="Restrict to one dataset id (default: every dataset).")
    mine_parser.add_argument("--min-coverage", type=float, default=0.3,
                             dest="min_coverage")
    mine_parser.add_argument("--turnover-band", default="0.08,0.25", dest="turnover_band",
                             help="MIN,MAX for sorting observed dataset train turnover; "
                                  "not a field cadence estimate.")
    mine_parser.add_argument("--limit", type=int, default=4,
                             help="Rows to show per dataset in each review category.")
    mine_parser.add_argument("--expr", default=None,
                             help="Semicolon-separated sub-expressions to apply --shape to. "
                                  "Choose vector reductions explicitly after reviewing their semantics.")
    mine_parser.add_argument("--shape", default="raw",
                             choices=("raw", "centre", "midtier", "change", "ratio_assets"),
                             help="Construction to apply to each --expr.")
    mine_parser.add_argument("--smooth", type=int, default=0,
                             help="Wrap each field in ts_mean(x, N) before ranking; daily "
                                  "attention fields reorder every day without it.")
    mine_parser.add_argument("--arms", type=int, default=8,
                             help="Arms to emit in the spec.")
    mine_parser.add_argument("--emit", default=None, metavar="PATH",
                             help="Draft a scan of numeric-review fields or explicit --expr; "
                                  "never silently aggregate vectors or overwrite an existing spec.")
    mine_parser.add_argument("--name", default=None, help="Spec batch name.")
    mine_parser.add_argument("--registry", default=None)
    mine_parser.bind_handler("mine.cmd_mine")

    prune_parser = sub.add_parser(
        "prune", help="Drop cached results that fail today's bar (dry run by default).",
        description="Reads <research>/prune-criteria.json so a changed requirement is a "
                    "file edit, not a code change. Reports what would go; --apply deletes "
                    "the cached PnL files. Book members, submitted alphas and anything "
                    "listed in `protect` are never touched.")
    prune_parser.add_argument("--apply", action="store_true",
                              help="Delete the files. Without this nothing is written.")
    prune_parser.add_argument("--criteria", default=None, metavar="PATH",
                              help="Criteria file (default <research>/prune-criteria.json).")
    prune_parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                              help="Override one criterion, e.g. --set min_fitness=1.2.")
    prune_parser.add_argument("--show-criteria", action="store_true", dest="show_criteria",
                              help="Print the criteria in force and stop.")
    prune_parser.add_argument("--limit", type=int, default=20)
    prune_parser.add_argument("--registry", default=None)
    prune_parser.bind_handler("prune.cmd_prune")

    bench_parser = sub.add_parser(
        "benchmark",
        help="Internal fitness vs the platform's.",
        description="Discount platform Fitness using train-Sharpe priors, the book "
                    "delta and block retention. Operator count produces auditability "
                    "warnings without changing the score.")
    bench_parser.add_argument("--batch", default=None, metavar="BATCH_JSON")
    bench_parser.add_argument("--ids", nargs="+", default=None, metavar="ID")
    bench_parser.add_argument("--criteria", default=None,
                              help="Weights file (default: built-in priors).")
    bench_parser.add_argument("--registry", default=None)
    bench_parser.bind_handler("benchmark.cmd_benchmark")
    _add_selection_args(bench_parser, freeze=False)
    _add_cost_args(bench_parser)

    feed_parser = sub.add_parser(
        "feed",
        help="A bounded research digest across papers, news, social sources, forums and market observations.",
        description="Collect selected sources, retain timestamps and provenance, and balance research leads. "
                    "Evidence, source claims and hypotheses remain distinct; collection does not run simulations.")
    feed_parser.add_argument("--topic", action="append", default=None,
                             help="Search this instead of deriving from open-threads.")
    feed_parser.add_argument("--source", action="append", default=None, metavar="ID",
                             help="Source ID: paper, news, social, forum, trends, all, or a configured ID; repeatable.")
    feed_parser.add_argument("--sources-file", default=None, metavar="PATH",
                             help="JSON source definitions for RSS/Atom, markets, local exports or structured harvests.")
    feed_parser.add_argument("--market", action="append", default=None, metavar="VENUE:SYMBOL",
                             help="Explicit market observation, e.g. coinbase:BTC-USD or alpaca:AAPL; repeatable.")
    feed_parser.add_argument("--book-depth", type=_positive_count, default=10,
                             help="Local order-book retention depth, 1-50; does not change provider coverage.")
    feed_parser.add_argument("--market-feed", type=str.lower, default="iex",
                             help="Alpaca stock feed; default iex is one exchange, with provider-specific access requirements.")
    feed_parser.add_argument("--summary", action="store_true",
                             help="Return a compact digest/table with source outcomes, coverage and evidence paths.")
    feed_parser.add_argument("--seed", action="append", default=None, metavar="ID",
                             help="Expand references/citations of a known OpenAlex ID or DOI; repeatable.")
    feed_parser.add_argument("--follow", choices=("references", "citations"), default="references",
                             help="Citation direction for --seed; an edge is a reading lead, not evidence of agreement.")
    feed_parser.add_argument("--from-threads", action="store_true", dest="from_threads",
                             help="Derive queries from open-threads.md.")
    feed_parser.add_argument("--topics", action="store_true",
                             help="Also read <research>/inspiration/topics.md "
                                  "(English queries, one per line).")
    feed_parser.add_argument("--topics-file", default=None, dest="topics_file")
    feed_parser.add_argument("--limit", type=int, default=5,
                             help="Items per retrieval job.")
    feed_parser.add_argument("--total", type=int, default=10,
                             help="Items in the digest.")
    feed_parser.add_argument("--max-topics", type=_non_negative_integer, default=4, dest="max_topics",
                             help="Maximum retrieval jobs across queries, seeds, fixed feeds and market observations.")
    feed_parser.add_argument("--workers", type=int, choices=range(1, 9), default=4,
                             help="Concurrent retrieval jobs, bounded independently of result count.")
    feed_parser.add_argument("--timeout", type=_positive_seconds, default=30.0,
                             metavar="SECONDS", help="Network timeout for each source request.")
    feed_parser.add_argument("--from-year", type=int, default=2005, dest="from_year")
    feed_parser.add_argument("--min-citations", type=_non_negative_integer, default=0,
                             dest="min_citations", help="Optional citation floor; default 0 keeps new papers eligible.")
    feed_parser.add_argument("--seen", default=None)
    feed_parser.add_argument("--draft-cards", default=None, dest="draft_cards",
                             metavar="PATH")
    feed_parser.add_argument("--action", action="store_true", dest="action",
                             help="Add declared book exposure and prior-trial context; unknown is not unexplored.")
    feed_parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                             help="Report only; do not update the seen store.")
    feed_parser.add_argument("--region", type=str.upper,
                             default=ml.DEFAULT_SETTINGS["region"])
    feed_parser.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    feed_parser.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    feed_parser.add_argument("--instrument-type", type=str.upper,
                             default=ml.DEFAULT_SETTINGS["instrumentType"])
    feed_parser.add_argument("--meta-max-age", type=_non_negative_seconds, default=None,
                             metavar="SECONDS", help="Maximum age of local scoped capability evidence.")
    def _feed_dispatch(args, sink):
        target = "feed.cmd_feed_action" if args.action else "feed.cmd_feed"
        return _dispatch_handler(target, args, sink)

    feed_parser.set_defaults(func=_feed_dispatch)

    api_parser = sub.add_parser(
        "api", help="Probe which BRAIN endpoints this account can actually read.")
    api_sub = api_parser.add_subparsers(dest="action", metavar="<action>",
                                        parser_class=JsonArgumentParser)
    api_probe = api_sub.add_parser(
        "probe", help="GET a fixed list of endpoints and report status codes.")
    api_probe.add_argument("--alpha", default=None,
                           help="An alpha id for the per-alpha endpoints.")
    api_probe.bind_handler("account.cmd_api_probe")

    _add_reference_commands(sub)

    cache = sub.add_parser(
        "cache", help="Inspect or clear local caches (session, catalog metadata).")
    cache_sub = cache.add_subparsers(dest="subcommand", metavar="<action>",
                                     parser_class=JsonArgumentParser)
    cache_info = cache_sub.add_parser(
        "info", help="Where caches live, what they hold, and how stale they are.")
    cache_info.bind_handler("account.cmd_cache_info")
    cache_clear = cache_sub.add_parser(
        "clear", help="Drop cached data. Locks are kept for running processes.")
    cache_clear.add_argument("--kind", choices=["session", "metadata", "all"],
                             default="all", help="What to clear (default: all).")
    cache_clear.bind_handler("account.cmd_cache_clear")

    catalog_parser = sub.add_parser(
        "catalog", help="Quota-free metadata: operators, datasets, fields.")
    cat = catalog_parser.add_subparsers(dest="subcommand", metavar="<kind>",
                                 parser_class=JsonArgumentParser)

    cat_op = cat.add_parser("operators", help="FASTEXPR operators.")
    cat_op.add_argument("--search", default="",
                        help="Ranked local search. Multi-word queries are AND; "
                             "'-word' excludes.")
    cat_op.add_argument("--fuzzy", action="store_true",
                        help="Allow one edit per token, for typos.")
    cat_op.add_argument("--any-term", action="store_true",
                        help="Match any query term instead of all of them.")
    cat_op.add_argument("--limit", type=int, default=None)
    cat_op.add_argument("--group", default="", help="Exact category, e.g. 'Time Series'.")
    cat_op.add_argument("--docs", nargs="*", metavar="NAME",
                        help="Also fetch full documentation for these operators.")

    _add_session_args(cat_op)
    cat_op.bind_handler("catalog.cmd_catalog_operators")

    cat_ds = cat.add_parser("datasets", help="Datasets for a region/universe/delay.")
    cat_ds.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_ds.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_ds.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_ds.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_ds.add_argument("--limit", type=int, default=None)
    cat_ds.add_argument("--theme", choices=["true", "false"], default=None,
                        help="Filter datasets by the platform theme flag; omit to leave it unset.")
    cat_ds.add_argument("--has-theme", action="store_true",
                        help="Keep only datasets with a non-empty themes list.")
    cat_ds.add_argument("--min-cov", type=float, default=None,
                        help="Keep only datasets with coverage >= MIN_COV (e.g. 0.6).")
    cat_ds.add_argument("--summary", action="store_true",
                        help="Bound catalog rows and show reported Pyramid/Theme metadata.")

    _add_session_args(cat_ds)
    cat_ds.bind_handler("catalog.cmd_catalog_datasets")

    cat_ds_one = cat.add_parser("dataset", help="Fetch one dataset's metadata directly by id.")
    cat_ds_one.add_argument("dataset_id", metavar="DATASET_ID", help="Dataset id, e.g. fundamental6.")
    _add_session_args(cat_ds_one)
    cat_ds_one.bind_handler("catalog.cmd_catalog_dataset")

    cat_field_one = cat.add_parser("field", help="Fetch one datafield's metadata and FASTEXPR wrapper by id.")
    cat_field_one.add_argument("field_id", metavar="FIELD_ID", help="Datafield id, e.g. fnd6_newa1v1300_assets.")
    _add_session_args(cat_field_one)
    cat_field_one.bind_handler("catalog.cmd_catalog_field")

    cat_find = cat.add_parser(
        "find", help="Search every dataset's fields at once (offline once cached).")
    cat_find.add_argument("query", nargs="?", help="Search terms; multi-word queries are ANDed. "
                          "May be omitted when filtering by usage, coverage or field type.")
    cat_find.add_argument("--dataset", default=None,
                          help="Comma-separated dataset ids to restrict to.")
    cat_find.add_argument("--min-coverage", type=float, default=None, dest="min_coverage",
                          help="Drop fields whose coverage is below this.")
    cat_find.add_argument("--max-alpha-count", type=int,
                          help="Keep fields with a reported alphaCount at or below this value.")
    cat_find.add_argument("--type", dest="field_type", type=str.upper, help="Keep a native BRAIN field type.")
    cat_find.add_argument("--sort", choices=["relevance", "pyramid-multiplier"], default="relevance",
                          help="Order by exact ID and coverage, or by descending reported Pyramid multiplier.")
    cat_find.add_argument("--stream", action="store_true", help="Emit catalog scan progress on stderr.")
    cat_find.add_argument("--fuzzy", action="store_true")
    cat_find.add_argument("--any-term", action="store_true", dest="any_term")
    cat_find.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_find.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_find.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_find.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_find.add_argument("--limit", type=int, default=25)
    _add_session_args(cat_find)
    cat_find.bind_handler("catalog.cmd_catalog_find")

    inventory = cat.add_parser("inventory", help="Enumerate all scoped datasets and fields with native coverage.")
    inventory.add_argument("--region", type=str.upper, required=True)
    inventory.add_argument("--universe", type=str.upper, required=True)
    inventory.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    inventory.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    inventory.add_argument("--stream", action="store_true", help="Emit catalog enumeration progress on stderr.")
    _add_session_args(inventory)
    inventory.set_defaults(query=None, dataset=None, min_coverage=None, limit=None)
    inventory.bind_handler("catalog.cmd_catalog_inventory")

    cat_unused = cat.add_parser(
        "unused",
        help="Which catalog fields the book has never touched, by dataset.")
    cat_unused.add_argument("--top", type=int, default=4,
                            help="Highest-coverage unused fields to show per dataset.")
    cat_unused.add_argument("--registry", default=None)
    cat_unused.bind_handler("catalog.cmd_catalog_unused")

    cat_f = cat.add_parser("fields", help="Datafields of one dataset.")
    cat_f.add_argument("dataset_pos", nargs="?", metavar="DATASET",
                       help="Dataset id, e.g. fundamental6.")
    cat_f.add_argument("--dataset", default=None,
                       help="Dataset id, e.g. fundamental6 (optional when passed positionally).")
    cat_f.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_f.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_f.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_f.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_f.add_argument("--type", dest="field_type", type=str.upper,
                       help="Keep a native BRAIN field type, including types newly exposed by this account.")
    cat_f.add_argument("--search", default="",
                       help="Ranked local search. Multi-word queries are AND; "
                            "prefix '-word' excludes; see --fuzzy and --any-term.")
    cat_f.add_argument("--fuzzy", action="store_true",
                       help="Allow one edit per token, for typos.")
    cat_f.add_argument("--any-term", action="store_true",
                       help="Match any query term instead of all of them.")
    cat_f.add_argument("--limit", type=int, default=None)
    cat_f.add_argument("--min-cov", type=float, default=None,
                       help="Keep only fields with coverage >= MIN_COV (e.g. 0.7).")
    cat_f.add_argument("--max-alphas", type=_non_negative_integer, default=None,
                       help="Keep only fields with alphaCount <= MAX_ALPHAS in the target scope.")
    cat_f.add_argument("--underutilized", action="store_true",
                       help="Keep only fields flagged underutilized=true (eligible for 3X theme bonuses).")
    cat_f.add_argument("--has-theme", action="store_true",
                       help="Keep only fields with a non-empty themes list.")
    cat_f.add_argument("--sort-by", default="default",
                       choices=["default", "alphas", "users", "coverage", "id"],
                       help="Sort fields locally before applying --limit.")
    cat_f.add_argument("--expressions", action="store_true",
                       help="Also emit ready-to-use FASTEXPR snippets.")
    cat_f.add_argument("--summary", action="store_true",
                       help="Bound field rows and show reported Pyramid/Theme metadata.")
    cat_f.add_argument("--opportunity", action="store_true",
                       help="Rank by coverage x pyramid multiplier / log(2+alphaCount): "
                            "high coverage, theme bonus, little prior mining first.")

    _add_session_args(cat_f)
    cat_f.bind_handler("catalog.cmd_catalog_fields")

    cat_cc = cat.add_parser(
        "concepts",
        help="Group fields by concept and show variants side by side.")
    cat_cc.add_argument("--dataset", default=None,
                        help="Limit to one dataset id, e.g. analyst4.")
    cat_cc.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_cc.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_cc.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_cc.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_cc.add_argument("--type", dest="field_type", type=str.upper,
                        help="Keep only this BRAIN field type.")
    cat_cc.add_argument("--tail-tokens", type=int, default=2,
                        help="Compare only the trailing N tokens, i.e. treat leading "
                             "words as family boilerplate (0 = use every token).")
    cat_cc.add_argument("--drop-numeric", action="store_true",
                        help="Ignore purely numeric tokens (e.g. vintage suffixes). "
                             "A mechanical rule, not catalog knowledge; off by default.")
    cat_cc.add_argument("--ignore-words", nargs="*", default=[],
                        help="Tokens to ignore when grouping, e.g. dataset family "
                             "words. No vocabulary is built in; supply it here.")
    cat_cc.add_argument("--search", default="",
                        help="Ranked search over concept tokens and member ids.")
    cat_cc.add_argument("--fuzzy", action="store_true",
                        help="Allow one edit per token, for typos.")
    cat_cc.add_argument("--any-term", action="store_true",
                        help="Match any query term instead of all of them.")
    cat_cc.add_argument("--min-members", type=int, default=2,
                        help="Only concepts with at least this many variants.")
    cat_cc.add_argument("--min-spread", type=float, default=0.0,
                        help="Only concepts whose coverage spread is at least this.")
    cat_cc.add_argument("--limit", type=int, default=40)

    _add_session_args(cat_cc)
    cat_cc.bind_handler("catalog.cmd_catalog_concepts")

    cat_vf = cat.add_parser(
        "verify",
        help="Check field ids against the live catalog (catches typed-from-memory names).")
    cat_vf.add_argument("--fields", nargs="+", default=[],
                        help="Field ids, comma or space separated.")
    cat_vf.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_vf.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_vf.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_vf.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_vf.add_argument("--strict", action="store_true",
                        help="Exit with INVALID_INPUT when any name is unknown.")

    _add_session_args(cat_vf)
    cat_vf.bind_handler("catalog.cmd_catalog_verify")

    cat_c = cat.add_parser("categories", help="Data categories with crowding stats.")
    cat_c.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_c.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_c.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])

    _add_session_args(cat_c)
    cat_c.bind_handler("catalog.cmd_catalog_categories")

    cat_audit = cat.add_parser(
        "field-audit",
        help="Audit a field set's period/unit/sign contract before combining.")
    cat_audit.add_argument("--fields", default="",
                           help="Comma-separated datafield ids to audit.")
    cat_audit.add_argument("--dataset", default=None,
                           help="Audit a whole dataset, or resolve --fields "
                                "inside it first.")
    cat_audit.add_argument("--operation", choices=list(field_contract.OPERATIONS),
                           default=None,
                           help="The combination you intend to run; decides the "
                                "verdict.")
    cat_audit.add_argument("--search", default="")
    cat_audit.add_argument("--limit", type=int, default=None)
    cat_audit.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_audit.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_audit.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_audit.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])

    _add_session_args(cat_audit)
    cat_audit.bind_handler("catalog.cmd_catalog_field_audit")

    cat_v = cat.add_parser(
        "virgin",
        help="Discover low-alphaCount virgin datasets and high-coverage MATRIX/VECTOR fields.")
    cat_v.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_v.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_v.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_v.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_v.add_argument("--max-ac", type=_non_negative_integer, default=100, dest="max_ac",
                       help="Maximum alphaCount ceiling (default 100).")
    cat_v.add_argument("--min-cov", type=float, default=0.65, dest="min_cov",
                       help="Minimum dataset coverage floor (default 0.65).")
    cat_v.add_argument("--limit-datasets", type=_positive_count, default=15, dest="limit_datasets",
                       help="Maximum virgin datasets to return (default 15).")
    cat_v.add_argument("--fields-per-dataset", type=_non_negative_integer, default=8, dest="fields_per_dataset",
                       help="Maximum virgin MATRIX/VECTOR fields per dataset (default 8).")
    cat_v.add_argument("--exclude-datasets", nargs="*", default=[], dest="exclude_datasets",
                       help="Dataset IDs to exclude.")
    cat_v.add_argument("--categories", nargs="*", default=[], dest="categories",
                       help="Restrict to specific dataset categories (e.g. model other analyst).")
    cat_v.add_argument("--no-fields", action="store_true", dest="no_fields",
                       help="Return ranked virgin datasets only without fetching fields.")
    cat_v.add_argument("--include-meta", action="store_true", dest="include_meta",
                       help="Keep identifier/categorical-looking field names.")
    cat_v.add_argument("--include-crowded", action="store_true", dest="include_crowded",
                       help="Do not filter out fields listed in crowded-fields.json.")
    _add_session_args(cat_v)
    cat_v.bind_handler("catalog.cmd_catalog_virgin")

    cat_s = cat.add_parser(
        "scout",
        help="Scout blank-pyramid datasets/fields (excluding model/other by default) and optionally emit a lean wave spec.")
    cat_s.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
    cat_s.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    cat_s.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    cat_s.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    cat_s.add_argument("--categories", nargs="*", default=[], dest="categories",
                       help="Restrict to specific dataset categories (e.g. analyst fundamental sentiment institutions).")
    cat_s.add_argument("--exclude-categories", nargs="*", default=[], dest="exclude_categories",
                       help="Additional dataset categories to exclude.")
    cat_s.add_argument("--include-all-categories", action="store_true", dest="include_all_categories",
                       help="Do not exclude model/other categories by default.")
    cat_s.add_argument("--exclude-datasets", nargs="*", default=[], dest="exclude_datasets",
                       help="Dataset IDs to exclude.")
    cat_s.add_argument("--include-known-bad", action="store_true", dest="include_known_bad",
                       help="Do not auto-exclude known bad-duration/crowded datasets (e.g. china_funda_data, GLB fundamental17).")
    cat_s.add_argument("--type-filter", type=str.upper, default="ALL", dest="type_filter",
                       help="Keep only ALL, MATRIX, or VECTOR fields (default ALL).")
    cat_s.add_argument("--min-ac", type=_non_negative_integer, default=0, dest="min_ac",
                       help="Minimum dataset alphaCount floor (default 0).")
    cat_s.add_argument("--max-ac", type=_non_negative_integer, default=500, dest="max_ac",
                       help="Maximum alphaCount ceiling (default 500).")
    cat_s.add_argument("--min-cov", type=float, default=0.60, dest="min_cov",
                       help="Minimum dataset coverage floor (default 0.60).")
    cat_s.add_argument("--limit-datasets", type=_positive_count, default=12, dest="limit_datasets",
                       help="Maximum datasets to return (default 12).")
    cat_s.add_argument("--fields-per-dataset", type=_non_negative_integer, default=10, dest="fields_per_dataset",
                       help="Maximum fields per dataset (default 10).")
    cat_s.add_argument("--include-meta", action="store_true", dest="include_meta",
                       help="Keep identifier/categorical-looking field names.")
    cat_s.add_argument("--include-crowded", action="store_true", dest="include_crowded",
                       help="Do not filter out fields listed in crowded-fields.json.")
    cat_s.add_argument("--emit-spec", default=None, dest="emit_spec",
                       help="Optional output path for a ready-to-gate Stage-1 lean exploration spec JSON.")
    cat_s.add_argument("--neutralization", type=str.upper, default="SUBINDUSTRY",
                       help="Neutralization for --emit-spec arms (default SUBINDUSTRY).")
    cat_s.add_argument("--decay", type=_non_negative_integer, default=10,
                       help="Decay for --emit-spec arms (default 10).")
    cat_s.add_argument("--truncation", type=float, default=0.08,
                       help="Truncation for --emit-spec arms (default 0.08).")
    cat_s.add_argument("--backfill-window", type=_positive_count, default=63, dest="backfill_window",
                       help="ts_backfill window for --emit-spec arms (default 63).")
    cat_s.add_argument("--label-prefix", default="scout", dest="label_prefix",
                       help="Arm label prefix for --emit-spec (default scout).")
    _add_session_args(cat_s)
    cat_s.bind_handler("catalog.cmd_catalog_scout")

    lint = sub.add_parser(
        "lint",
        help="Preflight FASTEXPR expressions or Python Alpha source (quota-free).")
    lint.add_argument("expression", nargs="?",
                      help="Expression to lint, e.g. 'rank(ts_delta(close, 5))'.")
    lint.add_argument("--file", dest="files", action="append", default=[],
                      help="Research file, Python source (.py), or - for stdin. "
                           "Later file settings override earlier files.")
    lint.add_argument("--expr", action="append", default=[], metavar="EXPRESSION",
                      help="Inline expression; repeat and combine with files or the positional expression.")
    lint.add_argument("--offline", action="store_true",
                      help="Check structure without platform catalogs or account access.")
    lint.add_argument("--dataset", default=None,
                      help="Treat this dataset's fields as known so unknown "
                           "identifiers are flagged.")
    lint.add_argument("--strict-fields", action="store_true",
                      help="Treat unknown identifiers as errors, not warnings.")
    _add_settings_args(lint)
    lint.add_argument("--denylist", default=None,
                      help="Override the learned denylist path.")

    _add_session_args(lint)
    lint.bind_handler("validation.cmd_lint")

    papers = sub.add_parser(
        "paper",
        help="Find, inspect and read papers or follow their citation graph via OpenAlex.")
    papers.add_argument("query", nargs="?", help="Keyword query; use --id to inspect a known paper.")
    papers.add_argument("--id", dest="paper_id", default=None, metavar="ID",
                        help="OpenAlex W ID or DOI, including their standard HTTPS URLs.")
    papers.add_argument("--related", choices=("references", "citations"), default=None,
                        help="Retrieve a bounded set of graph neighbours of --id.")
    papers.add_argument("--full-text", action="store_true",
                        help="Read advertised OpenAlex structured full text for --id; availability may be unknown.")
    papers.add_argument("--offset", type=_non_negative_integer, default=None,
                        help="Character offset for --full-text (default 0).")
    papers.add_argument("--max-chars", type=_positive_count, default=None,
                        help="Characters per full-text reading window (default 12000); complete text stays cached.")
    papers.add_argument("--timeout", type=_positive_seconds, default=30.0,
                        metavar="SECONDS", help="Network timeout per paper request.")
    papers.add_argument("--limit", type=int, default=10,
                        help="Number of papers, 1-50 (default 10).")
    papers.add_argument("--from-year", type=int, default=None,
                        help="Only papers published in or after this year.")
    papers.add_argument("--min-citations", type=int, default=None,
                        help="Drop papers with fewer citations than this.")

    papers.bind_handler("literature.cmd_paper")

    propose_p = sub.add_parser(
        "propose",
        help="Validate a spec offline and enqueue it into the daemon's AUTO_PREFLIGHT state (non-blocking).",
        description="Synchronously checks FASTEXPR/Python syntax, experiment design, `idea` presence, "
                    "and active request duplicates, then persists the run and wakes the daemon.")
    propose_p.add_argument("spec", nargs="?", default=None,
                           help="Path to SPEC.json or '-' for stdin.")
    propose_p.add_argument("--stdin", action="store_true", help="Read SPEC JSON from stdin.")
    propose_p.add_argument("--name", default=None, help="Optional override name for the run.")
    propose_p.bind_handler("daemon.cmd_propose")

    inbox_p = sub.add_parser(
        "inbox",
        help="List runs paused at interaction gates (GATE_*) and active background AUTO_* counts.")
    inbox_p.add_argument("--gate", default=None,
                         choices=["GATE_PREFLIGHT_BLOCKED", "GATE_TRIAGE", "GATE_APPROVE_FULL",
                                  "GATE_DESCRIBE", "GATE_CONFIRM_SUBMIT", "GATE_LABS"],
                         help="Filter actionable items to a specific gate state.")
    inbox_p.add_argument("--limit", type=_positive_count, default=20)
    inbox_p.bind_handler("daemon.cmd_inbox")

    runs_p = sub.add_parser("runs", help="List state-machine runs under the research directory.")
    runs_p.add_argument("--state", default=None, help="Filter runs by exact state name.")
    runs_p.add_argument("--prefix", default=None, help="Filter runs whose run_id or name starts with PREFIX.")
    runs_p.add_argument("--flat", action="store_true",
                        help="Include compact train-only per-arm status/metric rows under each run.")
    runs_p.add_argument("--limit", type=_positive_count, default=50)
    runs_p.bind_handler("daemon.cmd_runs")

    inspect_p = sub.add_parser(
        "inspect",
        help="Inspect one run, enforcing the protocol-level Train/Test firewall before freeze.")
    inspect_p.add_argument("run_id", metavar="RUN_ID")
    inspect_p.add_argument("--arm", default=None, help="Filter output to one arm label.")
    inspect_p.bind_handler("daemon.cmd_inspect")

    act_p = sub.add_parser(
        "act",
        help="Apply a decision transition to a run paused at a GATE_* interaction point.")
    act_p.add_argument("run_id", metavar="RUN_ID")
    act_p.add_argument("action", choices=["retry-preflight", "hydrate-pnl", "approve-full",
                                          "back-to-triage", "describe", "hold",
                                          "request-labs", "drop"])
    act_p.add_argument("--arms", default=None,
                       help="Comma-separated labels for hydrate-pnl, or one passing label for approve-full.")
    act_p.add_argument("--top", type=_positive_count, default=None, help="Top N positive QUICK arms for hydrate-pnl.")
    act_p.add_argument("--verdict", choices=["rejected", "falsified", "no_go"], default=None,
                       help="Ledger verdict applied by `drop`.")
    act_p.add_argument("--reason", default=None, help="Decision rationale saved on the run/ledger.")
    act_p.add_argument("--name", default=None, help="Candidate name for `describe`.")
    act_p.add_argument("--category", default=None, choices=list(ml.ALPHA_CATEGORIES), type=str.upper,
                       help="Candidate category for `describe`.")
    act_p.add_argument("--tags", nargs="+", default=None, help="Candidate tags for `describe`.")
    act_p.add_argument("--description", default=None,
                       help="Official Power Pool template description (>=100 chars) for `describe`.")
    act_p.add_argument("--trigger", default="anomaly",
                       choices=["anomaly", "distribution", "interaction"],
                       help="BRAIN Labs delegation trigger rule for `request-labs`.")
    act_p.add_argument("--dataset", default=None, help="Target dataset ID for `request-labs`.")
    act_p.add_argument("--fields", nargs="+", default=None, help="Target datafield IDs for `request-labs`.")
    act_p.add_argument("--question", action="append", default=None,
                       help="Quantitative question to verify in BRAIN Labs (repeatable).")
    act_p.add_argument("--expect", action="append", default=None,
                       help="Expected summary metric to return from BRAIN Labs (repeatable).")
    act_p.add_argument("--branch", action="append", default=None,
                       help="Conditional next-step branch 'cond -> action' (repeatable).")
    act_p.bind_handler("daemon.cmd_act")

    cancel_p = sub.add_parser("cancel", help="Cancel an active run and revoke any live platform simulations.")
    cancel_p.add_argument("run_id", metavar="RUN_ID")
    cancel_p.add_argument("--reason", default=None)
    cancel_p.bind_handler("daemon.cmd_cancel")

    wait_p = sub.add_parser(
        "wait",
        help="Wait efficiently on the daemon condition variable until an interaction gate arrives.")
    wait_p.add_argument("--run-id", default=None, help="Optional specific run ID to wait for.")
    wait_p.add_argument("--gate", default=None, help="Optional target gate name.")
    wait_p.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                        type=_non_negative_seconds, default=30.0,
                        help="Bounded wait timeout in seconds (capped at 60s).")
    wait_p.bind_handler("daemon.cmd_wait")

    breed_p = sub.add_parser(
        "breed",
        help="Draft a paired offspring spec JSON from a completed run ID or batch file.")
    breed_p.add_argument("source", metavar="RUN_ID_OR_FILE")
    breed_p.add_argument("--out", required=True, metavar="SPEC", help="Output path for the draft spec.")
    breed_p.add_argument("--seed", required=True, type=int, help="Random seed for parent pairing.")
    breed_p.add_argument("--limit", required=True, type=_positive_count, help="Max offspring per stratum.")
    breed_p.bind_handler("brief.cmd_breed")

    migrate_p = sub.add_parser(
        "migrate-workspace",
        help="Import legacy v3 backlog/ and backlog-results/ state into v4 runs/.")
    migrate_p.add_argument("--dry-run", action="store_true", help="Preview migration without writing runs/ or moving backlog.")
    migrate_p.bind_handler("daemon.cmd_migrate_workspace")

    daemon_p = sub.add_parser("daemon", help="Manage the resident single-writer daemon for this workspace.")
    daemon_sub = daemon_p.add_subparsers(dest="daemon_command", required=True, parser_class=JsonArgumentParser)
    d_start = daemon_sub.add_parser("start", help="Start the resident daemon if not already running.")
    d_start.bind_handler("daemon.cmd_daemon_start")
    d_stop = daemon_sub.add_parser("stop", help="Stop the resident daemon cleanly.")
    d_stop.bind_handler("daemon.cmd_daemon_stop")
    d_status = daemon_sub.add_parser("status", help="Show daemon status, active run counts, and config.")
    d_status.add_argument("--timeout", type=_positive_seconds, default=15.0,
                          help="Seconds to wait for the daemon's status response.")
    d_status.bind_handler("daemon.cmd_daemon_status")
    d_cfg = daemon_sub.add_parser("config", help="Read or update daemon scheduling parameters.")
    d_cfg.add_argument("--quota-floor", type=_non_negative_integer, default=None, dest="quota_floor")
    d_cfg.add_argument("--concurrency", type=_positive_count, default=None)
    d_cfg.add_argument("--multi-size", type=_positive_count, default=None, dest="multi_size")
    d_cfg.add_argument("--max-unchanged-defers", type=_positive_count, default=None, dest="max_unchanged_defers")
    d_cfg.add_argument("--self-corr-wait-seconds", type=_positive_count, default=None,
                       help="Per-turn wait budget for FULL self-correlation (default 10).")
    d_cfg.add_argument("--reconcile-interval-seconds", type=_non_negative_integer, default=None,
                       dest="reconcile_interval_seconds")
    d_cfg.add_argument("--preflight-ready-arms", type=_non_negative_integer, default=None,
                       help="Pause QUICK preflight while this many arms are ready for dispatch. Zero disables the limit.")
    d_cfg.bind_handler("daemon.cmd_daemon_config")
    d_serve = daemon_sub.add_parser("_serve", help="Internal foreground daemon server loop.")
    d_serve.bind_handler("daemon.cmd_daemon_serve")

    labs_p = sub.add_parser(
        "labs",
        help="Delegate quantitative datafield diagnostics to the human collaborator's BRAIN Labs sandbox.")
    labs_sub = labs_p.add_subparsers(dest="labs_command", required=True, parser_class=JsonArgumentParser)

    labs_open = labs_sub.add_parser(
        "open",
        help="Open a structured BRAIN Labs diagnostic ticket (warns on overlapping proposals).")
    labs_open.add_argument("--spec", default=None, help="Optional JSON file defining ticket fields.")
    labs_open.add_argument("--trigger", default=None, choices=["anomaly", "distribution", "interaction"],
                           help="Trigger rule: anomaly | distribution | interaction.")
    labs_open.add_argument("--region", default="USA", help="Target region (e.g. USA, ASI).")
    labs_open.add_argument("--universe", default="TOP3000", help="Target universe (e.g. TOP3000).")
    labs_open.add_argument("--delay", type=_non_negative_integer, default=1, help="Target delay integer.")
    labs_open.add_argument("--dataset", default=None, help="Optional dataset identifier.")
    labs_open.add_argument("--fields", nargs="+", default=None, help="One or more target datafield IDs.")
    labs_open.add_argument("--question", action="append", default=None,
                           help="Specific quantitative question to test in BRAIN Labs (repeatable).")
    labs_open.add_argument("--expect", action="append", default=None,
                           help="Expected summary metric name/definition to return (repeatable).")
    labs_open.add_argument("--branch", action="append", default=None,
                           help="Conditional next-step branch 'condition -> action' (repeatable).")
    labs_open.add_argument("--run-id", default=None, dest="run_id",
                           help="Reference an existing run. Use `act RUN_ID request-labs` to pause it.")
    labs_open.bind_handler("labs.cmd_labs_open")

    labs_list = labs_sub.add_parser("list", help="List BRAIN Labs diagnostic tickets.")
    labs_list.add_argument("--status", default=None, choices=["OPEN", "RESOLVED", "CANCELLED"], type=str.upper,
                           help="Filter tickets by status.")
    labs_list.add_argument("--field", default=None, help="Filter tickets referencing a datafield ID.")
    labs_list.add_argument("--limit", type=_positive_count, default=50, help="Maximum tickets returned (up to 100).")
    labs_list.bind_handler("labs.cmd_labs_list")

    labs_show = labs_sub.add_parser("show", help="Inspect one BRAIN Labs ticket card and Python snippet.")
    labs_show.add_argument("ticket_id", metavar="TICKET_ID", help="Labs ticket ID returned by `labs open`.")
    labs_show.bind_handler("labs.cmd_labs_show")

    labs_resolve = labs_sub.add_parser("resolve", help="Resolve an OPEN BRAIN Labs ticket with returned stats.")
    labs_resolve.add_argument("ticket_id", metavar="TICKET_ID", help="Open Labs ticket ID to resolve.")
    labs_resolve.add_argument("--summary", required=True, help="Summary findings from BRAIN Labs.")
    labs_resolve.add_argument("--metrics", default=None, help="Optional JSON object of returned summary statistics.")
    labs_resolve.add_argument("--chosen-branch", default=None, dest="chosen_branch",
                              help="Selected next-step branch recorded on the ticket.")
    labs_resolve.bind_handler("labs.cmd_labs_resolve")

    labs_cancel = labs_sub.add_parser("cancel", help="Cancel an OPEN BRAIN Labs ticket.")
    labs_cancel.add_argument("ticket_id", metavar="TICKET_ID", help="Open Labs ticket ID to cancel.")
    labs_cancel.add_argument("--reason", default=None, help="Reason for cancelling the ticket.")
    labs_cancel.bind_handler("labs.cmd_labs_cancel")

    labs_suggest = labs_sub.add_parser("suggest", help="Identify ledger fields with repeated anomalies needing Labs.")
    labs_suggest.add_argument("--region", default=None, type=str.upper, help="Filter ledger entries by region.")
    labs_suggest.add_argument("--field", default=None, help="Filter suggestions to one field ID.")
    labs_suggest.add_argument("--min-attempts", type=_positive_count, default=3, dest="min_attempts",
                              help="Minimum attempts before flagging repeated anomalies (default 3).")
    labs_suggest.add_argument("--limit", type=_positive_count, default=50, help="Maximum suggestions returned (up to 100).")
    labs_suggest.bind_handler("labs.cmd_labs_suggest")

    abl = sub.add_parser(
        "ablate",
        help="Generate leave-one-out and solo variants of a composite (no quota).",
        description="Answer 'does this leg earn its place?' with one batch "
                    "instead of hand-writing each variant. Writes a research "
                    "file; run it with `simulate`, then read it back with "
                    "`compare --contributions`.")
    abl.add_argument("file", nargs="?",
                     help="Research file (JSON) holding the composite. Omit with --expr.")
    abl.add_argument("--expr", default=None,
                     help="Composite expression: 'a = ...; b = ...; a + b'.")
    abl.add_argument("--ids", default=None,
                     help="Comma-separated ledger ids: write one ablation file per alpha. "
                          "Named sums use named legs; other parseable expressions use structural drop-term variants.")
    abl.add_argument("--out-dir", default=None,
                     help="With --ids, write <id>.json here (default: the research dir).")
    abl.add_argument("--modes", default="full,loo,solo",
                     help="Comma list from full, loo, solo (default all three).")
    _add_settings_args(abl)
    abl.add_argument("--out", default=None,
                     help="Write the research file here instead of only reporting it.")

    abl.bind_handler("experiments.cmd_ablate")

    cmp_ = sub.add_parser(
        "compare",
        help="Find and compare saved research batches using training evidence.",
        description="Read explicit result files or discover matching batches in the research "
                    "directory. Select the latest files and inspect labelled train metrics "
                    "without globbing or parsing JSON in a separate script.")
    cmp_.add_argument("files", nargs="*", help="Explicit result JSON paths, or - for stdin.")
    cmp_.add_argument("--match", action="append", default=[], metavar="GLOB",
                      help="Find result files under the research directory; quote the glob. Repeatable.")
    cmp_.add_argument("--latest", nargs="?", type=int, const=1, default=None, metavar="N",
                      help="Read only the newest N matching files by modification time (1 when omitted).")
    cmp_.add_argument("--min-fitness", type=float, default=None)
    cmp_.add_argument("--sort", default=None,
                      choices=["none", "fitness", "sharpe", "turnover", "returns", "id"],
                      help="Train sort (default fitness); frozen validation retains saved order.")
    cmp_.add_argument("--frozen", action="store_true",
                      help="Validate --selection without filtering or reordering on test evidence.")
    cmp_.add_argument("--contributions", action="store_true",
                      help="Also compute per-leg contributions from ablate labels.")
    cmp_.add_argument("--per-file", action="store_true",
                      help="Report contributions per input file so identically named ablation arms stay separate.")
    _add_selection_args(cmp_)
    _add_cost_args(cmp_)
    cmp_.add_argument("--summary", action="store_true",
                      help="Show bounded evidence rows with run identity, scope and missing evidence.")
    cmp_.add_argument("--format", choices=("json", "markdown"), default="json",
                      help="Include a Markdown table inside the JSON result; missing evidence stays unknown.")

    cmp_.bind_handler("experiments.cmd_compare")

    brief = sub.add_parser(
        "brief",
        help="One bounded document describing where the research stands (no quota; train-only scores).",
        description="Book composition, train-only recent scores and setbacks, source "
                    "paths, new write-ups and open questions. Start here, then read "
                    "only the evidence needed for the current research question.")
    brief.add_argument("--days", type=float, default=7.0,
                       help="How far back 'recent' reaches (default 7).")
    brief.add_argument("--top", type=int, default=5,
                       help="Maximum items per list, including memory and each thread state (at least 1).")
    brief.add_argument("--registry", default=None)
    brief.add_argument("--alpha", metavar="ALPHA_ID",
                       help="Also show claims that cite this Alpha, even when outside the recent claims list.")

    brief.bind_handler("brief.cmd_brief")

    ask = sub.add_parser(
        "ask",
        help="Query the local ledger: filter, group, summarise, correlate.",
        description="Filter ledger entries, group statistics, measure within-panel slopes, "
                    "or correlate cached PnL without network requests.")
    ask.add_argument("--where", default="",
                     help="Comma list of field=value / field!=value; fields: " +
                          ", ".join(alpha_registry.QUERY_FIELDS) +
                          " plus check=NAME:RESULT and has=metrics|pnl|checks.")
    ask.add_argument("--by", default=None,
                     help="Grouping axis; one of " + ", ".join(alpha_registry.QUERY_FIELDS) + ".")
    ask.add_argument("--stat", default="n",
                     help="Comma list: n, floor_share, median:METRIC, mean:METRIC, "
                          "p25:METRIC, p75:METRIC, min:METRIC, max:METRIC.")
    ask.add_argument("--panel", default="",
                     help="Comma list of metrics whose within-panel slope against numeric --by is reported.")
    ask.add_argument("--factor-ids", default=None,
                     help="Comma-separated ids whose average PnL becomes a factor; every "
                          "matched entry is correlated against it. Use it to ask how "
                          "many alphas are re-parameterisations of one measured leg.")
    ask.add_argument("--factor-where", default=None,
                     help="Build the factor from a ledger query instead of --factor-ids, "
                          "e.g. --factor-where status=ACTIVE for 'correlate every match "
                          "against the live book'.")
    ask.add_argument("--factor-threshold", type=float, default=0.8,
                     help="|r| at or above this counts as a variant of the factor "
                          "(default 0.8).")
    ask.add_argument("--matrix", default=None, choices=["corr"],
                     help="Pairwise correlation over cached PnL of matched entries.")
    ask.add_argument("--matrix-within", default="expr",
                     choices=["none", "expr", "family", "neutralization"],
                     help="Restrict matrix pairs to entries sharing this key. The "
                          "default (expr) answers 'same construction, different "
                          "settings' and therefore reports very few pairs when every "
                          "entry is a distinct expression - use --matrix-within none "
                          "for the whole matched set.")
    ask.add_argument("--min-overlap", type=int, default=200,
                     help="Shared trading days required for each correlation pair.")
    ask.add_argument("--list", action="store_true",
                     help="Include one line per matched entry.")
    ask.add_argument("--limit", type=int, default=20,
                     help="Maximum listed entries or correlation pairs.")
    ask.add_argument("--registry", default=None)
    ask.bind_handler("ledger.cmd_ask")

    views = sub.add_parser(
        "views",
        help="Who looked at test-period numbers, when, and for which alphas.",
        description="Reads the append-only log of validation views and their frozen selection identity.")
    views.add_argument("--alpha", default=None, help="Only entries naming this alpha id.")
    views.add_argument("--limit", type=int, default=50)

    views.bind_handler("brief.cmd_views")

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
    a_get.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                       type=_non_negative_seconds, default=180.0,
                       help="Wait budget for each requested evidence view (performance or recordsets).")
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
    a_chk.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                       type=_non_negative_seconds, default=180.0,
                       help="Seconds to wait for each alpha's async check job (default 180).")
    _add_session_args(a_chk)

    a_chk.bind_handler("alphas.cmd_alpha_check")

    a_submit = alpha_sub.add_parser("submit", help="Check or submit one alpha by ID, with or without a run.")
    a_submit.add_argument("alpha_id")
    a_submit.add_argument("--yes", action="store_true", help="Authorize submission after live checks pass.")
    a_submit.add_argument("--force", action="store_true",
                          help="Override blocking checks; unverified production correlation requires separate confirmation.")
    a_submit.add_argument("--confirm-unverified-prod", action="store_true",
                          help="With --yes --force, explicitly acknowledge that production correlation is unverified.")
    a_submit.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                          type=_non_negative_seconds, default=180.0,
                          help="Wait budget for live platform checks and submission status reads.")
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
    a_sc.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                      type=_non_negative_seconds, default=30.0,
                      help="Wait budget for platform self-correlation (default 30).")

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
    a_pc.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                      type=_non_negative_seconds, default=60.0,
                      help="Wait budget for the production correlation endpoint (default 60).")
    _add_session_args(a_pc)
    a_pc.bind_handler("alphas.cmd_alpha_prod_corr")

    a_pp = alpha_sub.add_parser(
        "pp-corr",
        help="Power Pool correlation detail via GET /alphas/{id}/correlations/power-pool.",
        description="Fetches Power Pool correlation records/histogram and checks the strict < 0.5 ceiling.")
    a_pp.add_argument("alpha_id")
    a_pp.add_argument("--limit", type=float, default=0.5,
                      help="Power Pool correlation ceiling (< limit required, default 0.5).")
    a_pp.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                      type=_non_negative_seconds, default=60.0,
                      help="Wait budget for the Power Pool correlation endpoint (default 60).")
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
    a_ready.add_argument("--max-wait-seconds", "--max-wait", dest="max_wait",
                         type=_non_negative_seconds, default=180.0,
                         help="Wait budget for live platform checks (default 180).")
    _add_session_args(a_ready)
    a_ready.bind_handler("alphas.cmd_alpha_readiness")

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
    _add_session_args(a_list)

    a_list.bind_handler("alphas.cmd_alpha_list")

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

    for parser_name in ("l_lst",):
        pass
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
    l_sync.add_argument("--max-wait-seconds", "--max-wait", type=float, default=300.0,
                        help="Network wait budget shared by login, listing, metrics and PnL (default 300s).")
    l_sync.add_argument("--dry-run", action="store_true", dest="dry_run")
    l_sync.add_argument("--registry", default=None)
    l_sync.add_argument("--hidden", action="store_true", help="Select the platform's hidden-alpha scope.")
    l_sync.add_argument("--alpha-type-not", default=None, metavar="TYPE",
                        help="Explicit type exclusion; omitted means no type exclusion.")
    l_sync.add_argument("--pnl", action="store_true",
                        help="Refresh daily PnL and record pagination/coverage evidence.")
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
    ra_sim.add_argument("--workers", type=int, default=2, help="Concurrent RA worker threads (1..4).")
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
    ra_chk.add_argument("--max-wait-seconds", type=float, default=45.0, dest="max_wait_seconds")
    _add_session_args(ra_chk)
    ra_chk.bind_handler("region_agnostic.cmd_ra_check")

    ra_res = ra_sub.add_parser(
        "resume",
        help="Resume polling SUBMITTED/TIMEOUT RA simulations from ledger or explicit simulation URLs/IDs without re-POSTing.",
    )
    ra_res.add_argument("simulation", nargs="*", help="Optional simulation IDs or full Location URLs (omit to resume pending ledger entries).")
    ra_res.add_argument("--ledger", default=None, help="RA JSONL ledger path (defaults to <research_dir>/ra-ledger.jsonl).")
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
    fmt.bind_handler("experiments.cmd_fmt")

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

    br = sub.choices["brief"]
    br.add_argument("--drift", action="store_true",
                    help="Also compare the platform's ACTIVE set with the ledger "
                         "(online; the rest of brief is offline).")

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
    a_self.bind_handler("alphas.cmd_alpha_self_check")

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
    a_corr.bind_handler("alphas.cmd_alpha_corr")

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
    _add_session_args(a_book)

    a_book.bind_handler("alphas.cmd_alpha_book")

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
    a_audit.bind_handler("alphas.cmd_alpha_audit")

    a_impact = alpha_sub.add_parser(
        "book-impact",
        help="Compute marginal Sharpe (dS_vol, dS_raw) and peer correlations vs the ACTIVE book.",
        description="Measures each candidate's marginal vol-weighted and raw-weighted Sharpe "
                    "contribution against the ACTIVE book using cached Parquet daily PnL.")
    a_impact.add_argument("alpha_id", nargs="+", help="One or more candidate alpha ids.")
    a_impact.add_argument("--exclude-challenge", action="store_true",
                          help="Exclude Challenge alphas from the book baseline.")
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
    a_impact.bind_handler("alphas.cmd_alpha_book_impact")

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
                         help="Subcommand and arguments (build|score-spec|recommend|gems ...).")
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

    _attach_examples(parser)
    return parser


_COMMAND_EXAMPLES = {
    "": ["brief", "inbox", "propose SPEC.json", "catalog fields fundamental6 --expressions --limit 10",
         "ledger list --family quality"],
    "help": ["help catalog fields", "help act"],
    "schema": ["schema propose", "schema act"],
    "propose": ["propose SPEC.json", "cat SPEC.json | research_cli.py propose --stdin"],
    "inbox": ["inbox", "inbox --gate GATE_TRIAGE"],
    "inspect": ["inspect RUN_ID", "inspect RUN_ID --arm arm_1"],
    "runs": ["runs --limit 20", "runs --state GATE_TRIAGE", "runs --prefix d08-y2- --flat"],
    "harvest": ["harvest --prefix d10-tb12 --min-fitness 2.0 --workers 12"],
    "labs": ["labs list --status OPEN", "labs suggest --region USA", "labs show TICKET_ID"],
    "act": [
        "act RUN_ID hydrate-pnl --top 3",
        "act RUN_ID approve-full",
        'act RUN_ID describe --name "Signal" --category ANALYST --tags rev --description "..."',
    ],
    "cancel": ["cancel RUN_ID --reason \"superseded\""],
    "wait": ["wait --max-wait 30", "wait --run-id RUN_ID --max-wait 60"],
    "breed": ["breed RUN_ID --out offspring.json --seed 17 --limit 4"],
    "shelf": ["shelf list", "shelf plan --max-correlation 0.70", "shelf sync"],
    "alpha submit": ["alpha submit ALPHA_ID", "alpha submit ALPHA_ID --yes"],
    "alpha audit": ["alpha audit RR92rlvz akeAOXg9 LLEgRpe1"],
    "alpha book-impact": ["alpha book-impact RR92rlvz akeAOXg9 --exclude-challenge --vs-ids vRZ3WpzA --joint"],
    "alpha crowd-proxy": [
        "alpha crowd-proxy --record RR92rlvz=0.8424",
        "alpha crowd-proxy kqv1aLYg omR3EVak akeAOXg9 --region GLB",
    ],
    "alpha resurrect": ["alpha resurrect --region GLB --pairs --vs-ids RR92rlvz"],
    "migrate-workspace": ["migrate-workspace --dry-run", "migrate-workspace"],
    "daemon": ["daemon start", "daemon status", "daemon config --quota-floor 200", "daemon stop"],
    "auth": ["auth check", "auth profile --consultant", "auth competitions"],
    "auth check": ["auth check"],
    "auth logout": ["auth logout", "auth logout --remote"],
    "auth profile": ["auth profile", "auth profile --consultant"],
    "auth competitions": ["auth competitions", "auth competitions --all"],
    "docs": ['docs get --query "power pool" --text', "docs list --query python --summary"],
    "docs list": ["docs list --query python --summary"],
    "docs get": ['docs get --query "power pool" --text',
                 "docs get how-translate-fast-expression-alpha-python-alpha",
                 "docs get how-translate-fast-expression-alpha-python-alpha --offline"],
    "docs articles": ["docs articles 41681062887191 --limit 5"],
    "docs article": ["docs article 41681217386903"],
    "forum": ['forum search "Systematic Predictions Challenge" --limit 5'],
    "forum topics": ["forum topics --limit 5"],
    "forum search": ['forum search "Systematic Predictions Challenge" --limit 5'],
    "forum get": ["forum get 41113878259479", "forum get 41113878259479 --refresh-meta"],
    "forum comments": ["forum comments 41996433774359 --limit 5"],
    "cache": ["cache info"],
    "cache info": ["cache info"],
    "cache clear": ["cache clear --kind metadata"],
    "catalog": ["catalog datasets --limit 10", "catalog fields fundamental6 --limit 10",
                "catalog field fnd6_newa1v1300_assets"],
    "catalog operators": ["catalog operators --search rank --limit 10"],
    "catalog datasets": ["catalog datasets --region USA --limit 10",
                         "catalog datasets --theme true --summary"],
    "catalog dataset": ["catalog dataset fundamental6"],
    "catalog field": ["catalog field fnd6_newa1v1300_assets"],
    "catalog fields": ["catalog fields fundamental6 --search liability --expressions --limit 10",
                       "catalog fields --dataset fundamental6 --summary"],
    "catalog inventory": ["catalog inventory --region KOR --universe TOP600 --stream"],
    "catalog find": ["catalog find debt --min-coverage 0.8",
                     "catalog find --region EUR --universe TOP2500 --dataset analyst69,analyst15 "
                     "--type MATRIX --max-alpha-count 0 --min-coverage 0.8 --sort pyramid-multiplier --stream"],
    "catalog concepts": ["catalog concepts --dataset fundamental6 --limit 10"],
    "catalog verify": ["catalog verify --fields close volume --strict"],
    "catalog categories": ["catalog categories"],
    "catalog field-audit": ["catalog field-audit --fields close,volume"],
    "lint": ['lint "rank(close)" --offline', "lint --file research.json",
             "lint --file reversal.py --offline"],
    "paper": ['paper "accruals stock returns" --limit 3',
              'paper --id W2741809807', 'paper --id W2741809807 --related references --limit 5',
              'paper --id W2741809807 --full-text --max-chars 12000'],
    "feed": ["feed --from-threads --workers 4 --timeout 30 --dry-run",
             'feed --topic "analyst revisions" --topic "earnings quality" --action',
             'feed --seed W2741809807 --follow citations --dry-run',
             'feed --source all --topic "earnings guidance" --max-topics 12 --summary --dry-run',
             'feed --sources-file radar-sources.json --summary --dry-run',
             'feed --market coinbase:BTC-USD --book-depth 10 --summary --dry-run'],
    "ablate": ['ablate --expr "a = rank(close); b = rank(volume); a + b" --out variants.json'],
    "compare": ["compare results.json --cost-bps 5 10 20 --freeze choice.json --summary",
                "compare --frozen --selection choice.json --summary",
                'compare --match "sample-batch*.json" --latest --sort none'],
    "brief": ["brief", "brief --days 7 --top 5"],
    "ask": ["ask --by neutralization --stat n,median:sharpe,floor_share",
            "ask --where status=ACTIVE --list"],
    "views": ["views --limit 10"],
    "alpha": ["alpha list --limit 10", "alpha get ALPHA_ID", "alpha readiness ALPHA_ID"],
    "alpha get": ["alpha get ALPHA_ID", "alpha get ALPHA_ID --performance",
                  "alpha get ALPHA_ID --correlations",
                  "alpha get ALPHA_ID --recordsets yearly-stats"],
    "alpha near": ['alpha near "rank(close)"', "alpha near ALPHA_ID"],
    "alpha check": ["alpha check ALPHA_ID", "alpha check ALPHA_A ALPHA_B --workers 2"],
    "alpha self-corr": ["alpha self-corr ALPHA_ID"],
    "alpha prod-corr": ["alpha prod-corr ALPHA_ID", "alpha prod-corr ALPHA_ID --save-archive pc.json"],
    "alpha pp-corr": ["alpha pp-corr ALPHA_ID"],
    "alpha readiness": ["alpha readiness ALPHA_ID",
                        'alpha readiness ALPHA_ID --track POWER_POOL --idea "Hypothesis..." --apply-description'],
    "alpha explain": ["alpha explain ALPHA_ID --no-corr"],
    "alpha list": ["alpha list --limit 10 --min-fitness 1", "alpha list --delay 1 --color GREEN"],
    "alpha self-check": ["alpha self-check ALPHA_ID"],
    "alpha corr": ["alpha corr ALPHA_A ALPHA_B --vs-book"],
    "alpha book": ["alpha book --limit 10", "alpha book --income"],
    "ledger": ["ledger list --family quality", "ledger coverage --list-missing"],
    "ledger sync": ["ledger sync --dry-run", "ledger sync --pnl"],
    "ledger record": ['ledger record ALPHA_ID --family quality --mechanism "profitability"'],
    "ledger list": ["ledger list --family quality --min-fitness 1", "ledger list --field close"],
    "ledger label": ["ledger label ALPHA_ID --family quality --verdict candidate"],
    "ledger impact": ["ledger impact ALPHA_ID"],
    "ledger lineage": ["ledger lineage ALPHA_ID"],
    "ledger coverage": ["ledger coverage --list-missing"],
}


def _command_children(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            summaries = {child.dest: child.help for child in action._choices_actions}
            return {name: (child, summaries.get(name, ""))
                    for name, child in action.choices.items()}
    return {}


def _examples(parser):
    path = " ".join(parser.prog.split()[1:])
    return ["python research_cli.py " + example for example in _COMMAND_EXAMPLES.get(path, [])]


def _attach_examples(parser):
    examples = _examples(parser)
    if examples:
        parser.epilog = "Examples:\n  " + "\n  ".join(examples)
    for child, summary in _command_children(parser).values():
        if child.description is None:
            child.description = summary
        _attach_examples(child)


def _find_command_parser(parser, path):
    parts = [word for part in path for word in part.split()]
    for part in parts:
        children = _command_children(parser)
        if part not in children:
            parser.error("unknown command %r" % part,
                         suggestions=difflib.get_close_matches(part, children, n=3, cutoff=0.6))
        parser = children[part][0]
    return parser


def _type_name(action):
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "boolean"
    if action.type is int:
        return "integer"
    if action.type in (float, _positive_seconds, _non_negative_seconds):
        return "number"
    return "string"


def _describe_options(parser):
    options = []
    for action in parser._actions:
        if isinstance(action, (argparse._SubParsersAction, argparse._HelpAction, argparse._VersionAction)):
            continue
        entry = {"flags": action.option_strings or [action.dest], "type": _type_name(action)}
        entry["required"] = action.required
        if action.nargs is not None:
            entry["nargs"] = action.nargs
        if isinstance(action, argparse._AppendAction):
            entry["repeatable"] = True
        if action.choices:
            entry["choices"] = [str(c) for c in action.choices]
        if action.help:
            entry["help"] = action.help
        default = getattr(action, "documented_default", action.default)
        if default not in (None, False, [], argparse.SUPPRESS):
            entry["default"] = default
        options.append(entry)
    return options


def describe_parser(parser, name="research_cli.py"):
    """Derive the complete call contract from the live parser."""
    description = {"command": name, "usage": parser.format_usage().strip(),
                   "options": _describe_options(parser), "examples": _examples(parser)}
    children = _command_children(parser)
    if children:
        description["subcommands"] = {name: describe_parser(child, name)
                                      for name, (child, _summary) in children.items()}
    return description


_OFFLINE_GATE_TOOLS = {
    "gate_arms": {"usage": "python tools/gate_arms.py INPUT [--out-dir DIR] [--fail-on-skip] "
                           "[--override REASON] [--dispatch-spec PATH]",
                  "description": "Filter a research batch using local prior and PnL evidence.",
                  "skip_exit_code": EXIT_CODES["GATE_SKIPPED"]},
    "prior_gate": {"usage": "python prior_gate.py [--research-dir DIR] {migrate,check,report} ...",
                   "description": "Build, query and report the offline prior index."},
}


@cache
def application_parser():
    """Share static command declarations across CLI calls and brief discovery."""
    return build_parser()


def top_level_commands():
    """Names of the top-level commands, so callers can point at the surface.

    A digest that never mentions the command surface is how a useful command
    stays invisible: the reader rebuilds what already exists.
    """
    return sorted(_command_children(application_parser()))


def _help_document(parser):
    children = _command_children(parser)
    document = {"usage": parser.format_usage().strip(), "description": parser.description,
                "examples": _examples(parser)}
    if children:
        document["commands"] = {name: summary for name, (_child, summary) in children.items()}
        document["common_options"] = _describe_options(parser)
    else:
        document["options"] = _describe_options(parser)
    document["next"] = "Use --help for terminal help, or schema COMMAND [SUBCOMMAND] for the JSON contract."
    if parser.prog == "research_cli.py":
        document["offline_tools"] = _OFFLINE_GATE_TOOLS
    return document


def cmd_help(parser, args, _sink):
    """Return structured usage and command options for a command path."""
    return _help_document(_find_command_parser(parser, args.path))


def cmd_schema(parser, args, _sink):
    """Emit the full machine-readable call contract or one command's schema."""
    from .research_route import SPEC_CONTRACT

    if args.name:
        selected = _find_command_parser(parser, args.name)
        return {"tool": "research_cli.py", "version": VERSION,
                "exit_codes": EXIT_CODES, "error_codes": ERROR_CODES,
                **({"campaign_spec": SPEC_CONTRACT} if args.name[0] in {"propose", "breed"} else {}),
                "command": describe_parser(selected, " ".join(selected.prog.split()[1:]))}
    described = describe_parser(parser)
    contract = {
        "tool": "research_cli.py",
        "version": VERSION,
        "stdout_contract": "exactly one JSON document, success or failure",
        "success_envelope": {"ok": True, "command": "propose", "data": "..."},
        "error_envelope": {
            "ok": False,
            "command": "propose",
            "error": {"code": "INVALID_INPUT", "message": "...", "hint": "..."},
        },
        "exit_codes": EXIT_CODES,
        "error_codes": ERROR_CODES,
        "research_file": config_io.RESEARCH_FILE_SPEC,
        "campaign_spec": SPEC_CONTRACT,
        "settings_defaults": ml.DEFAULT_SETTINGS,
        "settings_hints": {
            "region": ml.REGIONS,
            "neutralization": ml.NEUTRALIZATIONS,
            "universe": ml.UNIVERSES,
        },
        "settings_validation": {
            "offline": "structural validation only; descriptive hints are not permission limits",
            "online_source": "authenticated OPTIONS /simulations",
            "discovery": "auth check",
            "extensions": "--setting NAME=VALUE or settings in a research file",
            "unknown": "unpublished or stale capability evidence does not prove availability",
        },
        "credentials": {
            "env": ["BRAIN_USERNAME", "BRAIN_PASSWORD"],
            "file": ".env next to machine_lib.py (git-ignored)",
            "precedence": "real environment variables win over .env",
        },
        "session_cache": {
            "path": str(ml.session_cache_path()),
            "format": "cache envelope, mode 0600",
            "single_flight": "concurrent CLI calls share one login (file lock)",
            "note": ("cookies are reused until just before expiry and the file "
                     "lives outside the git working tree"),
        },
        "cache": {
            "root": research_paths.cache_root(),
            "layout": {
                "session": str(ml.session_cache_path()),
                "metadata": research_paths.metadata_root(),
                "locks": os.path.join(research_paths.cache_root(), "locks"),
            },
            "metadata_policy": ml.metadata_cache_policy(),
            "metadata_ttl_env": "BRAIN_METADATA_TTL (seconds; 0 disables)",
            "metadata_kinds": ["datasets", "datafields", "operators",
                               "operator-doc", "data-categories"],
            "stale_on_error": ("a failed refetch serves the last snapshot with "
                               "cache.stale=true instead of failing the command"),
            "commands": ["cache info", "cache clear --kind session|metadata|all",
                         "auth logout"],
        },
        "research_paths": research_paths.describe(),
        "offline_tools": _OFFLINE_GATE_TOOLS,
        "commands": described,
    }
    return contract
