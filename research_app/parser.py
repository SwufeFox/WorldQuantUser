"""Command parsing, terminal help, and the JSON command contract."""

from __future__ import annotations

import argparse
import difflib
import json
import math
from functools import cache, partial
from importlib import import_module

import alpha_registry
import field_contract
import machine_lib as ml

from .runtime import VERSION, CliError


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
            parsed._parser.error(f"unrecognized arguments: {' '.join(remaining)}")
        # argparse shares mutable defaults with the parser when a flag is absent.
        for key, value in vars(parsed).items():
            if isinstance(value, list) and value is parsed._parser.get_default(key):
                setattr(parsed, key, value.copy())
        return parsed

    def _check_value(self, action, value):
        if isinstance(action, argparse._SubParsersAction) and value not in action.choices:
            suggestions = difflib.get_close_matches(value, action.choices, n=3, cutoff=0.6)
            self.error(f"unknown command {value!r}", suggestions=suggestions)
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
            hint = f"did you mean {', '.join(suggestions)}? {hint}"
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


def _finite_float_type(*, name, parse_error, range_error, allow_zero, doc=None):
    def _parse(value):
        try:
            number = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(parse_error) from exc
        if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
            raise argparse.ArgumentTypeError(range_error)
        return number

    _parse.__name__ = name
    _parse.__qualname__ = name
    if doc is not None:
        _parse.__doc__ = doc
    return _parse


_non_negative_seconds = _finite_float_type(
    name="_non_negative_seconds",
    parse_error="must be a number of seconds",
    range_error="must be a finite number of seconds, zero or greater",
    allow_zero=True,
    doc='Seconds for TTL-style options, where 0 is meaningful (means "disabled").',
)

_cost_bps = _finite_float_type(
    name="_cost_bps",
    parse_error="cost must be a number of basis points",
    range_error="cost must be finite and non-negative",
    allow_zero=True,
)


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


_positive_seconds = _finite_float_type(
    name="_positive_seconds",
    parse_error="must be a number of seconds",
    range_error="must be a finite number of seconds greater than zero",
    allow_zero=False,
)


def _add_max_wait_arg(parser, *, default, help_text, dest="max_wait", arg_type=_non_negative_seconds):
    parser.add_argument(
        "--max-wait-seconds",
        "--max-wait",
        dest=dest,
        type=arg_type,
        default=default,
        help=help_text,
    )


def _add_catalog_scope_args(
    parser,
    *,
    require_region_universe=False,
    include_instrument_type=True,
    instrument_type_first=False,
):
    if include_instrument_type and instrument_type_first:
        parser.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])
    if require_region_universe:
        parser.add_argument("--region", type=str.upper, required=True)
        parser.add_argument("--universe", type=str.upper, required=True)
    else:
        parser.add_argument("--region", type=str.upper, default=ml.DEFAULT_SETTINGS["region"])
        parser.add_argument("--universe", type=str.upper, default=ml.DEFAULT_SETTINGS["universe"])
    parser.add_argument("--delay", type=_non_negative_integer, default=ml.DEFAULT_SETTINGS["delay"])
    if include_instrument_type and not instrument_type_first:
        parser.add_argument("--instrument-type", type=str.upper, default=ml.DEFAULT_SETTINGS["instrumentType"])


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


def _ra_worker_count(value):
    number = _positive_count(value)
    if number > 4:
        raise argparse.ArgumentTypeError("must be between 1 and 4")
    return number


def _setting_assignment(value):
    key, separator, raw = value.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError("expected NAME=VALUE")

    def invalid_constant(token):
        raise ValueError(f"non-finite JSON constant {token}")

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
    add(forum_sub, "session", "reference.cmd_forum_session",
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



def _add_core_auth_commands(sub, parser):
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


def _add_analysis_and_system_commands(sub):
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


def _add_catalog_and_lint_commands(sub):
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
    _add_catalog_scope_args(cat_ds, instrument_type_first=True)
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
    _add_catalog_scope_args(cat_find)
    cat_find.add_argument("--limit", type=int, default=25)
    _add_session_args(cat_find)
    cat_find.bind_handler("catalog.cmd_catalog_find")

    inventory = cat.add_parser("inventory", help="Enumerate all scoped datasets and fields with native coverage.")
    _add_catalog_scope_args(inventory, require_region_universe=True)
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
    _add_catalog_scope_args(cat_f)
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
    _add_catalog_scope_args(cat_cc)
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
    _add_catalog_scope_args(cat_vf)
    cat_vf.add_argument("--strict", action="store_true",
                        help="Exit with INVALID_INPUT when any name is unknown.")

    _add_session_args(cat_vf)
    cat_vf.bind_handler("catalog.cmd_catalog_verify")

    cat_c = cat.add_parser("categories", help="Data categories with crowding stats.")
    _add_catalog_scope_args(cat_c, include_instrument_type=False)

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
    _add_catalog_scope_args(cat_audit)

    _add_session_args(cat_audit)
    cat_audit.bind_handler("catalog.cmd_catalog_field_audit")

    cat_v = cat.add_parser(
        "virgin",
        help="Discover low-alphaCount virgin datasets and high-coverage MATRIX/VECTOR fields.")
    _add_catalog_scope_args(cat_v)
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
    _add_catalog_scope_args(cat_s)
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


def _add_workflow_and_daemon_commands(sub):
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
    runs_p.add_argument("--state", default=None, help="Filter runs by exact state name (or comma-separated states with --archive-stale-days).")
    runs_p.add_argument("--prefix", default=None, help="Filter runs whose run_id or name starts with PREFIX.")
    runs_p.add_argument("--flat", action="store_true",
                        help="Include compact train-only per-arm status/metric rows under each run.")
    runs_p.add_argument("--limit", type=_positive_count, default=50)
    runs_p.add_argument("--archive-stale-days", type=float, default=None,
                        help="Archive untouched pre-describe GATE_* runs older than N days into ARCHIVED.")
    runs_p.add_argument("--dry-run", action="store_true",
                        help="Preview how many stale gate runs would be archived without mutating workspace.db.")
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
    _add_max_wait_arg(wait_p, default=30.0, help_text="Bounded wait timeout in seconds (capped at 60s).")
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


def _add_experiment_and_brief_commands(sub):
    abl = sub.add_parser(
        "ablate",
        help="Generate leave-one-out and solo variants of a composite (no quota).",
        description="Answer 'does this leg earn its place?' with one batch "
                    "instead of hand-writing each variant. Writes a research "
                    "file; run it with `propose`, then read it back with "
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

    abl.bind_handler("exp_compare.cmd_ablate")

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

    cmp_.bind_handler("exp_compare.cmd_compare")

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
    br = sub.choices["brief"]
    br.add_argument("--drift", action="store_true",
                    help="Also compare the platform's ACTIVE set with the ledger "
                         "(online; the rest of brief is offline).")



def build_parser():
    """Build the complete CLI argument parser with subcommands, defaults and examples."""
    from . import parser_groups, parser_schema

    parser = JsonArgumentParser(
        prog="research_cli.py",
        description="WorldQuant research: discover data, check expressions, run experiments, "
                    "and keep the evidence. Results are JSON; progress goes to stderr.",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    sub = parser.add_subparsers(dest="command", metavar="<command>",
                                parser_class=JsonArgumentParser)

    _add_core_auth_commands(sub, parser)
    _add_analysis_and_system_commands(sub)
    _add_catalog_and_lint_commands(sub)
    _add_workflow_and_daemon_commands(sub)
    _add_experiment_and_brief_commands(sub)
    parser_groups.add_alpha_commands(sub)
    parser_groups.add_ledger_and_shelf_commands(sub)
    parser_groups.add_account_and_superalpha_commands(sub)
    parser_groups.add_wave_and_gm_commands(sub)

    parser_schema.attach_examples(parser)
    return parser


@cache
def application_parser():
    """Share static command declarations across CLI calls and brief discovery."""
    return build_parser()


def top_level_commands():
    """Names of the top-level commands, so callers can point at the surface."""
    from . import parser_schema

    return sorted(parser_schema.command_children(application_parser()))


from .parser_schema import (  # noqa: E402,F401
    _find_command_parser,
    _help_document,
    cmd_help,
    cmd_schema,
    describe_parser,
)
