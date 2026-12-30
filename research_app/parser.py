"""Command parsing, terminal help, and the JSON command contract."""

from __future__ import annotations

import argparse
import difflib
import json
import math
from functools import cache, partial
from importlib import import_module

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

    auth = sub.add_parser(
        "auth",
        help="Credentials, Consultant sync, platform notices, themes, API probes, and local caches.",
    )
    auth_sub = auth.add_subparsers(dest="subcommand", metavar="<action>",
                                   parser_class=JsonArgumentParser)
    auth_check = auth_sub.add_parser(
        "check", help="Verify credentials and report account permissions.")
    _add_session_args(auth_check)
    auth_check.bind_handler("account.cmd_auth_check")

    auth_sync = auth_sub.add_parser(
        "sync",
        help="One-shot Consultant grounding: sync official pyramids, OS scope, leaderboard, income, and themes.",
    )
    auth_sync.add_argument("--start-date", default=None, help="Optional YYYY-MM-DD pyramid window start override.")
    auth_sync.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD pyramid window end override.")
    auth_sync.add_argument("--skip-consultant", action="store_true", help="Skip refreshing consultant-state.json.")
    _add_session_args(auth_sync)
    auth_sync.bind_handler("account.cmd_auth_sync")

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

    leaderboard_p = auth_sub.add_parser(
        "leaderboard", help="Read consultant correlations, counts, osmosis rank and factors.")
    _add_session_args(leaderboard_p)
    leaderboard_p.bind_handler("account.cmd_leaderboard")

    themes_p = auth_sub.add_parser(
        "themes", help="List observed platform themes with regions, multipliers and freshness (offline).")
    themes_p.add_argument("--limit", type=_non_negative_integer, default=50,
                          help="Maximum themes to return; 0 returns none.")
    themes_p.bind_handler("themes.cmd_themes_list")

    messages_p = auth_sub.add_parser(
        "messages", help="Read platform notices: themes, quotas, eligibility, Osmosis.")
    messages_p.add_argument("--limit", type=_non_negative_integer, default=50,
                            help="How many notices to read, newest first (1-100).")
    messages_p.add_argument("--since", default=None, help="Only notices on or after this YYYY-MM-DD date.")
    messages_p.add_argument("--unread", action="store_true", help="Only notices not yet marked read.")
    messages_p.add_argument("--full", action="store_true",
                            help="Return the whole notice text, not a 240-character trim.")
    _add_session_args(messages_p)
    messages_p.bind_handler("account.cmd_messages")

    activities_p = auth_sub.add_parser(
        "activities", help="List the activity and payment categories on the account.")
    activities_p.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(activities_p)
    activities_p.bind_handler("account.cmd_activities")

    teams_p = auth_sub.add_parser("teams", help="List the teams this account belongs to.")
    teams_p.add_argument("--limit", type=_non_negative_integer, default=50)
    _add_session_args(teams_p)
    teams_p.bind_handler("account.cmd_teams")

    api_probe = auth_sub.add_parser(
        "api-probe", help="GET a fixed list of BRAIN endpoints and report status codes.")
    api_probe.add_argument("--alpha", default=None,
                           help="An alpha id for the per-alpha endpoints.")
    _add_session_args(api_probe)
    api_probe.bind_handler("account.cmd_api_probe")

    cache_p = auth_sub.add_parser(
        "cache", help="Inspect or clear local caches (session, catalog metadata).")
    cache_sub = cache_p.add_subparsers(dest="cache_action", metavar="<action>", required=True,
                                       parser_class=JsonArgumentParser)
    cache_info = cache_sub.add_parser(
        "info", help="Where caches live, what they hold, and how stale they are.")
    cache_info.bind_handler("account.cmd_cache_info")
    cache_clear = cache_sub.add_parser(
        "clear", help="Drop cached data. Locks are kept for running processes.")
    cache_clear.add_argument("--kind", choices=["session", "metadata", "all"],
                             default="all", help="What to clear (default: all).")
    cache_clear.bind_handler("account.cmd_cache_clear")

    _add_reference_commands(sub)


def _add_catalog_and_lint_commands(sub):
    catalog_parser = sub.add_parser(
        "catalog", help="Quota-free metadata: operators, datasets, fields, scouting, and offline field mining.")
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

    cat_s = cat.add_parser(
        "scout",
        help="Scout low-alphaCount / blank-pyramid datasets & fields (or datasets-only with --no-fields) and emit a lean spec.")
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
    cat_s.add_argument("--no-fields", action="store_true", dest="no_fields",
                       help="Return ranked low-alphaCount datasets only without fetching fields.")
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
    cat_s.add_argument("--lease-ttl", type=float, default=0.0, dest="lease_ttl",
                       help="Acquire TTL scope_leases (seconds) on returned datasets to prevent multi-agent collisions (0 disables).")
    cat_s.add_argument("--lease-owner", default=None, dest="lease_owner",
                       help="Agent/subagent owner identifier for scope_leases (default scout:<pid>).")
    _add_session_args(cat_s)
    cat_s.bind_handler("catalog.cmd_catalog_scout")

    cat_mine = cat.add_parser(
        "mine",
        help="Review cached fields absent from ledger expressions, definition gaps, and dataset turnover (offline).",
        description="Offline screening in the default simulation scope: separate numeric "
                    "fields from labels and VECTOR/EVENT reductions needing a definition. "
                    "Pass --unused-only for a compact per-dataset summary of untouched fields.")
    cat_mine.add_argument("--unused-only", action="store_true", dest="unused_only",
                          help="Return compact per-dataset unused catalog fields summary.")
    cat_mine.add_argument("--top", type=int, default=4,
                          help="Highest-coverage unused fields to show per dataset with --unused-only.")
    cat_mine.add_argument("--dataset", default=None,
                          help="Restrict to one dataset id (default: every dataset).")
    cat_mine.add_argument("--min-coverage", type=float, default=0.3,
                          dest="min_coverage")
    cat_mine.add_argument("--turnover-band", default="0.08,0.25", dest="turnover_band",
                          help="MIN,MAX for sorting observed dataset train turnover; "
                               "not a field cadence estimate.")
    cat_mine.add_argument("--limit", type=int, default=4,
                          help="Rows to show per dataset in each review category.")
    cat_mine.add_argument("--expr", default=None,
                          help="Semicolon-separated sub-expressions to apply --shape to. "
                               "Choose vector reductions explicitly after reviewing their semantics.")
    cat_mine.add_argument("--shape", default="raw",
                          choices=("raw", "centre", "midtier", "change", "ratio_assets"),
                          help="Construction to apply to each --expr.")
    cat_mine.add_argument("--smooth", type=int, default=0,
                          help="Wrap each field in ts_mean(x, N) before ranking; daily "
                               "attention fields reorder every day without it.")
    cat_mine.add_argument("--arms", type=int, default=8,
                          help="Arms to emit in the spec.")
    cat_mine.add_argument("--emit", default=None, metavar="PATH",
                          help="Draft a scan of numeric-review fields or explicit --expr; "
                               "never silently aggregate vectors or overwrite an existing spec.")
    cat_mine.add_argument("--name", default=None, help="Spec batch name.")
    cat_mine.add_argument("--registry", default=None)
    cat_mine.bind_handler("mine.cmd_mine")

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
    lint.add_argument("--track", type=str.upper, default=None,
                      choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS", "SUPER"],
                      help="Apply track-aware physics IR checks (pyramid, pp/power_pool, osmosis, super, regular).")
    _add_settings_args(lint)
    lint.add_argument("--denylist", default=None,
                      help="Override the learned denylist path.")
    _add_session_args(lint)
    lint.bind_handler("validation.cmd_lint")


def _add_workflow_and_daemon_commands(sub):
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
    brief.add_argument("--drift", action="store_true",
                       help="Also compare the platform's ACTIVE set with the ledger "
                            "(online; the rest of brief is offline).")
    brief.add_argument("--sync", action="store_true",
                       help="Run one-shot Consultant `auth sync` (pyramids, OS scope, leaderboard, income) first.")
    brief.bind_handler("brief.cmd_brief")

    propose_p = sub.add_parser(
        "propose",
        help="Validate (and optionally GM-gate & prior-rank) a spec offline and enqueue into AUTO_PREFLIGHT.",
        description="Synchronously checks FASTEXPR/Python syntax, experiment design, `idea` presence, "
                    "and active request duplicates, optionally running built-in GM + prior_gate + "
                    "prior_ranker (`--gate` / `--top N`) before persisting the run and waking the daemon.")
    propose_p.add_argument("spec", nargs="?", default=None,
                           help="Path to SPEC.json or '-' for stdin.")
    propose_p.add_argument("--stdin", action="store_true", help="Read SPEC JSON from stdin.")
    propose_p.add_argument("--name", default=None, help="Optional override name for the run.")
    propose_p.add_argument("--track", type=str.upper, default=None,
                           choices=["REGULAR", "POWER_POOL", "PP", "PYRAMID", "OSMOSIS"],
                           help="Target track override for track-aware physics lint & validation.")
    propose_p.add_argument("--gate", action="store_true",
                           help="Run built-in offline GM + prior_gate + prior_ranker before enqueueing.")
    propose_p.add_argument("--top", type=_positive_count, default=None,
                           help="Keep top-N ranked arms (preserving control arms) after offline gating.")
    propose_p.add_argument("--max-ops", type=_positive_count, default=8, dest="max_ops",
                           help="Maximum FASTEXPR operator count when --gate/--top is enabled (default 8).")
    propose_p.add_argument("--require-econ", action="store_true", dest="require_econ",
                           help="Require explicit `economic_relation` on every arm when gating.")
    propose_p.add_argument("--block-lit", action="store_true", dest="block_lit",
                           help="Drop arms targeting already-LIT (>=3/3) pyramids when gating.")
    propose_p.add_argument("--ignore-beliefs", action="store_true", dest="ignore_beliefs",
                           help="Bypass active SQLite `beliefs` blocks for an intentional re-test.")
    propose_p.add_argument("--respect-leases", action="store_true", dest="respect_leases",
                           help="Block arms whose datasets are actively leased by another agent in `scope_leases`.")
    propose_p.add_argument("--lease-owner", default=None, dest="lease_owner",
                           help="Current agent owner ID when checking `scope_leases`.")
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

    daemon_p = sub.add_parser(
        "daemon",
        help="Manage the unified resident daemon (state-machine scheduler + warm Unix-socket server).",
    )
    daemon_sub = daemon_p.add_subparsers(dest="daemon_command", required=True, parser_class=JsonArgumentParser)
    d_start = daemon_sub.add_parser("start", help="Start the resident daemon if not already running.")
    d_start.bind_handler("daemon.cmd_daemon_start")
    d_stop = daemon_sub.add_parser("stop", help="Stop the resident daemon cleanly.")
    d_stop.bind_handler("daemon.cmd_daemon_stop")
    d_status = daemon_sub.add_parser("status", help="Show daemon status, active run counts, warm socket health, and config.")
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
    d_cfg.add_argument("--max-pending-gates", type=_non_negative_integer, default=None, dest="max_pending_gates",
                       help="Cap pending GATE_* runs before blocking new proposals or L2 gate promotions (default 24; 0 disables).")
    d_cfg.bind_handler("daemon.cmd_daemon_config")
    d_ping = daemon_sub.add_parser("ping", help="Ping the resident daemon's warm Unix-socket server.")
    d_ping.bind_handler("daemon.cmd_daemon_ping")
    d_reload = daemon_sub.add_parser(
        "reload", help="Hot-reload in-memory GBDT prior, SVD, book-marginal, and catalog caches.")
    d_reload.bind_handler("daemon.cmd_daemon_reload")
    d_migrate = daemon_sub.add_parser(
        "migrate", help="Import legacy v3 backlog/ and backlog-results/ state into v4 runs/.")
    d_migrate.add_argument("--dry-run", action="store_true",
                           help="Preview migration without writing runs/ or moving backlog.")
    d_migrate.bind_handler("daemon.cmd_migrate_workspace")
    d_gc = daemon_sub.add_parser(
        "gc",
        help="Purge stale worker locks & temp files, prune expired leases, and archive legacy root clutter (dry-run by default).",
    )
    d_gc.add_argument("--apply", action="store_true",
                      help="Execute deletions/moves (without --apply, reports counts only).")
    d_gc.add_argument("--archive-legacy", action="store_true", dest="archive_legacy",
                      help="Move stale legacy root files/dirs and superseded vault JSON/JSONL into <research_dir>/archive/.")
    d_gc.add_argument("--older-than-days", type=float, default=14.0, dest="older_than_days",
                      help="Minimum age in days for archiving legacy root files/dirs (default 14).")
    d_gc.bind_handler("daemon.cmd_daemon_gc")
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
    _add_catalog_and_lint_commands(sub)
    _add_workflow_and_daemon_commands(sub)
    parser_groups.add_alpha_commands(sub)
    parser_groups.add_book_commands(sub)
    parser_groups.add_ledger_and_shelf_commands(sub)
    parser_groups.add_superalpha_and_ra_commands(sub)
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
