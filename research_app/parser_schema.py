"""CLI command examples, parser introspection, and structured `help` / `schema` handlers."""

from __future__ import annotations

import argparse
import difflib
import os

import machine_lib as ml
import research_config as config_io
import research_paths

from .runtime import ERROR_CODES, EXIT_CODES, VERSION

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

_OFFLINE_GATE_TOOLS = {
    "gate_arms": {"usage": "python tools/gate_arms.py INPUT [--out-dir DIR] [--fail-on-skip] "
                           "[--override REASON] [--dispatch-spec PATH]",
                  "description": "Filter a research batch using local prior and PnL evidence.",
                  "skip_exit_code": EXIT_CODES["GATE_SKIPPED"]},
    "prior_gate": {"usage": "python prior_gate.py [--research-dir DIR] {migrate,check,report} ...",
                   "description": "Build, query and report the offline prior index."},
}


def command_children(parser):
    """Return ``{subcommand_name: (subparser, summary)}`` for an ``ArgumentParser``."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            summaries = {child.dest: child.help for child in action._choices_actions}
            return {name: (child, summaries.get(name, ""))
                    for name, child in action.choices.items()}
    return {}


def _examples(parser):
    path = " ".join(parser.prog.split()[1:])
    return ["python research_cli.py " + example for example in _COMMAND_EXAMPLES.get(path, [])]


def attach_examples(parser):
    """Recursively attach ``epilog`` example invocations and default descriptions to subparsers."""
    examples = _examples(parser)
    if examples:
        parser.epilog = "Examples:\n  " + "\n  ".join(examples)
    for child, summary in command_children(parser).values():
        if child.description is None:
            child.description = summary
        attach_examples(child)


def _find_command_parser(parser, path):
    parts = [word for part in path for word in part.split()]
    for part in parts:
        children = command_children(parser)
        if part not in children:
            parser.error(f"unknown command {part!r}",
                         suggestions=difflib.get_close_matches(part, children, n=3, cutoff=0.6))
        parser = children[part][0]
    return parser


def _type_name(action):
    from . import parser as _parser_mod

    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "boolean"
    if action.type in (
        int,
        _parser_mod._positive_count,
        _parser_mod._non_negative_integer,
        _parser_mod._ra_worker_count,
    ):
        return "integer"
    if action.type in (
        float,
        _parser_mod._positive_seconds,
        _parser_mod._non_negative_seconds,
        _parser_mod._cost_bps,
    ):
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
    children = command_children(parser)
    if children:
        description["subcommands"] = {name: describe_parser(child, name)
                                      for name, (child, _summary) in children.items()}
    return description


def _help_document(parser):
    children = command_children(parser)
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
    return {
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
