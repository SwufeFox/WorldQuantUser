"""CLI reads for BRAIN's Zendesk community and Help Center."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import research_paths

from .reference_cache import read_cached
from .runtime import CliError, with_session
from .support_reader import support_get, support_pagination, with_support


def _resource_id(value):
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise CliError("INVALID_INPUT", "use the numeric ID from the BRAIN support link",
                       "pass the positive integer ID from the forum/Help Center URL or `docs articles` / `forum search`")
    return value


def _check_limit(value, maximum):
    if not 1 <= value <= maximum:
        raise CliError("INVALID_INPUT", f"--limit must be between 1 and {maximum}",
                       f"pass a value from 1 to {maximum}")


def _cursor_params(args):
    _check_limit(args.limit, 100)
    params = {"page[size]": args.limit}
    if args.cursor is not None:
        if not args.cursor.strip():
            raise CliError("INVALID_INPUT", "--cursor must be a non-empty after_cursor value",
                           "copy `pagination.after_cursor` from the previous response")
        params["page[after]"] = args.cursor
    return params


def _page_params(args, maximum):
    _check_limit(args.limit, maximum)
    if args.page < 1:
        raise CliError("INVALID_INPUT", "--page must be one or greater",
                       "pass --page 1 or greater")
    return {"page": args.page, "per_page": args.limit}


def _read(args, path, params, project):
    def read(brain_session):
        with with_support(brain_session) as support_session:
            return project(support_get(support_session, path, params=params))

    return read_cached(args, "support", {"path": path, "params": params or {}},
                       lambda: with_session(args, read))


def _records(payload, key, fields):
    rows = payload.get(key)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise CliError("SERVICE_ERROR", f"BRAIN support returned an invalid {key} list",
                       "retry with --refresh-meta or inspect the Support portal directly")
    return {key: [_project(row, fields) for row in rows], "count": payload.get("count"),
            "pagination": support_pagination(payload)}


def _record(payload, key, fields):
    row = payload.get(key)
    if not isinstance(row, dict) or row.get("id") is None:
        raise CliError("SERVICE_ERROR", f"BRAIN support returned an invalid {key}",
                       "verify the ID or retry with --refresh-meta")
    return {key: _project(row, fields)}


def _project(row, fields):
    return {key: row[key] for key in fields if key in row}


_TITLE_FIELDS = ("id", "title", "html_url", "created_at", "updated_at")
_POST_FIELDS = (*_TITLE_FIELDS, "topic_id", "comment_count", "status", "pinned", "closed")
_ARTICLE_FIELDS = (*_TITLE_FIELDS, "section_id", "locale")


def cmd_forum_topics(args, _sink):
    """List BRAIN community forum topics visible to the authenticated account."""
    return _read(args, "/api/v2/community/topics.json", _cursor_params(args),
                 lambda payload: _records(payload, "topics", ("id", "name", "html_url", "description")))


def cmd_forum_search(args, _sink):
    """Search BRAIN community forum posts by query string."""
    query = args.query.strip()
    if not query:
        raise CliError("INVALID_INPUT", "forum search needs a non-empty query",
                       "pass search keywords, e.g. `forum search \"power pool\"`")
    params = {**_page_params(args, 25), "query": query}
    return _read(args, "/api/v2/help_center/community_posts/search.json", params,
                 lambda payload: {"query": query, **_records(payload, "results", (*_POST_FIELDS, "snippet"))})


def cmd_forum_publish(args, _sink):
    """Create one forum post from an HTML file. Dry run unless --confirm is passed."""
    from .support_reader import support_post

    topic_id = _resource_id(args.topic_id)
    title = args.title.strip()
    if not title:
        raise CliError("INVALID_INPUT", "--title must not be blank",
                       "pass the post title exactly as it should appear")
    try:
        with open(args.html_file, encoding="utf-8") as handle:
            details = handle.read()
    except OSError as exc:
        raise CliError("INVALID_INPUT", "cannot read --html-file: %s" % exc,
                       "pass a readable UTF-8 HTML file") from exc
    if not details.strip():
        raise CliError("INVALID_INPUT", "--html-file is empty",
                       "the post body is the HTML itself; there is no Markdown step")
    payload = {"post": {"title": title, "details": details, "topic_id": int(topic_id)}}
    summary = {"topic_id": topic_id, "title": title, "html_characters": len(details),
               "confirmed": bool(args.confirm)}
    if not args.confirm:
        return {**summary, "published": False,
                "note": "dry run; pass --confirm to publish. A post awaiting moderation "
                        "cannot be read, edited or deleted by the API (HTTP 404).",
                "payload_preview": {"title": title, "details": details[:280],
                                    "topic_id": int(topic_id)}}

    def publish(brain_session):
        with with_support(brain_session) as support_session:
            created = support_post(support_session, "/api/v2/community/posts.json", payload)
        row = created.get("post") or {}
        return {**summary, "published": True, "post_id": row.get("id"),
                "status": row.get("status"), "html_url": row.get("html_url")}

    return with_session(args, publish)


def cmd_forum_session(args, _sink):
    """Report whether the Support session is usable, with the CSRF token redacted."""
    def project(payload):
        session = payload.get("current_session")
        if not isinstance(session, dict):
            raise CliError("SERVICE_ERROR", "BRAIN support returned no current_session",
                           "retry with --refresh-meta; a 403 here usually still sets cookies")
        token = session.get("csrf_token") or ""
        return {"authenticated": bool(token),
                "csrf_token_present": bool(token),
                "csrf_token_fingerprint": (token[:8] + "…" + token[-4:]) if len(token) > 14 else "",
                "current_session_fields": sorted(session)}

    return _read(args, "/api/v2/help_center/sessions.json", None, project)


def cmd_forum_topic(args, _sink):
    """Fetch one BRAIN community forum topic by numeric ID."""
    topic_id = _resource_id(args.topic_id)
    fields = ("id", "name", "html_url", "description", "created_at", "updated_at")
    return _read(args, f"/api/v2/community/topics/{topic_id}.json", None,
                 lambda payload: _record(payload, "topic", fields))


def cmd_forum_latest(args, _sink):
    """List the newest community posts across every topic."""
    return _read(args, "/api/v2/community/posts.json", _cursor_params(args),
                 lambda payload: _records(payload, "posts", _POST_FIELDS))


def cmd_forum_posts(args, _sink):
    """List the posts inside one BRAIN community forum topic."""
    topic_id = _resource_id(args.topic_id)
    return _read(args, f"/api/v2/community/topics/{topic_id}/posts.json", _cursor_params(args),
                 lambda payload: {"topic_id": topic_id,
                                  **_records(payload, "posts", _POST_FIELDS)})


def cmd_forum_get(args, _sink):
    """Fetch one BRAIN community forum post and its HTML body by numeric ID."""
    post_id = _resource_id(args.post_id)
    return _read(args, f"/api/v2/community/posts/{post_id}.json", None,
                 lambda payload: _record(payload, "post", (*_POST_FIELDS, "details")))


def cmd_forum_comments(args, _sink):
    """Fetch paginated comments for one BRAIN community forum post."""
    post_id = _resource_id(args.post_id)
    fields = ("id", "post_id", "html_url", "body", "official", "created_at", "updated_at")
    return _read(args, f"/api/v2/community/posts/{post_id}/comments.json", _cursor_params(args),
                 lambda payload: {"post_id": post_id, **_records(payload, "comments", fields)})


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_html_text(raw: str | None, *, max_chars: int = 1200) -> str:
    """Convert Zendesk HTML snippets or post bodies into compact plain text."""
    if not raw:
        return ""
    text = _HTML_TAG_RE.sub(" ", str(raw))
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    if max_chars > 0 and len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text


def load_digest_seen_ids(digest_path: Path) -> set[str]:
    """Read already-archived forum post IDs from a JSONL digest file."""
    seen: set[str] = set()
    if not digest_path.exists():
        return seen
    for line in digest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        pid = row.get("post_id") or row.get("id")
        if pid is not None:
            seen.add(str(pid))
    return seen


def upsert_forum_digest(records: list[dict], digest_path: Path) -> dict:
    """Append only unseen forum post records into a persistent JSONL digest file."""
    digest_path.parent.mkdir(parents=True, exist_ok=True)
    seen = load_digest_seen_ids(digest_path)
    added: list[dict] = []
    skipped = 0
    for rec in records:
        pid = str(rec.get("post_id") or rec.get("id") or "")
        if not pid:
            continue
        if pid in seen:
            skipped += 1
            continue
        seen.add(pid)
        added.append(rec)
    if added:
        with digest_path.open("a", encoding="utf-8") as handle:
            for rec in added:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "digest_path": str(digest_path),
        "new_count": len(added),
        "already_seen_count": skipped,
        "total_digest_count": len(seen),
        "new_posts": added,
    }


def cmd_forum_digest(args, _sink):
    """Incrementally fetch, strip, deduplicate, and archive BRAIN forum posts for hunter subagents."""
    rdir = Path(research_paths.ensure_dir())
    out_arg = getattr(args, "out", None)
    digest_path = Path(out_arg).expanduser() if out_arg else (rdir / "intel" / "forum-digest.jsonl")
    queries = [q.strip() for q in (getattr(args, "queries", None) or []) if q and q.strip()]
    use_latest = bool(getattr(args, "latest", False))
    topic_id = getattr(args, "topic_id", None)
    if topic_id is not None:
        topic_id = _resource_id(str(topic_id))
    if not queries and not use_latest and not topic_id:
        queries = ["power pool", "cluster", "superalpha"]
    limit = int(getattr(args, "limit", 15) or 15)
    _check_limit(limit, 25)
    fetch_body = bool(getattr(args, "fetch_body", False))
    max_fetch = max(0, int(getattr(args, "max_fetch", 5) if getattr(args, "max_fetch", None) is not None else 5))
    body_chars = max(200, int(getattr(args, "body_chars", 1600) or 1600))

    already_seen = load_digest_seen_ids(digest_path)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def work(brain_session):
        collected: dict[str, dict] = {}
        with with_support(brain_session) as support_session:
            def _ingest(rows, source_tag):
                for row in rows:
                    if not isinstance(row, dict) or row.get("id") is None:
                        continue
                    pid = str(row["id"])
                    if pid in collected:
                        if source_tag not in collected[pid]["sources"]:
                            collected[pid]["sources"].append(source_tag)
                        continue
                    collected[pid] = {
                        "post_id": pid,
                        "title": str(row.get("title") or "").strip(),
                        "topic_id": row.get("topic_id"),
                        "html_url": row.get("html_url"),
                        "created_at": row.get("created_at"),
                        "updated_at": row.get("updated_at"),
                        "comment_count": row.get("comment_count"),
                        "snippet": strip_html_text(row.get("snippet") or row.get("details"), max_chars=400),
                        "sources": [source_tag],
                        "fetched_at": now_iso,
                    }

            for q in queries:
                payload = support_get(
                    support_session,
                    "/api/v2/help_center/community_posts/search.json",
                    params={"query": q, "page": 1, "per_page": limit},
                )
                _ingest(payload.get("results") or [], f"search:{q}")

            if use_latest:
                payload = support_get(
                    support_session,
                    "/api/v2/community/posts.json",
                    params={"page[size]": limit},
                )
                _ingest(payload.get("posts") or [], "latest")

            if topic_id:
                payload = support_get(
                    support_session,
                    f"/api/v2/community/topics/{topic_id}/posts.json",
                    params={"page[size]": limit},
                )
                _ingest(payload.get("posts") or [], f"topic:{topic_id}")

            fetched_bodies = 0
            if fetch_body and max_fetch > 0:
                for pid, rec in collected.items():
                    if pid in already_seen or fetched_bodies >= max_fetch:
                        continue
                    try:
                        detail = support_get(support_session, f"/api/v2/community/posts/{pid}.json")
                        post = detail.get("post") or {}
                        rec["body_text"] = strip_html_text(post.get("details"), max_chars=body_chars)
                        fetched_bodies += 1
                    except CliError:
                        rec["body_text"] = ""
        return list(collected.values()), fetched_bodies

    records, fetched_bodies = with_session(args, work)
    summary = upsert_forum_digest(records, digest_path)
    summary["fetched_body_count"] = fetched_bodies
    summary["queries"] = queries
    summary["scanned_count"] = len(records)
    return summary


def cmd_docs_categories(args, _sink):
    """List English Help Center categories. The locale prefix is required; the bare path redirects."""
    return _read(args, "/api/v2/help_center/en-us/categories.json", _page_params(args, 100),
                 lambda payload: _records(payload, "categories",
                                          ("id", "name", "html_url", "locale", "description")))


def cmd_docs_sections(args, _sink):
    """List English Help Center sections, which is the level that owns articles."""
    return _read(args, "/api/v2/help_center/en-us/sections.json", _page_params(args, 100),
                 lambda payload: _records(payload, "sections",
                                          ("id", "name", "html_url", "locale", "category_id")))


def cmd_docs_search(args, _sink):
    """Search every Help Center article with one keyword query."""
    query = args.query.strip()
    if not query:
        raise CliError("INVALID_INPUT", "docs search needs a non-empty query",
                       "pass search keywords, e.g. `docs search \"power pool\"`")
    params = {**_page_params(args, 100), "query": query}
    return _read(args, "/api/v2/help_center/articles/search.json", params,
                 lambda payload: {"query": query,
                                  **_records(payload, "results", (*_ARTICLE_FIELDS, "snippet"))})


def cmd_docs_articles(args, _sink):
    """List English Help Center articles in a BRAIN Help Center category."""
    category_id = _resource_id(args.category_id)
    path = f"/api/v2/help_center/en-us/categories/{category_id}/articles.json"
    return _read(args, path, _page_params(args, 100),
                 lambda payload: {"category_id": category_id, **_records(payload, "articles", _ARTICLE_FIELDS)})


def cmd_docs_article(args, _sink):
    """Fetch one English Help Center article and its HTML body by numeric ID."""
    article_id = _resource_id(args.article_id)
    return _read(args, f"/api/v2/help_center/en-us/articles/{article_id}.json", None,
                 lambda payload: _record(payload, "article", (*_ARTICLE_FIELDS, "body")))
