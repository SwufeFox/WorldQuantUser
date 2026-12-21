"""Offline contracts for source transport, publication time and secret handling."""

import email.message
import io
import json
import socket
import sys
import unittest
import urllib.error
import urllib.request
import urllib.response
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import source_io


def _addrinfo(ip, port=443):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)


def _public_getaddrinfo(host, port, *_args, **_kwargs):
    return [_addrinfo("93.184.216.34", port)]


def _mock_opener(side_effect=None, return_value=None):
    opener = mock.MagicMock()
    if side_effect is not None:
        opener.open.side_effect = side_effect
    else:
        opener.open.return_value = return_value
    return opener


class SourceIOTests(unittest.TestCase):
    def test_unknown_or_coarse_publication_time_is_not_collection_time(self):
        for value, precision in [(None, "unknown"), ("6个月前", "unknown"),
                                 ("2026", "year"), ("2026-11-17", "date"),
                                 ("2026-11-17T09:00:00", "unknown")]:
            with self.subTest(value=value):
                result = source_io.parse_timestamp(value)
                self.assertIsNone(result["value"])
                self.assertEqual(result["precision"], precision)
        result = source_io.parse_timestamp("Tue, 17 Nov 2026 09:30:00 -0500")
        self.assertEqual(result["value"], "2026-11-17T14:30:00+00:00")

    def test_canonical_urls_keep_content_identity_and_redact_private_parameters(self):
        first = source_io.canonical_url("https://EXAMPLE.org/story?id=1&utm_source=test#top")
        self.assertEqual(first, "https://example.org/story?id=1")
        self.assertNotEqual(first, source_io.canonical_url("https://example.org/story?id=2"))
        reported = source_io.public_url("https://example.org/feed?token=fixture-secret&id=7")
        self.assertNotIn("fixture-secret", reported)
        self.assertIn("id=7", reported)
        with self.assertRaises(source_io.SourceError):
            source_io.validate_url("https://user:password@example.org/feed")

    def test_headers_are_not_forwarded_to_redirected_storage(self):
        seen = []

        def transport(request, timeout):
            seen.append(request)
            return io.BytesIO(b'{"result": 1}')

        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                mock.patch.object(source_io, "_build_opener", return_value=_mock_opener(side_effect=transport)):
            payload, evidence = source_io.request_json("https://example.org/data", timeout=3,
                headers={"Authorization": "Bearer fixture-secret", "APCA-API-KEY-ID": "fixture-key"})
        self.assertEqual(payload, {"result": 1})
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo):
            redirected = source_io._ValidatedRedirectHandler().redirect_request(
                seen[0], None, 302, "Moved", {}, "https://storage.example.org/data")
        self.assertIsNone(redirected.get_header("Authorization"))
        self.assertIsNone(redirected.get_header("Apca-api-key-id"))
        self.assertNotIn("fixture-secret", json.dumps(evidence))
        self.assertNotIn("fixture-key", json.dumps(evidence))

    def test_http_errors_keep_retry_timing_without_exposing_error_urls(self):
        error = urllib.error.HTTPError("https://example.org/?token=fixture-secret", 429,
                                       "echoed fixture-secret", {"Retry-After": "17"}, None)
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                mock.patch.object(source_io, "_build_opener", return_value=_mock_opener(side_effect=error)):
            with self.assertRaises(source_io.SourceError) as caught:
                source_io.request_json("https://example.org/data")
        report = caught.exception.public()
        self.assertEqual(report["code"], "RATE_LIMITED")
        self.assertEqual(report["retry_after_seconds"], 17)
        self.assertNotIn("fixture-secret", json.dumps(report))

    def test_invalid_or_oversized_json_is_not_empty_success(self):
        for body in (b'{broken', b'{"price": NaN}', b'{"price": 1e999}', b'not-json'):
            with self.subTest(body=body), \
                    mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                    mock.patch.object(source_io, "_build_opener", return_value=_mock_opener(return_value=io.BytesIO(body))):
                with self.assertRaises(source_io.SourceError) as caught:
                    source_io.request_json("https://example.org/data")
                self.assertEqual(caught.exception.code, "SERVICE_ERROR")
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                mock.patch.object(source_io, "_build_opener", return_value=_mock_opener(return_value=io.BytesIO(b'012345'))):
            with self.assertRaises(source_io.SourceError):
                source_io.request_bytes("https://example.org/data", max_bytes=5)

    def test_validate_url_rejects_non_global_literals_without_dns_lookup(self):
        blocked = [
            "http://127.0.0.1/feed",
            "http://127.0.0.1:8080/feed",
            "http://[::1]/feed",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://172.16.0.1/internal",
            "http://192.168.1.1/internal",
            "http://100.64.0.1/cgnat",
            "http://0.0.0.0/feed",
            "http://[::]/feed",
            "http://224.0.0.1/multicast",
            "http://[ff0e::1]/multicast",
            "http://[::ffff:127.0.0.1]/mapped",
            "http://[::ffff:169.254.169.254]/mapped",
            "http://[fe80::1%25eth0]/scoped",
            "http://localhost/feed",
            "http://localhost./feed",
            "http://api.localhost/feed",
        ]
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=AssertionError("no DNS in validate_url")), \
                mock.patch.object(source_io, "_build_opener", side_effect=AssertionError("no socket open")):
            for url in blocked:
                with self.subTest(url=url):
                    with self.assertRaises(source_io.SourceError) as caught:
                        source_io.validate_url(url)
                    self.assertEqual(caught.exception.code, "INVALID_INPUT")
                    with self.assertRaises(source_io.SourceError) as caught_req:
                        source_io.request_bytes(url)
                    self.assertEqual(caught_req.exception.code, "INVALID_INPUT")

            for allowed in ("https://example.org/feed", "https://93.184.216.34/feed",
                            "https://[2606:2800:220:1:248:1893:25c8:1946]/feed"):
                with self.subTest(allowed=allowed):
                    self.assertEqual(source_io.validate_url(allowed), allowed)

    def test_request_bytes_rejects_dns_resolved_non_global_ips_before_opening_socket(self):
        cases = [
            ("loopback", [_addrinfo("127.0.0.1")]),
            ("ipv6-loopback", [_addrinfo("::1")]),
            ("link-local", [_addrinfo("169.254.169.254")]),
            ("private", [_addrinfo("10.0.0.1")]),
            ("multicast", [_addrinfo("224.0.0.1")]),
            ("ipv6-mapped-loopback", [_addrinfo("::ffff:127.0.0.1")]),
            ("multi-homed-mixed", [_addrinfo("93.184.216.34"), _addrinfo("10.0.0.1")]),
        ]
        for label, resolved in cases:
            with self.subTest(label=label), \
                    mock.patch.object(source_io.socket, "getaddrinfo", return_value=resolved), \
                    mock.patch.object(source_io, "_build_opener", side_effect=AssertionError("socket must not open")):
                with self.assertRaises(source_io.SourceError) as caught:
                    source_io.request_bytes("https://internal.example.test/feed")
                self.assertEqual(caught.exception.code, "INVALID_INPUT")

    def test_redirect_handler_blocks_internal_targets_and_invalid_schemes(self):
        blocked_locations = [
            "http://127.0.0.1/ssrf-redirect-marker.xml",
            "http://[::1]/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://private.example.test/secret",
            "file:///etc/passwd",
            "https://user:pass@public.example.test/secret",
            "//127.0.0.1/protocol-relative",
        ]

        def fake_dns(host, port, *_args, **_kwargs):
            if host == "public.example.test":
                return [_addrinfo("93.184.216.34", port)]
            if host == "private.example.test":
                return [_addrinfo("10.0.0.5", port)]
            raise AssertionError(f"unexpected DNS lookup for {host}")

        for location in blocked_locations:
            with self.subTest(location=location):
                visited = []

                class _StubHTTPHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
                    def https_open(self, req):
                        visited.append(req.full_url)
                        if req.full_url == "https://public.example.test/start":
                            headers = email.message.Message()
                            headers["Location"] = location
                            resp = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, code=302)
                            resp.msg = "Found"
                            return resp
                        raise AssertionError(f"blocked redirect target was fetched: {req.full_url}")

                    http_open = https_open

                opener = urllib.request.build_opener(_StubHTTPHandler(), source_io._ValidatedRedirectHandler())
                with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=fake_dns), \
                        mock.patch.object(source_io, "_build_opener", return_value=opener):
                    with self.assertRaises(source_io.SourceError) as caught:
                        source_io.request_bytes("https://public.example.test/start")
                self.assertEqual(caught.exception.code, "INVALID_INPUT")
                self.assertEqual(visited, ["https://public.example.test/start"])

    def test_redirect_handler_allows_public_redirects_and_strips_auth_headers(self):
        seen_requests = []

        class _StubHTTPHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
            def https_open(self, req):
                seen_requests.append(req)
                if req.full_url == "https://public.example.test/start":
                    headers = email.message.Message()
                    headers["Location"] = "/final"
                    resp = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, code=302)
                    resp.msg = "Found"
                    return resp
                headers = email.message.Message()
                headers["Content-Type"] = "application/json"
                resp = urllib.response.addinfourl(io.BytesIO(b'{"ok": true}'), headers, req.full_url, code=200)
                resp.msg = "OK"
                return resp

        opener = urllib.request.build_opener(_StubHTTPHandler(), source_io._ValidatedRedirectHandler())
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                mock.patch.object(source_io, "_build_opener", return_value=opener):
            payload, _evidence = source_io.request_json(
                "https://public.example.test/start",
                headers={"Authorization": "Bearer secret-token"},
            )
        self.assertEqual(payload, {"ok": True})
        self.assertEqual([req.full_url for req in seen_requests],
                         ["https://public.example.test/start", "https://public.example.test/final"])
        self.assertEqual(seen_requests[0].get_header("Authorization"), "Bearer secret-token")
        self.assertIsNone(seen_requests[1].get_header("Authorization"))

    def test_redirect_handler_enforces_hop_limit(self):
        hops_seen = []

        class _LoopHTTPHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
            def https_open(self, req):
                hops_seen.append(req.full_url)
                headers = email.message.Message()
                headers["Location"] = f"https://public.example.test/hop-{len(hops_seen)}"
                resp = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, code=302)
                resp.msg = "Found"
                return resp

        opener = urllib.request.build_opener(_LoopHTTPHandler(), source_io._ValidatedRedirectHandler())
        with mock.patch.object(source_io.socket, "getaddrinfo", side_effect=_public_getaddrinfo), \
                mock.patch.object(source_io, "_build_opener", return_value=opener):
            with self.assertRaises(source_io.SourceError) as caught:
                source_io.request_bytes("https://public.example.test/hop-0")
        self.assertEqual(caught.exception.code, "SERVICE_ERROR")
        self.assertEqual(len(hops_seen), source_io.MAX_REDIRECTS + 1)


if __name__ == "__main__":
    unittest.main()
