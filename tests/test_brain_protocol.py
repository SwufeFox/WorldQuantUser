"""Offline BRAIN protocol regressions: quota pauses and recordset readiness."""

import json
import os
import tempfile
import time
import unittest
from datetime import datetime
from email.utils import formatdate
from pathlib import Path
from unittest import mock

import requests

import machine_lib as ml
from brain_core import alphas as core_alphas, simulations as core_simulations, transport as core_transport
import simulation_capabilities
import simulation_slots


ACCOUNT = {"state": "known", "fingerprint": "quota-fixture-account", "sources": ["user_id"]}
EASTERN_MIDNIGHT = datetime.fromisoformat("2026-12-01T05:00:00+00:00").timestamp()


def response(status=201, headers=None, payload=None):
    result = requests.Response()
    result.status_code = status
    result.headers.update(headers or {})
    result._content = json.dumps(payload or {}).encode("utf-8")
    return result


def quota_headers(remaining, reset="60"):
    headers = {"Location": "/simulations/fixture", "x-ratelimit-limit": "100",
               "X-Ratelimit-Remaining": str(remaining)}
    if reset is not None:
        headers["X-RATELIMIT-RESET"] = reset
    return headers


class TransportRetryTests(unittest.TestCase):
    def test_repeated_numeric_progress_without_status_stops_locally(self):
        session = mock.Mock()
        session.get.side_effect = [
            response(200, {"Retry-After": "5.0"}, {"progress": 0.1}),
            response(200, {"RateLimit-Reset": "7"}, {"progress": 0.35}),
            response(200, payload={"progress": 0.35}),
        ]
        with mock.patch.object(ml.time, "time", side_effect=[1000, 1479, 1959]), \
                mock.patch.object(core_transport, "sleep") as wait:
            receipt = ml.poll_simulation(session, f"{ml.BRAIN_API_URL}/simulations/Stalled1")
        self.assertEqual(wait.call_args_list, [mock.call(5), mock.call(7)])
        self.assertEqual(receipt["status"], "PLATFORM_STALLED")
        self.assertEqual(receipt["platform_stall"]["progress"], 0.35)
        self.assertEqual(receipt["platform_stall"]["response_keys"], ["progress"])
        self.assertEqual(receipt["platform_stall"]["unchanged_seconds"], 480)
        session.delete.assert_not_called()

    def test_resume_uses_previous_progress_observation(self):
        session = mock.Mock()
        session.get.return_value = response(200, {"Retry-After": "5"}, {"progress": 0.35})
        with mock.patch.object(ml.time, "time", return_value=2000), mock.patch.object(core_transport, "sleep") as wait:
            recent = ml.poll_simulation(session, f"{ml.BRAIN_API_URL}/simulations/Stalled1",
                                        deadline=time.monotonic() + 3)
            self.assertEqual(recent["status"], "PENDING")
            wait.assert_not_called()
        with mock.patch.object(ml.time, "time", return_value=2480), mock.patch.object(core_transport, "sleep") as wait:
            receipt = ml.poll_simulation(session, f"{ml.BRAIN_API_URL}/simulations/Stalled1",
                                         progress_observation=recent["progress_observation"])
            self.assertEqual(receipt["status"], "PLATFORM_STALLED")
            wait.assert_not_called()

    def test_terminal_simulation_snapshot_exposes_response_diagnostics(self):
        session = mock.Mock()
        body = {"id": "Child1", "status": "ERROR", "message": "wrong input count"}
        session.get.return_value = response(400, {"Retry-After": "1.25"}, body)
        report = {}
        payload, retry_after = ml.read_simulation_snapshot(
            session, "Child1", deadline=time.monotonic() + 4, report=report)
        self.assertEqual(payload, body)
        self.assertEqual(retry_after, 1.25)
        self.assertEqual(report, {"http_status": 400, "retry_after_seconds": 1.25, "body": body})

    def test_retry_after_supports_http_dates_and_rejects_malformed_headers(self):
        with mock.patch.object(ml.time, "time", return_value=EASTERN_MIDNIGHT):
            for raw, expected in [("1.25", 1.25),
                                  (formatdate(EASTERN_MIDNIGHT + 240, usegmt=True), 240),
                                  (formatdate(EASTERN_MIDNIGHT - 10, usegmt=True), 0)]:
                self.assertEqual(ml._retry_after_seconds(response(429, {"Retry-After": raw})), expected)
        for raw in ("soon", "nan", "inf", "-1"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ml.ServiceError, "invalid Retry-After"):
                ml._retry_after_seconds(response(200, {"Retry-After": raw}))

    def test_request_json_does_not_shorten_rate_limit_beyond_budget(self):
        for status in (429, 502):
            with self.subTest(status=status):
                session = mock.Mock()
                session.request.return_value = response(status, {"Retry-After": "200"})
                with mock.patch.object(core_transport, "sleep") as wait, self.assertRaises(ml.RateLimited) as raised:
                    ml.request_json(session, "GET", "/data-sets", deadline=time.monotonic() + 150)
                self.assertEqual(raised.exception.retry_after, 200)
                wait.assert_not_called()
                session.request.assert_called_once()

    def test_production_correlation_polls_with_retry_after_then_reset_then_fallback(self):
        first = response(200, {"Retry-After": "1", "RateLimit-Reset": "27"})
        second = response(200, {"X-RateLimit-Reset": "3", "RateLimit-Reset": "27"})
        third = response(200)
        for item in (first, second, third):
            item._content = b""
        session = mock.Mock()
        session.get.side_effect = [first, second, third, response(200, payload={"max": 0.8991})]
        with mock.patch.object(ml.time, "sleep") as wait:
            capture = ml.fetch_prod_correlation(session, "A")
        self.assertEqual(capture["max"], 0.8991)
        self.assertEqual(wait.call_args_list, [mock.call(1), mock.call(3), mock.call(2)])

    def test_production_correlation_error_and_pending_are_distinct(self):
        session = mock.Mock()
        for payload, headers, error in [
                ({"result": "ERROR"}, {}, ml.CorrelationComputationError),
                ({"result": "PENDING"}, {"RateLimit-Reset": "27"}, ml.CorrelationPending),
                ({"max": None, "records": []}, {}, ml.CorrelationPending)]:
            session.get.return_value = response(200, headers, payload)
            with self.subTest(payload=payload), self.assertRaises(error) as raised:
                ml.fetch_prod_correlation(session, "A", max_wait_seconds=0)
            if headers:
                self.assertEqual(raised.exception.retry_after, 27)

    def test_pending_prod_reports_wait_and_original_receipt(self):
        pending = response(200, {"Retry-After": "1"})
        pending._content = b""
        session = mock.Mock()
        session.get.return_value = pending
        with mock.patch.object(ml.time, "monotonic", side_effect=[0, 0, 0, 0, 0, 0]), \
                self.assertRaises(ml.CorrelationPending) as raised:
            ml.fetch_prod_correlation(session, "A", max_wait_seconds=0.5)
        error = raised.exception
        for text in ("平台仍在计算生产相关", "已等待 0 秒", "服务端建议再等 1 秒", "本次等待上限 0.5 秒", "不需要重跑"):
            self.assertIn(text, str(error))
        self.assertIn("research_cli.py alpha prod-corr A", error.hint)
        self.assertEqual(error.details["http_status"], 200)
        self.assertEqual(error.details["response_body"], "")
        session.get.assert_called_once()

    def test_pending_self_retries_until_budget_and_retains_each_receipt(self):
        clock = [10.0]
        pending = response(200, {"Retry-After": "1"})
        pending._content = b""
        session = mock.Mock()
        session.get.side_effect = [pending, pending, response(200, {"Retry-After": "8"}, {"status": "PENDING"})]
        events = mock.Mock()

        def sleep(seconds):
            clock[0] += seconds

        with mock.patch.object(ml.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(ml.time, "sleep", side_effect=sleep), self.assertRaises(ml.CorrelationPending) as raised:
            ml.fetch_self_correlation(session, "A", max_wait_seconds=5, on_event=events)
        error = raised.exception
        for fragment in ("已重试 2 次共 2 秒", "最后一次回执是 HTTP 200", "服务端建议再等 8 秒", "等待上限 5 秒"):
            self.assertIn(fragment, str(error))
        self.assertIn("research_cli.py alpha self-corr A --max-wait 5", error.hint)
        self.assertEqual([event.args[0]["attempt"] for event in events.call_args_list], [1, 2, 3])
        self.assertIn("PENDING", error.details["receipts"][-1]["response_body"])

    def test_daily_pnl_polls_using_reset_and_exponential_fallback(self):
        session = mock.Mock()
        first = response(200, {"RateLimit-Reset": "7"})
        second = response(200)
        third = response(200)
        for item in (first, second, third):
            item._content = b""
        session.get.side_effect = [first, second, third,
                                   response(200, payload={"records": [["2020-01-01", 2]], "count": 1})]
        with mock.patch.object(ml.time, "sleep") as wait:
            series = ml.fetch_daily_pnl(session, "A", attempts=4)
        self.assertEqual(series, {"2020-01-01": 2.0})
        self.assertEqual(wait.call_args_list, [mock.call(7), mock.call(2), mock.call(4)])

    def test_progress_and_metrics_share_readiness_without_losing_resume_details(self):
        url = ml.BRAIN_API_URL + "/simulations/accepted"
        for read, identifier, pending in (
            (ml.poll_simulation, url, {"status": "PENDING", "progress_url": url}),
            (ml.fetch_alpha_metrics, "A1", {"_deferred": True}),
        ):
            with self.subTest(read=read.__name__):
                events = []
                session = mock.Mock()
                session.get.side_effect = [response(200, {"Retry-After": "1"}),
                                           response(503, {"Retry-After": "2"}),
                                           response(429, {"Retry-After": "120"})]
                with mock.patch.object(core_transport, "sleep") as wait:
                    result = read(session, identifier, deadline=time.monotonic() + 30,
                                  on_event=lambda kind, data: events.append((kind, data)))
                self.assertEqual(result, {**pending, "next_poll_after_seconds": 120.0})
                self.assertEqual(wait.call_args_list, [mock.call(1.0), mock.call(2.0)])
                self.assertEqual(events, [("polling", {"retry_after": 1.0}),
                                          ("polling", {"retry_after": 2.0})])
                self.assertEqual(session.get.call_count, 3)

    def test_get_retries_partial_transfer_and_gateway_failure(self):
        session = mock.Mock()
        session.request.side_effect = [requests.exceptions.ChunkedEncodingError(),
                                       response(502), response(200, payload={"results": [1]})]
        with mock.patch.object(core_transport, "sleep") as wait:
            payload = ml.request_json(session, "GET", "/data-sets")
        self.assertEqual(payload, {"results": [1]})
        self.assertEqual(session.request.call_count, 3)
        self.assertEqual(wait.call_args_list, [mock.call(0.5), mock.call(1.0)])

    def test_read_retry_stops_before_wait_budget_expires(self):
        session = mock.Mock()
        session.request.side_effect = requests.exceptions.ReadTimeout()
        with mock.patch.object(core_transport, "sleep") as wait, self.assertRaises(ml.ServiceError):
            ml.request_json(session, "GET", "/data-sets", deadline=time.monotonic() + 0.2)
        session.request.assert_called_once()
        wait.assert_not_called()

    def test_post_transport_error_and_bad_tls_are_not_retried(self):
        for method, failure in (("POST", requests.exceptions.ReadTimeout()),
                                ("GET", requests.exceptions.SSLError())):
            with self.subTest(method=method):
                session = mock.Mock()
                session.request.side_effect = failure
                with mock.patch.object(core_transport, "sleep") as wait, self.assertRaises(ml.ServiceError):
                    ml.request_json(session, method, "/simulations")
                session.request.assert_called_once()
                wait.assert_not_called()


class SimulationQuotaTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        for patcher in (
            mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": self.directory.name}),
            mock.patch.object(simulation_capabilities, "account_provenance", return_value=ACCOUNT),
            mock.patch.object(simulation_capabilities, "cached", return_value={
                "state": "unknown", "account": ACCOUNT,
                "concurrency": {"state": "unknown", "limit": None}}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_batch(self, session, **options):
        report = {}
        # These protocol tests use mock HTTP responses. Leave budget for disk contention on CI.
        arguments = {"concurrency": 1, "max_wait_seconds": 120, "scheduling_report": report}
        arguments.update(options)
        with mock.patch.object(core_simulations, "poll_simulation", return_value={"status": "COMPLETE", "alpha": "A1"}), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", return_value={"is": {}}):
            records = ml.simulate_alphas(session, ["rank(cap)", "rank(volume)", "rank(sales)"], **arguments)
        return records, report

    def test_default_fastexpr_formatting_is_identical_in_preview_and_single_post(self):
        original = "x = rank(close); rank(x)"
        expected = "x = rank(close);\nrank(x)"
        preview = ml.simulate_alphas(None, [original], dry_run=True)[0]
        self.assertEqual(preview["expression"], original)
        self.assertEqual(preview["payload"]["regular"], expected)

        session = mock.Mock()
        session.post.return_value = response(headers=quota_headers(5))
        raw = {**preview["payload"], "regular": original}
        ml.submit_single_simulation(session, raw)
        self.assertEqual(session.post.call_args.kwargs["json"], preview["payload"])
        self.assertEqual(raw["regular"], original)

    def test_default_wire_formatting_preserves_python_and_sensitive_string_literals(self):
        for language, source in (("PYTHON", "def alpha(data, delay):\n    return data.close\n"),
                                 ("FASTEXPR", 'group_rank(close, "a  b")')):
            with self.subTest(language=language):
                payload = {"type": "REGULAR", "settings": {"language": language}, "regular": source}
                self.assertIs(ml.format_simulation_payload(payload), payload)

    def test_success_exhausts_quota_without_losing_accepted_job_or_posting_later_waves(self):
        session = mock.Mock()
        session.post.return_value = response(headers=quota_headers(0))
        records, report = self.run_batch(session)
        self.assertEqual(session.post.call_count, 1)
        self.assertEqual([row["status"] for row in records], ["COMPLETE", "QUEUED", "QUEUED"])
        self.assertEqual(records[0]["alpha_id"], "A1")
        self.assertFalse(records[1]["submission_attempted"])
        self.assertEqual(report["quota"]["remaining"], 0)
        self.assertTrue(report["quota"]["blocked"])
        self.assertEqual(simulation_slots.snapshot(ACCOUNT, 1)["active"], 0)

    def test_single_dispatch_leaves_later_groups_queued_even_after_first_job_finishes(self):
        session = mock.Mock()
        session.post.return_value = response(headers=quota_headers(5))
        records, report = self.run_batch(session, concurrency=2, single_dispatch=True)
        session.post.assert_called_once()
        self.assertEqual([row["status"] for row in records], ["COMPLETE", "QUEUED", "QUEUED"])
        self.assertEqual(report["quota"]["remaining"], 5)

    def test_resume_polls_accepted_job_at_zero_then_only_posts_queued_work_after_reset(self):
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT - 120):
            simulation_slots.observe_quota(ACCOUNT, quota_headers(0, reset="1"))
        records = [
            {"expression": "rank(cap)", "decay": 0, "status": "PENDING", "submission_attempted": True,
             "progress_url": "https://api.worldquantbrain.com/simulations/accepted"},
            {"expression": "rank(volume)", "decay": 0, "status": "QUEUED"},
            {"expression": "rank(sales)", "decay": 0, "status": "QUEUED"},
        ]
        blocked = mock.Mock()
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT - 1):
            saved, _ = self.run_batch(blocked, initial_records=records)
        blocked.post.assert_not_called()
        self.assertEqual(saved[0]["alpha_id"], "A1")
        renewed = mock.Mock()
        renewed.post.return_value = response(headers=quota_headers(5))
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT):
            expired = simulation_slots.quota_snapshot(ACCOUNT)
            self.assertEqual(expired["state"], "reset_due")
            self.assertIsNone(expired["remaining"])
            self.assertEqual(expired["reset_at"], EASTERN_MIDNIGHT + 86400)
            self.assertFalse(expired["blocked"])
            completed, report = self.run_batch(renewed, initial_records=saved)
        self.assertEqual(renewed.post.call_count, 2)
        self.assertEqual([row["status"] for row in completed], ["COMPLETE"] * 3)
        self.assertEqual(report["quota"]["remaining"], 5)

    def test_daily_429_stops_immediately_without_sleep_or_later_batch_posts(self):
        session = mock.Mock()
        session.post.return_value = response(429, {**quota_headers(0), "Retry-After": "3600"})
        with mock.patch.object(core_transport, "sleep") as wait:
            records, report = self.run_batch(session)
        self.assertEqual(session.post.call_count, 1)
        wait.assert_not_called()
        self.assertTrue(all(row["status"] == "QUEUED" for row in records))
        self.assertFalse(records[0]["submission_attempted"])
        self.assertEqual(report["quota"]["remaining"], 0)
        self.assertEqual(simulation_slots.snapshot(ACCOUNT, 1)["active"], 0)

    def test_transient_throttle_honors_backoff_and_preserves_positive_daily_remaining(self):
        session = mock.Mock()
        session.post.side_effect = [response(429, {**quota_headers(5), "Retry-After": "2"}),
                                    response(headers=quota_headers(4))]
        now = 100

        def advance_clock(seconds):
            nonlocal now
            now += seconds

        with mock.patch.object(simulation_slots.time, "time", side_effect=lambda: now), \
                mock.patch.object(core_simulations, "sleep", side_effect=advance_clock) as wait:
            progress = ml.submit_single_simulation(session, {"regular": "rank(cap)"})
            self.assertEqual(simulation_slots.quota_snapshot(ACCOUNT)["remaining"], 4)
        wait.assert_called_once_with(2)
        self.assertEqual(session.post.call_count, 2)
        self.assertEqual(progress, "https://api.worldquantbrain.com/simulations/fixture")

    def test_throttle_beyond_wait_budget_does_not_skip_into_later_waves(self):
        session = mock.Mock()
        session.post.return_value = response(429, {**quota_headers(5), "Retry-After": "3600"})
        with mock.patch.object(core_transport, "sleep") as wait:
            records, _ = self.run_batch(session)
        self.assertEqual(session.post.call_count, 1)
        self.assertTrue(all(row["status"] == "QUEUED" for row in records))
        wait.assert_not_called()

    def test_zero_without_reset_header_pauses_until_eastern_midnight(self):
        session = mock.Mock()
        session.post.return_value = response(headers=quota_headers(0, reset=None))
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT - 60):
            saved, report = self.run_batch(session)
            self.assertTrue(simulation_slots.quota_snapshot(ACCOUNT)["blocked"])
        self.assertEqual(session.post.call_count, 1)
        self.assertTrue(report["quota"]["blocked"])
        self.assertEqual(report["quota"]["reset_at"], EASTERN_MIDNIGHT)
        later = mock.Mock()
        later.post.return_value = response(headers=quota_headers(5))
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT + 1):
            completed, _ = self.run_batch(later, initial_records=saved)
        self.assertEqual(later.post.call_count, 2)
        self.assertTrue(all(row["status"] == "COMPLETE" for row in completed))

    def test_missing_or_invalid_headers_never_invent_zero_or_nonfinite_output(self):
        for headers in ({}, {"X-Ratelimit-Limit": "100"}, {"X-Ratelimit-Reset": "1"},
                        {"X-Ratelimit-Remaining": "1.5", "X-Ratelimit-Reset": "nan"},
                        {"X-Ratelimit-Limit": "5", "X-Ratelimit-Remaining": "8", "X-Ratelimit-Reset": "inf"}):
            with self.subTest(headers=headers):
                session = mock.Mock()
                session.post.return_value = response(headers={"Location": "/simulations/fixture", **headers})
                records, report = self.run_batch(session)
                self.assertEqual(session.post.call_count, 3)
                self.assertTrue(all(row["status"] == "COMPLETE" for row in records))
                self.assertEqual(report["quota"]["state"], "unknown")
                self.assertIsNone(report["quota"]["remaining"])
                self.assertFalse(report["quota"]["blocked"])
                json.dumps(report, allow_nan=False)

    def test_quota_is_scoped_to_account_and_unrelated_headers_are_not_saved(self):
        session = mock.Mock()
        session.post.return_value = response(headers={**quota_headers(0), "Set-Cookie": "unrelated-secret"})
        ml.submit_single_simulation(session, {"regular": "rank(cap)"})
        blocked = mock.Mock()
        with self.assertRaises(ml.RateLimited):
            ml.submit_single_simulation(blocked, {"regular": "rank(volume)"})
        blocked.post.assert_not_called()
        other = {**ACCOUNT, "fingerprint": "another-fixture-account"}
        with mock.patch.object(simulation_capabilities, "account_provenance", return_value=other):
            session.post.return_value = response(headers={"Location": "/simulations/other"})
            self.assertTrue(ml.submit_single_simulation(session, {"regular": "rank(volume)"}).endswith("/other"))
        journal, _ = simulation_slots._paths(ACCOUNT["fingerprint"])
        self.assertNotIn("unrelated-secret", json.dumps(simulation_slots._load(journal, ACCOUNT["fingerprint"])))

    def test_quota_rejects_balance_rebound_and_requires_next_window_evidence(self):
        def observe(offset, remaining, issued=None):
            headers = {"X-Ratelimit-Limit": "5000"}
            if remaining is not None:
                headers["X-Ratelimit-Remaining"] = str(remaining)
            if issued is not None:
                headers["Date"] = formatdate(EASTERN_MIDNIGHT + issued, usegmt=True)
            with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT + offset):
                return simulation_slots.observe_quota(ACCOUNT, headers)

        first = observe(-60, 2975)
        self.assertEqual(observe(-59, 2983, issued=1), first)
        self.assertEqual(observe(-58, 2960)["remaining"], 2960)
        lower = observe(-59, 2959)
        self.assertEqual((lower["remaining"], lower["observed_at"]), (2959, EASTERN_MIDNIGHT - 58))
        unknown = observe(-57, None)
        self.assertIsNone(unknown["remaining"])
        self.assertEqual(observe(-56, 2960), unknown)
        self.assertIsNone(observe(-58, 2958)["remaining"])
        self.assertEqual(observe(-55, 2957)["remaining"], 2957)
        observation = observe(2, 2956, issued=-1)
        with mock.patch.object(simulation_slots.time, "time", return_value=EASTERN_MIDNIGHT + 2):
            self.assertEqual(simulation_slots.quota_view(observation)["state"], "reset_due")
        renewed = observe(3, 4998)
        self.assertEqual(renewed["remaining"], 4998)
        self.assertEqual(observe(4, 2960, issued=-1), renewed)

    def test_latest_post_without_a_balance_clears_visible_quota(self):
        session = mock.Mock()
        session.post.side_effect = [
            response(headers=quota_headers(5)),
            response(headers={"Location": "/simulations/fixture"}),
            response(headers=quota_headers(6)),
        ]
        _, report = self.run_batch(session)
        for quota in (report["quota"], simulation_slots.quota_snapshot(ACCOUNT)):
            self.assertEqual(quota["state"], "unknown")
            self.assertIsNone(quota["remaining"])

    def test_quota_clock_handles_both_eastern_dst_transitions(self):
        for observed, seconds, expected in (
            ("2026-03-08T05:00:00+00:00", 23 * 3600,
             {"UTC": "2026-03-09T04:00:00+00:00", "ET": "2026-03-09T00:00:00-04:00",
              "CST": "2026-03-09T12:00:00+08:00"}),
            ("2026-11-01T04:00:00+00:00", 25 * 3600,
             {"UTC": "2026-11-02T05:00:00+00:00", "ET": "2026-11-02T00:00:00-05:00",
              "CST": "2026-11-02T13:00:00+08:00"}),
        ):
            with self.subTest(observed=observed):
                now = datetime.fromisoformat(observed).timestamp()
                observation = {"observed_at": now, "remaining": 5, "reset_seconds": 17}
                with mock.patch.object(simulation_slots.time, "time", return_value=now):
                    quota = simulation_slots.quota_view(observation)
                    empty = simulation_slots.quota_snapshot({})
                self.assertEqual(quota["reset_after_seconds"], seconds)
                self.assertEqual(quota["reset_times"], expected)
                self.assertEqual(quota["observed_times"]["UTC"], observed)
                self.assertEqual(quota["reset_timezone"], "America/New_York")
                self.assertEqual(empty["state"], "unknown")
                self.assertEqual(empty["reset_times"], expected)

    def test_quota_storage_failure_does_not_discard_accepted_progress_identity(self):
        session = mock.Mock()
        session.post.return_value = response(headers=quota_headers(0))
        events = []
        with mock.patch.object(simulation_slots, "_save", side_effect=OSError("disk")):
            progress = ml.submit_single_simulation(session, {"regular": "rank(cap)"},
                on_event=lambda kind, payload: events.append((kind, payload)))
        self.assertEqual(progress, "https://api.worldquantbrain.com/simulations/fixture")
        self.assertEqual(events[0][1]["remaining"], 0)
        self.assertEqual(events[0][1]["storage_error"], "OSError")

    def test_simulation_resume_keeps_known_progress_and_then_retries_metrics_only(self):
        expression = "rank(cap)"
        progress_url = "https://api.worldquantbrain.com/simulations/accepted"
        initial = [{"expression": expression, "decay": 0, "status": "PENDING",
                    "submission_attempted": True, "progress_url": progress_url}]
        session = mock.Mock()
        events = []
        options = {"concurrency": 1, "max_wait_seconds": 10,
                   "on_event": lambda kind, payload: events.append((kind, payload))}
        session.get.side_effect = requests.exceptions.ReadTimeout()
        with mock.patch.object(core_simulations, "sleep"):
            pending = ml.simulate_alphas(session, [expression], initial_records=initial, **options)
        self.assertEqual(pending[0]["status"], "PENDING")
        self.assertEqual(pending[0]["progress_url"], progress_url)
        self.assertEqual(session.get.call_count, 3)

        session.get.reset_mock()
        session.get.side_effect = [response(200, payload={"status": "COMPLETE", "alpha": "A1"}),
                                   response(502), requests.exceptions.ChunkedEncodingError(), response(504)]
        with mock.patch.object(core_simulations, "sleep"):
            pending = ml.simulate_alphas(session, [expression], initial_records=pending, **options)
        self.assertEqual(pending[0]["status"], "PENDING")
        self.assertTrue(pending[0]["metrics_pending"])
        self.assertEqual(pending[0]["alpha_id"], "A1")
        self.assertNotIn("progress_url", pending[0])
        event, discovered = events[-2]
        self.assertEqual(event, "pending")
        self.assertEqual(discovered["alpha_id"], "A1")
        self.assertTrue(discovered["metrics_pending"])
        self.assertIsNone(discovered["error"])

        session.get.reset_mock()
        session.get.side_effect = None
        session.get.return_value = response(200, payload={"is": {"fitness": 1.2}})
        completed = ml.simulate_alphas(session, [expression], initial_records=pending, **options)
        self.assertEqual(completed[0]["status"], "COMPLETE")
        self.assertEqual(completed[0]["metrics"], {"fitness": 1.2})
        self.assertIsNone(completed[0]["error"])
        session.get.assert_called_once()
        self.assertEqual(session.get.call_args.args[0], f"{ml.BRAIN_API_URL}/alphas/A1")
        session.post.assert_not_called()

    def test_simulation_http_timeout_is_an_unresolved_submission(self):
        session = mock.Mock()
        session.post.return_value = response(408)
        result = ml.simulate_alphas(session, ["rank(cap)"], concurrency=1, max_wait_seconds=10)
        self.assertEqual(result[0]["status"], "UNKNOWN_SUBMISSION")
        session.post.assert_called_once()
        session.get.assert_not_called()


    def test_documented_terminal_states_release_slots_and_classify_outcomes(self):
        import alpha_registry

        for status in ("TIMEOUT", "FAIL", "ERROR", "CANCELLED", "WARNING"):
            with self.subTest(status=status):
                session = mock.Mock()
                session.post.return_value = response(headers={"Location": "/simulations/fixture"})
                with mock.patch.object(core_simulations, "poll_simulation", return_value={"status": status}):
                    records = ml.simulate_alphas(session, ["rank(cap)", "rank(volume)"], concurrency=1)
                self.assertEqual(session.post.call_count, 2)
                self.assertEqual([row["status"] for row in records], [status, status])
                self.assertTrue(all("progress_url" not in row for row in records))
                self.assertEqual(simulation_slots.snapshot(ACCOUNT, 1)["active"], 0)
                statuses = [(row.get("status") or "").upper() for row in records]
                failed = sum(s in simulation_slots.TERMINAL_FAILURE_STATUSES for s in statuses)
                completed = sum(s in alpha_registry.FINISHED_STATUSES for s in statuses)
                self.assertEqual(failed, 0 if status == "WARNING" else 2)
                self.assertEqual(completed, 2 if status == "WARNING" else 0)


class RecordsetReadinessTests(unittest.TestCase):
    def test_interrupted_cache_publication_keeps_previous_verified_series(self):
        import pnl_store

        session = mock.Mock()
        with tempfile.TemporaryDirectory() as directory:
            previous = {"2020-01-01": 1.0}
            session.get.return_value = response(200, payload={"records": [["2020-01-01", 1]], "count": 1})
            self.assertEqual(ml.fetch_daily_pnl(session, "A", cache_dir=directory), previous)
            publish = pnl_store._publish_recordset_frame

            def interrupt_data(cache_dir, series_by_alpha):
                if "A" in series_by_alpha:
                    raise KeyboardInterrupt
                return publish(cache_dir, series_by_alpha)

            # Repeated interruptions must carry the proof for the data still on disk.
            for value in (2, 3):
                session.get.return_value = response(200, payload={"records": [["2020-01-01", value]], "count": 1})
                with mock.patch.object(pnl_store, "_publish_recordset_frame", side_effect=interrupt_data), \
                        self.assertRaises(KeyboardInterrupt):
                    ml.fetch_daily_pnl(session, "A", cache_dir=directory, max_age_hours=0)
                offline = mock.Mock()
                self.assertEqual(ml.fetch_daily_pnl(offline, "A", cache_dir=directory), previous)
                offline.get.assert_not_called()
            self.assertEqual(ml.fetch_daily_pnl(session, "A", cache_dir=directory, max_age_hours=0),
                             {"2020-01-01": 3.0})
            self.assertTrue(ml.pnl_cache_status(directory, "A")["complete"])

    def test_interrupted_pnl_page_retries_same_offset(self):
        session = mock.Mock()
        session.get.side_effect = [
            response(200, payload={"records": [["2020-01-01", 1]], "count": 2}),
            requests.exceptions.ChunkedEncodingError(),
            response(200, payload={"records": [["2020-01-02", 2]], "count": 2}),
        ]
        report = {}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(core_transport, "sleep") as wait:
            result = ml.fetch_daily_pnl(session, "A", cache_dir=directory, page_limit=1, report=report)
        self.assertEqual(result, {"2020-01-01": 1.0, "2020-01-02": 2.0})
        self.assertEqual(report["pages"], 2)
        self.assertTrue(report["complete"])
        self.assertEqual([call.kwargs["params"]["offset"] for call in session.get.call_args_list], [0, 1, 1])
        wait.assert_called_once_with(0.5)

    def test_retry_after_overrides_nonempty_body_and_only_ready_values_are_cached(self):
        session = mock.Mock()
        session.get.side_effect = [
            response(200, {"Retry-After": "2"}, {"records": [["2020-01-01", 999]], "count": 1}),
            response(200, payload={"records": [["2020-01-01", 2]], "count": 1}),
        ]
        report = {}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ml.time, "sleep") as wait:
            import pnl_store
            series = ml.fetch_daily_pnl(session, "A", cache_dir=directory, report=report)
            self.assertEqual(series, {"2020-01-01": 2.0})
            self.assertEqual(pnl_store.read_pnl(directory, "A"), series)
            self.assertFalse((Path(directory) / "A.json").exists())
        wait.assert_called_once_with(2)
        self.assertEqual(session.get.call_count, 2)
        self.assertTrue(report["complete"])
        self.assertEqual(report["pages"], 1)

    def test_long_delay_keeps_existing_cache_and_reports_incomplete_evidence(self):
        for status in (200, 429):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "A.json"
                original = b'{"2020-01-01": 7}'
                path.write_bytes(original)
                session = mock.Mock()
                session.get.return_value = response(status, {"Retry-After": "7200"}, {"records": []})
                report = {}
                with mock.patch.object(ml.time, "sleep") as wait, self.assertRaises(ml.RateLimited):
                    ml.fetch_daily_pnl(session, "A", cache_dir=directory, max_age_hours=0,
                                       max_wait_seconds=1, report=report)
                wait.assert_not_called()
                self.assertEqual(session.get.call_count, 1)
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse(report["complete"])
                self.assertEqual(report["retry_after_seconds"], 7200)
                self.assertEqual(report["error"], "RATE_LIMITED")

    def test_attempt_limit_never_turns_a_pending_body_into_complete_data(self):
        session = mock.Mock()
        session.get.return_value = response(200, {"Retry-After": "1"}, {"records": [["2020-01-01", 999]]})
        report = {}
        with mock.patch.object(ml.time, "sleep") as wait, self.assertRaises(ml.RateLimited):
            ml.fetch_daily_pnl(session, "A", attempts=1, report=report)
        wait.assert_not_called()
        self.assertFalse(report["complete"])
        self.assertEqual(report["pages"], 0)

    def test_batch_cold_miss_writes_one_delta_file_and_two_fsyncs(self):
        import os
        import pnl_store

        alpha_ids = [f"COLD{i:03d}" for i in range(50)]

        def fake_get(url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            idx = int(aid[4:])
            return response(200, payload={"records": [["2020-01-01", float(idx)]], "count": 1})

        session = mock.Mock()
        session.get.side_effect = fake_get
        reports = {}
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(pnl_store, "write_pnl_many", wraps=pnl_store.write_pnl_many) as write_spy, \
                    mock.patch.object(pnl_store, "_publish_frame", wraps=pnl_store._publish_frame) as pub_spy, \
                    mock.patch.object(os, "fsync", wraps=os.fsync) as fsync_spy:
                loaded = ml.fetch_daily_pnls(
                    session, alpha_ids, cache_dir=directory, max_workers=8, reports=reports
                )
            self.assertEqual(len(loaded), 50)
            self.assertEqual(list(loaded.keys()), alpha_ids)
            self.assertTrue(all(reports[aid]["complete"] is True and reports[aid]["cached"] is True for aid in alpha_ids))
            self.assertEqual(write_spy.call_count, 1)
            self.assertEqual(pub_spy.call_count, 1)
            self.assertEqual(fsync_spy.call_count, 2)
            deltas = list((Path(directory) / "deltas").glob("*.parquet"))
            self.assertEqual(len(deltas), 1)

            # Subsequent batch load must hit Parquet cache with zero HTTP calls.
            offline = mock.Mock()
            cached = ml.fetch_daily_pnls(offline, alpha_ids, cache_dir=directory)
            offline.get.assert_not_called()
            self.assertEqual(cached, loaded)

    def test_batch_429_retry_after_shares_pause_and_never_caches_partial_pages(self):
        import pnl_store

        calls = []

        def fake_get(url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            offset = (params or {}).get("offset", 0)
            calls.append((aid, offset))
            if aid == "THROTTLED":
                if offset == 0:
                    return response(200, payload={"records": [["2020-01-01", 1.0]], "count": 2})
                return response(429, {"Retry-After": "60"}, {"records": []})
            return response(200, payload={"records": [["2020-01-01", 5.0]], "count": 1})

        session = mock.Mock()
        session.get.side_effect = fake_get
        reports = {}
        errors = {}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ml.time, "sleep") as wait:
            loaded = ml.fetch_daily_pnls(
                session, ["THROTTLED", "OK1"], cache_dir=directory, page_limit=1,
                attempts=1, max_wait_seconds=2.0, max_workers=1, reports=reports, errors=errors
            )
            self.assertNotIn("THROTTLED", loaded)
            self.assertIn("THROTTLED", errors)
            self.assertIsInstance(errors["THROTTLED"], ml.RateLimited)
            self.assertFalse(reports["THROTTLED"]["complete"])
            self.assertEqual(reports["THROTTLED"]["retry_after_seconds"], 60.0)
            # Partial page for THROTTLED must never be cached.
            self.assertIsNone(pnl_store.read_pnl(directory, "THROTTLED"))
            # Sibling alpha saw the shared 60s pause exceed the 2s wait budget and did not burst.
            self.assertIn("OK1", errors)
            self.assertIsInstance(errors["OK1"], ml.RateLimited)
            self.assertEqual([c for c in calls if c[0] == "OK1"], [])
        wait.assert_not_called()

    def test_batch_auth_error_halts_workers_flushes_completed_and_raises(self):
        import pnl_store

        calls = []

        def fake_get(url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            calls.append(aid)
            if aid == "A0":
                return response(200, payload={"records": [["2020-01-01", 1.0]], "count": 1})
            if aid == "A1":
                return response(401, payload={"detail": "unauthorized"})
            return response(200, payload={"records": [["2020-01-01", 2.0]], "count": 1})

        session = mock.Mock()
        session.get.side_effect = fake_get
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ml.AuthError):
                ml.fetch_daily_pnls(
                    session, ["A0", "A1", "A2", "A3", "A4"],
                    cache_dir=directory, max_workers=1
                )
            # A0 completed before A1 returned 401 and must be flushed to Parquet.
            self.assertEqual(pnl_store.read_pnl(directory, "A0"), {"2020-01-01": 1.0})
            self.assertIsNone(pnl_store.read_pnl(directory, "A1"))
            self.assertEqual(calls, ["A0", "A1"])

    def test_batch_tight_deadline_stops_cleanly_and_persists_completed_alphas(self):
        import pnl_store

        clock = {"now": 100.0}

        def fake_monotonic():
            return clock["now"]

        def fake_get(url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            clock["now"] += 1.0
            return response(200, payload={"records": [["2020-01-01", 3.0]], "count": 1})

        session = mock.Mock()
        session.get.side_effect = fake_get
        reports = {}
        errors = {}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(ml.time, "monotonic", side_effect=fake_monotonic):
            loaded = ml.fetch_daily_pnls(
                session, ["D0", "D1", "D2", "D3"],
                cache_dir=directory, deadline=102.0, max_workers=1,
                reports=reports, errors=errors
            )
            self.assertEqual(list(loaded.keys()), ["D0", "D1"])
            self.assertEqual(errors, {})
            self.assertEqual(pnl_store.read_pnl(directory, "D0"), {"2020-01-01": 3.0})
            self.assertEqual(pnl_store.read_pnl(directory, "D1"), {"2020-01-01": 3.0})
            self.assertIsNone(pnl_store.read_pnl(directory, "D2"))
            self.assertIsNone(pnl_store.read_pnl(directory, "D3"))


if __name__ == "__main__":
    unittest.main()
