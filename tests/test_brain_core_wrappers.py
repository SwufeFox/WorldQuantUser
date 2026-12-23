"""Offline unit tests for consolidated brain_core catalog and simulation wrappers."""

from __future__ import annotations

from unittest import mock

import pytest

import machine_lib as ml
from brain_core import catalog, simulations


class TestCatalogItemWrappers:
    """Tests for get_dataset and get_datafield validation, quoting, and caching."""

    @pytest.mark.parametrize(
        ("fn", "cache_kind", "endpoint_prefix"),
        [
            (catalog.get_dataset, "dataset", "/data-sets/"),
            (catalog.get_datafield, "datafield", "/data-fields/"),
            (ml.get_dataset, "dataset", "/data-sets/"),
            (ml.get_datafield, "datafield", "/data-fields/"),
        ],
    )
    def test_strips_quotes_and_omits_none_deadline(self, fn, cache_kind, endpoint_prefix):
        session = object()
        report = []
        captured_cache_args = {}
        captured_request_calls = []

        def fake_cached(s, kind, params, fetcher, refresh, rep):
            captured_cache_args.update(
                s=s, kind=kind, params=params, refresh=refresh, report=rep
            )
            return fetcher(s)

        def fake_request_json(s, method, path, **kwargs):
            captured_request_calls.append((s, method, path, kwargs))
            return {"id": params_id}

        params_id = "fund/a b"
        with mock.patch.object(catalog, "_cached_account_catalog", side_effect=fake_cached), \
                mock.patch.object(catalog.transport, "request_json", side_effect=fake_request_json):
            result = fn(session, "  fund/a b  ", refresh=True, report=report)

        assert result == {"id": params_id}
        assert captured_cache_args == {
            "s": session,
            "kind": cache_kind,
            "params": {"id": "fund/a b"},
            "refresh": True,
            "report": report,
        }
        assert captured_request_calls == [
            (session, "GET", f"{endpoint_prefix}fund%2Fa%20b", {})
        ]

    @pytest.mark.parametrize(
        ("fn", "endpoint_prefix"),
        [
            (catalog.get_dataset, "/data-sets/"),
            (catalog.get_datafield, "/data-fields/"),
        ],
    )
    def test_forwards_explicit_deadline(self, fn, endpoint_prefix):
        session = object()
        captured_request_calls = []

        def fake_cached(s, kind, params, fetcher, refresh, rep):
            return fetcher(s)

        def fake_request_json(s, method, path, **kwargs):
            captured_request_calls.append((method, path, kwargs))
            return {"ok": True}

        with mock.patch.object(catalog, "_cached_account_catalog", side_effect=fake_cached), \
                mock.patch.object(catalog.transport, "request_json", side_effect=fake_request_json):
            assert fn(session, "pv1", deadline=123.5) == {"ok": True}

        assert captured_request_calls == [("GET", f"{endpoint_prefix}pv1", {"deadline": 123.5})]

    @pytest.mark.parametrize("bad_id", [None, 123, "", "   ", "\t\n"])
    def test_get_dataset_rejects_invalid_ids(self, bad_id):
        with pytest.raises(ValueError, match="dataset_id must be a nonempty string"):
            catalog.get_dataset(object(), bad_id)

    @pytest.mark.parametrize("bad_id", [None, 123, "", "   ", "\t\n"])
    def test_get_datafield_rejects_invalid_ids(self, bad_id):
        with pytest.raises(ValueError, match="field_id must be a nonempty string"):
            catalog.get_datafield(object(), bad_id)


class TestOperatorWrappers:
    """Tests for fetch_operators and _fetch_operators filtering and forwarding."""

    SAMPLE_OPERATORS = [
        {"name": "ts_rank", "category": "Time Series", "description": "Rolling Rank over window"},
        {"name": "rank", "category": "Cross Sectional", "description": "Cross-sectional rank"},
        {"name": "add", "category": "Arithmetic", "description": None},
        {"name": None, "category": None, "description": "Fallback DESCRIPTION match"},
        {},
    ]

    def test_private_fetch_operators_filters_group_and_search(self):
        session = object()
        pages = [self.SAMPLE_OPERATORS[:3], self.SAMPLE_OPERATORS[3:]]
        with mock.patch.object(catalog, "_catalog_pages", return_value=pages) as pages_mock:
            all_ops = catalog._fetch_operators(session, deadline=42.0)
            ts_only = catalog._fetch_operators(session, group="Time Series")
            search_only = catalog._fetch_operators(session, search="RANK")
            missing_fields = catalog._fetch_operators(session, search="description")
            combined = catalog._fetch_operators(session, search="rank", group="Time Series")

        assert len(all_ops) == len(self.SAMPLE_OPERATORS)
        assert [o["name"] for o in ts_only] == ["ts_rank"]
        assert [o["name"] for o in search_only] == ["ts_rank", "rank"]
        assert missing_fields == [self.SAMPLE_OPERATORS[3]]
        assert [o["name"] for o in combined] == ["ts_rank"]
        pages_mock.assert_any_call(session, "/operators", deadline=42.0)

    def test_public_fetch_operators_uses_cache_and_filters(self):
        session = object()
        report = []

        def fake_cached(kind, params, fetcher, refresh=None, report=None):
            assert kind == "operators"
            assert params == {}
            assert refresh is True
            assert report is not None
            return {"data": fetcher()}

        with mock.patch.object(catalog, "cached_metadata", side_effect=fake_cached), \
                mock.patch.object(catalog, "_catalog_pages", return_value=[self.SAMPLE_OPERATORS]) as pages_mock:
            result = ml.fetch_operators(
                session,
                search="ROLLING",
                group="Time Series",
                refresh=True,
                report=report,
                deadline=99.0,
            )

        assert [o["name"] for o in result] == ["ts_rank"]
        pages_mock.assert_called_once_with(session, "/operators", deadline=99.0)

    def test_public_fetch_operators_handles_missing_fields_without_error(self):
        with mock.patch.object(catalog, "cached_metadata", return_value={"data": self.SAMPLE_OPERATORS}):
            assert catalog.fetch_operators(object(), group="Missing") == []
            assert catalog.fetch_operators(object(), search="fallback") == [self.SAMPLE_OPERATORS[3]]


class TestAlphaFieldHelpers:
    """Tests for alpha_candidate_ids, alpha_families, and alpha_labels."""

    def test_aligned_extraction_and_missing_keys(self):
        alphas = [
            {"expression": "a", "candidate_id": "c1", "family": "fam1", "mechanism": "mech1", "label": "lbl1", "name": "n1"},
            {"expression": "b", "candidate_id": None, "family": "fam2", "mechanism": "", "label": "lbl2", "name": "n2"},
            {"expression": "c", "name": "n3"},
            {"expression": "d"},
        ]

        assert simulations.alpha_candidate_ids(alphas, 4) == ["c1", None, None, None]
        assert simulations.alpha_families(alphas, 4) == ["fam1", "fam2", None, None]
        assert simulations.alpha_labels(alphas, 4) == ["mech1", "lbl2", "n3", None]
        assert ml.alpha_candidate_ids(alphas, 4) == ["c1", None, None, None]
        assert ml.alpha_families(alphas, 4) == ["fam1", "fam2", None, None]
        assert ml.alpha_labels(alphas, 4) == ["mech1", "lbl2", "n3", None]

    @pytest.mark.parametrize(
        "fn",
        [
            simulations.alpha_candidate_ids,
            simulations.alpha_families,
            simulations.alpha_labels,
        ],
    )
    def test_returns_none_list_on_empty_non_dict_or_length_mismatch(self, fn):
        assert fn([], 3) == [None, None, None]
        assert fn(["rank(close)", "rank(open)"], 2) == [None, None]
        assert fn([("rank(close)", 4)], 1) == [None]
        assert fn([{"candidate_id": "c1", "family": "f1", "mechanism": "m1"}], 2) == [None, None]
        assert fn(
            [
                {"candidate_id": "c1", "family": "f1", "mechanism": "m1"},
                "not-a-dict",
            ],
            2,
        ) == [None, None]
