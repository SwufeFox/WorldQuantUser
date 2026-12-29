#!/usr/bin/env python3
"""Tests for the closed-direction list and the places that consume it.

High Fitness does not make a family viable when concentration fails. Two properties
matter for reporting those closed directions:

* a missing or damaged file must **not** stop a tool -- it degrades to "nothing is
  closed", and the absence is visible in the returned payload;
* a closed family must be **labelled and sorted last**, never silently dropped.
  Hiding the row is how it got recommended in the first place.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import closed_families as cf  # noqa: E402


def write_spec(root, closed):
    path = os.path.join(root, "closed.json")
    with open(path, "w") as handle:
        json.dump({"version": 1, "closed": closed}, handle)
    return path


class Loading(unittest.TestCase):
    def test_a_missing_file_is_an_empty_list_not_an_exception(self):
        payload = cf.load("/definitely/not/here.json")
        self.assertEqual(payload["closed"], [])
        self.assertIn("error", payload)

    def test_a_damaged_file_is_reported_and_survivable(self):
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "closed.json")
        with open(path, "w") as handle:
            handle.write("{not json")
        self.assertEqual(cf.load(path)["closed"], [])
        self.assertEqual(cf.closed_families(path), set())

    def test_only_entries_with_a_family_match_count(self):
        directory = tempfile.mkdtemp()
        path = write_spec(directory, [
            {"id": "a", "match": {"family": "option"}, "reason": "concentration"},
            {"id": "b", "match": None, "reason": "a technique, not a family"},
        ])
        self.assertEqual(cf.closed_families(path), {"option"})
        self.assertEqual(cf.reason("option", path), "concentration")
        self.assertIsNone(cf.reason("quality", path))


if __name__ == "__main__":
    unittest.main()