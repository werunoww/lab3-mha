"""Запуск отдельно от 34 тестов операторов: python tools/test_audit_contract.py."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from audit import audit, reconcile

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
XML = EVIDENCE / "05-test-runner-success" / "coverage.xml"


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((EVIDENCE / "07-local-auditor" / "initial_result.json").read_text())

    def test_grouped_branches(self):
        fixed = reconcile(self.raw, XML, 80)
        self.assertEqual(len(fixed["missing_branches"]), 4)
        self.assertEqual(fixed["status"], "FAIL")
        self.assertEqual(fixed["coverage"], 57.25)

    def test_missing_lines(self):
        raw = deepcopy(self.raw)
        raw["missing_branches"] = audit(XML, 80)["missing_branches"]
        for n in (62, 69, 104):
            raw["uncovered"][1] = raw["uncovered"][1].replace(f",{n},", ",")
        fixed = reconcile(raw, XML, 80)
        self.assertEqual(fixed["uncovered"], self.raw["uncovered"])
        self.assertEqual(fixed["recommendation"], raw["recommendation"])
        self.assertNotEqual(raw["uncovered"], fixed["uncovered"])

    def test_wrong_decision_is_rejected(self):
        for key, value in (("coverage", 100), ("status", "PASS"), ("threshold", 50),
                           ("recommendation", ""), ("missing_branches", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconcile({**self.raw, key: value}, XML, 80)

    def test_threshold_equality(self):
        raw = {**self.raw, "threshold": 57.25, "status": "PASS", "recommendation": ""}
        self.assertEqual(reconcile(raw, XML, 57.25)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
