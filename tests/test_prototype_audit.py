import unittest

from tools.audit_prototype import classify


class PrototypeAuditTests(unittest.TestCase):
    def report(self, *, name="pillow", version="13.0.0", identifier="CVE-2026-137940",
               fixes=None, aliases=None):
        return {"dependencies": [{"name": name, "version": version, "vulns": [{
            "id": identifier, "fix_versions": fixes or [], "aliases": aliases or [],
        }]}]}

    def test_only_approved_unfixed_advisory_is_accepted(self):
        accepted, blocked = classify(self.report())
        self.assertEqual(len(accepted), 1)
        self.assertFalse(blocked)

    def test_fix_available_revokes_exception(self):
        accepted, blocked = classify(self.report(fixes=["13.1.0"]))
        self.assertFalse(accepted)
        self.assertEqual(len(blocked), 1)

    def test_release_never_accepts_prototype_exception(self):
        accepted, blocked = classify(self.report(), release=True)
        self.assertFalse(accepted)
        self.assertEqual(len(blocked), 1)

    def test_other_advisories_and_versions_remain_blocking(self):
        for report in (self.report(identifier="CVE-other"), self.report(version="13.0.1"),
                       self.report(name="other")):
            with self.subTest(report=report):
                accepted, blocked = classify(report)
                self.assertFalse(accepted)
                self.assertEqual(len(blocked), 1)

    def test_alias_is_recognized(self):
        accepted, blocked = classify(self.report(identifier="GHSA-example",
                                               aliases=["CVE-2026-137940"]))
        self.assertEqual(len(accepted), 1)
        self.assertFalse(blocked)

    def test_skipped_dependency_is_not_accepted(self):
        with self.assertRaises(ValueError):
            classify({"dependencies": [{"name": "pillow", "skip_reason": "unavailable"}]})
