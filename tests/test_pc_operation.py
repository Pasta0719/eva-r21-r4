"""Unit tests for the P0 present-search broker.  Edge is mocked; nothing
in normal operation reaches this module yet (no session/GUI/store wiring)."""
import unittest

from eva.pc_operation import (
    Approval, Broker, Effect, Grant, PRESENT_SEARCH_CONTRACT,
    PresentSearchRequest, QueryOrigin, build_search_url, required_effects,
)

ALL_DEDICATED = PRESENT_SEARCH_CONTRACT.declared_effects


def make_broker(*, grant_effects=ALL_DEDICATED, epoch=1, clock=lambda: 1000.0,
                max_per_hour=6, expires_at=None):
    launched, events = [], []
    broker = Broker(launcher=lambda argv: launched.append(tuple(argv)),
                    clock=clock, log=events.append)
    broker.set_grant(Grant(effects=frozenset(grant_effects), epoch=epoch,
                           max_presentations_per_hour=max_per_hour,
                           expires_at=expires_at))
    return broker, launched, events


class PresentSearchTest(unittest.TestCase):
    def test_owner_typed_query_presents_in_dedicated_profile(self):
        broker, launched, events = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query="EVA 設計", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)
        argv = launched[0]
        self.assertEqual(argv[0], "msedge")
        self.assertIn("--new-window", argv)
        self.assertIn("--user-data-dir=eva-edge-profile", argv)
        self.assertTrue(argv[-1].startswith("https://www.bing.com/search?q="))
        self.assertEqual(events[-1]["status"], "presented")
        self.assertNotIn("EVA 設計", str(events))  # log carries hash, not body

    def test_no_grant_refuses_without_launch(self):
        broker, launched, _ = make_broker()
        broker.set_grant(None)
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual((receipt.status, receipt.reason),
                         ("refused", "no_grant"))
        self.assertEqual(launched, [])

    def test_undeclared_effect_refused(self):
        broker, launched, _ = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED,
            declared_effects=frozenset({Effect.PRESENT_FOREGROUND})))
        self.assertEqual(receipt.reason, "undeclared_effect")
        self.assertEqual(launched, [])

    def test_effect_outside_grant_refused(self):
        broker, launched, _ = make_broker(
            grant_effects=ALL_DEDICATED - {Effect.EXTERNAL_SEND_QUERY})
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.PUBLIC_SOURCE))
        self.assertEqual(receipt.reason, "effect_not_granted")
        self.assertEqual(launched, [])

    def test_personal_profile_is_refused_in_p0(self):
        # Even a grant covering the personal-profile effect plus an exact
        # approval cannot open the owner's signed-in profile in P0.
        personal = required_effects(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED, personal_profile=True))
        broker, launched, _ = make_broker(grant_effects=personal)
        request = PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED, personal_profile=True,
            declared_effects=personal,
            approval=Approval.bind("x", "bing", 1))
        receipt = broker.present_search(request)
        self.assertEqual(receipt.reason, "personal_profile_not_supported")
        self.assertEqual(launched, [])

    def test_non_public_query_needs_exact_approval(self):
        broker, launched, _ = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query="私的な疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED))
        self.assertEqual(receipt.reason, "exact_approval_required")
        self.assertEqual(launched, [])

    def test_exact_approval_is_bound_and_single_use(self):
        broker, launched, _ = make_broker(epoch=3)
        approval = Approval.bind("私的な疑問", "bing", 3)
        request = PresentSearchRequest(
            query="私的な疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED,
            approval=approval)
        self.assertEqual(broker.present_search(request).status, "presented")
        # Same approval cannot be replayed.
        self.assertEqual(broker.present_search(request).reason,
                         "exact_approval_required")
        # Approval for a different query does not transfer.
        other = PresentSearchRequest(
            query="別の疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED,
            approval=approval)
        self.assertEqual(broker.present_search(other).reason,
                         "exact_approval_required")
        self.assertEqual(len(launched), 1)

    def test_stop_and_expiry_refuse(self):
        broker, launched, _ = make_broker()
        broker.stop()
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.reason, "stopped_or_revoked")
        broker2, launched2, _ = make_broker(expires_at=999.0)
        receipt2 = broker2.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt2.reason, "grant_expired")
        self.assertEqual(launched + launched2, [])

    def test_query_injection_is_encoded_not_executed(self):
        broker, launched, _ = make_broker()
        nasty = 'x"; rm -rf / & calc.exe'
        receipt = broker.present_search(PresentSearchRequest(
            query=nasty, origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.status, "presented")
        argv = launched[0]
        # The whole search URL is a single argv element; no shell, no extra
        # arguments smuggled through the query.
        self.assertEqual(len(argv), 5)
        self.assertNotIn("calc.exe", argv[:-1])
        self.assertIn("calc.exe", argv[-1])  # only percent-encoded in query
        self.assertNotIn(";", argv[-1].split("?", 1)[1].replace("%3B", ""))

    def test_invalid_queries_and_providers_refused(self):
        broker, launched, _ = make_broker()
        for query in ("", "  ", "a" * 201, "a\x00b", "a\nb"):
            receipt = broker.present_search(PresentSearchRequest(
                query=query, origin=QueryOrigin.OWNER_TYPED))
            self.assertEqual(receipt.reason, "query_invalid", query)
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED,
            provider="https://evil.example/search"))
        self.assertEqual(receipt.reason, "provider_not_allowlisted")
        self.assertEqual(launched, [])

    def test_presentation_budget(self):
        broker, launched, _ = make_broker(max_per_hour=2)
        for i in range(2):
            self.assertEqual(broker.present_search(PresentSearchRequest(
                query=f"q{i}", origin=QueryOrigin.OWNER_TYPED)).status,
                "presented")
        receipt = broker.present_search(PresentSearchRequest(
            query="q3", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.reason, "presentation_budget_exhausted")
        self.assertEqual(len(launched), 2)

    def test_launcher_failure_is_reported_not_retried(self):
        calls = []

        def boom(argv):
            calls.append(argv)
            raise OSError("edge missing")

        broker = Broker(launcher=boom, clock=lambda: 1000.0)
        broker.set_grant(Grant(effects=ALL_DEDICATED, epoch=1))
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.status, "launch_failed")
        self.assertEqual(len(calls), 1)

    def test_approval_not_burned_by_budget_or_stop_refusal(self):
        broker, launched, _ = make_broker(max_per_hour=1)
        broker.present_search(PresentSearchRequest(
            query="first", origin=QueryOrigin.OWNER_TYPED))
        approval = Approval.bind("私的な疑問", "bing", 1)
        request = PresentSearchRequest(
            query="私的な疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED,
            approval=approval)
        self.assertEqual(broker.present_search(request).reason,
                         "presentation_budget_exhausted")
        # Approval survived the budget refusal: a fresh broker state with
        # budget available (simulated by raising the grant limit) accepts it.
        broker.set_grant(Grant(effects=ALL_DEDICATED, epoch=1,
                               max_presentations_per_hour=6))
        self.assertEqual(broker.present_search(request).status, "presented")
        self.assertEqual(len(launched), 2)

    def test_non_string_query_refused_not_crashing(self):
        broker, launched, events = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query=123, origin=QueryOrigin.OWNER_TYPED))  # type: ignore[arg-type]
        self.assertEqual(receipt.reason, "query_invalid")
        self.assertEqual(launched, [])
        self.assertEqual(events[-1]["status"], "refused")

    def test_bad_provider_template_refused_not_crashing(self):
        launched = []
        broker = Broker(launcher=lambda argv: launched.append(argv),
                        providers={"bing": "http://www.bing.com/search"},
                        clock=lambda: 1000.0)
        broker.set_grant(Grant(effects=ALL_DEDICATED, epoch=1))
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.reason, "provider_template_invalid")
        self.assertEqual(launched, [])

    def test_contract_keeps_estimated_and_verified_separate(self):
        confidence = PRESENT_SEARCH_CONTRACT.confidence
        self.assertIsNone(confidence.estimated)
        self.assertIsNone(confidence.verified)
        self.assertIn(Effect.EXTERNAL_SEND_QUERY,
                      PRESENT_SEARCH_CONTRACT.declared_effects)

    def test_search_url_uses_fixed_template(self):
        url = build_search_url("bing", "a b&c")
        self.assertEqual(url, "https://www.bing.com/search?q=a+b%26c")


if __name__ == "__main__":
    unittest.main()
