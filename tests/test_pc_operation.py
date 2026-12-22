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


class ExpandedBrokerTest(unittest.TestCase):
    """P1-P3 under the owner's startup grant.  All launchers mocked."""

    def make(self, tmp, **kwargs):
        import os
        from eva.pc_operation import make_default_broker
        launched, events, clipboard = [], [], []
        broker = make_default_broker(
            profile_dir=os.path.join(tmp, "profile"),
            output_dir=os.path.join(tmp, "out"),
            allowed_roots=(tmp,), log=events.append,
            launcher=lambda argv: launched.append(tuple(argv)))
        broker._clipboard_writer = clipboard.append
        return broker, launched, events, clipboard

    def test_startup_grant_offers_p0_to_p3_without_personal_profile(self):
        import tempfile
        from eva.pc_operation import Effect, owner_startup_grant
        grant = owner_startup_grant()
        self.assertNotIn(Effect.BROWSER_PROFILE_PERSONAL, grant.effects)
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = self.make(tmp)
            self.assertEqual(set(broker.available_capabilities()), {
                "pc.present_search", "pc.reveal_path",
                "pc.open_file_readonly", "pc.launch_app",
                "pc.clipboard_write", "pc.create_file"})
            broker.stop()
            self.assertEqual(broker.available_capabilities(), ())

    def test_reveal_and_open_inside_roots_only(self):
        import os, tempfile
        from eva.pc_operation import PathRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, events, _ = self.make(tmp)
            revealed, opened = [], []
            broker._revealer = revealed.append
            broker._opener = opened.append
            note = os.path.join(tmp, "note.txt")
            with open(note, "w") as f:
                f.write("x")
            self.assertEqual(broker.reveal_path(
                PathRequest(note)).status, "presented")
            self.assertEqual(broker.open_file_readonly(
                PathRequest(note)).status, "presented")
            self.assertEqual((revealed, opened), ([note], [note]))
            outside = broker.reveal_path(PathRequest("/etc/hosts"))
            self.assertEqual(outside.reason, "path_outside_roots")
            script = os.path.join(tmp, "run.ps1")
            with open(script, "w") as f:
                f.write("x")
            denied = broker.open_file_readonly(PathRequest(script))
            self.assertEqual(denied.reason, "extension_not_allowlisted")
            secret = os.path.join(tmp, ".env")
            with open(secret, "w") as f:
                f.write("x")
            self.assertEqual(broker.reveal_path(
                PathRequest(secret)).reason, "path_outside_roots")
            self.assertEqual(len(revealed) + len(opened), 2)

    def test_launch_app_allowlist_fixed_argv(self):
        import tempfile
        from eva.pc_operation import LaunchAppRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, *_ = self.make(tmp)
            receipt = broker.launch_app(LaunchAppRequest("calculator"))
            self.assertEqual(receipt.status, "presented")
            self.assertEqual(launched, [("calc.exe",)])
            for bad in ("cmd", "calc.exe", "../calc", "calculator;rm"):
                self.assertEqual(broker.launch_app(
                    LaunchAppRequest(bad)).reason, "app_not_allowlisted")
            self.assertEqual(len(launched), 1)

    def test_clipboard_non_public_needs_exact_approval(self):
        import tempfile
        from eva.pc_operation import (Approval, ClipboardWriteRequest,
                                      QueryOrigin)
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, events, clipboard = self.make(tmp)
            request = ClipboardWriteRequest(
                "私的な本文", QueryOrigin.NON_PUBLIC_DERIVED)
            self.assertEqual(broker.clipboard_write(request).reason,
                             "exact_approval_required")
            self.assertEqual(clipboard, [])
            approved = ClipboardWriteRequest(
                "私的な本文", QueryOrigin.NON_PUBLIC_DERIVED,
                approval=Approval.bind("私的な本文", "clipboard", 1))
            self.assertEqual(broker.clipboard_write(approved).status, "done")
            self.assertEqual(clipboard, ["私的な本文"])
            self.assertNotIn("私的な本文", str(events))

    def test_create_file_never_overwrites_or_escapes(self):
        import os, tempfile
        from eva.pc_operation import CreateFileRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = self.make(tmp)
            receipt = broker.create_file(
                CreateFileRequest("memo.md", "# hi"))
            self.assertEqual(receipt.status, "done")
            with open(os.path.join(tmp, "out", "memo.md")) as f:
                self.assertEqual(f.read(), "# hi")
            again = broker.create_file(CreateFileRequest("memo.md", "other"))
            self.assertEqual(again.reason, "file_already_exists")
            for bad in ("../evil.txt", "sub/evil.txt", "evil.exe",
                        "evil.ps1", "CON.txt"):
                self.assertEqual(broker.create_file(
                    CreateFileRequest(bad, "x")).reason,
                    "name_not_allowlisted", bad)
            with open(os.path.join(tmp, "out", "memo.md")) as f:
                self.assertEqual(f.read(), "# hi")

    def test_unknown_capability_and_stop_refused(self):
        import tempfile
        from eva.pc_operation import LaunchAppRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, *_ = self.make(tmp)
            self.assertEqual(broker.execute(
                "pc.delete_file", LaunchAppRequest("calculator")).reason,
                "unknown_capability")
            broker.stop()
            self.assertEqual(broker.launch_app(
                LaunchAppRequest("calculator")).reason, "stopped_or_revoked")
            self.assertEqual(launched, [])

    def test_real_launcher_is_argv_without_shell(self):
        from unittest import mock
        from eva import pc_operation
        with mock.patch.object(pc_operation.subprocess, "Popen") as popen:
            pc_operation.subprocess_launcher(("msedge", "--new-window", "u"))
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["msedge", "--new-window", "u"])
        self.assertIs(kwargs["shell"], False)
