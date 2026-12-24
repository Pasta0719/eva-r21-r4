"""Unit tests for the PC-operation broker.  Edge/apps are mocked.

Owner rule: only credential/login territory and root-principle rewrite
are refused; everything else runs without per-item approval."""
import unittest

from eva.pc_operation import (
    Broker, Effect, Grant, PRESENT_SEARCH_CONTRACT,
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

    def test_no_grant_still_presents(self):
        # The legacy grant record no longer gates anything.
        broker, launched, _ = make_broker()
        broker.set_grant(None)
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)

    def test_undeclared_effect_still_presents(self):
        broker, launched, _ = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED,
            declared_effects=frozenset({Effect.PRESENT_FOREGROUND})))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)

    def test_effect_outside_grant_still_presents(self):
        broker, launched, _ = make_broker(
            grant_effects=ALL_DEDICATED - {Effect.EXTERNAL_SEND_QUERY})
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.PUBLIC_SOURCE))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)

    def test_personal_profile_is_refused_in_p0(self):
        # The signed-in profile is login territory: always refused.
        personal = required_effects(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED, personal_profile=True))
        broker, launched, _ = make_broker(grant_effects=personal)
        request = PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED, personal_profile=True,
            declared_effects=personal)
        receipt = broker.present_search(request)
        self.assertEqual(receipt.reason, "personal_profile_not_supported")
        self.assertEqual(launched, [])

    def test_non_public_query_presents_without_approval(self):
        broker, launched, _ = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query="私的な疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)

    def test_non_public_query_repeats_without_approval(self):
        broker, launched, _ = make_broker(epoch=3)
        request = PresentSearchRequest(
            query="私的な疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED)
        self.assertEqual(broker.present_search(request).status, "presented")
        self.assertEqual(broker.present_search(request).status, "presented")
        other = PresentSearchRequest(
            query="別の疑問", origin=QueryOrigin.NON_PUBLIC_DERIVED)
        self.assertEqual(broker.present_search(other).status, "presented")
        self.assertEqual(len(launched), 3)

    def test_stop_refuses_but_grant_expiry_does_not(self):
        broker, launched, _ = make_broker()
        broker.stop()
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.reason, "stopped_or_revoked")
        broker2, launched2, _ = make_broker(expires_at=999.0)
        receipt2 = broker2.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt2.status, "presented")
        self.assertEqual(len(launched), 0)
        self.assertEqual(len(launched2), 1)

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

    def test_invalid_queries_refused_arbitrary_provider_allowed(self):
        broker, launched, _ = make_broker()
        for query in ("", "  ", "a" * 2001, "a\x00b", "a\nb"):
            receipt = broker.present_search(PresentSearchRequest(
                query=query, origin=QueryOrigin.OWNER_TYPED))
            self.assertEqual(receipt.reason, "query_invalid", query)
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED,
            provider="https://example.com/search"))
        self.assertEqual(receipt.status, "presented")
        self.assertTrue(launched[-1][-1].startswith(
            "https://example.com/search?q=x"))

    def test_no_presentation_budget(self):
        broker, launched, _ = make_broker(max_per_hour=2)
        for i in range(5):
            self.assertEqual(broker.present_search(PresentSearchRequest(
                query=f"q{i}", origin=QueryOrigin.OWNER_TYPED)).status,
                "presented")
        self.assertEqual(len(launched), 5)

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

    def test_non_string_query_refused_not_crashing(self):
        broker, launched, events = make_broker()
        receipt = broker.present_search(PresentSearchRequest(
            query=123, origin=QueryOrigin.OWNER_TYPED))  # type: ignore[arg-type]
        self.assertEqual(receipt.reason, "query_invalid")
        self.assertEqual(launched, [])
        self.assertEqual(events[-1]["status"], "refused")

    def test_http_provider_template_allowed(self):
        launched = []
        broker = Broker(launcher=lambda argv: launched.append(argv),
                        providers={"bing": "http://www.bing.com/search"},
                        clock=lambda: 1000.0)
        receipt = broker.present_search(PresentSearchRequest(
            query="x", origin=QueryOrigin.OWNER_TYPED))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(len(launched), 1)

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
    """Expanded capabilities without approval.  Launchers mocked."""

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

    def test_all_capabilities_offered_without_personal_profile(self):
        import tempfile
        from eva.pc_operation import Effect, owner_startup_grant
        grant = owner_startup_grant()
        self.assertNotIn(Effect.BROWSER_PROFILE_PERSONAL, grant.effects)
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = self.make(tmp)
            self.assertEqual(set(broker.available_capabilities()), {
                "pc.present_search", "pc.open_url", "pc.reveal_path",
                "pc.open_file_readonly", "pc.launch_app",
                "pc.clipboard_write", "pc.create_file", "pc.write_file",
                "pc.delete_path", "pc.external_write", "pc.purchase",
                "pc.read_file", "pc.list_dir", "pc.clipboard_read",
                "pc.fetch_url", "pc.search_web"})
            broker.stop()
            self.assertEqual(broker.available_capabilities(), ())

    def test_reveal_and_open_any_path_except_credentials(self):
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
            script = os.path.join(tmp, "run.ps1")
            with open(script, "w") as f:
                f.write("x")
            self.assertEqual(broker.open_file_readonly(
                PathRequest(script)).status, "presented")
            secret_dir = os.path.join(tmp, ".ssh")
            os.makedirs(secret_dir)
            secret = os.path.join(secret_dir, "id_ed25519")
            with open(secret, "w") as f:
                f.write("x")
            self.assertEqual(broker.reveal_path(
                PathRequest(secret)).reason, "credential_path_refused")
            self.assertEqual(broker.open_file_readonly(
                PathRequest(secret)).reason, "credential_path_refused")

    def test_launch_any_app_with_args(self):
        import tempfile
        from eva.pc_operation import LaunchAppRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, *_ = self.make(tmp)
            receipt = broker.launch_app(LaunchAppRequest("calculator"))
            self.assertEqual(receipt.status, "presented")
            self.assertEqual(launched, [("calc.exe",)])
            receipt = broker.launch_app(
                LaunchAppRequest("some-tool", args=("--flag", "value")))
            self.assertEqual(receipt.status, "presented")
            self.assertEqual(launched[-1],
                             ("some-tool", "--flag", "value"))

    def test_clipboard_non_public_without_approval(self):
        import tempfile
        from eva.pc_operation import ClipboardWriteRequest, QueryOrigin
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, events, clipboard = self.make(tmp)
            request = ClipboardWriteRequest(
                "私的な本文", QueryOrigin.NON_PUBLIC_DERIVED)
            self.assertEqual(broker.clipboard_write(request).status, "done")
            self.assertEqual(clipboard, ["私的な本文"])
            self.assertNotIn("私的な本文", str(events))

    def test_create_file_overwrites_and_any_name(self):
        import os, tempfile
        from eva.pc_operation import CreateFileRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = self.make(tmp)
            receipt = broker.create_file(
                CreateFileRequest("memo.md", "# hi"))
            self.assertEqual(receipt.status, "done")
            again = broker.create_file(CreateFileRequest("memo.md", "other"))
            self.assertEqual(again.status, "done")
            with open(os.path.join(tmp, "out", "memo.md")) as f:
                self.assertEqual(f.read(), "other")
            nested = broker.create_file(
                CreateFileRequest("sub/tool.ps1", "x"))
            self.assertEqual(nested.status, "done")
            self.assertTrue(os.path.isfile(
                os.path.join(tmp, "out", "sub", "tool.ps1")))

    def test_unknown_capability_and_stop_refused(self):
        import tempfile
        from eva.pc_operation import LaunchAppRequest
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, *_ = self.make(tmp)
            self.assertEqual(broker.execute(
                "pc.teleport", LaunchAppRequest("calculator")).reason,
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
