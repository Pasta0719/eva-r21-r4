"""Dialogue PC operation + autonomous exploration candidates.

Launcher/clipboard are mocks; real apps are never started.  The
model planner is a stub returning a typed pc_request, exactly as
EVA's model would after reading the utterance.
"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import importlib.util
import sys
import types


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, value)
        return value


for _name in ("sklearn", "sklearn.linear_model", "networkx", "httpx",
              "trafilatura", "fitz", "faster_whisper", "mss", "cv2",
              "sounddevice", "psutil", "cryptography", "fastapi",
              "uvicorn", "websockets", "PySide6"):
    _parent = _name.split(".")[0]
    if _parent not in sys.modules and \
            importlib.util.find_spec(_parent) is None:
        sys.modules[_name] = _Stub(_name)
    elif _parent in sys.modules and isinstance(sys.modules[_parent], _Stub):
        sys.modules.setdefault(_name, _Stub(_name))

from eva import pc_operation
from eva.cognition import dialogue_pc, session, session_prompt
from eva.memory import Store


class _Trace:
    def __init__(self):
        self.stages = []

    def stage(self, *args, **kwargs):
        self.stages.append((args, kwargs))


class _Router:
    def __init__(self, plan):
        self.plan = plan
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return self.plan, "stub-model"


class PcDialogueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.store = Store(root / "eva.db")
        self.launched = []
        self.clipboard = {"text": ""}
        broker = pc_operation.Broker(
            dedicated_profile_dir=str(root / "profile"),
            output_dir=str(root / "out"),
            allowed_roots=(str(root),),
            launcher=lambda argv: self.launched.append(tuple(argv)),
            clipboard_writer=lambda text: self.clipboard.update(text=text),
            clipboard_reader=lambda: self.clipboard["text"])
        self.broker = broker
        self.app = SimpleNamespace(
            store=self.store, pc_operation=broker,
            settings={"pc_operation_enabled": True},
            assistant_notice=lambda text: None, daily=object(),
            router=_Router({"action": "none"}))

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def bundle(self, query, scopes=()):
        return SimpleNamespace(query=query, scopes=set(scopes), issues=[],
                               public_research_status=None, rows=[],
                               provenance={})

    def run_respond(self, query, plan, scopes=()):
        self.app.router = _Router(plan)
        return asyncio.run(dialogue_pc.respond(
            self.app, self.bundle(query, scopes), "turn1", _Trace()))

    def test_gate_is_broad_but_ordinary_chat_skips_planner(self):
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "電卓を開いてほしい"))
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "ダウンロードフォルダの中身を見せて"))
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "これメモに書いておいて"))
        self.assertFalse(dialogue_pc.looks_like_pc_request(
            "今日はいい天気だね"))
        self.assertFalse(dialogue_pc.looks_like_pc_request(
            "くら寿司の営業時間を教えて"))
        result = self.run_respond("今日はいい天気だね",
                                  {"action": "pc_operate", "pc_request": {
                                      "capability": "pc.launch_app",
                                      "app": "calculator"}})
        self.assertIsNone(result)
        self.assertEqual(self.app.router.requests, [])
        self.assertEqual(self.launched, [])

    def test_dialogue_launches_app_and_reads_back(self):
        result = self.run_respond(
            "電卓を開いてほしい",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.launch_app", "app": "calculator"}})
        self.assertIsNotNone(result)
        text, route = result
        self.assertEqual(route, "dialogue_pc_operation")
        self.assertEqual(self.launched, [("calc.exe",)])
        self.assertIn("起動", text)
        self.assertIn("calc.exe", text)

    def test_dialogue_writes_memo_and_verifies_file(self):
        result = self.run_respond(
            "これメモに書いておいて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.create_file", "name": "memo.txt",
                "content": "恵比寿で焼肉"}})
        text, _route = result
        written = self.root / "out" / "memo.txt"
        self.assertEqual(written.read_text(encoding="utf-8"), "恵比寿で焼肉")
        self.assertIn("確認しました", text)

    def test_dialogue_clipboard_write_read_back_and_list_dir(self):
        result = self.run_respond(
            "これクリップボードに入れて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.clipboard_write", "text": "桜台から恵比寿"}})
        self.assertEqual(self.clipboard["text"], "桜台から恵比寿")
        self.assertIn("読み戻して確認", result[0])
        (self.root / "out").mkdir(exist_ok=True)
        (self.root / "out" / "a.txt").write_text("x", encoding="utf-8")
        result = self.run_respond(
            "出力フォルダの中身を見せて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.list_dir",
                "path": str(self.root / "out")}})
        self.assertIn("a.txt", result[0])

    def test_planner_none_and_credential_refusal(self):
        result = self.run_respond("ファイルの話なんだけど",
                                  {"action": "none"})
        self.assertIsNone(result)
        (self.root / ".ssh").mkdir()
        (self.root / ".ssh" / "id_rsa").write_text("x", encoding="utf-8")
        result = self.run_respond(
            "このファイルを開いてほしい",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.read_file",
                "path": str(self.root / ".ssh" / "id_rsa")}})
        self.assertIn("止めました", result[0])

    def test_exploration_candidates_are_concrete_and_choosable(self):
        out = self.root / "out"
        out.mkdir(exist_ok=True)
        (out / "note.txt").write_text("hello", encoding="utf-8")
        candidates = self.broker.exploration_candidates()
        self.assertTrue(candidates)
        kinds = {c["kind"] for c in candidates}
        self.assertIn("app", kinds)
        self.assertIn("place", kinds)
        self.assertIn("file", kinds)
        for candidate in candidates:
            self.assertIn(candidate["pc_request"]["capability"],
                          self.broker.available_capabilities())
        file_candidate = next(c for c in candidates
                              if c["kind"] == "file")
        receipt = self.broker.execute(
            file_candidate["pc_request"]["capability"],
            session._pc_typed_request(
                file_candidate["pc_request"]["capability"],
                file_candidate["pc_request"]))
        self.assertEqual(receipt.status, "done")
        self.assertIn("hello", receipt.content)

    def use_catalog(self, entries):
        broker = pc_operation.Broker(
            dedicated_profile_dir=str(self.root / "profile"),
            output_dir=str(self.root / "out"),
            allowed_roots=(str(self.root),),
            launcher=lambda argv: self.launched.append(tuple(argv)),
            clipboard_writer=lambda text: self.clipboard.update(text=text),
            clipboard_reader=lambda: self.clipboard["text"],
            app_catalog_provider=lambda: entries)
        self.broker = broker
        self.app.pc_operation = broker
        return broker

    def test_all_installed_apps_listed_paged_and_launchable(self):
        entries = [{"name": f"App {i:03d}", "app": f"app{i}.exe"}
                   for i in range(300)]
        entries.append({"name": "Steam", "app": r"D:\Steam\Steam.exe"})
        entries.append({"name": "Google Chrome",
                        "app": r"C:\Program Files\Chrome\chrome.exe"})
        entries.append({"name": "電卓アプリ",
                        "app": r"shell:AppsFolder\Microsoft.Calculator!App"})
        entries.append({"name": "777タウン.net起動",
                        "app": r"D:\777town\777boot.lnk"})
        broker = self.use_catalog(entries)
        # Every app is reachable by paging list_apps to the end.
        names, offset = [], 0
        while True:
            receipt = broker.execute(
                "pc.list_apps",
                session._pc_typed_request("pc.list_apps",
                                          {"offset": offset}))
            self.assertEqual(receipt.status, "done")
            names += receipt.content.splitlines()
            if "next_offset=" not in receipt.detail:
                break
            offset = int(receipt.detail.split("next_offset=")[1])
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 304)
        for expected in ("Steam", "Google Chrome", "App 299",
                         "calculator", "notepad"):
            self.assertIn(expected, names)
        # Query narrows the list.
        receipt = broker.list_apps(
            pc_operation.ListAppsRequest(query="steam"))
        self.assertEqual(receipt.content, "Steam")
        # Launch by exact name (any case), unique partial, Store
        # AppID, and shortcut all resolve; detail reads back target.
        for app, argv in (
                ("steam", (r"D:\Steam\Steam.exe",)),
                ("Chrome", (r"C:\Program Files\Chrome\chrome.exe",)),
                ("電卓アプリ",
                 ("explorer.exe",
                  r"shell:AppsFolder\Microsoft.Calculator!App")),
                ("777タウン.net起動",
                 ("explorer.exe", r"D:\777town\777boot.lnk"))):
            receipt = broker.launch_app(
                pc_operation.LaunchAppRequest(app))
            self.assertEqual(receipt.status, "presented", app)
            self.assertEqual(self.launched[-1], argv)
            self.assertIn(argv[-1], receipt.detail)

    def test_ambiguous_app_name_reads_back_matches(self):
        broker = self.use_catalog([
            {"name": "Zqx Editor", "app": "editor.exe"},
            {"name": "Zqx Runner", "app": "runner.exe"}])
        receipt = broker.launch_app(
            pc_operation.LaunchAppRequest("code-xyz-not-a-command"))
        self.assertEqual(receipt.status, "presented")
        receipt = broker.launch_app(
            pc_operation.LaunchAppRequest("Zqx"))
        self.assertEqual(receipt.reason, "app_ambiguous")
        self.assertIn("Zqx Editor", receipt.detail)
        self.assertIn("Zqx Runner", receipt.detail)

    def test_exploration_rotation_covers_whole_catalog(self):
        entries = [{"name": f"Game {i:02d}", "app": f"game{i}.exe"}
                   for i in range(40)]
        entries.append({"name": "Uninstall Game", "app": "unins.exe"})
        broker = self.use_catalog(entries)
        (self.root / "out").mkdir(exist_ok=True)
        (self.root / "out" / "note.txt").write_text("x",
                                                    encoding="utf-8")
        seen, kinds = set(), set()
        for _ in range(12):
            candidates = broker.exploration_candidates()
            kinds |= {c["kind"] for c in candidates}
            seen |= {c["pc_request"]["app"] for c in candidates
                     if c["kind"] == "app"}
        for i in range(40):
            self.assertIn(f"Game {i:02d}", seen)
        self.assertNotIn("Uninstall Game", seen)
        self.assertIn("place", kinds)
        self.assertIn("file", kinds)
        # The full list still shows the uninstaller.
        receipt = broker.list_apps(
            pc_operation.ListAppsRequest(query="uninstall"))
        self.assertIn("Uninstall Game", receipt.content)

    def test_shortcut_scan_builds_catalog(self):
        start = self.root / "StartMenu"
        (start / "Games").mkdir(parents=True)
        (start / "Steam.lnk").write_bytes(b"x")
        (start / "Games" / "VALORANT.lnk").write_bytes(b"x")
        (start / "Steam.url").write_text("[InternetShortcut]",
                                         encoding="utf-8")
        found = pc_operation.discover_installed_apps([str(start)])
        names = {entry["name"] for entry in found}
        self.assertEqual(names, {"Steam", "VALORANT"})
        broker = pc_operation.Broker(
            dedicated_profile_dir=str(self.root / "profile"),
            output_dir=str(self.root / "out"),
            launcher=lambda argv: self.launched.append(tuple(argv)),
            app_search_roots=[str(start)])
        receipt = broker.launch_app(
            pc_operation.LaunchAppRequest("VALORANT"))
        self.assertEqual(receipt.status, "presented")
        self.assertEqual(self.launched[-1][0], "explorer.exe")
        self.assertTrue(self.launched[-1][1].endswith("VALORANT.lnk"))

    def test_dialogue_launches_named_installed_app(self):
        self.use_catalog([
            {"name": "Steam", "app": r"D:\Steam\Steam.exe"},
            {"name": "Apex Legends", "app": r"D:\Apex\Apex.exe"}])
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "Steamを開いて"))
        result = self.run_respond(
            "Steamを開いて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.launch_app", "app": "Steam"}})
        self.assertIsNotNone(result)
        self.assertEqual(self.launched, [(r"D:\Steam\Steam.exe",)])
        self.assertIn("Steam", result[0])
        packet = self.app.router.requests[0].messages[1]["content"]
        self.assertIn('"apps_total": 4', packet)
        self.assertIn('"Steam"', packet)
        # Listing apps from dialogue reads the names back.
        result = self.run_respond(
            "起動できるアプリの一覧を見せて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.list_apps"}})
        self.assertIn("Steam", result[0])
        self.assertIn("Apex Legends", result[0])

    def test_ban_risk_apps_not_suggested_or_launched_alone(self):
        broker = self.use_catalog([
            {"name": "Steam", "app": r"D:\Steam\Steam.exe"},
            {"name": "VALORANT",
             "app": r"C:\Riot Games\VALORANT\VALORANT.exe"},
            {"name": "Apex Legends",
             "app": r"D:\EA Games\Apex\r5apex.exe"},
            {"name": "777タウン.net起動",
             "app": r"D:\777town\777boot.lnk"},
            {"name": "星空オンラインMMORPG", "app": "hoshizora.exe"},
            {"name": "Renamed Shortcut",
             "app": r"D:\SteamLibrary\steamapps\common\x\x.exe"},
            {"name": "Google Chrome",
             "app": r"C:\Program Files\Chrome\chrome.exe"},
            {"name": "Offline Puzzle", "app": "puzzle.exe"}])
        ban = {"Steam", "VALORANT", "Apex Legends", "777タウン.net起動",
               "星空オンラインMMORPG", "Renamed Shortcut"}
        # Alone: rotation never suggests a ban-risk app, but safe
        # apps (including an offline game) still come round.
        seen = set()
        for _ in range(12):
            seen |= {c["pc_request"]["app"]
                     for c in broker.exploration_candidates()
                     if c["kind"] == "app"}
        self.assertFalse(seen & ban)
        self.assertIn("Google Chrome", seen)
        self.assertIn("Offline Puzzle", seen)
        # Alone: even naming one directly (found via pc.list_apps)
        # is refused, by name, by partial name, and by path.
        for app in ("Steam", "Apex", r"D:\777town\777boot.exe"):
            receipt = broker.execute(
                "pc.launch_app",
                session._pc_typed_request(
                    "pc.launch_app", {"app": app}))
            self.assertEqual(
                receipt.reason,
                "ban_risk_autonomous_launch_refused", app)
        self.assertEqual(self.launched, [])
        # The autonomous list still shows everything, with the
        # warning that listing is not proof it is safe to open.
        receipt = broker.execute(
            "pc.list_apps",
            session._pc_typed_request("pc.list_apps", {}))
        self.assertIn("Steam", receipt.content)
        self.assertIn("banリスク", receipt.detail)
        # Owner asked in dialogue: the same apps open.
        result = self.run_respond(
            "VALORANTを開いて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.launch_app", "app": "VALORANT"}})
        self.assertIsNotNone(result)
        self.assertEqual(
            self.launched,
            [(r"C:\Riot Games\VALORANT\VALORANT.exe",)])
        # Dialogue candidates include the requested ban-risk app.
        candidates = broker.exploration_candidates(
            query="Steamを開いて", owner_requested=True)
        self.assertIn("Steam", {c["pc_request"].get("app")
                                 for c in candidates})
        # Unknown titles carry no host signal: the model itself is
        # told to judge and not open when unsure.
        guide = session_prompt.PC_OPERATION_GUIDE
        self.assertIn("banリスク", guide)
        self.assertIn("該当・不明なら開かず", guide)
        self.assertIn("banリスク",
                      session.pc_packet_info(
                          self.app,
                          broker.available_capabilities())["apps_how"])

    def test_session_packet_points_at_full_catalog(self):
        self.use_catalog([{"name": f"App {i}", "app": f"a{i}.exe"}
                          for i in range(50)])
        info = session.pc_packet_info(
            self.app, self.broker.available_capabilities())
        self.assertEqual(info["apps_total"], 52)
        self.assertNotIn("apps", info)
        self.assertIn("pc.list_apps", info["apps_how"])
        self.assertIn("pc.list_apps",
                      session_prompt.PC_OPERATION_GUIDE)

    def test_candidates_visible_at_select_and_pc_complete(self):
        packet = {"pc_operation": {"capabilities": []},
                  "pc_exploration_candidates": [{"kind": "app"}]}
        staged = session_prompt.stage_packet(packet, "complete",
                                             "pc_operate")
        self.assertIn("pc_exploration_candidates", staged)
        staged = session_prompt.stage_packet(packet, "complete", "wait")
        self.assertNotIn("pc_exploration_candidates", staged)
        self.assertIn("pc_exploration_candidates",
                      session_prompt.PC_OPERATION_GUIDE)
        self.assertIn("選ばなくてもよい",
                      session_prompt.PC_OPERATION_GUIDE)
        self.assertIn("pc_exploration_candidates",
                      session._DROPPABLE_PACKET_FIELDS)


if __name__ == "__main__":
    unittest.main()
