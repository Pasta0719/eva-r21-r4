import asyncio
import ipaddress
import os
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.distributed import Peer, Replica
from eva.kernel import CognitiveEvent
from eva.resources import Budget


def test_spontaneous_dialogue_follows_real_learning_event(tmp_path):
    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", _legacy_regression=True)
        notices = []
        eva.assistant_notice = notices.append
        try:
            from eva.evolution import initial_tasks
            await eva.evolution.improve(next(initial_tasks()))
            learned = eva.store.rows("events", event_type="learning_result")[0][1]
            eva.workspace.process(learned)
            candidate, features = eva.workspace.choose({"dialogue"})
            await eva._run_activity(candidate, features)
            _, message = eva.store.rows("episodes", kind="assistant")[0]
            assert message["spontaneous"]
            assert learned["content"]["text"] in message["text"]
            assert notices == [message["text"]]
            assert eva.store.rows("events", event_type="dialogue", source="workspace")
        finally:
            await eva.close()
    asyncio.run(run())


def test_sensor_permission_survives_restart_and_prevents_capture(tmp_path, monkeypatch):
    async def run():
        path = tmp_path / "eva.db"
        eva = EVA(path, tmp_path / "scratch", _legacy_regression=True)
        try:
            def must_not_run(*args):
                pytest.fail("a disabled camera must never be opened")
            monkeypatch.setattr(eva.perception, "_camera", must_not_run)
            for kind in ("camera", "screen", "microphone", "files"):
                with pytest.raises(PermissionError):
                    await eva.perception.capture(kind)
            eva.perception.configure("camera", True, device=3)
            eva.perception.configure("camera", False)
            with pytest.raises(PermissionError):
                await eva.perception.capture("camera")
        finally:
            await eva.close()
        restarted = EVA(path, tmp_path / "scratch", _legacy_regression=True)
        try:
            assert not restarted.perception.allowed("camera")
            assert restarted.store.get("permissions", "camera")["device"] == 3
        finally:
            await restarted.close()
    asyncio.run(run())


def test_selected_pdf_import_uses_real_extractor(tmp_path):
    import pymupdf

    path = tmp_path / "notes.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 65), "Photosynthesis in low light")
        doc.save(path)

    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", _legacy_regression=True)
        try:
            key = await eva.perception.import_file(path)
            event = eva.store.get("events", key)
            assert "Photosynthesis" in event["content"]["text"]
            assert event["provenance"]["filename"] == "notes.pdf"
            assert eva.workspace.process(event)
            assert eva.store.rows("interests")
        finally:
            await eva.close()
    asyncio.run(run())


def test_video_preserves_sample_order_and_timestamps(tmp_path):
    import cv2
    import numpy as np
    from eva.perception import Perception

    path = tmp_path / "sequence.avi"
    output = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (64, 48))
    assert output.isOpened()
    try:
        for value in range(0, 200, 10):
            output.write(np.full((48, 64, 3), value, dtype="uint8"))
    finally:
        output.release()
    frames = Perception._video(path)
    timestamps = [float(stamp.split()[0]) for stamp, _ in frames]
    assert timestamps == sorted(timestamps)
    assert len(timestamps) == len(set(timestamps)) == 6
    assert timestamps[0] == 0 and timestamps[-1] > 2


def test_continuous_activity_without_human_input(tmp_path, monkeypatch):
    """Verify the original autonomous-generation condition independently of host load."""
    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch",
                  transports={key: httpx.MockTransport(lambda _: httpx.Response(503))
                              for key in ("local-ollama", "local-llama")}, _legacy_regression=True)
        host_sample=eva.resources.sample
        def available_cpu():
            return {**host_sample(),"cpu":15.,"gpus":[]}
        # Control only the resource input signal; the scheduler, sandbox and adoption are real.
        def sample():
            eva.resources.telemetry=available_cpu()
            return eva.resources.telemetry
        monkeypatch.setattr(eva.resources,"sample",sample)
        try:
            from eva.evolution import initial_tasks
            for task in list(initial_tasks())[:2]:
                eva.evolution.register_task(task)
            settings = vars(Budget(think_interval=.15))
            eva.resources.configure("CUSTOM", settings)
            await eva.start()
            for _ in range(100):
                if eva.store.genome()["generation"] >= 3:
                    break
                await asyncio.sleep(.1)
            assert eva.store.genome()["generation"] >= 3
            assert eva.store.rows("history")
            assert not eva.store.rows("episodes", kind="dialogue")
        finally:
            await eva.close()
    asyncio.run(run())


def test_resource_guard_defers_then_recovers_real_experiment(tmp_path, monkeypatch):
    async def run():
        eva=EVA(tmp_path/"eva.db",tmp_path/"scratch",
                transports={key:httpx.MockTransport(lambda _:httpx.Response(503))
                            for key in ("local-ollama","local-llama")}, _legacy_regression=True)
        host_sample=eva.resources.sample
        signal={"cpu":99.}
        def sample():
            eva.resources.telemetry={**host_sample(),"cpu":signal["cpu"],"gpus":[]}
            return eva.resources.telemetry
        monkeypatch.setattr(eva.resources,"sample",sample)
        try:
            from eva.evolution import initial_tasks
            eva.evolution.register_task(next(initial_tasks()))
            eva.resources.configure("CUSTOM",vars(Budget(think_interval=.15)))
            eva.resources.sample()
            await eva.start()
            async with asyncio.timeout(2):
                while eva.tick_count < 2:
                    await asyncio.sleep(.025)
            assert eva.resources.pressure()>=.98
            assert eva.store.genome()["generation"]==1
            assert not eva.store.rows("experiments")
            signal["cpu"]=15.
            eva.resources.sample()
            eva.activity_sleep.set()
            for _ in range(100):
                if eva.store.genome()["generation"] >= 2:
                    break
                await asyncio.sleep(.1)
            assert eva.store.genome()["generation"]>=2
            assert eva.store.rows("experiments")
        finally:
            await eva.close()
    asyncio.run(run())


def test_research_results_enter_cognition_and_keep_provenance(tmp_path):
    def public_fixtures(req):
        if req.url.path == "/w/api.php":
            return httpx.Response(200, json={"query": {"pages": [{
                "title": "光合成", "pageid": 33, "fullurl": "https://ja.wikipedia.org/wiki/光合成",
                "extract": "光合成では光エネルギーを利用して有機化合物が合成される。光の波長によって効率が異なる。",
            }]}})
        return httpx.Response(200, json={"message": {"items": [{
            "DOI": "10.1000/test", "title": ["Photosynthesis and Environment"], "publisher": "Example",
            "abstract": "<jats:p>Plants vary in photosynthesis by environment and light intensity.</jats:p>",
        }]}})

    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", research_transport=httpx.MockTransport(public_fixtures), _legacy_regression=True)
        try:
            with pytest.raises(PermissionError):
                await eva.research.investigate("光合成", manual=True)
            eva.store.put("permissions", "web", {"enabled": True})
            result = await eva.research.investigate("光合成", manual=True)
            assert result["gain"] > 0 and len(result["sources"]) == 2
            for key in result["claims"]:
                claim = eva.store.get("knowledge_claims", key)
                assert claim["provenance"]["url"].startswith("https://")
                assert claim["evidence"]
            _, event = eva.store.rows("events", event_type="research_result")[0]
            candidates = eva.workspace.process(event)
            assert {"Planning", "Criticism"} <= {c.origin_module for c in candidates}
            assert eva.store.rows("goals")
        finally:
            await eva.close()
    asyncio.run(run())


def make_tls(path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "EVA loopback test")])
    clock = datetime.now(UTC)
    certificate = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
                   .public_key(private.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(clock - timedelta(minutes=3)).not_valid_after(clock + timedelta(days=1))
                   .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                   .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                                  critical=False).sign(private, hashes.SHA256()))
    cert, key = path / "tls-cert.pem", path / "tls-key.pem"
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    return cert, key


def test_real_tls_between_authoritative_store_and_replica(tmp_path):
    async def run():
        import websockets
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", _legacy_regression=True)
        replica = Replica(tmp_path / "replica.db")
        try:
            cert, key = make_tls(tmp_path)
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            device, token = eva.hub.register("loopback replica", ["observe", "experiment"])
            url = f"wss://127.0.0.1:{port}/eva/sync"
            await eva.hub.start("127.0.0.1", port, cert, key)
            with pytest.raises(websockets.InvalidStatus):
                await Peer(replica, url, device, "invalid", str(cert)).run(once=True)
            peer = Peer(replica, url, device, token, str(cert))
            first = await peer.observe("光学素子の角度を測定", "obs-demo")
            assert await peer.observe("同一イベントID", "obs-demo") == first
            snap = await peer.run(once=True)
            assert snap["identity"]["id"] == eva.store.identity()["id"]
            assert [row["text"] for _, row in snap["episodes"]] == ["光学素子の角度を測定"]
            count = replica.apply(eva.hub.command(device, eva.hub.auth(device, token), {"op": "sync", "since": 0}))
            assert count == 0
            await eva.hub.close()
            await eva.hub.start("127.0.0.1", port, cert, key)
            eva.workspace.observe("再接続で同期するデータ")
            after = await peer.run(once=True)
            assert after["cursor"] > snap["cursor"]
            assert len(after["episodes"]) == 2
        finally:
            replica.close()
            await eva.close()
    asyncio.run(run())


def test_authenticated_peer_can_take_a_bounded_experiment(tmp_path):
    async def run():
        from eva.distributed import serve_job
        from eva.dsl import node
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", _legacy_regression=True)
        try:
            device, token = eva.hub.register("capacity", ["experiment"])
            authorized = eva.hub.auth(device, token)
            with pytest.raises(PermissionError):
                eva.hub.command(device, authorized, {"op": "observation", "event_id": "x", "text": "test"})
            program = {"input_type": "num", "output_type": "num", "ast": node("abs", "num", node("input", "num"))}
            key = eva.hub.offer("experiment", {"programs": [program], "inputs": [-8, 9], "skills": {}})
            job = eva.hub.command(device, authorized, {"op": "job"})
            assert job["job"] == key
            tested = await serve_job(job["role"], job["payload"], eva.router, tmp_path / "scratch")
            assert tested[0]["outputs"] == [8, 9]
            assert eva.hub.command(device, authorized, {"op": "job_result", "id": key, "result": tested})["ack"] == key
            assert eva.store.get("operational", key)["status"] == "complete"
            eva.hub.revoke(device)
            assert eva.hub.auth(device, token) is None
        finally:
            await eva.close()
    asyncio.run(run())


def test_japanese_gui_and_background_share_real_state(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from eva.gui import Window

    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    window = Window(tmp_path / "eva.db", tmp_path / "scratch")
    failure = []
    evidence = {}

    def verify(data):
        try:
            assert window.stack.count() == 11
            assert data["genome"]["generation"] >= 1
            for i in range(window.stack.count()):
                window.navigation.setCurrentRow(i)
                assert window.heading.text()
            window.bridge.call("test-observe", lambda app: app.workspace.observe("GUI統合テストの観測"))
        except AssertionError as exc:
            failure.append(exc)
            window._quit()

    def on_result(name, value):
        if name == "test-observe":
            evidence["event"] = value
            window.bridge.call("test-state", lambda app: app.tick(wait=True))
        if name == "test-state":
            window.bridge.call("test-focus", lambda app: app.store.get("events", evidence["event"]))
        if name == "test-focus":
            evidence["status"] = value["status"]
            window._quit()

    window.bridge.ready.connect(verify)
    window.bridge.result.connect(on_result)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(window._quit)
    timeout.start(18000)
    window.show()
    qt.exec()
    timeout.stop()
    window.bridge.thread.join(8)
    assert not window.bridge.thread.is_alive()
    assert not failure, failure
    assert evidence.get("status") == "processed"
