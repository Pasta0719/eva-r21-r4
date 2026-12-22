from types import SimpleNamespace
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from eva import observation_feed as feed
from eva.gui.observation import ObservationWindow, sample
from eva.memory import Knowledge, Store


class Bridge:
    def __init__(self):
        self.calls = []

    def call(self, *args):
        self.calls.append(args)
        return True


@pytest.fixture
def qt():
    qt = QApplication.instance() or QApplication([])
    yield qt
    qt.processEvents()


def test_live_feed_bounded_and_private(tmp_path):
    store = Store(tmp_path/'runtime.db')
    assert not feed.watching(store)
    feed.publish(store, 'inference_started', request_id='missing')
    observer = feed.attach(store.path)
    try:
        assert feed.watching(store)
        for i in range(600):
            feed.publish(store, 'inference_started', request_id=str(i), api_key='secret', prompt='private')
        events, cursor, missing = observer.read()
        assert len(events) == 512 and cursor == 600 and missing == 88
        assert events[0][3] == {'request_id': '88'}
        assert observer.read(cursor)[0] == ()
        feed.publish(store, 'reasoning_delta', request_id='real', text='モデルが公開した情報')
        assert observer.read(cursor)[0] == ()
        feed.publish(store, 'inference_queued', request_id='real')
        feed.publish(store, 'reasoning_delta', request_id='real', text='モデルが公開した情報')
        assert observer.read(cursor + 1)[0][0][3]['text'] == 'モデルが公開した情報'
        feed.retire(store, 'real')
        feed.publish(store, 'reasoning_delta', request_id='real', text='終了後の情報')
        feed.publish(store, 'reasoning_delta', request_id='missing')
        assert observer.read(cursor)[1] == 602
    finally:
        feed.detach(store.path, observer)
        store.close()
    feed.publish(store, 'inference_finished', request_id='after_close')
    assert observer.read()[1] == 602 and not feed.watching(store)


def test_existing_cognitive_state_live_and_replay(qt, tmp_path):
    profile = tmp_path/'eva.db'
    store = Store(profile)
    bridge = Bridge()
    viewer = ObservationWindow(bridge, profile)
    try:
        knowledge = Knowledge(store)
        concept = knowledge.concept('架空資料の測定値')
        adjacent = knowledge.concept('関連する比較実験')
        knowledge.connect(concept, adjacent, 'compare', provenance={'source': 'exp-42'})
        memory = store.episode('observation', '実際の参照記憶')
        store.put('operational', 'workspace', {'attention': [concept, adjacent], 'recalled_ids': [memory],
                                             'recent_event': 'event'})
        store.put('events', 'event', {'id': 'event', 'event_type': 'document_observation',
                                      'related_concept_ids': [concept], 'source': 'sensor:fixture'})
        viewer.show()
        qt.processEvents()
        assert viewer.isWindow() and bridge.calls == [('observation_frame', sample)]
        viewer.accept(sample(SimpleNamespace(store=store)))
        assert len(viewer.frames) == 1 and len(viewer.network.lookup) == 2
        item = next(i for i in viewer.network.scene_data.items() if i.data(0) == concept)
        item.setSelected(True)
        assert '実際の参照記憶' in viewer.node_info.toPlainText()
        assert 'exp-42' in viewer.node_info.toPlainText()
        assert 'sensor:fixture' in viewer.node_info.toPlainText()
        feed.publish(store, 'inference_queued', request_id='call', model='qwen', queue_ms=15)
        feed.publish(store, 'reasoning_delta', request_id='call', text='公開ストリーム')
        feed.publish(store, 'inference_finished', request_id='call', finish_reason='stop', completion_tokens=99)
        viewer._pump()
        assert '公開ストリーム' in viewer.reasoning.toPlainText()
        assert '"completion_tokens": 99' in viewer.runtime.toPlainText()
        state = store.get('operational', 'workspace')
        store.put('operational', 'workspace', {**state, 'attention': []})
        viewer.accept(sample(SimpleNamespace(store=store)))
        viewer.live.setChecked(False)
        viewer.slider.setValue(0)
        assert "再生" in viewer.status.text()
        assert len(viewer.network.lookup) == 2
        assert viewer.reasoning.toPlainText() == ''
        viewer.slider.setValue(len(viewer.frames)-1)
        assert viewer.network.lookup == {}
        assert '公開ストリーム' in viewer.reasoning.toPlainText()
        assert viewer.feed is not None
        viewer.live.setChecked(True)
        feed.publish(store, 'inference_queued', request_id='new-call', model='qwen')
        viewer._pump()
        assert viewer.reasoning.toPlainText() == ''
        viewer.close()
        assert not feed.watching(store)
        assert not viewer.reasoning_text and '公開ストリーム' not in viewer.reasoning.toPlainText()
    finally:
        viewer.close()
        store.close()


def test_sidebar_real_qt_bridge_no_observer_inference(qt, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QPushButton
    from eva.app import EVA
    from eva.gui import Window
    from eva.intelligence.router import Router

    before = []
    state = {'samples': 0}
    async def forbidden(*args, **kwargs):
        before.append('inference')
        raise AssertionError('observation must not request inference')

    monkeypatch.setattr(Router, 'generate', forbidden)
    db = tmp_path/'eva.db'
    app = EVA(db, tmp_path/'scratch')
    app.configure(background_enabled=False)
    app.store.close()
    win = Window(db, tmp_path/'scratch')
    problems = []

    def ready(_):
        try:
            button = win.findChild(QPushButton, 'openCognitiveObserver')
            assert button is not None
            button.click()
            assert win.observer.isVisible() and win.observer.isWindow()
        except Exception as exc:
            problems.append(exc)
            win._quit()

    def sampled(name, value):
        if name != "observation_frame":
            return
        state['samples'] += 1
        if state['samples'] == 2:
            try:
                assert win.observer.frames
                win.observer.close()
                assert not feed.watching(SimpleNamespace(path=db))
                assert win.isVisible()
            except Exception as exc:
                problems.append(exc)
            win._quit()

    win.bridge.ready.connect(ready)
    win.bridge.result.connect(sampled)
    qt.setQuitOnLastWindowClosed(False)
    win.show()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(win._quit)
    timer.start(9000)
    qt.exec()
    timer.stop()
    win.bridge.thread.join(8)
    assert not win.bridge.thread.is_alive()
    assert not problems and state['samples'] == 2
    assert not before


def test_late_open_distinguishes_active_inference_and_paused_autonomy(qt, tmp_path):
    from asyncio import Future, PriorityQueue
    from eva.gui.observation import runtime_state

    db = tmp_path/'runtime.db'
    store = Store(db)
    queue = PriorityQueue()
    from asyncio import new_event_loop
    loop = new_event_loop()
    try:
        cancelled = loop.create_future()
        cancelled.cancel()
        pending = loop.create_future()
        queue.put_nowait((5, 0, SimpleNamespace(request_id="cancelled", task_type="think"), cancelled, None))
        queue.put_nowait((9, 1, SimpleNamespace(request_id="next", task_type="think"), pending, None))
        router = SimpleNamespace(
            queue=queue, running_requests={'active': SimpleNamespace(task_type='think')},
            observer_active={'active': {'model': 'qwen4-35b-a3b', 'stage': 'provider',
                                         'prompt': 'do not surface prompt'}},
        )
        app = SimpleNamespace(store=store, router=router, settings={'background_enabled': False})
        assert runtime_state(app)['queue_depth'] == 1
        viewer = ObservationWindow(Bridge(), db)
        viewer.show()
        try:
            viewer.accept(sample(app))
            assert "モデル推論中 1件" in viewer.run_status.text()
            assert "待機 1件" in viewer.run_status.text()
            assert 'qwen4-35b-a3b' in viewer.runtime.toPlainText()
            assert 'do not surface prompt' not in viewer.runtime.toPlainText()
            assert '自律活動： 一時停止' in viewer.context.toPlainText()
            assert viewer.reasoning.toPlainText() == ''
            feed.publish(store, 'inference_finished', request_id='active', status='success')
            viewer._pump()
            assert "モデル推論中" not in viewer.run_status.text()
            assert "推論要求は待機中" in viewer.run_status.text()
        finally:
            viewer.close()
    finally:
        pending.cancel()
        loop.close()
        store.close()


def test_review_pipeline_shows_exclusion_and_traceable_followup(qt, tmp_path):
    db = tmp_path/'review.db'
    store = Store(db)
    viewer = ObservationWindow(Bridge(), db)
    try:
        store.put("observed_documents", "doc-id", {"filename": "採取メモ.txt"})
        store.put("observation_reviews", "review-id",
                  {"document_id":"doc-id", "state":"suppressed", "reason":"no_new_evidence",
                   "sources":{"A":{"chunk_id":"first-chunk","line":4,"end_line":6}}})
        store.put("inquiry_threads", "thread-id",
            {"state":"awaiting_evidence", "review_id":"review-id", "question":"別資料でも観測された？",
             "refs":[{"document_id":"doc-id","chunk_id":"first-chunk","line":4,"end_line":6}],
             "selected_method":"local_crosscheck", "reason":"source_exhausted"})
        viewer.show()
        viewer.accept(sample(SimpleNamespace(store=store)))
        display = viewer.pipeline.toPlainText()
        for expected in ("採取メモ.txt", "除外", "新しい根拠がなく", "根拠不足・保留",
                         "別資料でも観測された？", "first-chunk", '"end_line": 6', "review-id"):
            assert expected in display
    finally:
        viewer.close()
        store.close()


def test_open_during_real_router_waiting_for_mocked_provider(qt, tmp_path):
    import asyncio
    import httpx
    from eva.app import EVA
    from eva.intelligence.backends import InferenceBackend, InferenceRequest

    async def scenario():
        db = tmp_path/"eva.db"
        app = EVA(db, tmp_path/"scratch")
        reached, finish = asyncio.Event(), asyncio.Event()
        sent = []
        viewer = ObservationWindow(Bridge(), db)

        async def api(request):
            sent.append(request)
            reached.set()
            await finish.wait()
            return httpx.Response(200, json={
                "choices":[{"finish_reason":"stop", "message":{"content":"模擬応答"}}],
            })

        backend = InferenceBackend("compatible", "http://127.0.0.1:8000/v1",
                                   transport=httpx.MockTransport(api))
        app.router.registry.backends["lamq"] = backend
        app.store.put("model_registry", "q35", {"model_id":"qwen4-35b-a3b", "display_name":"Qwen",
            "backend_id":"lamq","backend_kind":"compatible","local":True,"availability":True,
            "capabilities":{"chat": True, "stream": True}})
        app.store.put("operational", "inference", {"auto":False, "routes":{"think":"q35"}})
        request = InferenceRequest("think", [{"role":"user","content":"閉じた試験用資料"}], local_only=True)
        work = asyncio.create_task(app.router.generate(request))
        try:
            await asyncio.wait_for(reached.wait(), 3)
            assert not feed.watching(app.store)
            viewer.show()
            viewer.accept(sample(app))
            assert "モデル推論中 1件" in viewer.run_status.text()
            assert "qwen4-35b-a3b" in viewer.runtime.toPlainText()
            assert request.request_id in viewer.runtime.toPlainText()
            assert "閉じた試験用資料" not in viewer.runtime.toPlainText()
            assert len(sent) == 1
            finish.set()
            assert (await work)[0] == "模擬応答"
            viewer._pump()
            assert viewer.run_status.text() == "実行中の推論なし"
        finally:
            finish.set()
            viewer.close()
            await asyncio.gather(work, return_exceptions=True)
            await app.close()
            await backend.close()

    asyncio.run(scenario())
