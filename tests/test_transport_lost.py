from eva.intelligence.registry import Registry


class FakeStore:
    def __init__(self):
        self.rows_data = {
            ("intelligence_backends", "daily-router-glimmer"): {
                "enabled": True, "status": "online", "error": None},
            ("intelligence_backends", "local-llama"): {"enabled": False},
            ("intelligence_backends", "local-ollama"): {"enabled": False},
        }

    def get(self, table, key, default=None):
        return self.rows_data.get((table, key), default)

    def put(self, table, key, body):
        self.rows_data[(table, key)] = body

    def rows(self, table, limit, **filters):
        return []


def test_transport_lost_does_not_mark_offline_without_probe():
    store = FakeStore()
    registry = Registry(store)
    registry.transport_lost("daily-router-glimmer")
    config = store.get("intelligence_backends", "daily-router-glimmer")
    assert config["status"] == "online"
    assert config["error"] is None
    assert registry.refresh_requested.is_set()
