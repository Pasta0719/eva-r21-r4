"""Prestart application-level cold preview model restriction, not OS egress isolation."""
from eva.kernel import digest
from eva.preview_model_transport import BACKEND, BASE, MODEL, _FixedLAMQ

GENERATION_CEILING = 6144
REASONING_EFFORT = "low"


def restrict_model_before_start(app):
    """Only called on the verified disposable cold clone, before discovery."""
    rows = app.store.rows("intelligence_backends", 31)
    if len(rows) >= 30:
        raise PermissionError("preview_backend_inventory_out_of_bounds")
    with app.store.transaction():
        for key, row in rows:
            app.store.put("intelligence_backends", key, {**row, "enabled": False, "allow_remote": False})
        app.configure(allow_remote_chat=False, delegate_inference=False, delegate_experiments=False,
                      semantic_memory=False)
        app.store.put("permissions", "web", {"enabled":False})
        # 0 seconds means inherit the request deadline (240s for cognition;
        # a bounded first-choice phase may have less time).
        app.registry.configure("compatible", BASE, key=BACKEND, allow_remote=False,
                               reasoning_effort=REASONING_EFFORT,
                               generation_tokens=GENERATION_CEILING, generation_timeout=0)
        selected = digest([BACKEND, MODEL])
        app.store.put("operational", "inference", {"auto":False, "fallback":None,
            "backend_priority":"compatible", "routes":dict.fromkeys(("chat","think","extract","research"), selected)})
        app.registry.transports = {BACKEND: _FixedLAMQ()}
