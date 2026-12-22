"""Run the normal cognition controller inside the launcher's disposable profile."""
import asyncio
import base64
import json
from pathlib import Path
import sys
from threading import Lock
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "EVA"), sys.argv[1]]

import httpx
from eva.app import EVA
from eva.kernel import digest
from eva.preview_model_transport import BACKEND, BASE, MODEL, _FixedLAMQ
from observe import acquisitions, inventory, uses
from protocol import MAX_REQUEST, MAX_RESPONSE, MAX_TOKENS, TIMEOUT, read


def send(value):
    print(json.dumps(value, ensure_ascii=True, separators=(",", ":")), flush=True)


class Relay(httpx.AsyncBaseTransport):
    def __init__(self):
        self.lock = Lock()

    def exchange(self, request, body):
        with self.lock:
            send({"type": "request", "method": request.method, "path": request.url.path,
                  "body": base64.b64encode(body).decode("ascii")})
            frame = sys.stdin.buffer.readline(2 * MAX_RESPONSE)
            if not frame or not frame.endswith(b"\n"):
                raise httpx.ReadError("growth relay disconnected", request=request)
            value = json.loads(frame)
            if value.get("error"):
                raise httpx.ReadError("growth relay request failed", request=request)
            headers = {"content-type": value.get("content_type", "application/json")}
            return httpx.Response(value["status"], headers=headers, content=base64.b64decode(value["body"], validate=True))

    async def handle_async_request(self, request):
        body = await request.aread()
        if len(body) > MAX_REQUEST:
            raise httpx.RequestError("growth relay input limit", request=request)
        return await asyncio.to_thread(self.exchange, request, body)


async def run(control, profile, inputs):
    settings = read(control / "launch.json")
    database = profile / "eva.sqlite"
    if database.exists() == settings["initialize"]:
        raise ValueError("initial_profile_mismatch")
    app = EVA(database, profile / "experiments", autonomous_research=True,
              transports={BACKEND: _FixedLAMQ(Relay(), token_utilities=True)})
    started = time.monotonic()
    try:
        if settings["initialize"]:
            for key, config in app.store.rows("intelligence_backends"):
                app.registry.configure(config["kind"], config["url"], key=key, enabled=False)
            app.registry.configure("compatible", BASE, key=BACKEND, schema_format="prompt",
                                   reasoning_effort="low", generation_timeout=TIMEOUT, generation_tokens=MAX_TOKENS)
            app.store.put("operational", "inference", {"auto": False, "routes": {"think": digest([BACKEND, MODEL])}})
            app.configure(initiative=False, semantic_memory=False)
            for path in sorted(inputs.iterdir()):
                await app.perception.import_file(path)
            imported = app.store.rows("observed_documents", 100)
            if len(imported) != len(list(inputs.iterdir())) or any(record["status"] != "read" for _, record in imported):
                raise ValueError("observation_ingress_failed")
        backends = {key for key, record in app.store.rows("intelligence_backends") if record["enabled"]}
        if backends != {BACKEND} or app.store.get("permissions", "web", {}).get("enabled"):
            raise PermissionError("growth_profile_authority_changed")
        initial = inventory(app.store)
        send({"type": "boot", "token": settings["token"], "inventory": initial,
              "phase": settings["phase"], "pid": __import__("os").getpid()})

        def target_observed():
            if settings["phase"] == "C":
                if settings.get("observe_full_window") is True:
                    return False
                return any(
                    entry["isolated_outcome_receipt"] not in settings["previous_uses"]
                    for _, entry in uses(app.store, settings["skill_b"])
                )
            return any(acquisitions(app.store, settings["previous_skills"]))

        # This fence stops admission of another unit of work after the normal
        # scheduler has already committed the sought observation.
        app._protected_cold_stop_ready = target_observed
        await app.start()
        while True:
            if (control / "stop").is_file():
                reason = ("phase_deadline" if read(control / "stop")["reason"] == "phase_deadline"
                          else "operator_stop")
                break
            if target_observed() and not app.workers:
                reason = "milestone"
                break
            if time.monotonic() - started > settings["seconds"]:
                reason = "phase_deadline"
                break
            await asyncio.sleep(.15)
    finally:
        await app.close()
    send({"type": "closed", "reason": reason, "token": settings["token"]})


if __name__ == "__main__":
    asyncio.run(run(*(Path(arg) for arg in sys.argv[2:])))
