"""Desktop speech output via the user's installed, local AivisSpeech Engine."""
from __future__ import annotations

import atexit
import json
import math
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:10101"
PORT = 10101
MAX_WAV = 24 * 1024 * 1024
# A model can need over 45 s when loaded on demand. Keep connection/write deadlines short.
SYNTHESIS_TIMEOUT = httpx.Timeout(90.0, connect=5.0, write=5.0, pool=5.0)


def _read_voice_config(path):
    with path.open("rb") as f:
        raw = f.read(8193)
    if len(raw) > 8192:
        raise ValueError("旧EVAの音声設定が大きすぎます。")
    try:
        value = json.loads(raw)
    except (UnicodeError, ValueError):
        raise ValueError("旧EVAの音声設定を読み取れません。") from None
    if not isinstance(value, dict):
        raise ValueError("旧EVAの音声設定が不正です。")
    return value


def mascot_voice(home, environ=None):
    """Old mascot speaker settings, read-only.

    Start-Desktop-EVA.ps1 resolves the old voice.json (including a
    redirected Downloads folder) and passes it as EVA_AIVIS_VOICE_CONFIG.
    An explicitly named config that is missing or unreadable is an error,
    never a silent switch to a different speaker. Without the variable,
    the historical Downloads locations are searched as before.
    """
    environ = os.environ if environ is None else environ
    explicit = environ.get("EVA_AIVIS_VOICE_CONFIG")
    if explicit:
        try:
            return _read_voice_config(Path(explicit))
        except FileNotFoundError:
            raise ValueError("旧EVAの音声設定が見つかりません。") from None
    for version in ("EVA-Mascot-v3.2", "EVA-Mascot-v3.1"):
        path = Path(home) / "Downloads" / version / "voice.json"
        try:
            return _read_voice_config(path)
        except FileNotFoundError:
            continue
    return {}


def engine_path(environ):
    for var, extra in (("LOCALAPPDATA", ("Programs",)), ("ProgramFiles", ()), ("ProgramW6432", ())):
        if root := environ.get(var):
            base = Path(root)
            if base.is_absolute():
                path = base.joinpath(*extra, "AivisSpeech", "AivisSpeech-Engine", "run.exe")
                if path.is_file():
                    return path
    return None


def style(speakers, config):
    try:
        ids = [st["id"] for person in speakers for st in person["styles"] if type(st["id"]) is int]
    except (TypeError, KeyError):
        raise ValueError("AivisSpeechの話者一覧を読めません。") from None
    if not ids:
        raise ValueError("AivisSpeechに使える既存音声がありません。")
    selected = config.get("speaker")
    if selected is None:
        return ids[0]  # Same default as the original desktop mascot.
    if type(selected) is not int or selected not in ids:
        raise ValueError("旧EVAの話者がAivisSpeechの一覧にありません。")
    return selected


class PartialSpeechError(OSError):
    """Speech failed after some chunks already played.

    ``remaining_text`` is only the part that was not heard yet, so a
    fallback voice reads that instead of starting the whole text over.
    """

    def __init__(self, message, remaining_text):
        super().__init__(message)
        self.remaining_text = remaining_text


def split_speech_text(text, limit=180):
    """Sentence-sized chunks: nothing is silently cut at 1000 chars,
    and the first chunk can play while later ones are synthesised.

    Paragraph breaks survive chunking: a newline run is its own piece,
    so joining the chunks reproduces the paragraph structure instead
    of flattening the text into one block.
    """
    import re
    pieces = []
    for part in re.split(r"(\n+)", text):
        if not part:
            continue
        if part.startswith("\n"):
            pieces.append(part)
        else:
            pieces.extend(sentence.strip() for sentence in
                          re.findall(r"[^。！？!?\n]+[。！？!?]?", part)
                          if sentence.strip())
    if not any(piece.strip() for piece in pieces):
        return []
    chunks, current = [], ""
    for piece in pieces:
        while len(piece) > limit:
            if current:
                chunks.append(current); current = ""
            chunks.append(piece[:limit]); piece = piece[limit:]
        if len(current) + len(piece) > limit and current:
            chunks.append(current); current = piece
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks


class Voice:
    def __init__(self, transport=None):
        self.transport = transport
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.process = None

    def client(self):
        return httpx.Client(base_url=BASE, trust_env=False, follow_redirects=False, transport=self.transport)

    @staticmethod
    def _query(client, route, **kwargs):
        return client.request("POST" if kwargs else "GET", route, timeout=5 if not kwargs else 30,
                              **kwargs).raise_for_status().json()

    def speakers(self, client):
        manifest = self._query(client, "/engine_manifest")
        if not isinstance(manifest, dict) or "aivis" not in str(manifest.get("name", "")).casefold():
            raise ValueError("10101番のサービスはAivisSpeechではありません。")
        return self._query(client, "/speakers")

    def _start(self):
        with self.lock:
            if self.closed.is_set():
                return
            if self.process is not None and self.process.poll() is None:
                return
            # A listener we could not verify must not be replaced or stopped.
            with socket.socket() as sock:
                sock.settimeout(.3)
                if sock.connect_ex(("127.0.0.1", PORT)) == 0:
                    return
            path = engine_path(os.environ)
            if os.name != "nt" or path is None:
                raise OSError("インストール済みのAivisSpeech Engineが見つかりません。")
            appdata = os.environ.get("APPDATA")
            if not appdata or not any((Path(appdata) / "AivisSpeech-Engine" / "Models").glob("*.aivmx")):
                raise OSError("既存のAivisSpeech音声モデルを確認できません。")
            self.process = subprocess.Popen(
                [str(path), "--host", "127.0.0.1", "--port", str(PORT),
                 "--no-use_gpu", "--cpu_num_threads", "4"],
                cwd=path.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )

    def ready(self, client, stop):
        deadline = time.monotonic() + 75
        launched = False
        while not self.closed.is_set() and not stop.is_set():
            try:
                return self.speakers(client)
            except (httpx.ConnectError, httpx.TimeoutException):
                # A half-started engine can accept the connection and
                # then not answer; that used to escape as a raw
                # timeout instead of waiting out the startup bound.
                if not launched:
                    self._start()
                    launched = True
                if self.process is not None and self.process.poll() is not None:
                    raise OSError("AivisSpeech Engineが起動直後に終了しました。") from None
                if time.monotonic() >= deadline:
                    raise OSError(
                        "AivisSpeech Engineの起動が75秒以内に"
                        "終わりませんでした。") from None
                stop.wait(.25)
        return None

    def warm(self):
        try:
            with self.client() as client:
                self.ready(client, self.closed)
        except (OSError, httpx.HTTPError, ValueError):
            # The voice action will surface its own error without blocking GUI startup.
            pass

    def render(self, text, stop, on_play, play):
        stage = "接続確認"
        chunks = []
        played = 0

        def remaining():
            return "".join(chunks[played:])

        try:
            with self.client() as client:
                speakers = self.ready(client, stop)
                if speakers is None or stop.is_set():
                    return
                config = mascot_voice(Path.home())
                speaker = style(speakers, config)
                stage = "読み上げ設定"
                chunks = split_speech_text(text)
                for index, chunk in enumerate(chunks):
                    if stop.is_set():
                        return
                    if not chunk.strip():
                        played = index + 1
                        continue
                    payload = self._query(client, "/audio_query",
                                          params={"text": chunk, "speaker": speaker})
                    if not isinstance(payload, dict):
                        raise ValueError("AivisSpeechの音声設定応答が不正です。")
                    for key in ("speedScale", "volumeScale", "intonationScale"):
                        value = config.get(key)
                        if type(value) in (int, float) and 0 <= value <= 4 and math.isfinite(value):
                            payload[key] = value
                    if stop.is_set():
                        return
                    with tempfile.TemporaryDirectory(prefix="eva-aivis-") as tmp:
                        path = Path(tmp) / "speech.wav"
                        stage = "音声合成"
                        with client.stream("POST", "/synthesis", params={"speaker": speaker}, json=payload,
                                           timeout=SYNTHESIS_TIMEOUT) as response:
                            response.raise_for_status()
                            length = 0
                            with path.open("wb") as out:
                                for block in response.iter_bytes(chunk_size=65536):
                                    if stop.is_set():
                                        return
                                    length += len(block)
                                    if length > MAX_WAV:
                                        raise ValueError("AivisSpeechの音声が長すぎます。")
                                    out.write(block)
                        if not stop.is_set():
                            # Play each chunk as soon as it exists; the
                            # owner hears the start instead of silence
                            # until the whole text is synthesised.
                            play(path, stop, on_play)
                            if stop.is_set():
                                return
                            # Only a chunk that finished playing counts
                            # as heard; a failure inside play() leaves
                            # this chunk in the remaining text.
                            played = index + 1
        except httpx.HTTPError as exc:
            if stop.is_set() or self.closed.is_set():
                return
            # Raw exceptions can include the utterance in a URL; report only stable metadata.
            if isinstance(exc, httpx.HTTPStatusError):
                detail = f"HTTP {exc.response.status_code}"
            elif isinstance(exc, httpx.ReadTimeout) and stage == "音声合成":
                detail = "90秒以内に音声が返りませんでした"
            elif isinstance(exc, httpx.TimeoutException):
                detail = "通信がタイムアウトしました"
            else:
                detail = "ローカルエンジンと通信できませんでした"
            message = f"AivisSpeechの{stage}に失敗しました（{detail}）。"
            if played and remaining().strip():
                raise PartialSpeechError(message, remaining()) from None
            raise OSError(message) from None
        except (OSError, ValueError) as exc:
            if played and remaining().strip() and not stop.is_set():
                raise PartialSpeechError(str(exc), remaining()) from None
            raise

    def close(self):
        self.closed.set()
        with self.lock:
            process = self.process
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=3)
                    except Exception:
                        pass
                except ProcessLookupError:
                    pass


VOICE = Voice()
atexit.register(VOICE.close)


def warm():
    threading.Thread(target=VOICE.warm, name="eva-aivis-warmup", daemon=True).start()
