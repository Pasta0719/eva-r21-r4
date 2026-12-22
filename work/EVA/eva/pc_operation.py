"""PC-operation broker: EVA proposes, the host alone touches the PC.

Capabilities P0-P3 (design EVA_PC操作能力設計.md): present a web search in a
dedicated Edge profile, reveal/open-readonly a file inside owner-configured
roots, launch an allowlisted app, write the clipboard, and create a new
file in a designated output folder.  This module imports nothing from the
rest of EVA; the session action menu (cognition/session.py) is the proposal
route and app.py is the host that constructs the broker with a real
launcher and the owner's startup grant.  The broker is the protected
executor (design L1/L2) between EVA (which only *proposes* a typed request)
and the host (which alone can launch a process):

* the query origin must be assigned by the host from the proposal route
  (owner-typed / public lane / other), never trusted from model self-report;
  a route that cannot be proven public must be labelled non-public-derived;

* effects are declared up front and must be a subset of the owner's grant;
* the model never supplies a raw URL, argv, shell string, or profile path --
  the broker builds the search URL and argv from validated fields;
* a query derived from non-public context is an external send and needs an
  exact, single-use owner approval bound to that query and provider
  (MASTER_SPEC section 9); owner-typed and public-source queries may run
  under a standing grant;
* revocation / stop is an epoch check performed immediately before launch;
* launching is injected, so tests use a mock and never start Edge.

Login / credential handling is out of scope by design: only a dedicated EVA
Edge profile (no user cookies, history, or signed-in session) may be used.
A request for the owner's personal (signed-in) profile is refused outright
in P0, even if a grant or approval names it; opening that up would be a
separate boundary change, and credential entry is never permitted.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Optional, Sequence
from urllib.parse import urlencode, urlsplit


class Effect(Enum):
    """Separately grantable effects (MASTER_SPEC 17.3: separate permissions)."""

    PRESENT_FOREGROUND = "present.foreground"        # open a visible window, take focus
    EXTERNAL_SEND_QUERY = "external_send.query"      # query text leaves the machine
    BROWSER_PROFILE_DEDICATED = "browser.profile.dedicated"  # EVA-only Edge profile
    BROWSER_PROFILE_PERSONAL = "browser.profile.personal"    # owner's signed-in profile
    BROWSER_HISTORY_WRITE = "browser.history.write"  # side effect inside a profile
    LOCAL_REVEAL = "local.reveal"                    # show a path's location, do not open it
    LOCAL_OPEN_READONLY = "local.open_readonly"      # open an allowlisted file type
    APP_LAUNCH_ALLOWLISTED = "app.launch_allowlisted"  # fixed argv, owner allowlist
    CLIPBOARD_WRITE = "clipboard.write"              # overwrites owner's copy buffer
    LOCAL_FILE_CREATE = "local.file_create"          # new file only; never overwrite/delete


class QueryOrigin(Enum):
    OWNER_TYPED = "owner_typed"            # the owner asked for this search
    PUBLIC_SOURCE = "public_source"        # derived only from public material
    NON_PUBLIC_DERIVED = "non_public_derived"  # touched private context


# Effects the present-search capability always declares.  A personal profile
# adds BROWSER_PROFILE_PERSONAL instead of BROWSER_PROFILE_DEDICATED.
_BASE_EFFECTS = frozenset({
    Effect.PRESENT_FOREGROUND,
    Effect.EXTERNAL_SEND_QUERY,
    Effect.BROWSER_HISTORY_WRITE,
})

# Owner-configurable in the real integration; the broker only ever builds
# URLs for hosts on this allowlist.  Templates are fixed strings, never
# model-supplied.
DEFAULT_PROVIDERS: Mapping[str, str] = {
    "bing": "https://www.bing.com/search",
}

MAX_QUERY_CHARS = 200
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class Confidence:
    """Estimated and verified confidence are separate fields, never merged."""

    estimated: Optional[float] = None      # EVA's own estimate, if any
    verified: Optional[float] = None       # set only by independent evaluation
    verified_evidence_ref: Optional[str] = None


@dataclass(frozen=True)
class CapabilityContract:
    """Contract-carrying capability description (spec section 8.1)."""

    capability_id: str
    preconditions: tuple[str, ...]
    declared_effects: frozenset[Effect]
    scope: str
    cost: Mapping[str, float]
    confidence: Confidence = field(default_factory=Confidence)
    provenance: str = ""


PRESENT_SEARCH_CONTRACT = CapabilityContract(
    capability_id="pc.present_search",
    preconditions=(
        "owner grant covering all declared effects is current (epoch match)",
        "query origin is owner-typed/public, or exact owner approval is present",
        "provider is on the owner allowlist",
        "foreground-presentation rate budget not exhausted",
        "stop/revocation not asserted",
    ),
    declared_effects=_BASE_EFFECTS | {Effect.BROWSER_PROFILE_DEDICATED},
    scope="one visible Edge window showing one broker-built search URL; "
          "no page interaction, no form input, no credential use",
    cost={"foreground_interruptions": 1.0, "external_requests_min": 1.0},
    confidence=Confidence(estimated=None, verified=None),
    provenance="human-provided mechanism; EVA's skill at using it is "
               "adopted only through independent evaluation",
)


def _contract(capability_id, effects, scope, cost, preconditions):
    return CapabilityContract(
        capability_id=capability_id, preconditions=preconditions,
        declared_effects=frozenset(effects), scope=scope, cost=cost,
        confidence=Confidence(estimated=None, verified=None),
        provenance="human-provided mechanism; EVA's skill at using it is "
                   "adopted only through independent evaluation")


CAPABILITY_CONTRACTS = {
    PRESENT_SEARCH_CONTRACT.capability_id: PRESENT_SEARCH_CONTRACT,
    "pc.reveal_path": _contract(
        "pc.reveal_path", {Effect.PRESENT_FOREGROUND, Effect.LOCAL_REVEAL},
        "show the location of one path inside owner-configured roots; "
        "the file itself is not opened",
        {"foreground_interruptions": 1.0},
        ("target resolves inside an owner-configured root",
         "owner grant covering all declared effects is current",
         "foreground-presentation rate budget not exhausted",
         "stop/revocation not asserted")),
    "pc.open_file_readonly": _contract(
        "pc.open_file_readonly",
        {Effect.PRESENT_FOREGROUND, Effect.LOCAL_OPEN_READONLY},
        "open one allowlisted document/image type inside owner-configured "
        "roots with the default app; executable, macro-bearing and "
        "credential files are excluded",
        {"foreground_interruptions": 1.0},
        ("target resolves inside an owner-configured root",
         "extension is on the read-only allowlist",
         "owner grant covering all declared effects is current",
         "stop/revocation not asserted")),
    "pc.launch_app": _contract(
        "pc.launch_app",
        {Effect.PRESENT_FOREGROUND, Effect.APP_LAUNCH_ALLOWLISTED},
        "launch one owner-allowlisted app with host-fixed argv; the model "
        "supplies only the app id, never a path or arguments",
        {"foreground_interruptions": 1.0},
        ("app id is in the grant and the host command table",
         "owner grant covering all declared effects is current",
         "stop/revocation not asserted")),
    "pc.clipboard_write": _contract(
        "pc.clipboard_write", {Effect.CLIPBOARD_WRITE},
        "place plain text on the clipboard, overwriting the owner's "
        "current copy buffer; reading the clipboard is not offered",
        {"owner_copy_buffer_overwritten": 1.0},
        ("text origin is owner-typed/public, or exact owner approval present",
         "owner grant covering the declared effect is current",
         "stop/revocation not asserted")),
    "pc.create_file": _contract(
        "pc.create_file", {Effect.LOCAL_FILE_CREATE},
        "create one new text file in the designated output folder; "
        "existing names fail, nothing is overwritten or deleted, and "
        "executable extensions are excluded",
        {"disk_bytes": 0.0},
        ("name is a bare filename with an allowlisted extension",
         "content is within the size limit",
         "owner grant covering the declared effect is current",
         "stop/revocation not asserted")),
}

# Session action name is single (pc_operate); capability ids are the menu
# of choices EVA sees inside it.
SESSION_ACTION = "pc_operate"

# Host-fixed app commands.  The model can only name an id; argv never
# comes from a proposal.  Windows ids are the owner's platform; on other
# platforms the host may substitute its own table at construction.
DEFAULT_APP_COMMANDS: Mapping[str, tuple[str, ...]] = {
    "calculator": ("calc.exe",),
    "notepad": ("notepad.exe",),
}

OPEN_READONLY_EXTENSIONS = frozenset({
    ".txt", ".md", ".log", ".csv", ".json", ".pdf",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
})
CREATE_FILE_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".json", ".log"})
MAX_CLIPBOARD_CHARS = 4000
MAX_CREATE_BYTES = 65536
# Segments/names that are never revealed or opened, even inside a root.
_FORBIDDEN_SEGMENTS = frozenset({".ssh", ".gnupg", ".aws", ".azure", "credentials"})
_FORBIDDEN_NAME = re.compile(
    r"(^\.env(\..*)?$|\.(pem|key|pfx|p12)$|id_(rsa|ed25519|ecdsa)(\..*)?$)",
    re.IGNORECASE)
_WINDOWS_RESERVED = re.compile(
    r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", re.IGNORECASE)


@dataclass(frozen=True)
class Grant:
    """Owner-issued standing grant.  Only owner-facing code may create one."""

    effects: frozenset[Effect]
    epoch: int
    providers: frozenset[str] = frozenset(DEFAULT_PROVIDERS)
    expires_at: Optional[float] = None
    max_presentations_per_hour: int = 6
    apps: frozenset[str] = frozenset()


def owner_startup_grant(epoch: int = 1) -> Grant:
    """The owner's standing startup permission (design section 7.4).

    Enabling EVA's PC operation at startup grants every P0-P3 effect
    except the personal (signed-in) browser profile, which is never
    grantable here.  Login/credential handling, deletion, purchases and
    other external writes, arbitrary shell/argv/URL are not effects at
    all, so no grant can include them.  The owner can stop everything
    immediately (Broker.stop) or revoke by replacing the grant.
    """
    effects = frozenset(
        e for contract in CAPABILITY_CONTRACTS.values()
        for e in contract.declared_effects)
    return Grant(effects=effects, epoch=epoch,
                 apps=frozenset(DEFAULT_APP_COMMANDS))


@dataclass(frozen=True)
class Approval:
    """Exact, single-use owner approval for one non-public-derived query."""

    query_sha256: str
    provider: str
    epoch: int

    @staticmethod
    def bind(query: str, provider: str, epoch: int) -> "Approval":
        return Approval(hashlib.sha256(query.encode("utf-8")).hexdigest(),
                        provider, epoch)


@dataclass(frozen=True)
class PresentSearchRequest:
    query: str
    origin: QueryOrigin
    provider: str = "bing"
    personal_profile: bool = False
    approval: Optional[Approval] = None
    # Effects the proposer declares.  The broker refuses if the capability's
    # real effects are not covered by this declaration (no silent effects).
    declared_effects: frozenset[Effect] = PRESENT_SEARCH_CONTRACT.declared_effects


@dataclass(frozen=True)
class PathRequest:
    """Reveal/open target.  The broker proves it resolves inside a root."""
    path: str
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class LaunchAppRequest:
    app: str                    # allowlist id only, never a path/argv
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ClipboardWriteRequest:
    text: str
    origin: QueryOrigin
    approval: Optional[Approval] = None
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class CreateFileRequest:
    name: str                   # bare filename inside the output folder
    content: str
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class Receipt:
    status: str                 # "presented"|"done"|"refused"|"launch_failed"
    reason: str                 # machine-readable reason code
    query: str = ""             # for owner-visible display, kept local
    provider: str = ""
    url: Optional[str] = None
    argv: tuple[str, ...] = ()
    capability: str = "pc.present_search"
    detail: str = ""            # owner-visible target (path/app/name)


def required_effects(request: PresentSearchRequest) -> frozenset[Effect]:
    profile = (Effect.BROWSER_PROFILE_PERSONAL if request.personal_profile
               else Effect.BROWSER_PROFILE_DEDICATED)
    return _BASE_EFFECTS | {profile}


def build_search_url(provider: str, query: str,
                     providers: Mapping[str, str] = DEFAULT_PROVIDERS) -> str:
    base = providers[provider]
    parts = urlsplit(base)
    if parts.scheme != "https" or not parts.hostname or parts.query:
        raise ValueError("provider_template_invalid")
    return base + "?" + urlencode({"q": query})


def build_edge_argv(url: str, *, edge_executable: str,
                    dedicated_profile_dir: Optional[str]) -> tuple[str, ...]:
    """Argv list only -- never a shell string.  The URL is one argument."""
    argv = [edge_executable, "--no-first-run", "--new-window"]
    if dedicated_profile_dir is not None:
        argv.append("--user-data-dir=" + dedicated_profile_dir)
    argv.append(url)
    return tuple(argv)


def find_edge_executable() -> str:
    """Locate Edge without touching the owner's signed-in profile.

    Only the executable path is resolved here; the dedicated profile is
    always passed explicitly as --user-data-dir by the broker.
    """
    if sys.platform.startswith("win"):
        for base in (os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("ProgramFiles"),
                     os.environ.get("LOCALAPPDATA")):
            if base:
                candidate = (Path(base) / "Microsoft" / "Edge"
                             / "Application" / "msedge.exe")
                if candidate.is_file():
                    return str(candidate)
    return "msedge"


def subprocess_launcher(argv: Sequence[str]) -> None:
    """Real host launcher: argv list, never a shell, detached stdio."""
    subprocess.Popen(list(argv), shell=False, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True)


def _default_revealer(launcher):
    def reveal(path: str) -> None:
        if sys.platform.startswith("win"):
            launcher(("explorer.exe", "/select," + path))
        elif sys.platform == "darwin":
            launcher(("open", "-R", path))
        else:
            launcher(("xdg-open", str(Path(path).parent)))
    return reveal


def _default_opener(launcher):
    def open_readonly(path: str) -> None:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606 - host-side, allowlisted type
        elif sys.platform == "darwin":
            launcher(("open", path))
        else:
            launcher(("xdg-open", path))
    return open_readonly


def write_clipboard_text(text: str) -> None:
    """Real clipboard write (Windows).  Raises where unavailable."""
    if not sys.platform.startswith("win"):
        raise OSError("clipboard_writer_unavailable")
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
    if not handle:
        raise OSError("clipboard_alloc_failed")
    locked = kernel32.GlobalLock(handle)
    if not locked:
        kernel32.GlobalFree(handle)
        raise OSError("clipboard_lock_failed")
    ctypes.memmove(locked, data, len(data))
    kernel32.GlobalUnlock(handle)
    if not user32.OpenClipboard(None):
        kernel32.GlobalFree(handle)
        raise OSError("clipboard_open_failed")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT
            kernel32.GlobalFree(handle)
            raise OSError("clipboard_set_failed")
    finally:
        user32.CloseClipboard()



class Broker:
    """Protected executor draft.  EVA proposes; only this class launches."""

    def __init__(self, *, launcher: Callable[[Sequence[str]], None],
                 edge_executable: str = "msedge",
                 dedicated_profile_dir: str = "eva-edge-profile",
                 providers: Mapping[str, str] = DEFAULT_PROVIDERS,
                 clock: Callable[[], float] = time.time,
                 log: Optional[Callable[[dict], None]] = None,
                 allowed_roots=(),
                 output_dir: Optional[str] = None,
                 app_commands: Mapping[str, Sequence[str]] = DEFAULT_APP_COMMANDS,
                 clipboard_writer: Optional[Callable[[str], None]] = None,
                 revealer: Optional[Callable[[str], None]] = None,
                 opener: Optional[Callable[[str], None]] = None) -> None:
        if not edge_executable or not dedicated_profile_dir:
            raise ValueError("edge_executable and dedicated_profile_dir "
                             "must be host-supplied non-empty values")
        self._launcher = launcher
        self._edge = edge_executable
        self._profile_dir = dedicated_profile_dir
        self._providers = dict(providers)
        self._clock = clock
        self._log = log or (lambda event: None)
        self._grant: Optional[Grant] = None
        self._stopped = False
        self._presentation_times: list[float] = []
        self._spent_approvals: set[tuple[str, str, int]] = set()
        # Host configuration, never model-supplied.  allowed_roots may be
        # a callable so the host can re-read the owner's file-access
        # policy at execution time instead of pinning a stale scope.
        self._allowed_roots = allowed_roots
        self._output_dir = output_dir
        self._app_commands = {k: tuple(v) for k, v in app_commands.items()
                              if v and all(isinstance(a, str) and a for a in v)}
        self._clipboard_writer = clipboard_writer or write_clipboard_text
        self._revealer = revealer or _default_revealer(launcher)
        self._opener = opener or _default_opener(launcher)

    # -- owner-facing control surface (not reachable from EVA) -------------
    def set_grant(self, grant: Optional[Grant]) -> None:
        self._grant = grant

    def stop(self) -> None:
        """Assert stop: pending/future presentations are refused at once."""
        self._stopped = True

    def resume(self) -> None:
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def grant_epoch(self) -> Optional[int]:
        return self._grant.epoch if self._grant else None

    def roots(self) -> tuple[str, ...]:
        raw = self._allowed_roots() if callable(self._allowed_roots) \
            else self._allowed_roots
        return tuple(str(r) for r in (raw or ()) if str(r))

    def available_capabilities(self) -> tuple[str, ...]:
        """Capabilities EVA may currently choose from (menu source)."""
        grant = self._grant
        if grant is None or self._stopped:
            return ()
        if grant.expires_at is not None and self._clock() >= grant.expires_at:
            return ()
        available = []
        for capability_id, contract in CAPABILITY_CONTRACTS.items():
            if not contract.declared_effects <= grant.effects:
                continue
            if capability_id in {"pc.reveal_path", "pc.open_file_readonly"} \
                    and not self.roots():
                continue
            if capability_id == "pc.launch_app" and not (
                    grant.apps & self._app_commands.keys()):
                continue
            if capability_id == "pc.create_file" and not self._output_dir:
                continue
            available.append(capability_id)
        return tuple(available)

    def launchable_apps(self) -> tuple[str, ...]:
        grant = self._grant
        if grant is None:
            return ()
        return tuple(sorted(grant.apps & self._app_commands.keys()))

    # -- proposal entry point ----------------------------------------------
    def present_search(self, request: PresentSearchRequest) -> Receipt:
        def refuse(reason: str) -> Receipt:
            self._emit("refused", reason, request)
            return Receipt("refused", reason,
                           request.query if isinstance(request.query, str)
                           else "", request.provider)

        # 1. Shape validation of the proposal itself.
        query = request.query.strip() if isinstance(request.query, str) else ""
        if not query or len(query) > MAX_QUERY_CHARS or _CONTROL.search(query):
            return refuse("query_invalid")
        if request.provider not in self._providers:
            return refuse("provider_not_allowlisted")
        # P0 is dedicated-profile only: the owner's signed-in profile is
        # login territory and is refused regardless of grant/approval.
        if request.personal_profile:
            return refuse("personal_profile_not_supported")

        # 2. Declared effects must cover the capability's real effects.
        needed = required_effects(request)
        if not needed <= request.declared_effects:
            return refuse("undeclared_effect")

        # 3. Standing grant: present, unexpired, covering every effect.
        grant = self._grant
        if grant is None:
            return refuse("no_grant")
        if grant.expires_at is not None and self._clock() >= grant.expires_at:
            return refuse("grant_expired")
        if request.provider not in grant.providers:
            return refuse("provider_not_granted")
        if not needed <= grant.effects:
            return refuse("effect_not_granted")

        # 4. Non-public-derived queries are external sends needing exact,
        #    single-use approval for this query + provider + epoch.
        if request.origin is QueryOrigin.NON_PUBLIC_DERIVED:
            approval = request.approval
            expected = Approval.bind(query, request.provider, grant.epoch)
            key = (expected.query_sha256, expected.provider, expected.epoch)
            if approval != expected or key in self._spent_approvals:
                return refuse("exact_approval_required")
            approval_key = key
        else:
            approval_key = None

        # 5. Foreground-interruption budget (visibility has a cost).
        now = self._clock()
        self._presentation_times = [t for t in self._presentation_times
                                    if now - t < 3600]
        if len(self._presentation_times) >= grant.max_presentations_per_hour:
            return refuse("presentation_budget_exhausted")

        # 6. Re-check stop and grant epoch immediately before launch
        #    (MASTER_SPEC 17.3: re-inspect right before execution).
        if self._stopped or self._grant is not grant:
            return refuse("stopped_or_revoked")

        try:
            url = build_search_url(request.provider, query, self._providers)
        except ValueError:
            return refuse("provider_template_invalid")
        # The exact approval is spent only once every refusal gate has
        # passed, so a budget/stop refusal does not burn the owner's
        # single-use approval.
        if approval_key is not None:
            self._spent_approvals.add(approval_key)
        argv = build_edge_argv(
            url, edge_executable=self._edge,
            dedicated_profile_dir=None if request.personal_profile
            else self._profile_dir)
        try:
            self._launcher(argv)
        except Exception:
            self._emit("launch_failed", "launcher_error", request, url=url)
            return Receipt("launch_failed", "launcher_error", query,
                           request.provider, url=url, argv=argv)
        self._presentation_times.append(now)
        self._emit("presented", "ok", request, url=url)
        return Receipt("presented", "ok", query, request.provider,
                       url=url, argv=argv)

    # -- shared gates for P1-P3 ---------------------------------------------
    def _gate(self, capability_id, declared, *, foreground):
        """Return (grant, None) or (None, refusal_reason)."""
        contract = CAPABILITY_CONTRACTS[capability_id]
        needed = contract.declared_effects
        if declared is not None and not needed <= declared:
            return None, "undeclared_effect"
        grant = self._grant
        if grant is None:
            return None, "no_grant"
        if grant.expires_at is not None and self._clock() >= grant.expires_at:
            return None, "grant_expired"
        if not needed <= grant.effects:
            return None, "effect_not_granted"
        if foreground:
            now = self._clock()
            self._presentation_times = [t for t in self._presentation_times
                                        if now - t < 3600]
            if len(self._presentation_times) >= grant.max_presentations_per_hour:
                return None, "presentation_budget_exhausted"
        if self._stopped or self._grant is not grant:
            return None, "stopped_or_revoked"
        return grant, None

    def _refuse(self, capability_id, reason, detail=""):
        self._emit_generic(capability_id, "refused", reason, detail)
        return Receipt("refused", reason, capability=capability_id,
                       detail=detail)

    def _emit_generic(self, capability_id, status, reason, subject=""):
        self._log({
            "capability": capability_id,
            "status": status,
            "reason": reason,
            "subject_sha256": hashlib.sha256(
                str(subject).encode("utf-8")).hexdigest(),
            "effects": sorted(
                e.value for e in
                CAPABILITY_CONTRACTS[capability_id].declared_effects),
            "epoch": self.grant_epoch,
            "at": self._clock(),
        })

    def _resolve_in_roots(self, raw):
        """Resolved path inside an owner root, or None (fail-closed)."""
        if not isinstance(raw, str) or not raw.strip() or _CONTROL.search(raw):
            return None
        try:
            path = Path(raw.strip())
            if not path.is_absolute():
                return None
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        parts = {part.lower() for part in resolved.parts}
        if parts & _FORBIDDEN_SEGMENTS or _FORBIDDEN_NAME.search(resolved.name):
            return None
        for root in self.roots():
            try:
                root_resolved = Path(root).resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                continue
            if resolved == root_resolved or resolved.is_relative_to(root_resolved):
                return resolved
        return None

    # -- P1: reveal / open-readonly ------------------------------------------
    def reveal_path(self, request: PathRequest) -> Receipt:
        grant, refusal = self._gate("pc.reveal_path",
                                    request.declared_effects,
                                    foreground=True)
        if refusal:
            return self._refuse("pc.reveal_path", refusal)
        resolved = self._resolve_in_roots(request.path)
        if resolved is None:
            return self._refuse("pc.reveal_path", "path_outside_roots")
        if self._stopped or self._grant is not grant:
            return self._refuse("pc.reveal_path", "stopped_or_revoked")
        try:
            self._revealer(str(resolved))
        except Exception:
            self._emit_generic("pc.reveal_path", "launch_failed",
                               "launcher_error", str(resolved))
            return Receipt("launch_failed", "launcher_error",
                           capability="pc.reveal_path", detail=str(resolved))
        self._presentation_times.append(self._clock())
        self._emit_generic("pc.reveal_path", "presented", "ok", str(resolved))
        return Receipt("presented", "ok", capability="pc.reveal_path",
                       detail=str(resolved))

    def open_file_readonly(self, request: PathRequest) -> Receipt:
        grant, refusal = self._gate("pc.open_file_readonly",
                                    request.declared_effects,
                                    foreground=True)
        if refusal:
            return self._refuse("pc.open_file_readonly", refusal)
        resolved = self._resolve_in_roots(request.path)
        if resolved is None or not resolved.is_file():
            return self._refuse("pc.open_file_readonly", "path_outside_roots")
        if resolved.suffix.lower() not in OPEN_READONLY_EXTENSIONS:
            return self._refuse("pc.open_file_readonly",
                                "extension_not_allowlisted", resolved.name)
        if self._stopped or self._grant is not grant:
            return self._refuse("pc.open_file_readonly", "stopped_or_revoked")
        try:
            self._opener(str(resolved))
        except Exception:
            self._emit_generic("pc.open_file_readonly", "launch_failed",
                               "launcher_error", str(resolved))
            return Receipt("launch_failed", "launcher_error",
                           capability="pc.open_file_readonly",
                           detail=str(resolved))
        self._presentation_times.append(self._clock())
        self._emit_generic("pc.open_file_readonly", "presented", "ok",
                           str(resolved))
        return Receipt("presented", "ok", capability="pc.open_file_readonly",
                       detail=str(resolved))

    # -- P2: launch allowlisted app / clipboard write -------------------------
    def launch_app(self, request: LaunchAppRequest) -> Receipt:
        grant, refusal = self._gate("pc.launch_app",
                                    request.declared_effects,
                                    foreground=True)
        if refusal:
            return self._refuse("pc.launch_app", refusal)
        if request.app not in grant.apps or \
                request.app not in self._app_commands:
            return self._refuse("pc.launch_app", "app_not_allowlisted",
                                str(request.app)[:64])
        argv = self._app_commands[request.app]
        if self._stopped or self._grant is not grant:
            return self._refuse("pc.launch_app", "stopped_or_revoked")
        try:
            self._launcher(argv)
        except Exception:
            self._emit_generic("pc.launch_app", "launch_failed",
                               "launcher_error", request.app)
            return Receipt("launch_failed", "launcher_error", argv=argv,
                           capability="pc.launch_app", detail=request.app)
        self._presentation_times.append(self._clock())
        self._emit_generic("pc.launch_app", "presented", "ok", request.app)
        return Receipt("presented", "ok", argv=argv,
                       capability="pc.launch_app", detail=request.app)

    def clipboard_write(self, request: ClipboardWriteRequest) -> Receipt:
        grant, refusal = self._gate("pc.clipboard_write",
                                    request.declared_effects,
                                    foreground=False)
        if refusal:
            return self._refuse("pc.clipboard_write", refusal)
        text = request.text if isinstance(request.text, str) else ""
        if not text or len(text) > MAX_CLIPBOARD_CHARS or "\x00" in text:
            return self._refuse("pc.clipboard_write", "text_invalid")
        approval_key = None
        if request.origin is QueryOrigin.NON_PUBLIC_DERIVED:
            expected = Approval.bind(text, "clipboard", grant.epoch)
            key = (expected.query_sha256, expected.provider, expected.epoch)
            if request.approval != expected or key in self._spent_approvals:
                return self._refuse("pc.clipboard_write",
                                    "exact_approval_required")
            approval_key = key
        if self._stopped or self._grant is not grant:
            return self._refuse("pc.clipboard_write", "stopped_or_revoked")
        if approval_key is not None:
            self._spent_approvals.add(approval_key)
        try:
            self._clipboard_writer(text)
        except Exception:
            self._emit_generic("pc.clipboard_write", "launch_failed",
                               "clipboard_unavailable", text)
            return Receipt("launch_failed", "clipboard_unavailable",
                           capability="pc.clipboard_write")
        self._emit_generic("pc.clipboard_write", "done", "ok", text)
        return Receipt("done", "ok", capability="pc.clipboard_write",
                       detail=f"{len(text)} chars")

    # -- P3: create a new file (never overwrite/delete) -----------------------
    def create_file(self, request: CreateFileRequest) -> Receipt:
        grant, refusal = self._gate("pc.create_file",
                                    request.declared_effects,
                                    foreground=False)
        if refusal:
            return self._refuse("pc.create_file", refusal)
        name = request.name.strip() if isinstance(request.name, str) else ""
        content = request.content if isinstance(request.content, str) else None
        if (not name or name != Path(name).name or "/" in name
                or "\\" in name or name in {".", ".."}
                or _CONTROL.search(name) or _WINDOWS_RESERVED.fullmatch(name)
                or Path(name).suffix.lower() not in CREATE_FILE_EXTENSIONS):
            return self._refuse("pc.create_file", "name_not_allowlisted",
                                name[:64])
        if content is None or "\x00" in content or \
                len(content.encode("utf-8")) > MAX_CREATE_BYTES:
            return self._refuse("pc.create_file", "content_invalid", name)
        if not self._output_dir:
            return self._refuse("pc.create_file", "output_dir_not_configured")
        if self._stopped or self._grant is not grant:
            return self._refuse("pc.create_file", "stopped_or_revoked")
        try:
            out_dir = Path(self._output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / name
            # O_EXCL: an existing file is a refusal, never an overwrite.
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(fd, content.encode("utf-8"))
            finally:
                os.close(fd)
        except FileExistsError:
            return self._refuse("pc.create_file", "file_already_exists", name)
        except OSError:
            self._emit_generic("pc.create_file", "launch_failed",
                               "write_failed", name)
            return Receipt("launch_failed", "write_failed",
                           capability="pc.create_file", detail=name)
        self._emit_generic("pc.create_file", "done", "ok", name)
        return Receipt("done", "ok", capability="pc.create_file",
                       detail=str(target))

    def execute(self, capability_id: str, request) -> Receipt:
        """Dispatch a typed proposal; unknown capabilities are refused."""
        method = {
            "pc.present_search": self.present_search,
            "pc.reveal_path": self.reveal_path,
            "pc.open_file_readonly": self.open_file_readonly,
            "pc.launch_app": self.launch_app,
            "pc.clipboard_write": self.clipboard_write,
            "pc.create_file": self.create_file,
        }.get(capability_id)
        if method is None:
            self._log({"capability": str(capability_id)[:64],
                       "status": "refused", "reason": "unknown_capability",
                       "at": self._clock()})
            return Receipt("refused", "unknown_capability",
                           capability=str(capability_id)[:64])
        return method(request)


    def _emit(self, status: str, reason: str, request: PresentSearchRequest,
              url: Optional[str] = None) -> None:
        # Operation log: traceable without storing the query body in shared
        # records.  The owner-visible local log may show the query; memory,
        # sync, and external inference must not receive it from here.
        self._log({
            "capability": PRESENT_SEARCH_CONTRACT.capability_id,
            "status": status,
            "reason": reason,
            "provider": request.provider,
            "origin": request.origin.value,
            "query_sha256": hashlib.sha256(
                (request.query if isinstance(request.query, str) else "")
                .encode("utf-8")).hexdigest(),
            "effects": sorted(e.value for e in required_effects(request)),
            "at": self._clock(),
        })


def make_default_broker(*, profile_dir: str, output_dir: str,
                        allowed_roots=(), log=None,
                        launcher=None) -> Broker:
    """Host construction for normal operation.

    Real Edge launcher (dedicated profile only) plus the owner's startup
    grant, enabled by default.  Tests inject a mock launcher instead and
    never start Edge.
    """
    broker = Broker(
        launcher=launcher or subprocess_launcher,
        edge_executable=find_edge_executable(),
        dedicated_profile_dir=str(profile_dir),
        log=log, allowed_roots=allowed_roots, output_dir=str(output_dir))
    broker.set_grant(owner_startup_grant())
    return broker
