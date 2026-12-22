"""P0 PC-operation broker: "present a web search in Edge" (pc.present_search).

This module deliberately imports nothing from the rest of EVA and is not yet
wired into the session action menu, dialogue path, GUI, or store: nothing in
normal operation can reach it, no grant exists by default, and no real
launcher is provided here.  It is the protected broker (design L1/L2) that
would sit between EVA (which only *proposes* a typed request) and the host
(which alone can launch a process).  Wiring it to a proposal route, owner grant UI, persistence, and a real Edge launcher is a later, separately
reviewed step (shadow mode first); this step only lands the mechanism and
its boundary tests so they can be evaluated in isolation:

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
import re
import time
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


@dataclass(frozen=True)
class Grant:
    """Owner-issued standing grant.  Only owner-facing code may create one."""

    effects: frozenset[Effect]
    epoch: int
    providers: frozenset[str] = frozenset(DEFAULT_PROVIDERS)
    expires_at: Optional[float] = None
    max_presentations_per_hour: int = 6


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
class Receipt:
    status: str                 # "presented" | "refused" | "launch_failed"
    reason: str                 # machine-readable reason code
    query: str                  # for owner-visible display, kept local
    provider: str
    url: Optional[str] = None
    argv: tuple[str, ...] = ()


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


class Broker:
    """Protected executor draft.  EVA proposes; only this class launches."""

    def __init__(self, *, launcher: Callable[[Sequence[str]], None],
                 edge_executable: str = "msedge",
                 dedicated_profile_dir: str = "eva-edge-profile",
                 providers: Mapping[str, str] = DEFAULT_PROVIDERS,
                 clock: Callable[[], float] = time.time,
                 log: Optional[Callable[[dict], None]] = None) -> None:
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

    # -- owner-facing control surface (not reachable from EVA) -------------
    def set_grant(self, grant: Optional[Grant]) -> None:
        self._grant = grant

    def stop(self) -> None:
        """Assert stop: pending/future presentations are refused at once."""
        self._stopped = True

    def resume(self) -> None:
        self._stopped = False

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
