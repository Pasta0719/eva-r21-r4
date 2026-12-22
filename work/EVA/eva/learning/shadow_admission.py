"""Read-only, in-process pre-admission for a local comparison; no live entry.

The caller of confirm_trusted_local_selection must be an authenticated local
owner control. A document, model, or database flag is not such a control.
"""
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import asyncio
import hashlib
import json
from pathlib import Path
import re
import secrets
import tempfile
import threading

from eva.cognition.experience_learning import parse_selected_table
from eva.dsl import SIGNATURES, typecheck, validate
from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import bound_source
from eva.learning import Task, input_signature
from eva.learning.composition_worker import benchmark
from eva.learning.method_outcomes import freeze
from eva.memory import Store
from eva.perception.documents import chunks, indexed_metadata, indexed_stamp, split_chunks
from eva.perception.file_access import ReadDenied


_SPLITS = ("training", "holdout", "replay")
_LEASE = threading.Lock()
_SHA = re.compile('[0-9a-f]{64}\\Z')
_REFERENCE_OPS = frozenset(SIGNATURES) | {"input", "item", "map"}


class AdmissionError(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    observation: str
    sha256: str


@dataclass(frozen=True)
class SelectedPlan:
    training: Source
    holdout: Source
    replay: Source
    reference: dict  # independently supplied, fixed data-only reference procedure


@dataclass(frozen=True)
class Ticket:
    token: str


def _files_bytes(text, encoding):
    # `read_text` marks valid plain UTF-8 and UTF-8 BOM as 'utf-8-sig'.
    # Shadow validation is deliberately limited to byte-round-trippable UTF-8.
    if encoding not in {"utf-8", "utf-8-sig"}:
        raise AdmissionError("shadow_requires_utf8_sources")
    raw = text.encode("utf-8")
    return (raw, b"\xef\xbb\xbf" + raw) if encoding == "utf-8-sig" else (raw,)


_COHORT_SCOPE = ContextVar("preview_operator_cohort", default=None)


def _check_cohort_store(app, source):
    if (not isinstance(source, Store) or source is app.store or source.db is app.store.db
            or source.db.execute("PRAGMA query_only").fetchone()[0] != 1):
        raise AdmissionError("preview_cohort_not_read_only")
    return source


@contextmanager
def _bind_operator_cohort(app, source):
    """Caller already runs under evaluator custody; this adds no OS authority."""
    if source is None:
        yield
        return
    token = _COHORT_SCOPE.set((app, _check_cohort_store(app, source)))
    try:
        yield
    finally:
        _COHORT_SCOPE.reset(token)


def _cohort_store(app):
    scope = _COHORT_SCOPE.get()
    if scope is None:
        return app.store
    owner, source = scope
    if owner is not app:
        raise AdmissionError("preview_cohort_source_replaced")
    return _check_cohort_store(app, source)


@contextmanager
def _cohort_transaction(app):
    """Keep state/CAS in the profile; hold a separate cohort read snapshot."""
    with app.store.transaction():
        source = _cohort_store(app)
        if source is app.store or source.db.in_transaction:
            yield
        else:
            source.db.execute("BEGIN")
            try:
                yield
            finally:
                source.db.rollback()


def _selected_metadata(app, chosen):
    store = _cohort_store(app)
    if (not isinstance(chosen, Source) or not isinstance(chosen.observation, str)
            or not 1 <= len(chosen.observation) <= 64 or not isinstance(chosen.sha256, str) or not _SHA.fullmatch(chosen.sha256)):
        raise AdmissionError("shadow_invalid_selection_reference")
    doc = indexed_metadata(store, chosen.observation) or {}
    if doc:
        # H2 exposes a minimal catalogue; check the stored file-byte count
        # for the independent round-trip proof without materializing the body.
        raw = store.db.execute(
            "SELECT json_extract(body,'$.byte_count'),json_extract(body,'$.encoding'),"
            "json_type(body,'$.manual_selection'),json_extract(body,'$.cognition_reply_request') "
            "FROM observed_documents WHERE id=?", (chosen.observation,)).fetchone()
        count, encoding, selected_kind, reply_request = raw if raw is not None else (None, None, None, None)
        # SQLite maps JSON booleans to integer 0/1 in json_extract. Preserve
        # the original strict true requirement, not truthiness of a number.
        doc.update(byte_count=count, encoding=encoding, manual_selection=selected_kind=="true",
                   cognition_reply_request=reply_request)
    event = store.get("events", chosen.observation, {})
    provenance = event.get("provenance", {})
    if (doc.get("id") != chosen.observation or doc.get("sha256") != chosen.sha256
            or doc.get("status") != "complete" or doc.get("manual_selection") is not True
            or doc.get("cognition_reply_request") or doc.get("installed_relative")
            or doc.get("ext") not in {".json", ".csv"}
            or event.get("id") != chosen.observation or event.get("event_type") != "source_observation"
            or event.get("source") != "file" or event.get("status") != "processed"
            or provenance.get("private") is not True or provenance.get("local_document") is not True
            or provenance.get("document_id") != chosen.observation):
        raise AdmissionError("shadow_source_not_manual_local_observation")
    try:
        stamp = indexed_stamp(store, doc)
    except ReadDenied as exc:
        raise AdmissionError("shadow_indexed_source_not_permitted") from exc
    return doc, (stamp, doc["byte_count"])


def _exact_material(store, doc):
    n, count = doc.get("characters"), doc.get("chunk_count")
    if type(n) is not int or not 0 < n <= 32000 or type(count) is not int or not 0 < count <= 32:
        raise AdmissionError("shadow_source_bounds")
    parts = list(chunks(store, doc))
    if not all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in parts):
        raise AdmissionError("shadow_source_changed")
    text = "".join(row["text"] for row in parts)
    if (len(text) != n or [part for _,part in split_chunks(text)] != parts
            or not any(len(raw) == doc.get("byte_count") and hashlib.sha256(raw).hexdigest() == doc["sha256"]
                       for raw in _files_bytes(text, doc.get("encoding")))):
        raise AdmissionError("shadow_source_changed")
    return text


def _read_explicit(app, chosen, split, metadata):
    doc, _ = metadata
    text = _exact_material(_cohort_store(app), doc)
    info = parse_selected_table(text, doc["ext"])
    if info is None or info[1] != split:
        raise AdmissionError("shadow_not_an_explicit_typed_split")
    spec, _, rows = info
    return spec, (chosen.observation, chosen.sha256, rows)


def _key(spec, entries):
    # Same content identity as the ordinary experience-learning admission.
    return "experience:" + digest([spec["input_type"], spec["output_type"],
        [sorted(canonical([input_signature(x), input_signature(y)]) for x,y in entries[split])
         for split in ("training", "holdout")]])


def _reference(task, program):
    if (type(program) is not dict or set(program) != {"ast", "input_type", "output_type"}
            or (program["input_type"], program["output_type"]) != (task.input_type, task.output_type)):
        raise AdmissionError("shadow_requires_predeclared_reference")
    try:
        validate(program, {})  # No inherited learner, network, or candidate can be the oracle.
    except (ValueError, TypeError, KeyError) as exc:
        raise AdmissionError("shadow_reference_not_ordinary_typed_operation") from exc
    stack = [program["ast"]]
    while stack:
        node = stack.pop()
        if node["op"] not in _REFERENCE_OPS:  # No condition tables, fitted constants or executable lookup skills.
            raise AdmissionError("shadow_reference_not_ordinary_typed_operation")
        stack.extend(node.get("args", ()))


def _prior_evaluations(app, typed):
    rows = app.store.rows("experiments", 513)
    if len(rows) > 512:
        raise AdmissionError("shadow_known_exposure_scan_exceeds_bound")
    for _, record in rows:
        measured = record.get("inputs")
        if not isinstance(measured, list):
            continue
        for kind, seen in typed.items():
            if any(typecheck(x, kind) and input_signature(x) in seen for x in measured):
                raise AdmissionError("shadow_known_prior_evaluation")


def _prepare(app, selection, method_ids, *, expected_scope=None):
    with _cohort_transaction(app):
        return _prepare_locked(app, selection, method_ids, expected_scope=expected_scope)


def _bind_selection_locked(app, selection, *, expected_scope=None):
    """Check current source metadata without opening any training or labels."""
    if not app.store.db.in_transaction:
        raise AdmissionError("shadow_requires_transactional_selection_binding")
    if not 2 <= len(selection) <= 8 or not all(isinstance(item, SelectedPlan) for item in selection):
        raise AdmissionError("shadow_two_to_eight_explicit_plans")
    # Refuse the entire selection before opening any chunk if any chosen
    # snapshot lacks current H2 authority. Keep this snapshot through parsing.
    bindings = tuple((getattr(item, split), _selected_metadata(app, getattr(item, split)))
                     for item in selection for split in _SPLITS)
    scope = tuple((source, stamp) for source, (_, stamp) in bindings)
    if expected_scope is not None and expected_scope != scope:
        raise AdmissionError("shadow_selection_or_reference_changed")
    return bindings, scope


def _source_scope_before_acquisition(app, selection, *, expected_scope=None):
    """Trusted host metadata preflight; provides no reader or authority grant."""
    with _cohort_transaction(app):
        _, scope = _bind_selection_locked(app, selection, expected_scope=expected_scope)
        return scope


def _prepare_locked(app, selection, method_ids, *, expected_scope=None):
    tasks, references, witnesses, scope = _prepare_examples_locked(app, selection, expected_scope=expected_scope)
    return freeze(app.store, tasks, method_ids), tasks, references, witnesses, scope


def _prepare_examples_locked(app, selection, *, expected_scope=None, excluded_inputs=None,
                             required_partition=None, excluded_research_inputs=None):
    """Verify protected observed partitions; does not choose a study policy."""
    used = set()
    targets = {}
    tasks, references, witnesses = [], [], []
    bindings, scope = _bind_selection_locked(app, selection, expected_scope=expected_scope)
    selected = iter(bindings)
    for group_index,item in enumerate(selection):
        specs, group = [], {}
        for split in _SPLITS:
            source, metadata = next(selected)
            spec, file = _read_explicit(app, source, split, metadata)
            if file[1] in used:
                raise AdmissionError("shadow_reused_source_revision")
            used.add(file[1])
            specs.append(spec)
            group[split] = [file]
        if not all(spec == specs[0] for spec in specs):
            raise AdmissionError("shadow_split_schemas_differ")
        entries, provenance = app.experience_learning._examples(group)
        spec = specs[0]
        if required_partition is not None and any(
                required_partition(group_index, split, row[0]) is not True
                for split in _SPLITS for row in entries[split]):
            raise AdmissionError("shadow_protected_partition_input_out_of_scope")
        ident = _key(spec, entries)
        if (app.store.get("operational", "learned:" + ident) or app.store.get("operational", "dataset:" + ident)
                or app.store.rows("learning_results", 1, task=ident)):
            raise AdmissionError("shadow_existing_normal_learning_intent_or_exposure")
        seen = targets.setdefault(spec["input_type"], set())
        cases = {input_signature(row[0]) for split in _SPLITS for row in entries[split]}
        if excluded_inputs is not None and cases & excluded_inputs.get(spec["input_type"], ()):
            raise AdmissionError("shadow_known_prior_training_input")
        if excluded_research_inputs and spec["input_type"] in excluded_research_inputs:
            from .research_submission import input_fingerprint
            excluded = excluded_research_inputs[spec["input_type"]]
            if any(input_fingerprint(spec["input_type"], row[0]) in excluded
                   for split in _SPLITS for row in entries[split]):
                raise AdmissionError("shadow_known_ordinary_research_input")
        if cases & seen:
            raise AdmissionError("shadow_reused_partition_input")
        seen.update(cases)
        task = Task(ident, "local scoped typed comparison", spec["input_type"], spec["output_type"],
                    entries["training"], entries["holdout"])
        _reference(task, item.reference)
        tasks.append(task)
        references.append(item.reference)
        witnesses.append(digest([provenance, specs[0], entries["replay"], item.reference]))
    _prior_evaluations(app, targets)
    return tasks, references, tuple(witnesses), scope


class ShadowAdmission:
    """Single-use prototype gate; no integration or persistent settings."""
    def __init__(self, app):
        self._app = app
        self._approval = None
        self._proof = None
        self._proof_reference_wall = None
        self._consent_revision = 0

    def _allowed_activity_worker(self):
        return None

    def _live(self):
        app = self._app
        allowed = self._allowed_activity_worker()
        if (app.closed or app.chat_pending
                or any(worker is not allowed for worker in app.workers.values()) or app.worker_lock.locked()
                or app.perception.import_lock.locked() or not app.settings["background_enabled"]):
            raise AdmissionError("shadow_yields_to_foreground_or_stop")
        if (app.resources.budget().experiment_workers < 1 or not app.resources.storage_available()
                or app.resources.pressure() >= .98):
            raise AdmissionError("shadow_resources_unavailable")
        permissions = app.store.rows("permissions", 101)
        if len(permissions) > 100:
            raise AdmissionError("shadow_permission_snapshot_exceeds_bound")
        identity, genome = app.store.identity()["id"], app.store.genome()["genome_id"]
        epoch = app.store.genome_pointer_epoch(identity, genome)
        if epoch is None:
            raise AdmissionError("shadow_generation_authority_unavailable")
        return digest([identity, genome, epoch, permissions, app.perception.revisions])

    def _prepare_selection(self, selection, methods, *, expected_scope=None):
        """Use one preparation path for consent, proof and result readback."""
        return _prepare(self._app, selection, methods, expected_scope=expected_scope)

    def confirm_trusted_local_selection(self, selection, method_ids):
        """Only an actual local owner confirmation handler may invoke this.

        Nothing is activated by document metadata, an inferable token, or a
        permission row. This development API has no existing installed caller.
        """
        view = self._live()
        study, _, _, witnesses, scope = self._prepare_selection(selection, method_ids)
        # Canonical deep copy before any await: reference or selected docs cannot
        # be substituted by a mutable caller object after consent.
        saved = [(item.training, item.holdout, item.replay, canonical(item.reference)) for item in selection]
        ticket = Ticket(secrets.token_urlsafe(24))
        # Failed validation authorizes nothing and does not revoke a valid
        # earlier grant. Commit the new scope synchronously on this coordinator.
        self._consent_revision += 1
        self._approval = (ticket, self._consent_revision, view, tuple(saved), tuple(method_ids),
                          study.protocol_id, witnesses, scope)
        self._proof = None
        self._proof_reference_wall = None
        return ticket

    def _consent(self, revision):
        if revision != self._consent_revision:
            raise AdmissionError("shadow_consent_superseded")

    def _consume(self, attribute, expected, revision):
        self._consent(revision)
        if getattr(self, attribute) is not expected:
            raise AdmissionError("shadow_consent_no_longer_pending")
        setattr(self, attribute, None)
        if attribute == "_proof":
            self._proof_reference_wall = None

    def _recheck(self, revision, view, plans, methods, protocol_id, witnesses, scope):
        self._consent(revision)
        if self._live() != view:
            raise AdmissionError("shadow_generation_or_permission_changed")
        selected = [SelectedPlan(*parts, json.loads(reference)) for *parts,reference in plans]
        study, tasks, refs, observed, current_scope = self._prepare_selection(
            selected, methods, expected_scope=scope)
        if study.protocol_id != protocol_id or observed != witnesses or scope != current_scope:
            raise AdmissionError("shadow_selection_or_reference_changed")
        return study, tasks, refs

    def _source_guard(self, revision, view, scope):
        store = _cohort_store(self._app)
        previous_stamp = None

        def check():
            nonlocal previous_stamp
            with _cohort_transaction(self._app):
                if _cohort_store(self._app) is not store:
                    raise AdmissionError("preview_cohort_source_replaced")
                self._consent(revision)
                if self._live() != view:
                    raise AdmissionError("shadow_generation_or_permission_changed")
                # Other connections can change the saved chunks without
                # changing doc metadata. Recheck bytes on a DB revision,
                # never bypass the per-call H2 permission check.
                revision_stamp = (store.db.execute("PRAGMA data_version").fetchone()[0], store.db.total_changes)
                docs = []
                for source, approved in scope:
                    doc, actual = _selected_metadata(self._app, source)
                    if approved != actual:
                        raise AdmissionError("shadow_selection_or_reference_changed")
                    docs.append(doc)
                if revision_stamp != previous_stamp:
                    for doc in docs:
                        _exact_material(store, doc)
                    previous_stamp = revision_stamp

        # The Lab's disposable result Store is not the source authority.
        return bound_source(check, lambda: _cohort_transaction(self._app))

    async def _owned(self, revision, view, consume, work, *, source_check):
        self._consent(revision)
        if not _LEASE.acquire(blocking=False):
            raise AdmissionError("shadow_already_running")
        job = None
        try:
            source_check()
            # A newer confirmed token attempting the lease while a superseded
            # child is being reaped must not be consumed while the lease is busy.
            consume()
            job = asyncio.create_task(work())
            while True:
                done, _ = await asyncio.wait({job}, timeout=.05)
                source_check()
                if done:
                    return job.result()
        finally:
            try:
                if job is not None and not job.done():
                    job.cancel()
                    draining = asyncio.gather(job, return_exceptions=True)
                    interrupted = False
                    while not draining.done():
                        try:
                            await asyncio.shield(draining)
                        except asyncio.CancelledError:
                            interrupted = True
                    if interrupted:
                        raise asyncio.CancelledError
                elif job is not None and not job.cancelled():
                    job.exception()  # Consume a child failure if a foreground event won the same tick.
            finally:
                _LEASE.release()

    def _before_reference_evaluation(self, *, study, plans, methods, witnesses, scope, source_check):
        """Protected experiment variants may reserve their approved study here."""

    async def prove(self, approval):
        still = self._approval
        if still is None or approval is not still[0]:
            raise AdmissionError("shadow_requires_explicit_selection_approval")
        _, revision, view, plans, methods, protocol_id, witnesses, scope = still
        study, tasks, refs = self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
        source_check = self._source_guard(revision, view, scope)
        verified, reference_wall = [], []
        async def measure():
            self._before_reference_evaluation(study=study, plans=plans, methods=methods,
                                              witnesses=witnesses, scope=scope, source_check=source_check)
            with tempfile.TemporaryDirectory(prefix="eva-shadow-proof-") as folder:
                root = Path(folder)
                with closing(Store(root / "refs.db")) as disposable:
                    lab = Laboratory(disposable, root / "lab")
                    for ordinal,(task, ref) in enumerate(zip(tasks, refs)):
                        cases = task.training + task.holdout
                        ident, result = await lab.evaluate(ref, cases, {}, local_examples=True,
                                                           independent_replay=True, source_check=source_check)
                        sealed = disposable.get("operational", "isolated-learning-check:" + ident)
                        if (not result["passed"] or not result["repeatable"] or not result["all_examples_matched"]
                                or sealed != {"experiment_hash": digest(result), "program_hash": digest(ref),
                                              "skills_hash": digest({})}):
                            raise AdmissionError("shadow_predeclared_reference_disagrees")
                        witness=getattr(self,"_forward_assay",None)
                        if witness is not None:
                            with self._app.store.transaction():
                                witness.reference(ordinal,ident,sealed,result)
                        verified.append(digest([ident, sealed]))
                        reference_wall.append(result["runtime"])
        await self._owned(revision, view, lambda: self._consume("_approval", still, revision), measure,
                          source_check=source_check)
        self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
        token = Ticket(secrets.token_urlsafe(24))
        self._proof = (token, revision, view, plans, methods, protocol_id, witnesses, scope, tuple(verified))
        self._proof_reference_wall = (self._proof, tuple(reference_wall))
        return token

    async def run(self, proof):
        internal = self._proof
        if internal is None or proof is not internal[0]:
            raise AdmissionError("shadow_requires_reproduced_local_reference")
        _, revision, view, plans, methods, protocol_id, witnesses, scope, verified = internal
        study, _, _ = self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
        source_check = self._source_guard(revision, view, scope)
        result = await self._owned(revision, view, lambda: self._consume("_proof", internal, revision),
                                   lambda: benchmark(self._app.store, study, source_check=source_check),
                                   source_check=source_check)
        self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
        return {"scope": "local_readonly_shadow_comparison", "report_id": digest([protocol_id, verified]),
                "reference_checks": len(verified), "live_adoption_allowed": False,
                "outcomes": [self._summary(row) for row in result["results"]]}

    @staticmethod
    def _summary(row):
        def arm(role):
            observed = row[role]
            keep = {key: observed["search"][key] for key in ("feature_attempts", "dsl_calls", "completed_dsl_steps")}
            return {"checked": observed["status"] == "reproduced", "exact_matches": observed["exact_matches"],
                    "old_cases_preserved": None if observed["preservation"] is None else observed["preservation"]["status"] == "pass",
                    **keep}
        return {"cases": row["cases"], "baseline": arm("baseline"), "shadow": arm("prototype"),
                "worker_wall_s": row["search_worker_wall_s"]}
