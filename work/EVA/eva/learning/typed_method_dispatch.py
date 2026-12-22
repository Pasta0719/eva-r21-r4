"""Optional host-only typed nomination. It cannot change Evolution or admit evaluation."""
import asyncio
from dataclasses import asdict, dataclass
import json
import re

from eva.dsl import typecheck, validate
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import TransactionalInput, bound_source
from . import Task, input_signature, proposal_methods
from .composition_probe import TrainingProblem
from .composition_worker import MAX_TIMEOUT, WorkerFailure, train_plan_worker
from .typed_method_inheritance import InheritanceDenied, _Binding, _EvaluatorSeam


_SHA = re.compile(r"[a-f0-9]{64}\Z")


class DispatchRevoked(PermissionError):
    """A stale or denied scope cannot be interpreted as a clean abstention."""


@dataclass(frozen=True)
class Applicability:
    """Value returned by a trusted independent scope verifier, not a capability."""
    method_id: str
    plan_sha256: str
    method_applicability_sha256: str
    task_scope_sha256: str
    training_sha256: str
    applicability_witness_sha256: str


@dataclass(frozen=True)
class Nomination:
    method_id: str
    plan_sha256: str
    candidate_sha256: str
    attempts: int
    elapsed_s: float
    # Revalidates live permission before delivering a detached program; it
    # neither evaluates nor claims independent success or authority to adopt.
    materialize: object


@dataclass(frozen=True)
class Offer:
    status: str
    nomination: Nomination | None = None


def _valid_ref(value):
    return type(value) is str and bool(_SHA.fullmatch(value))


def _input_view(task):
    if (type(task) is not Task or type(task.key) is not str or not task.key.startswith("experience:")
            or not _valid_ref(task.key[len("experience:"):])
            or type(task.training) is not list or not 4 <= len(task.training) <= 60
            or type(task.holdout) is not list or task.holdout
            or type(task.input_type) is not str or type(task.output_type) is not str
            or task.input_type not in proposal_methods.TYPES or task.output_type not in proposal_methods.TYPES):
        raise ValueError("typed_dispatch_requires_ordinary_training_only_task")
    for row in task.training:
        if (type(row) not in (list, tuple) or len(row) != 2 or not typecheck(row[0], task.input_type)
                or not typecheck(row[1], task.output_type)):
            raise ValueError("typed_dispatch_invalid_training")
    if len({input_signature(x) for x,_ in task.training}) < 4:
        raise ValueError("typed_dispatch_invalid_training")
    # No caller description or scope gets into the worker. The task key is
    # present only in the verified scope and must not vary across rechecks.
    return canonical({"key": task.key, "description": "", "input_type": task.input_type,
                      "output_type": task.output_type, "training": task.training, "holdout": []})


@dataclass(frozen=True)
class _TrustedStartup:
    """Explicit embedding-only trust; never built from a persisted setting."""
    installed_proof: _EvaluatorSeam
    verify_applicability: object

    def bind(self):
        if type(self.installed_proof) is not _EvaluatorSeam:
            raise TypeError("typed_startup_requires_installed_evaluator")
        return trusted_dispatch(bind_descendant=self.installed_proof.bind_descendant,
                                verify_applicability=self.verify_applicability)


def trusted_dispatch(*, bind_descendant, verify_applicability):
    """Construct a private host helper ONLY with genuine persistent verifiers.

    bind_descendant(store) comes from trusted evaluator_seam.
    verify_applicability(store, binding, training_view, scope_ref) checks a
    predeclared support predicate against authorized task facts and returns
    Applicability or None. Shape agreement alone never authorizes a request.
    Both injected functions are trusted host code and must be read-only.
    """
    if not callable(bind_descendant) or not callable(verify_applicability):
        raise TypeError("typed_dispatch_requires_trusted_host_verifiers")

    async def nominate(store, training_only, *, scope_ref, source_check, timeout_s=MAX_TIMEOUT):
        if (type(source_check) is not TransactionalInput or not _valid_ref(scope_ref)
                or type(timeout_s) not in (int, float) or not 0 < timeout_s <= MAX_TIMEOUT):
            raise ValueError("typed_dispatch_invalid_scope")
        view_json = _input_view(training_only)
        train_sha = digest(json.loads(view_json)["training"])
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = start + timeout_s
        denied = False

        def check_decision(binding):
            proof = verify_applicability(store, binding, Task(**json.loads(view_json)), scope_ref)
            if proof is None:
                return None
            if (type(proof) is not Applicability or not all(_valid_ref(v) for v in asdict(proof).values())
                    or (proof.method_id, proof.plan_sha256, proof.method_applicability_sha256,
                        proof.task_scope_sha256, proof.training_sha256) != (
                            binding.method_id, binding.plan_hash, binding.applicability_sha256,
                            scope_ref, train_sha)):
                raise DispatchRevoked("typed_dispatch_applicability_binding_mismatch")
            return proof

        with source_check.transaction():
            source_check()
            try:
                binding = bind_descendant(store)
            except InheritanceDenied:
                return Offer("incumbent_no_verified_method")
            if type(binding) is not _Binding:
                raise DispatchRevoked("typed_dispatch_untrusted_method_binding")
            plan = binding.materialize()
            view = Task(**json.loads(view_json))
            if ((plan["input_type"], plan["output_type"]) != (view.input_type, view.output_type)):
                return Offer("incumbent_incompatible_shape")
            proof = check_decision(binding)
            if proof is None:
                return Offer("incumbent_no_proven_applicability")
            plan_json = canonical(plan)

        def current():
            nonlocal denied
            if denied:
                raise DispatchRevoked("typed_dispatch_revoked")
            try:
                with source_check.transaction():
                    source_check()
                    if canonical(binding.materialize()) != plan_json or check_decision(binding) != proof:
                        raise DispatchRevoked("typed_dispatch_scope_changed")
            except Exception as exc:
                denied = True
                raise DispatchRevoked("typed_dispatch_revoked") from exc

        guard = bound_source(current, source_check.transaction)
        problem = TrainingProblem("", "", view.input_type, view.output_type, tuple(view.training))
        try:
            async with asyncio.timeout_at(deadline):
                current()
                remaining = deadline-loop.time()
                if remaining <= 0:
                    raise TimeoutError
                receipt = await train_plan_worker(problem, json.loads(plan_json), source_check=guard,
                                                  timeout=min(MAX_TIMEOUT, remaining))
                current()
                if loop.time() >= deadline:
                    raise TimeoutError
        except (WorkerFailure, TimeoutError) as exc:
            # Recoverable algorithm timeout is optional; a wrapped source
            # refusal is sticky and cannot silently fall back under old scope.
            current()
            if isinstance(exc, TimeoutError) or str(exc) == "composition_worker_timeout":
                return Offer("incumbent_typed_training_timeout")
            raise
        measured = receipt["training"]
        if measured["plan_sha256"] != binding.plan_hash:
            raise DispatchRevoked("typed_dispatch_receipt_plan_changed")
        winner = measured["winner"]
        if winner is None:
            return Offer("incumbent_typed_training_abstained")
        nominee = winner["program"]
        validate(nominee, {})
        if (nominee["input_type"], nominee["output_type"]) != (view.input_type, view.output_type):
            raise DispatchRevoked("typed_dispatch_receipt_shape_changed")
        program_json = canonical(nominee)

        def materialize():
            current()
            return json.loads(program_json)

        return Offer("typed_training_nomination", Nomination(binding.method_id, binding.plan_hash,
                     digest(nominee), measured["attempts"], loop.time()-start, materialize))

    return nominate
