"""No-recipe evaluator handoff. This neither issues nor modifies authority."""
from contextlib import contextmanager

from ..laboratory.guarded_input import TransactionalInput, bound_source
from . import founder_method_study
from .shadow_admission import _cohort_transaction, _cohort_store, _prepare_examples_locked


async def compare_founder(app, seal, plan, selection, *, protected_source,
                          approved_documents, cohort_sha256, founder_training, wall_seconds):
    """Reuse the isolated cohort's actual H2 selection and reference checks.

    Call only within the evaluator-owned cohort binding; protected_source must
    verify live independently provisioned authority, and raise on revocation.
    This has no code path from an ordinary EVA model action.
    """
    if not isinstance(protected_source, TransactionalInput) or _cohort_store(app) is app.store:
        raise PermissionError("founder_handoff_without_independent_custody")

    @contextmanager
    def transaction():
        with protected_source.transaction(), _cohort_transaction(app):
            yield

    with transaction():
        protected_source()
        tasks, _, witnesses, frozen_selection = _prepare_examples_locked(app, selection)
        protected_source()

    def current():
        protected_source()
        from .shadow_admission import _bind_selection_locked
        _bind_selection_locked(app, selection, expected_scope=frozen_selection)

    contract = dict(approved_documents=approved_documents, cohort_sha256=cohort_sha256,
                    source_witnesses=witnesses, founder_training=founder_training,
                    wall_seconds=wall_seconds, source_check=bound_source(current,transaction))
    frozen = founder_method_study.freeze(app.store,seal,plan,tasks,**contract)
    return await founder_method_study.observe(frozen,app.store,seal,plan,tasks,**contract)
