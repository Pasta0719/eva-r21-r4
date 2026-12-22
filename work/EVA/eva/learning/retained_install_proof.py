"""Embedding-only adapter for installed evidence; not pending authorization."""
from dataclasses import dataclass
from sqlite3 import Error as SQLiteError

from eva.kernel import digest
from .independent_method_outcome_receipt import ExpectedOutcome, _verify_retained_install_receipt
from .typed_method_inheritance import _InstallLink, _seal, INSTALL, METHOD, SCOPE


@dataclass(frozen=True)
class ProtectedInstall:
    link: _InstallLink
    expected: ExpectedOutcome
    raw: bytes
    signature: bytes


def installed_verifier(*, protected_lookup, current_evaluator):
    """Build the installed callback for evaluator_seam, never its parent callback.

    protected_lookup(proof_ref) is a synchronous read-only lookup in a verified
    host snapshot, NOT a read of stored EVA claims or an RPC inside the Store
    transaction. Its immutable entry was independently corroborated at install
    and binds the exact candidate, authority and child. Never seed this snapshot
    from the receipt or restored EVA data. current_evaluator(expected) supplies
    the currently authorized role for that scope, not authority from the entry.
    """
    if not callable(protected_lookup) or not callable(current_evaluator):
        raise TypeError("typed_retained_protected_lookup_required")

    def verify(store, seal, owner, parent):
        try:
            with store.transaction():
                seal = _seal(seal)
                entry = protected_lookup(seal.proof_ref)
                if type(entry) is not ProtectedInstall or type(entry.expected) is not ExpectedOutcome:
                    return False
                link, expected = entry.link, entry.expected
                if type(link) is not _InstallLink or link.seal != seal:
                    return False
                method_id = digest([SCOPE, seal.plan_hash, seal.applicability_sha256])
                if (link.method_id != method_id or (link.owner, link.evaluated_parent) != (owner,parent)
                        or (expected.owner,expected.evaluated_parent,expected.parent_pointer_epoch,
                            expected.local_admission_epoch,expected.plan_hash,expected.intent_hash,
                            expected.applicability_sha256,expected.protocol_precommit,expected.measurement_sha256)
                           != (owner,parent,link.parent_epoch,link.admission_epoch,seal.plan_hash,
                               seal.intent_hash,seal.applicability_sha256,seal.protocol_ref,seal.evidence_sha256)):
                    return False
                record = store.get("operational",INSTALL+method_id,{})
                method = store.get("operational",METHOD+method_id,{})
                if (record.get("ancestor") != link.installed_child or record.get("owner") != owner
                        or record.get("evaluated_parent") != parent or record.get("_local_experience") is not True
                        or method.get("id") != method_id):
                    return False
                receipt = _verify_retained_install_receipt(
                    store,entry.raw,entry.signature,expected=expected,selected_plan=method.get("plan"),
                    current_evaluator=lambda: current_evaluator(expected),original_parent=parent)
                return bool(receipt is not None and receipt.signed_receipt_sha256 == seal.proof_ref
                            and protected_lookup(seal.proof_ref) == entry
                            and store.get("operational",INSTALL+method_id,{}) == record
                            and store.get("operational",METHOD+method_id,{}) == method)
        except (ValueError,TypeError,AttributeError,KeyError,OverflowError,RuntimeError,SQLiteError):
            return False

    return verify


def _retained_startup(*, protected_lookup, current_evaluator, verify_applicability):
    """Build installed-only boot trust from externally corroborated host readers."""
    from .typed_method_dispatch import _TrustedStartup
    from .typed_method_inheritance import evaluator_seam

    if not callable(verify_applicability):
        raise TypeError("typed_retained_applicability_required")
    installed = installed_verifier(protected_lookup=protected_lookup,
                                   current_evaluator=current_evaluator)
    # Installed evidence is never a pending receipt. The seam cannot
    # authorize another adoption from this boot configuration.
    lineage = evaluator_seam(verify_pending=lambda *_: None,
                             verify_installed=installed)
    return _TrustedStartup(lineage, verify_applicability)
