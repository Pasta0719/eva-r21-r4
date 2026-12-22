"""Generic v3 capsule verification; no file open, authority, spend or score.

The protected host and evaluator must receive a previously authenticated
scope index and resolve the exact selected B leaf. Caller-held pins are not
read from the supplied corpus. This module does not establish independence,
corpus freshness or role identity. Call only inside the protected roles.
"""
from eva.dsl import TYPES, typecheck, validate
from eva.kernel import digest
from eva.learning import input_signature
from deployment_material import _data_json
from post_cold_attribution import blind_commitment
from prospective_scope_index import DOMAIN, ScopeLeaf, _commitment

FORMAT = "eva-preview-prospective-blind-corpus/1"
MAX_BYTES = 4096
_FIELDS = {"format", "task_scope", "training", "reservation", "inputs", "reference", "nonce"}
_REFERENCE = {"input_type", "output_type", "ast"}


def leaf_binding(index_sha256, leaf):
    """Same exact leaf witness bound by the existing applicability verifier."""
    if (type(leaf) is not ScopeLeaf or not all(map(_commitment,
            (index_sha256, leaf.task_scope, leaf.training, leaf.blind, leaf.reservation)))):
        raise PermissionError("preview_prospective_blind_invalid_leaf")
    return digest([DOMAIN, index_sha256, leaf.task_scope, leaf.training, leaf.blind, leaf.reservation])


def open_frozen_corpus(raw, *, index_sha256, leaf, expected_leaf_sha256, input_type, output_type):
    """Verify canonical bytes against outside pins; return only to evaluator.

    Expected leaf must come from the verified A policy and the actual eligible
    matched B scope, not from this envelope or an untrusted result. Existing
    comparison still checks source freshness, exposure, exact fixed scope,
    overlap with B sets, predeclared reference performance, and single use.
    """
    if (not _commitment(expected_leaf_sha256)
            or leaf_binding(index_sha256, leaf) != expected_leaf_sha256
            or type(input_type) is not str or input_type not in TYPES
            or type(output_type) is not str or output_type not in TYPES
            or type(raw) is not bytes or not 1 <= len(raw) <= MAX_BYTES):
        raise PermissionError("preview_prospective_blind_scope_required")
    try:
        record = _data_json(raw)
        if (set(record) != _FIELDS or record["format"] != FORMAT
                or (record["task_scope"], record["training"], record["reservation"]) !=
                   (leaf.task_scope, leaf.training, leaf.reservation)
                or not _commitment(record["nonce"])):
            raise ValueError
        inputs, reference = record["inputs"], record["reference"]
        if (type(inputs) is not list or not 2 <= len(inputs) <= 4
                or any(not typecheck(x, input_type) for x in inputs)
                or len({input_signature(x) for x in inputs}) != len(inputs)
                or type(reference) is not dict or set(reference) != _REFERENCE
                or (reference["input_type"], reference["output_type"]) != (input_type, output_type)):
            raise ValueError
        validate(reference, {})  # No installed skill or model is the reference.
        if blind_commitment(inputs, reference, nonce=record["nonce"]) != leaf.blind:
            raise ValueError
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError, UnicodeError) as exc:
        raise PermissionError("preview_prospective_blind_corpus_unbound") from None
    return inputs, reference, record["nonce"]
