"""Focused checks of the new preparation path only (synthetic, not approvals)."""
from hashlib import sha256

import pytest

from research_formal_a_author import _POLICY, assemble, conforms_to_policy, draw_rows
from research_formal_material import inspect_a


def test_exact_independent_policy_is_required_before_sampling(monkeypatch):
    def unexpected():
        pytest.fail("material draw before checked independent policy")
    monkeypatch.setattr("research_formal_a_author.SystemRandom",unexpected)
    with pytest.raises(PermissionError,match="generation_policy_unapproved"):
        assemble(policy=_POLICY,approved_policy_sha256="0"*64,excluded_inputs=(),
                 still_independent=lambda:True)


def test_public_calibration_cases_never_pass_generation_or_review():
    from itertools import permutations

    for prior in permutations([2, -3, 0, -1]):
        assert not conforms_to_policy([prior],1)
    assert conforms_to_policy([[5, -3, 0, -1]],1)

    class Draw:
        values=iter((2,-3,0,-1,5,-3,0,-1))

        def randint(self,lo,hi):
            value=next(self.values)
            assert lo<=value<=hi
            return value

        def shuffle(self,row):
            row.reverse()

    assert list(draw_rows(1,set(),Draw()))==[[-1,0,-3,5]]


def test_single_partition_pack_input_shape_and_independent_verifier(tmp_path):
    # Exercise the serializer and independent check without an official draw.
    files=assemble(policy=_POLICY,approved_policy_sha256=sha256(_POLICY).hexdigest(),
                   excluded_inputs=(),still_independent=lambda:True)
    for name,body in files.items():
        path=tmp_path/name
        path.write_bytes(body)
        path.chmod(0o600)
    partition,counts=inspect_a(tmp_path,approved_source_sha256=sha256(files["sources.json"]).hexdigest(),
                               allowed_families=frozenset(("absolute_total","absolute_median")),
                               still_independent=lambda:True)
    assert len(partition)==40 and counts=={"training":16,"holdout":16,"replay":8}


def test_formal_packer_emits_native_source_witness(tmp_path,monkeypatch):
    import asyncio
    import json
    import os
    import cohort_pack

    roots={tag:tmp_path/tag for tag in ("INPUT","OUTPUT","DRAFTS")}
    for tag,path in roots.items():
        path.mkdir(mode=0o700)
        monkeypatch.setattr(cohort_pack,"_"+tag,path)
    files=assemble(policy=_POLICY,approved_policy_sha256=sha256(_POLICY).hexdigest(),
                   excluded_inputs=(),still_independent=lambda:True)
    fd=os.open(roots["INPUT"],os.O_RDONLY|os.O_DIRECTORY)
    try:
        for name,body in files.items():
            cohort_pack._write(fd,name,body,0o600)
    finally:
        os.close(fd)
    asyncio.run(cohort_pack._pack_cohort("pack-formal-founder-a"))
    manifest=(roots["DRAFTS"]/"trial.pack.json").read_bytes()
    witness=json.loads((roots["DRAFTS"]/"formal-founder-a.witness.json").read_bytes())
    assert witness["pack_sha256"]==sha256(manifest).hexdigest()
    assert witness["cohort_sha256"]==sha256((roots["OUTPUT"]/"cohort.sqlite").read_bytes()).hexdigest()
    assert len(witness["sources_sha256"])==64


def test_native_evaluator_dispatch_reaches_formal_pack_without_authority(monkeypatch):
    from types import SimpleNamespace
    import sys
    import cohort_pack
    import launch_ready
    import wsl_evaluator_entry as entry
    seen=[]
    class Socket:
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
    monkeypatch.setattr(entry,"os",SimpleNamespace(getuid=lambda:33,geteuid=lambda:33,
                                                  getgid=lambda:34,getegid=lambda:34))
    monkeypatch.setattr(entry,"socket",SimpleNamespace(socket=lambda **k:Socket()))
    monkeypatch.setattr(launch_ready,"_ready_then_wait",lambda s:seen.append("GO"))
    monkeypatch.setattr(sys,"path",list(sys.path))
    async def pack(mode):
        seen.append(mode)
    monkeypatch.setattr(cohort_pack,"_pack_cohort",pack)
    entry._main(["pack-formal-founder-a","11"])
    assert seen==["GO","pack-formal-founder-a"]
