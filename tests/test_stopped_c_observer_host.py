from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from eva.kernel import canonical
from stopped_c_observer_host import FORMAT, _observed, run_stopped_observer
from matched_later_dispatch import ClosedResearchComparison
from deployment_material import _file_bytes
from wsl_warm_launch import _WarmStage


class ProtectedHost(unittest.TestCase):
    def fixture(self,root):
        path=Path(root)
        return _WarmStage(path/"package",path/"python",path/"python"/"bin"/"python",
                 path/"deps",23,24,path/"private",path/"trial",path/"trust",120)

    def test_new_exact_role_layout_no_private_evaluator_mounted(self):
        with TemporaryDirectory() as root:
            stage=self.fixture(root)
            argv=stage._argv(mode="observe-research-c")
            self.assertIn("--unshare-net",argv)
            self.assertEqual(argv[-2:],("/eva/operator/wsl_evaluator_entry.py","observe-research-c"))
            for name in ("request.json","capsule.json","retained.json"):
                i=argv.index("/observe-c-input/"+name)
                self.assertEqual(argv[i-2:i],("--ro-bind",str(stage.operator_root/"observe-research-c"/name)))
            for path in ("/observe-c-b","/observe-c-after"):
                self.assertEqual(argv[argv.index(path)-2],"--ro-bind")
            self.assertEqual(argv[argv.index("/observe-c-output")-2],"--bind")
            for key in ("signer.ed25519","cohort.sqlite","/operator-private","/trial","/trusted/matched-research.json"):
                self.assertNotIn(key,argv)
            with self.assertRaisesRegex(PermissionError,"preflight_required"):
                stage.role(mode="observe-research-c")

    def test_host_stages_then_calls_supervisor_without_emitting_success(self):
        class EndOfTest(RuntimeError):
            pass
        with TemporaryDirectory() as root:
            base=Path(root)
            def closed(path,raw):
                path.mkdir(mode=0o700,parents=True)
                db=path/"eva.sqlite"
                db.write_bytes(raw)
                db.chmod(0o600)
                d,s=path.stat(),db.stat()
                return (d.st_dev,d.st_ino),(s.st_dev,s.st_ino)
            cu,eg=os.geteuid(),os.getegid()
            private=base/"private"
            b_root=private/"matched-compare"/"after"
            closed(b_root,b"stopped B DB sentinel")
            cold_root=base/"cold"
            c_bytes=b"stopped C DB sentinel"
            cid,cdb=closed(cold_root,c_bytes)
            retained=base/"proof"
            proof=b"retained proof sentinel"
            retained.write_bytes(proof)
            capsule_path=base/"capsule"
            capsule_path.write_bytes(b"bound coarse capsule sentinel")
            a=SimpleNamespace(owner="one",original_install_sha256=sha256(proof).hexdigest(),
                              after_database_sha256=sha256(b"stopped B DB sentinel").hexdigest())
            comparison=ClosedResearchComparison(a,"6"*64,"inconclusive")
            pin=SimpleNamespace(owner="one",root_id=cid,db_id=cdb)
            cfg={"private":private,"founder_uid":cu+1,"evaluator_uid":cu,"evaluator_gid":eg,"cold_uid":cu}
            role=object()
            scope=object()
            commands=[]
            @contextmanager
            def capsule(*_,**kwargs):
                self.assertTrue(kwargs["live"]() and kwargs["stopped"]())
                yield capsule_path,sha256(capsule_path.read_bytes()).hexdigest()
            def read_fixture(path, *, uid, limit, private):
                self.assertEqual((path,uid,limit,private),(capsule_path,0,4096,False))
                return _file_bytes(path,uid=cu,limit=limit,private=private)
            def copy_fixture(*_,root,name,stopped,**__):
                self.assertTrue(stopped())
                did,db=closed(root/name,c_bytes)
                return {"root_id":list(did),"database_id":list(db),"database_sha256":sha256(c_bytes).hexdigest()}
            def fake_supervisor(**kw):
                commands.append(kw["argv"])
                self.assertIs(kw["authority_lookup"](scope),role)
                self.assertIsNone(kw["authority_lookup"](object()))
                self.assertTrue(kw["isolated"])
                self.assertIsNotNone(kw["stopped_lookup"]())
                staged=private/"observe-research-c"
                self.assertEqual({p.name for p in staged.iterdir()},
                                 {"after","out","request.json","capsule.json","retained.json"})
                self.assertEqual((staged/"retained.json").read_bytes(),proof)
                self.assertEqual((staged/"after"/"eva.sqlite").read_bytes(),c_bytes)
                raise EndOfTest("native runner intentionally not invoked")
            stage=self.fixture(root)
            warm=SimpleNamespace(preflight=lambda:None,
                role=lambda *,mode:SimpleNamespace(command=stage._argv(mode=mode),executable="/usr/bin/python3",
                               home="/",uid=cu,gid=eg,deadline=40))
            fds=(os.open(cold_root,os.O_RDONLY|os.O_DIRECTORY),os.open(retained,os.O_RDONLY))
            try:
                with (patch("stopped_c_observer_host._require_existing_lock"),
                      patch("wsl_preview._authority_lookup",return_value=lambda _:role),
                      patch("wsl_preview._idle",return_value=True),
                      patch("wsl_preview._role_uids",return_value=(cu,)),
                      patch("stopped_c_observer_host._pair",side_effect=copy_fixture),
                      patch("stopped_c_observer_host._file_bytes",side_effect=read_fixture),
                      patch("research_c_launch.capsule",side_effect=capsule),
                      patch("supervise_phase._supervise_phase",side_effect=fake_supervisor)):
                    with self.assertRaisesRegex(EndOfTest,"intentionally not invoked"):
                        run_stopped_observer(cfg,warm,pin=pin,cold_fd=fds[0],proof_fd=fds[1],
                                             comparison=comparison,role=role,scope=scope,live=lambda:True,lock_fd=4)
            finally:
                for fd in fds:
                    os.close(fd)
            self.assertEqual(len(commands),1)
            self.assertEqual(commands[0][-1],"observe-research-c")

    def test_parser_requires_matching_context_and_c_digest(self):
        uid="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        a=SimpleNamespace(request_sha256="1"*64,event=uid)
        proof=SimpleNamespace(anchor=a)
        record={"format":FORMAT,"capsule_sha256":"2"*64,"c_database_sha256":"3"*64,
                "witness":{"request":"1"*64,"event":uid,"session":"cognition-session:"+"4"*64,
                           "intent":"5"*64,"action":"calculate","witness_sha256":"6"*64}}
        self.assertEqual(_observed(canonical(record).encode(),proof,"2"*64,"3"*64),record)
        with self.assertRaisesRegex(PermissionError,"result_unbound"):
            _observed(canonical(record).encode(),proof,"2"*64,"f"*64)
        record["witness"]["request"]="f"*64
        with self.assertRaisesRegex(PermissionError,"result_unbound"):
            _observed(canonical(record).encode(),proof,"2"*64,"3"*64)
