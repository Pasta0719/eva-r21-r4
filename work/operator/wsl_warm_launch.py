"""Immutable-launch builder for an already provisioned native WSL evaluator."""
from dataclasses import dataclass, field
import os
from pathlib import Path
import stat

from supervise_phase import _supervise_phase
from trial_sequence import _Launch

_ENTRY = "/eva/operator/wsl_evaluator_entry.py"
_DRAFT_MODES = frozenset(("draft-initial", "draft-initial-first", "draft-custody", "draft-trial"))
_REGISTER_MODE = "register-local-evaluator"
_PACK_MODES = frozenset(("pack-initial", "pack-trial", "pack-formal-founder-a", "review-formal-founder-a", "pack-automatic-initial", "pack-automatic-trial", "pack-automatic-followup-trial"))


def _trusted_path(path, *, leaf_uid=0, private=False, directory=False):
    """Immutable native paths only; no symlink or mutable parent substitution."""
    path = Path(path)
    if not path.is_absolute() or path == Path("/") or ".." in path.parts:
        raise PermissionError("preview_unpinned_launch_path")
    for ancestor in path.parents:
        st = ancestor.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
            raise PermissionError("preview_untrusted_launch_parent")
    st = path.lstat()
    if ((stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode) is False
            or st.st_uid != leaf_uid or st.st_mode & 0o022
            or (private and stat.S_IMODE(st.st_mode) != 0o700)
            or (not directory and st.st_nlink != 1)):
        raise PermissionError("preview_untrusted_launch_leaf")
    return str(path)


def _same_scope(a, b):
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


@dataclass(frozen=True)
class _WarmStage:
    package_root: Path
    python_prefix: Path
    python_executable: Path
    dependency_root: Path
    evaluator_uid: int
    evaluator_gid: int
    operator_root: Path
    trial_root: Path
    trust_root: Path
    deadline: int
    _passed: bool = field(default=False, init=False, repr=False)

    def _argv(self, *, mode):
        if mode not in {"probe", "pending", "pending-first", "pending-first-alt", "pending-research", "pending-followup", "reserve-followup", "continue-cognition", "observation-experience-project", "first-alternate-prepare", "first-alternate-commit", "observe", "observe-first", "prepare", "evaluate", "publish", "publish-research", "compare-later", "observe-research-c"} | _DRAFT_MODES | _PACK_MODES | {_REGISTER_MODE}:
            raise PermissionError("preview_invalid_warm_mode")
        cmd = ["/usr/bin/bwrap", "--unshare-user", "--unshare-pid", "--unshare-net",
               "--die-with-parent", "--clearenv", "--cap-drop", "ALL",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--dir", "/trusted"]
        if self.python_prefix != Path("/usr"):
            cmd += ["--ro-bind", str(self.python_prefix), str(self.python_prefix)]
        cmd += ["--ro-bind", str(self.package_root), "/eva",
                "--ro-bind", str(self.dependency_root), "/deps"]
        if mode=="review-formal-founder-a":
            cmd += ["--ro-bind",str(self.operator_root/"trial-inputs"),"/pack-input",
                    "--ro-bind",str(self.operator_root/"trial"),"/pack-output",
                    "--ro-bind",str(self.operator_root/"drafts"),"/drafts"]
        elif mode in _PACK_MODES:
            automatic = mode.startswith("pack-automatic-")
            source="trial" if mode in {"pack-automatic-followup-trial","pack-formal-founder-a"} else (
                mode.removeprefix("pack-").removeprefix("automatic-"))
            if not automatic:
                cmd += ["--ro-bind",str(self.operator_root/(source+"-inputs")),"/pack-input"]
            cmd += ["--bind",str(self.operator_root/source),"/pack-output",
                    "--bind",str(self.operator_root/"drafts"),"/drafts"]
        elif mode in _DRAFT_MODES:
            source = "initial" if mode in {"draft-initial","draft-initial-first"} else "trial"
            filename = "initial-cohort.sqlite" if source == "initial" else "cohort.sqlite"
            cmd += ["--ro-bind", str(self.trial_root), "/trial",
                    "--ro-bind", str(self.operator_root/source/filename), "/draft-cohort/"+filename,
                    "--bind", str(self.operator_root/"drafts"), "/drafts"]
        elif mode == _REGISTER_MODE:
            cmd += ["--ro-bind", str(self.trial_root), "/trial",
                    "--bind", str(self.operator_root/"trial"), "/operator-private",
                    "--bind", str(self.operator_root/"drafts"), "/drafts"]
        elif mode == "observe-research-c":
            root=self.operator_root/"observe-research-c"
            cmd += ["--dir","/observe-c-input"]
            for name in ("request.json","capsule.json","retained.json"):
                cmd += ["--ro-bind",str(root/name),"/observe-c-input/"+name]
            cmd += ["--ro-bind",str(self.operator_root/"matched-compare"/"after"),"/observe-c-b",
                    "--ro-bind",str(root/"after"),"/observe-c-after",
                    "--bind",str(root/"out"),"/observe-c-output"]
        elif mode == "compare-later":
            root=self.operator_root/"matched-compare"
            cmd += ["--dir","/matched-input","--ro-bind",str(root/"request.json"),"/matched-input/request.json",
                    "--ro-bind",str(root/"retained.json"),"/matched-input/retained.json",
                    "--ro-bind",str(root/"before"),"/matched-before","--ro-bind",str(root/"after"),"/matched-after",
                    "--bind",str(root/"out"),"/matched-output"]
        elif mode in {"pending-followup", "reserve-followup"}:
            base=self.operator_root/"trial"
            cmd += ["--ro-bind",str(self.trial_root),"/trial"]
            if mode == "pending-followup":
                cmd += ["--dir","/operator-private",
                        "--ro-bind",str(base/"operator.sqlite"),"/operator-private/operator.sqlite"]
            else:
                # The original directory persists SQLite's rollback journal.
                # All known non-ledger content is masked before the interpreter starts.
                cmd += ["--bind",str(base),"/operator-private"]
                for name in ("signer.ed25519","cohort.sqlite","incoming.json"):
                    cmd += ["--ro-bind","/dev/null","/operator-private/"+name]
            cmd += ["--ro-bind",str(base/"trial.json"),"/operator-private/trial.json"]
        elif mode in {"pending", "pending-first", "pending-first-alt", "pending-research"}:
            cmd += ["--ro-bind", str(self.trial_root), "/trial"]
        elif mode=="publish-research":
            cmd += ["--ro-bind",str(self.trial_root),"/trial",
                    "--bind",str(self.operator_root/"trial"),"/operator-private"]
            # These files exist for evaluate, but publication needs only the
            # public trial packet and read-only original ledger.
            for name in ("signer.ed25519","cohort.sqlite","incoming.json"):
                cmd += ["--ro-bind","/dev/null","/operator-private/"+name]
            for name in ("trial.json","operator.sqlite"):
                cmd += ["--ro-bind",str(self.operator_root/"trial"/name),"/operator-private/"+name]
        elif mode=="continue-cognition":
            cmd += ["--bind",str(self.trial_root),"/trial"]
        elif mode=="observation-experience-project":
            cmd += ["--dir","/operator-private","--ro-bind",str(self.operator_root/"initial"/"initial-first.json"),
                    "/operator-private/initial-first.json","--bind",str(self.trial_root),"/trial"]
        elif mode != "probe":
            first = mode in {"observe-first","first-alternate-prepare","first-alternate-commit"}
            source_access = "--ro-bind" if first else "--bind"
            cmd += [source_access, str(self.operator_root/("initial" if mode in {"observe","observe-first","first-alternate-prepare","first-alternate-commit"} else "trial")), "/operator-private",
                    "--bind", str(self.trial_root), "/trial"]
        cmd += ["--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8", "--chdir", "/tmp",
                str(self.python_executable), "-I", "-S", "-B", _ENTRY, mode]
        return tuple(cmd)

    def _founder_command(self, mode):
        cmd = list(self._argv(mode="probe"))
        cmd.remove("--unshare-net")
        cmd[-1] = mode
        return cmd

    def preflight_founder(self, uid, gid):
        if not self._passed or uid == self.evaluator_uid or gid == self.evaluator_gid:
            raise PermissionError("preview_distinct_founder_preflight_required")
        _supervise_phase(argv=tuple(self._founder_command("founder-probe")),
                         role_executable=str(self.python_executable), home="/",
                         uid=uid, gid=gid, isolated=False, local_founder=True, deadline=12)

    def founder(self, sources, profile, uid, gid, *, relay=False):
        """No evaluator mounts or UID; only fixed local LAMQ can be used."""
        if type(relay) is not bool or not self._passed or uid == self.evaluator_uid or gid == self.evaluator_gid:
            raise PermissionError("preview_distinct_founder_preflight_required")
        object.__setattr__(self, "_passed", False)
        from eva.perception.file_access import _linux_mounts
        _linux_mounts(sources)
        _linux_mounts(profile)
        _trusted_path(sources, leaf_uid=uid, private=True, directory=True)
        _trusted_path(profile, leaf_uid=uid, private=True, directory=True)
        if any(_same_scope(profile, p) for p in (self.operator_root, self.trial_root,
               self.trust_root, self.package_root, self.python_prefix, self.dependency_root, sources)):
            raise PermissionError("preview_founder_mount_overlap")
        cmd = (list(self._argv(mode="probe")) if relay else self._founder_command("founder"))
        if relay is True:
            cmd[-1] = "founder-relay"
        at = cmd.index("--setenv")
        cmd[at:at] = ["--bind",str(profile),"/trial","--ro-bind",str(sources),"/founder"]
        return _Launch(tuple(cmd),str(self.python_executable),"/",uid,gid,self.deadline)

    def alternate_model(self, uid, gid):
        """Use the reserved founder account in a profile-free local model role."""
        from first_alternate_model_channel import ENTRY, MODE
        if (not self._passed or type(uid) is not int or type(gid) is not int
                or uid<=0 or gid<=0 or uid==self.evaluator_uid or gid==self.evaluator_gid):
            raise PermissionError("preview_distinct_model_preflight_required")
        _trusted_path(self.package_root/"operator"/Path(ENTRY).name)
        object.__setattr__(self, "_passed", False)
        cmd=self._founder_command(MODE)
        cmd[-2]=ENTRY
        return _Launch(tuple(cmd),str(self.python_executable),"/",uid,gid,self.deadline)

    def _verify_public_paths(self):
        if (not self.python_executable.is_relative_to(self.python_prefix)
                or self.python_executable == self.python_prefix):
            raise PermissionError("preview_python_outside_pinned_prefix")
        for path in (self.package_root, self.dependency_root, self.python_prefix):
            _trusted_path(path, directory=True)
        _trusted_path(self.python_executable)
        for path in (self.package_root/"operator"/"wsl_evaluator_entry.py",
                     self.package_root/"operator"/"launch_ready.py"):
            _trusted_path(path)
        _trusted_path("/usr/bin/bwrap")

    def _verify_scope_names(self):
        # No metadata reads of protected inputs at preflight. Refuse obvious
        # mount overlap before exposing the public package to the probe.
        private = (self.operator_root, self.trial_root, self.trust_root)
        public = (self.package_root, self.python_prefix, self.dependency_root, Path("/usr"))
        if (not all(isinstance(p, Path) and p.is_absolute() and ".." not in p.parts
                    for p in (*private, *public))
                or type(self.evaluator_uid) is not int or self.evaluator_uid <= 0
                or type(self.evaluator_gid) is not int or self.evaluator_gid <= 0
                or any(_same_scope(x, y) for x in private for y in public)
                or any(_same_scope(x, y) for i,x in enumerate(private) for y in private[i+1:])):
            raise PermissionError("preview_warm_role_scope")

    def preflight(self):
        """Complete real interpreter readiness + wrapper/inner exit, no private binds."""
        from eva.learning.preview_operator_host import _native_users

        object.__setattr__(self, "_passed", False)
        self._verify_scope_names()
        if not _native_users() or os.geteuid() != 0 or os.getuid() != 0:
            raise PermissionError("preview_native_wsl_supervisor_required")
        self._verify_public_paths()
        _supervise_phase(argv=self._argv(mode="probe"), role_executable=str(self.python_executable),
                         home="/", uid=self.evaluator_uid, gid=self.evaluator_gid,
                         isolated=True, deadline=24)
        object.__setattr__(self, "_passed", True)

    def role(self, *, mode="evaluate"):
        """Only after preflight may the live command receive scoped mounts."""
        if mode not in {"pending", "pending-first", "pending-first-alt", "pending-research", "pending-followup", "reserve-followup", "continue-cognition", "observation-experience-project", "first-alternate-prepare", "first-alternate-commit", "observe", "observe-first", "prepare", "evaluate", "publish-research", "compare-later", "observe-research-c"} | _DRAFT_MODES | _PACK_MODES | {_REGISTER_MODE}:
            raise PermissionError("preview_invalid_warm_mode")
        if not self._passed:
            raise PermissionError("preview_warm_preflight_required")
        object.__setattr__(self, "_passed", False)
        self.verify_directory_permissions()
        from eva.perception.file_access import _linux_mounts
        if mode in _PACK_MODES:
            automatic = mode.startswith("pack-automatic-")
            review = mode=="review-formal-founder-a"
            source="trial" if mode in {"pack-automatic-followup-trial","pack-formal-founder-a",
                                       "review-formal-founder-a"} else (
                mode.removeprefix("pack-").removeprefix("automatic-"))
            dirs = (source,"drafts") if automatic else (source+"-inputs",source,"drafts")
            for name in dirs:
                root=self.operator_root/name
                _linux_mounts(root)
                info=root.lstat()
                if (not stat.S_ISDIR(info.st_mode) or info.st_uid!=self.evaluator_uid
                        or stat.S_IMODE(info.st_mode)!=0o700
                        or (name==source and not review and any(root.iterdir()))):
                    raise PermissionError("preview_untrusted_empty_pack_subscope")
        elif mode in _DRAFT_MODES:
            self._verify_draft_material(mode)
        elif mode == _REGISTER_MODE:
            self._verify_draft_material("draft-trial")
        elif mode == "observe-research-c":
            from eva.learning.preview_operator_host import _private_path
            root=self.operator_root/"observe-research-c"
            for sub in (root,root/"after",root/"out",self.operator_root/"matched-compare"/"after"):
                _linux_mounts(sub)
                _private_path(sub,evaluator=self.evaluator_uid,owner=self.evaluator_uid)
            if ({p.name for p in root.iterdir()}!={"request.json","capsule.json","retained.json","after","out"}
                    or any((root/"out").iterdir())):
                raise PermissionError("preview_observe_c_untrusted_inventory")
            for name in ("request.json","capsule.json","retained.json"):
                info=(root/name).lstat()
                if (not stat.S_ISREG(info.st_mode) or info.st_uid!=self.evaluator_uid
                        or info.st_gid!=self.evaluator_gid or info.st_nlink!=1 or info.st_mode&0o077):
                    raise PermissionError("preview_observe_c_untrusted_inventory")
        elif mode == "compare-later":
            from eva.learning.preview_operator_host import _private_path
            base=self.operator_root/"matched-compare"
            for sub in (base,base/"before",base/"after",base/"out"):
                _linux_mounts(sub)
                _private_path(sub,evaluator=self.evaluator_uid,owner=self.evaluator_uid)
            for item in (base/"request.json",base/"retained.json"):
                meta=item.lstat()
                if not stat.S_ISREG(meta.st_mode) or meta.st_uid!=self.evaluator_uid or meta.st_nlink!=1 or meta.st_mode & 0o077:
                    raise PermissionError("preview_matched_evaluator_scope_invalid")
        elif mode in {"pending-followup", "reserve-followup"}:
            base=self.operator_root/"trial"
            _linux_mounts(base)
            from eva.learning.preview_operator_host import _private_path
            _private_path(base,evaluator=self.evaluator_uid,owner=self.evaluator_uid)
            names={"trial.json","operator.sqlite"}
            if mode=="reserve-followup":
                names |= {"signer.ed25519","cohort.sqlite","incoming.json"}
                if {p.name for p in base.iterdir()}!=names:
                    raise PermissionError("preview_followup_old_ledger_not_closed")
            for name in names:
                item=base/name
                info=item.lstat()
                if (not stat.S_ISREG(info.st_mode) or info.st_uid!=self.evaluator_uid
                        or info.st_nlink!=1 or info.st_mode & 0o077
                        or any(os.path.lexists(str(item)+suffix)
                               for suffix in ("-wal","-shm","-journal",".recovery-required"))):
                    raise PermissionError("preview_unsealed_historical_trial")
        elif mode=="publish-research":
            base=self.operator_root/"trial"
            _linux_mounts(base)
            info=base.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid!=self.evaluator_uid
                    or stat.S_IMODE(info.st_mode)!=0o700):
                raise PermissionError("preview_research_publication_untrusted_inventory")
            names={"trial.json","operator.sqlite","signer.ed25519","cohort.sqlite","incoming.json"}
            if {path.name for path in base.iterdir()} != names:
                raise PermissionError("preview_research_publication_untrusted_inventory")
            for name in names:
                info=(base/name).lstat()
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1
                        or info.st_uid!=self.evaluator_uid or info.st_mode&0o077):
                    raise PermissionError("preview_research_publication_untrusted_inventory")
        elif mode=="observation-experience-project":
            grant=self.operator_root/"initial"/"initial-first.json"
            from eva.learning.preview_operator_host import _private_path
            _private_path(grant.parent,evaluator=self.evaluator_uid,owner=self.evaluator_uid)
            _linux_mounts(grant.parent)
            meta=grant.lstat()
            if (not stat.S_ISREG(meta.st_mode) or meta.st_uid!=self.evaluator_uid or meta.st_nlink!=1
                    or stat.S_IMODE(meta.st_mode)&0o077):
                raise PermissionError("preview_invalid_read_only_observation_grant")
        elif mode not in {"pending", "pending-first", "pending-first-alt", "pending-research", "continue-cognition"}:
            authority_home=self.operator_root/("initial" if mode in {"observe","observe-first","first-alternate-prepare","first-alternate-commit"} else "trial")
            _linux_mounts(authority_home)
            info=authority_home.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != self.evaluator_uid
                    or stat.S_IMODE(info.st_mode) != 0o700):
                raise PermissionError("preview_untrusted_operator_subscope")
        return _Launch(self._argv(mode=mode), str(self.python_executable),
                       str(self.trial_root), self.evaluator_uid, self.evaluator_gid, self.deadline)

    def _verify_draft_material(self, mode):
        from eva.perception.file_access import _linux_mounts

        source = "initial" if mode in {"draft-initial","draft-initial-first"} else "trial"
        filename = "initial-cohort.sqlite" if source=="initial" else "cohort.sqlite"
        for root in (self.operator_root/source, self.operator_root/"drafts"):
            _linux_mounts(root)
            info=root.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid!=self.evaluator_uid
                    or stat.S_IMODE(info.st_mode)!=0o700):
                raise PermissionError("preview_untrusted_draft_subscope")
        path=self.operator_root/source/filename
        info=path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid!=self.evaluator_uid or info.st_nlink!=1
                or info.st_mode & 0o277 or not 1<=info.st_size<=32*1024*1024
                or any(os.path.lexists(str(path)+s) for s in ("-wal","-shm","-journal",".recovery-required"))):
            raise PermissionError("preview_unsealed_input_cohort")

    def verify_directory_permissions(self):
        self._verify_scope_names()
        self._verify_public_paths()
        from eva.perception.file_access import _linux_mounts

        private = (self.operator_root, self.trial_root)
        _trusted_path(self.trust_root, directory=True)
        if self.trust_root.stat().st_mode & 0o111 != 0o111:
            raise PermissionError("preview_untraversable_public_authority")
        for leaf in self.trust_root.iterdir():
            if leaf.name == "later-sources":
                _trusted_path(leaf, directory=True)
                if leaf.stat().st_mode & 0o555 != 0o555:
                    raise PermissionError("preview_later_sources_not_readable")
                # Exact contents are verified in the cold role before indexing.
                continue
            if leaf.name == "scope-index.json":
                _trusted_path(leaf)
                if stat.S_IMODE(leaf.lstat().st_mode) != 0o644:
                    raise PermissionError("preview_research_scope_index_mode")
                continue  # Entrypoints independently verify its signed digest.
            if leaf.name not in {"current-evaluator.json", "later-task.json", "custodian.pub"}:
                raise PermissionError("preview_nondesignated_public_authority_file")
            _trusted_path(leaf)
            if leaf.stat().st_mode & 0o444 != 0o444:
                raise PermissionError("preview_public_authority_not_readable")
        for path in private:
            _linux_mounts(path)
            _trusted_path(path, leaf_uid=self.evaluator_uid, private=True, directory=True)
