import json
import os
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'work/growth'))
import run_growth as g


def test_model_timestamp(tmp_path, monkeypatch):
    row = {'id': g.MODEL, 'context_length': 8192, 'owned_by': 'lamq', 'created': 1}
    monkeypatch.setattr(g, 'upstream', lambda *a: (200, None, json.dumps({'data':[row]}).encode(), None))
    first = g.model(tmp_path)
    row['created'] = 2
    assert g.model(tmp_path) == first
    assert json.loads((tmp_path/'model-preflight/2.raw').read_bytes())['data'][0]['created'] == 2
    row['owned_by'] = 'other'
    assert g.model(tmp_path) != first
    row['context_length'] = 4096
    with pytest.raises(g.Blocked): g.model(tmp_path)


def test_staged_inputs(tmp_path):
    (tmp_path/'a.txt').write_bytes(b'abc')
    cmd = ['bwrap','--tmpfs','/inputs','--','python']
    with g.staged_inputs(cmd,tmp_path) as (actual, opts):
        fd, = opts['pass_fds']
        assert os.read(fd,3) == b'abc'
        assert actual == cmd[:3]+['--file',str(fd),'/inputs/a.txt','--remount-ro','/inputs']+cmd[3:]
    with pytest.raises(OSError): os.fstat(fd)
    (tmp_path/'link').symlink_to(tmp_path/'a.txt')
    with pytest.raises(OSError):
        with g.staged_inputs(cmd,tmp_path): pass


def test_hardlink_rejected(tmp_path):
    (tmp_path/'a').write_bytes(b'a')
    os.link(tmp_path/'a',tmp_path/'b')
    with pytest.raises(g.Blocked):
        with g.staged_inputs(['bwrap','--tmpfs','/inputs','--','python'],tmp_path): pass
