"""Python 3.12 call-entry evidence for a synthetic Daily run. Does not inspect arguments."""
import json,sys
from pathlib import Path
from collections import defaultdict
import pytest
root=Path.cwd()
seen=defaultdict(set)
cache={}
def enter(code,offset):
    path=code.co_filename
    if path not in cache:
        cache[path]=Path(path).relative_to(root).as_posix() if Path(path).is_relative_to(root/'work'/'EVA'/'eva') else None
    name=cache[path]
    if name:
        seen[name].add((code.co_firstlineno,code.co_qualname))

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    m=sys.monitoring
    tid=m.PROFILER_ID
    m.use_tool_id(tid,'eva-test')
    m.register_callback(tid,m.events.PY_START,enter)
    m.set_events(tid,m.events.PY_START)
    try:
        yield
    finally:
        m.set_events(tid,0)
        m.register_callback(tid,m.events.PY_START,None)
        m.free_tool_id(tid)
        with (root.parent/'trace3.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(test=item.nodeid,calls={k:sorted(v) for k,v in seen.items()})),file=f)
        seen.clear()
