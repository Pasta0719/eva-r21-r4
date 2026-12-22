import pytest

from continuation_limits import supervisor_deadline, frames
from supervise_phase import _supervise_phase
from wsl_preview import _main


def test_hour_window_retains_relay_and_stop_budget():
    assert supervisor_deadline(3600)==3620
    assert frames(3620)==2048 and frames(720)==128


@pytest.mark.parametrize("window",[9,3661,3600.0,True])
def test_window_bounds(window):
    with pytest.raises(ValueError,match="preview_continuation_deadline"):
        supervisor_deadline(window)


def test_window_is_not_granted_to_other_roles():
    common=dict(argv=("/usr/bin/false",), role_executable="/usr/bin/false",
                home="/tmp", uid=1, gid=1, isolated=True, deadline=3620)
    with pytest.raises(ValueError,match="preview_invalid_phase"):
        _supervise_phase(**common)
    with pytest.raises(PermissionError,match="preview_continuation_requires_isolated_cognition_role"):
        _supervise_phase(**common,continuation_model=True)
    with pytest.raises(SystemExit) as exit:
        _main(["run","--duration-seconds","3600"])
    assert exit.value.code==2
