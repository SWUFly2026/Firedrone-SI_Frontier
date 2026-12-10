import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from measurement_report import parse_tof, summarize
from scene_runtime import Runtime
from sensor_diagnostics import grounded_ranges
from terminal_controls import ApprovalGate, TerminalControls


def packet(t, vx=1, yaw=0):
    return dict(event='telemetry_sample', monotonic=t, telemetry=dict(vgx=vx, vgy=0, yaw=yaw))


def marked(samples, start=0, end=.2):
    return [dict(event='measurement_begin', measurement=1, monotonic=start), *samples,
            dict(event='measurement_end', measurement=1, monotonic=end)]


@pytest.mark.parametrize('raw,expected', [('tof 500',50), ('tof 8190',None),
    ('tof 8191',None), ('tof 0',None), ('error',None), ('tof x',None), ('tof -1',None)])
def test_range_parser(raw, expected):
    assert parse_tof(raw) == expected


def test_nominal_speed_integration_is_path_not_position():
    report = summarize(marked([packet(0,10),packet(.1,10),packet(.2,10)]),1,20)
    assert report['estimated_path_cm'] == pytest.approx(20)
    assert report['path_error_cm'] == pytest.approx(0)
    assert report['metric_position_validated'] is False


def test_yaw_wrap():
    r = summarize(marked([packet(0,yaw=179),packet(.2,yaw=-179)]),1,expected_yaw_deg=2)
    assert r['yaw_error_deg'] == 0


def test_gap_disables_error_comparison():
    r = summarize(marked([packet(0),packet(1)],end=1),1,10)
    assert r['telemetry_gaps'] == 1 and r['path_error_cm'] is None


def test_boundary_missing_disables_comparison():
    r = summarize(marked([packet(.5),packet(.6)],end=1),1,10)
    assert r['measurement_boundary_gap'] and r['path_error_cm'] is None


def test_unmarked_reference_rejected():
    with pytest.raises(ValueError):
        summarize([packet(0)],expected_path_cm=40)


def test_incomplete_measurement_rejected():
    with pytest.raises(ValueError):
        summarize([dict(event='measurement_begin',measurement=1,monotonic=0)],1)


def test_marker_does_not_approve_flight():
    gate, stop, done, called = ApprovalGate(), threading.Event(), threading.Event(), []
    terminal = TerminalControls(gate,stop,done,called.append)
    gate.begin()
    for char in 'b\ne\n':
        terminal.feed(char)
    assert called == ['b','e'] and not gate.event.is_set() and not stop.is_set()


def test_runtime_markers_and_concurrent_json_log():
    rt = Runtime(None,{},SimpleNamespace())
    rt.journal = io.StringIO()
    rt.mark_measurement('b')
    rt.mark_measurement('b')
    threads = [threading.Thread(target=lambda:rt.log('sample',quiet=True)) for _ in range(10)]
    for t in threads: t.start()
    for t in threads: t.join()
    rt.mark_measurement('e')
    records = [json.loads(line) for line in rt.journal.getvalue().splitlines()]
    assert len(records) == 12
    assert all('monotonic' in r for r in records)
    assert records[-1]['measurement'] == 1


def test_grounded_range_worker_rejects_armed_mode_before_access():
    rt = SimpleNamespace(args=SimpleNamespace(arm=True,diagnostics=True))
    with pytest.raises(ValueError): grounded_ranges(rt)


def test_diagnostic_arm_rejected_before_import_or_connect():
    script = Path(__import__('scene_runtime').__file__)
    result = subprocess.run([sys.executable,str(script),'--diagnostics','--arm'],capture_output=True,text=True)
    assert result.returncode == 2
    assert 'cannot be combined' in result.stderr
