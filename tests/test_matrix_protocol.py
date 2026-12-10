from types import SimpleNamespace
import pytest
from matrix_protocol import matrix_ack_ok
from classroom_person_runtime import ClassroomRuntime


@pytest.mark.parametrize('response',['matrix ok','mled ok',' MATRIX OK\r\n','matrix  ok'])
def test_known_success_acknowledgements(response):
    assert matrix_ack_ok(response)


@pytest.mark.parametrize('response',['error','matrix error','error matrix ok','matrix okay','ok','',None,b'matrix ok'])
def test_bad_or_ambiguous_acknowledgements_rejected(response):
    assert not matrix_ack_ok(response)


@pytest.mark.parametrize('response',['matrix ok','mled ok'])
def test_actual_signal_path_logs_success_and_completes(monkeypatch,response):
    import classroom_person_runtime as module
    clock=[0.]
    monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    sent=[]
    drone=SimpleNamespace(hover=lambda:None,tello=SimpleNamespace(
        send_read_command=lambda command:sent.append(command) or response))
    rt=ClassroomRuntime(drone,{},SimpleNamespace())
    rt.check=lambda:None
    logged=[]
    rt.log=lambda event,**data:logged.append((event,data))
    def wait(seconds):
        clock[0]+=seconds
        return False
    rt.stop=SimpleNamespace(wait=wait)
    rt.signal()
    assert sent==['EXT mled l r 2 EXIT']
    assert logged[0][0]=='exit_signal_ack' and logged[0][1]['response']==response
    assert rt.error is None and clock[0]>=3


def test_signal_still_rejects_device_error():
    rt=ClassroomRuntime(SimpleNamespace(hover=lambda:None,tello=SimpleNamespace(
        send_read_command=lambda command:'matrix error')),{},SimpleNamespace())
    with pytest.raises(RuntimeError,match='acknowledgement failed'):
        rt.signal()
