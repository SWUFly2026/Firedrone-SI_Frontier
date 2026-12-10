import threading
import io
import sys
from terminal_controls import ApprovalGate, TerminalControls


def setup():
    gate, stop, done = ApprovalGate(), threading.Event(), threading.Event()
    return gate, stop, TerminalControls(gate, stop, done)


def test_enter_approves_only_pending_prompt():
    gate, stop, terminal = setup()
    terminal.feed('\r')
    gate.begin()
    assert not gate.event.is_set()
    terminal.feed('\r')
    assert gate.event.is_set() and gate.answer and not stop.is_set()


def test_n_requires_enter_and_skips():
    gate, _, terminal = setup()
    gate.begin()
    terminal.feed('n')
    assert not gate.event.is_set()
    terminal.feed('\r')
    assert gate.event.is_set() and not gate.answer


def test_partial_old_answer_does_not_answer_new_prompt():
    gate, _, terminal = setup()
    gate.begin()
    terminal.feed('n')
    gate.cancel()
    gate.begin()
    terminal.feed('\r')
    assert not gate.event.is_set()


def test_landing_request_works_without_approval():
    for key in ('l', 'q'):
        gate, stop, terminal = setup()
        terminal.feed(key)
        terminal.feed('\r')
        assert stop.is_set() and not gate.event.is_set()


def test_invalid_text_does_not_approve():
    gate, _, terminal = setup()
    gate.begin()
    for char in 'yes\n':
        terminal.feed(char)
    assert not gate.event.is_set()


def test_auto_mode_terminal_eof_does_not_stop_mission(monkeypatch):
    gate, stop, terminal = setup()
    terminal.stop_on_eof = False
    monkeypatch.setattr(sys, 'stdin', io.StringIO(''))
    terminal.run()
    assert not stop.is_set() and gate.current() is None
