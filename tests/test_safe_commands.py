import logging

import pytest

from safe_commands import install

NO_REPLY = "Aborting command '{}'. Did not receive a response after 7 seconds"


class FakeTello:
    """The three djitellopy members install() relies on."""
    LOGGER = logging.getLogger('fake-tello')

    def __init__(self, replies, retry_count=3):
        self.replies = list(replies)
        self.retry_count = retry_count
        self.sent = []
        self.errors = []

    def send_command_with_return(self, command, timeout=7):
        self.sent.append((command, timeout))
        reply = self.replies.pop(0)
        return NO_REPLY.format(command) if reply == 'NO_REPLY' else reply

    def raise_result_error(self, command, response):
        self.errors.append((command, response))
        raise RuntimeError(f'{command}: {response}')

    def send_control_command(self, command, timeout=7):          # the original djitellopy behaviour
        response = 'max retries exceeded'
        for _ in range(self.retry_count):
            response = self.send_command_with_return(command, timeout=timeout)
            if 'ok' in response.lower():
                return True
        self.raise_result_error(command, response)


def test_a_motion_command_with_no_reply_is_not_sent_again():
    """Real run: 'up 27' got no reply, was repeated, and the drone climbed twice."""
    lost = []
    tello = install(FakeTello(['NO_REPLY', 'ok']), lost.append)
    assert tello.send_control_command('up 27') is True
    assert [c for c, _ in tello.sent] == ['up 27']                # exactly one transmission
    assert lost == ['up 27']                                      # and it is reported


def test_a_refused_motion_command_is_still_retried():
    tello = install(FakeTello(['error Not joystick', 'error Not joystick', 'ok']))
    assert tello.send_control_command('forward 40') is True
    assert len(tello.sent) == 3


def test_repeated_refusals_still_raise():
    tello = install(FakeTello(['error Not joystick'] * 3))
    with pytest.raises(RuntimeError, match='Not joystick'):
        tello.send_control_command('ccw 90')
    assert len(tello.sent) == 3


@pytest.mark.parametrize('command', ['up 27', 'down 20', 'left 20', 'right 20', 'forward 200', 'back 30',
                                     'cw 90', 'ccw 24', 'go 20 0 0 10', 'flip f'])
def test_every_motion_verb_gets_the_policy(command):
    tello = install(FakeTello(['NO_REPLY']))
    assert tello.send_control_command(command) is True and len(tello.sent) == 1


@pytest.mark.parametrize('command', ['takeoff', 'land', 'speed 10', 'streamon', 'command'])
def test_other_commands_keep_the_original_retry_behaviour(command):
    tello = install(FakeTello(['NO_REPLY', 'ok']))
    assert tello.send_control_command(command, timeout=20) is True
    assert [t for _, t in tello.sent] == [20, 20]                 # sent again, with the caller's timeout


def test_the_timeout_is_passed_through_for_motion_commands():
    tello = install(FakeTello(['ok']))
    tello.send_control_command('forward 40', timeout=30)
    assert tello.sent == [('forward 40', 30)]
