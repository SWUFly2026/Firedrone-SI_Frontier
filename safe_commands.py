"""Never repeat a motion command that may already have run.

djitellopy resends a control command whenever it gets no 'ok' - including when it got NO reply at all.
A lost reply does not mean a lost command: in a real run 'up 27' was answered by nothing for 7 s, was
sent again, and the drone climbed 54 cm (150 cm target, 170 cm measured). A reply that is an explicit
error (for example 'error Not joystick', which the drone sends while RC control is still active) means
the move was refused, so repeating it is safe and stays as it was.
"""
import time

MOTION_COMMANDS = ('up', 'down', 'left', 'right', 'forward', 'back', 'cw', 'ccw', 'go', 'curve', 'flip')
NO_REPLY_PREFIX = 'Aborting command'          # djitellopy's text when the response timeout ran out
NOT_JOYSTICK = 'not joystick'                 # refusal while a recent RC stream is still 'active' on the drone
JOYSTICK_WAIT_S = 1.0
JOYSTICK_WAITS = 6
TURN_COMMANDS = ('cw', 'ccw')
TURN_DONE_FRACTION = .5      # a turn counts as done when the IMU yaw moved at least this share of it


def install(tello, on_ack_lost=None):
    """Wrap tello.send_control_command on this instance; returns the same object."""
    original = tello.send_control_command

    def send_control_command(command, timeout=None):
        extra = {} if timeout is None else {'timeout': timeout}
        if command.split(' ', 1)[0] not in MOTION_COMMANDS:
            return original(command, **extra)
        response = 'max retries exceeded'
        attempt = waits = 0
        resent_turn = False
        while attempt < tello.retry_count:
            try:
                yaw_before = tello.get_yaw() if command.split(' ', 1)[0] in TURN_COMMANDS else None
            except Exception:
                yaw_before = None
            response = tello.send_command_with_return(command, **extra)
            if 'ok' in response.lower():
                return True
            if NOT_JOYSTICK in response.lower() and waits < JOYSTICK_WAITS:
                # Refused, so nothing moved: stay quiet for a second (no rc packets) and ask again. Four quick
                # retries in a row all failed in a real flight right after the hover lock's RC stream.
                waits += 1
                time.sleep(JOYSTICK_WAIT_S)
                continue
            attempt += 1
            if response.startswith(NO_REPLY_PREFIX):
                # No answer: the move most likely ran and only the reply was lost. Do not send it again - except
                # a turn the IMU shows did NOT happen (the drone ignored it while still in RC mode): stay quiet,
                # then send it once more.
                if on_ack_lost:
                    on_ack_lost(command)
                if yaw_before is not None and not resent_turn:
                    try:
                        time.sleep(JOYSTICK_WAIT_S)
                        want = float(command.split()[1])
                        moved = abs((tello.get_yaw()-yaw_before+180) % 360-180)
                        if moved < TURN_DONE_FRACTION*want:
                            resent_turn = True
                            attempt -= 1
                            continue
                    except Exception:
                        pass
                return True
            tello.LOGGER.debug("Command attempt #{} refused for command: '{}' ({})".format(attempt, command, response))
        tello.raise_result_error(command, response)
        return False

    tello.send_control_command = send_control_command
    return tello
