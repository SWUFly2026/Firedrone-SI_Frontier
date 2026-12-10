"""Line-based terminal approvals; never blocks the OpenCV display thread."""
import os
import sys
import threading


class ApprovalGate:
    def __init__(self):
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.token = 0
        self.pending = False
        self.answer = False

    def begin(self):
        with self.lock:
            self.token += 1
            self.pending = True
            self.answer = False
            self.event.clear()
            return self.token

    def current(self):
        with self.lock:
            return self.token if self.pending else None

    def submit(self, token, approved):
        with self.lock:
            if not self.pending or token != self.token:
                return False
            self.pending = False
            self.answer = approved
            self.event.set()
            return True

    def cancel(self):
        with self.lock:
            self.pending = False


class TerminalControls:
    def __init__(self, gate, stop, done, on_measurement=None, on_snapshot=None,
                 stop_on_eof=True):
        self.gate, self.stop, self.done = gate, stop, done
        self.on_measurement = on_measurement
        self.on_snapshot = on_snapshot
        self.stop_on_eof = stop_on_eof
        self.buffer = ''
        self.token = None

    def feed(self, char):
        if char == '\x03':
            self.stop.set()
            return
        if char in ('\r', '\n'):
            token = self.token if self.buffer else self.gate.current()
            command = self.buffer.strip().lower()
            self.buffer, self.token = '', None
            if command in ('l', 'q'):
                self.stop.set()
                print('\n[TERMINAL] Stop/landing requested.', flush=True)
            elif command in ('b', 'e') and self.on_measurement:
                self.on_measurement(command)
            elif command == 's' and self.on_snapshot:
                self.on_snapshot()
            elif command in ('', 'n'):
                accepted = self.gate.submit(token, command == '')
                print('\n[TERMINAL] ' + ('Approved.' if accepted and command == '' else
                      'Skipped.' if accepted else 'No matching approval pending.'), flush=True)
            else:
                print('\n[TERMINAL] Enter=approve, n+Enter=skip, l/q+Enter=stop, s+Enter=raw snapshot (preview).', flush=True)
        elif char in ('\b', '\x7f'):
            self.buffer = self.buffer[:-1]
        else:
            if not self.buffer:
                self.token = self.gate.current()
            self.buffer += char

    def run(self):
        try:
            if os.name == 'nt' and sys.stdin.isatty():
                import msvcrt
                while not self.stop.is_set() and not self.done.is_set():
                    if not msvcrt.kbhit():
                        self.stop.wait(.03)
                        continue
                    char = msvcrt.getwch()
                    if char in ('\x00', '\xe0'):
                        msvcrt.getwch()  # function/arrow key suffix
                        continue
                    msvcrt.putwch('\n' if char == '\r' else char)
                    self.feed(char)
            else:
                # Daemon reader: EOF requests stop; it is not joined during
                # shutdown because readline can wait for an unfinished line.
                while not self.stop.is_set() and not self.done.is_set():
                    line = sys.stdin.readline()
                    if not line:
                        if self.stop_on_eof:
                            self.stop.set()
                        break
                    for char in line:
                        self.feed(char)
        except (OSError, ValueError):
            self.stop.set()
