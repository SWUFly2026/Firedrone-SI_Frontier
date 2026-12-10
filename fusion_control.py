"""Single response-command owner and expiring, independently refreshed RC lease."""
import threading
import time
from runtime_core import Latest
from person_fusion import RangeSample


class ToFPoller:
    # Only RC (no acknowledgement) may coexist with this worker. Stop/join it
    # BEFORE takeoff/land/matrix/any other command expecting a response.
    def __init__(self,tello,clock=time.monotonic):
        self.tello,self.clock=tello,clock
        self.latest=Latest()
        self.stop=threading.Event()
        self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):
        self.thread.start()
        return self

    def run(self):
        sequence=0
        bad=0
        slow=0
        try:
            while not self.stop.is_set():
                began=self.clock()
                # Integer seconds required by installed DJITelloPy type checks.
                # RC watchdog does NOT wait for this call (stale cutoff .3s).
                raw=self.tello.send_command_with_return('EXT tof?',timeout=1)
                ended=self.clock()
                parts=raw.split()
                if len(parts)!=2 or parts[0]!='tof' or not parts[1].lstrip('-').isdigit():
                    # A stray/misrouted reply ('unknown command: tof') happens under heavy RC
                    # traffic. Publish an INVALID sample (consumers hold) and only give up
                    # after repeated failures.
                    bad+=1
                    sequence+=1
                    self.latest.put(RangeSample(sequence,began,ended,None))
                    if bad>=3:
                        raise RuntimeError('unexpected ToF reply x3; reconnect before retry: '+repr(raw))
                    self.stop.wait(.1)
                    continue
                bad=0
                mm=int(parts[1])
                sequence+=1
                self.latest.put(RangeSample(sequence,began,ended,None if mm<=0 else float('inf') if mm>=8190 else mm/10))
                # A late reply is still published; every consumer rejects a sample that is stale or whose
                # round trip was too long and holds still meanwhile. One slow answer must not end the flight;
                # only a run of them means the link is really bad.
                if ended-began>.25:
                    slow+=1
                    if slow>=5:
                        raise RuntimeError('ToF request exceeded .25s freshness budget 5 times in a row')
                else:
                    slow=0
                self.stop.wait(.1)
        except Exception as exc:
            self.error=repr(exc)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError('ToF worker did not stop; response channel still occupied')


class RcLease:
    """No blind keepalive: commands expire if perception/control stalls.

    Software scheduling and UDP delivery are NOT a hardware emergency stop.
    Worker is the only RC sender while active; close joins before other control.
    """
    def __init__(self,send,external_stop,clock=time.monotonic):
        self.send,self.external_stop,self.clock=send,external_stop,clock
        self.lock=threading.Lock()
        self.command=(0,0,0,0)
        self.expires=0.
        self.stop=threading.Event()
        self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):
        self.thread.start()
        return self

    def update(self,command,valid_until):
        # lr <=12, ud <=35 (climb/descent to a person's chest height), forward <=30 (far cruise), yaw <=60.
        if len(command)!=4 or any(type(v) is not int for v in command) \
                or abs(command[0])>12 or abs(command[2])>35 or abs(command[1])>30 or abs(command[3])>60:
            raise ValueError('bounded integer RC channels required')
        with self.lock:
            self.command=tuple(command)
            self.expires=min(valid_until,self.clock()+.12)

    def current(self):
        with self.lock:
            if self.external_stop.is_set() or self.stop.is_set() or self.clock()>=self.expires:
                return (0,0,0,0)
            return self.command

    def run(self):
        try:
            while not self.stop.is_set():
                self.send(*self.current())
                self.stop.wait(.05)
        except Exception as exc:
            self.error=repr(exc)
            self.external_stop.set()
        finally:
            try: self.send(0,0,0,0)
            except Exception as exc: self.error=repr(exc)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        if self.thread.is_alive():
            raise RuntimeError('RC sender did not stop')
