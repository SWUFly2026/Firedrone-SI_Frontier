"""Velocity/heading dead reckoning for a cleared, bounded RC experiment.

NOT SLAM, not measured XY, not proof of exact return. Assumes measured horizontal
velocity is predominantly body-forward; large cross-track velocity aborts.
The configurable scale and body-forward telemetry axis require flight calibration.
"""
from dataclasses import dataclass
import math
import time
import threading
from angled_cruise import wrap


@dataclass(frozen=True)
class Motion:
    stamp: float
    yaw: float
    forward_cm_s: float
    lateral_cm_s: float


class MotionMeter:
    def __init__(self,tello,scale,max_speed,clock=time.monotonic):
        self.tello,self.scale,self.max_speed,self.clock=tello,scale,max_speed,clock
        self.previous=tello.get_current_state()
        self.motion=None

    def sample(self):
        now=self.clock()
        state=self.tello.get_current_state()
        if state is not self.previous:
            self.previous=state
            try: yaw,vx,vy=(float(state[k]) for k in ('yaw','vgx','vgy'))
            except (KeyError,ValueError,TypeError) as exc:
                raise RuntimeError('missing heading/velocity') from exc
            if not all(math.isfinite(v) for v in (yaw,vx,vy)):
                raise RuntimeError('invalid heading/velocity')
            # MEASURED on this drone (98 moving samples over all flight logs): vgx/vgy are
            # NOT body-frame. They are takeoff-frame velocities with reversed sign:
            #   (vgx, vgy) = -speed * (cos yaw, sin yaw)   (yaw clockwise from takeoff heading)
            # so forward-at-takeoff = -vgx and rightward = -vgy. Convert to the body-frame
            # (forward, right) that RouteEstimate expects, using the reported yaw.
            a=math.radians(yaw)
            gy,gx=-vx*self.scale,-vy*self.scale      # forward-at-takeoff, right-at-takeoff
            forward=gx*math.sin(a)+gy*math.cos(a)
            right=gx*math.cos(a)-gy*math.sin(a)
            self.motion=Motion(now,yaw,forward,right)
        if self.motion is None:
            return None
        if now-self.motion.stamp>.25:
            raise RuntimeError('telemetry stale')
        if math.hypot(self.motion.forward_cm_s,self.motion.lateral_cm_s)>self.max_speed:
            raise RuntimeError('measured speed outside calibration')
        return self.motion


class RouteEstimate:
    def __init__(self):
        self.x=self.y=self.distance=0.
        self.previous=None
        self.points=[(0.,0.)]

    def update(self,motion,record=True):
        if self.previous is not None:
            dt=motion.stamp-self.previous.stamp
            if dt==0: return
            # A state packet that arrives late (Wi-Fi, CPU load) makes two samples more than .25 s apart; the last
            # flight landed 4 s into the door crossing on that ('odometry observation gap'). Gaps up to 1.5 s are
            # integrated with the two end velocities (they change little in that time); a longer or backwards gap
            # is skipped without integrating instead of stopping the mission.
            if not 0<dt<=1.5:
                self.previous=motion
                return
            # Body axes must be experimentally checked for installed firmware.
            def world(m):
                a=math.radians(m.yaw)
                return (m.forward_cm_s*math.sin(a)+m.lateral_cm_s*math.cos(a),
                        m.forward_cm_s*math.cos(a)-m.lateral_cm_s*math.sin(a))
            a,b=world(self.previous),world(motion)
            dx,dy=((a[i]+b[i])*.5*dt for i in (0,1))
            self.x+=dx
            self.y+=dy
            self.distance+=math.hypot(dx,dy)
            if record and math.dist((self.x,self.y),self.points[-1])>=8:
                self.points.append((self.x,self.y))
        self.previous=motion

    def add_straight(self,cm,heading_deg):
        """Add a displacement the telemetry cannot see (slower than its 10 cm/s step)."""
        a=math.radians(heading_deg)
        steps=max(1,int(cm//8))
        for _ in range(steps):
            self.x+=cm/steps*math.sin(a)
            self.y+=cm/steps*math.cos(a)
            self.points.append((self.x,self.y))
        self.distance+=cm

    def reanchor(self,x,y):
        """Replace the estimated position (a vision fix) without counting it as travel."""
        self.x,self.y=x,y

    def end_segment(self):
        if math.dist((self.x,self.y),self.points[-1])>1:
            self.points.append((self.x,self.y))

    def reverse_waypoints(self):
        self.end_segment()
        return list(reversed(self.points[:-1]))

    def steering(self,target,motion,radius=3,cruise=False):
        dx,dy=target[0]-self.x,target[1]-self.y
        remaining=math.hypot(dx,dy)
        heading=math.degrees(math.atan2(dx,dy))
        error=wrap(heading-motion.yaw)
        if remaining<=radius: return (0,0,0,0),True
        # Never strafe or reverse blind: turn first when well off-axis. Measured on this
        # drone: rc forward <5 and rc yaw <~15 do nothing, and telemetry only registers
        # speeds in 10 cm/s steps, so use firm commands (rc 12 ~ 10 cm/s, rc 20 ~ 17 cm/s).
        yaw=0 if abs(error)<=4 else (1 if error>0 else -1)*max(15,min(40,round(abs(error)*1.2)))
        forward=0 if abs(error)>15 else (20 if cruise or remaining>40 else 12)
        return (0,forward,0,yaw),False


class RouteTracker:
    """Read-only telemetry worker also tracks drift during approvals/EXIT."""
    def __init__(self,tello,calibration,external_stop):
        self.meter=MotionMeter(tello,calibration.telemetry_scale_cm_s,calibration.max_speed_cm_s)
        self.route=RouteEstimate()
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.external_stop=external_stop
        self.error=None
        self.latest=None
        self.record=True
        self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):
        self.thread.start()
        return self

    def run(self):
        began=time.monotonic()
        stale_since=None
        try:
            while not self.stop.is_set() and not self.external_stop.is_set():
                try:
                    motion=self.meter.sample()
                except RuntimeError as exc:
                    # The drone's state stream stalled for a moment (the last flight ended on one such gap). Wait
                    # for it, do not integrate across the gap, and give up only after 1.5 s of silence.
                    if 'telemetry stale' not in str(exc): raise
                    now=time.monotonic()
                    stale_since=stale_since or now
                    if now-stale_since>1.5: raise
                    self.route.previous=None
                    self.stop.wait(.02)
                    continue
                stale_since=None
                if motion is not None:
                    with self.lock:
                        self.route.update(motion,record=self.record)
                        self.latest=motion
                elif time.monotonic()-began>1:
                    raise RuntimeError('no fresh telemetry for route origin')
                self.stop.wait(.02)
        except Exception as exc:
            self.error=repr(exc)
            self.external_stop.set()

    def snapshot(self):
        if self.error: raise RuntimeError(self.error)
        with self.lock:
            m=self.latest
            if m is None or time.monotonic()-m.stamp>.8:
                raise RuntimeError('route telemetry unavailable/stale')
            return m,(self.route.x,self.route.y),self.route.distance

    def add_straight(self,cm,heading_deg):
        with self.lock:
            self.route.add_straight(cm,heading_deg)

    def reanchor(self,x,y):
        with self.lock:
            self.route.reanchor(x,y)

    def begin_return(self):
        self.snapshot()
        with self.lock:
            self.record=False
            return self.route.reverse_waypoints()

    def steering(self,target,radius=3,cruise=False):
        self.snapshot()
        with self.lock:
            return self.route.steering(target,self.latest,radius,cruise)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        if self.thread.is_alive(): raise RuntimeError('route tracker did not stop')
