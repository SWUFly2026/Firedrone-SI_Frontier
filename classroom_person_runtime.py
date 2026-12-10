"""Supervised classroom experiment, not door entry or autonomous evacuation.

50 cm is a lower abort limit, NOT a guaranteed body-to-human distance. Commands
reserve 20 cm extra margin; nominal stopping band is 70..90 cm. One stationary
participant, clear surveyed floor/flight corridor, guards and an operator required.
"""
import math
import time
from scene_runtime import Runtime, main, MOTION_MAX_AGE
from runtime_core import same_box, centered
from person_readiness import PersonReadiness
from matrix_protocol import matrix_ack_ok

MIN_PERSON_CM = 50
BRAKE_MARGIN_CM = 20
STEP_CM = 20
MAX_VALID_TOF_CM = 120


def approach_step(range_cm):
    if range_cm is None or not math.isfinite(range_cm) or not 0 < range_cm <= MAX_VALID_TOF_CM:
        raise RuntimeError('range unknown/outside validated envelope; no approach')
    if range_cm < MIN_PERSON_CM + BRAKE_MARGIN_CM:
        raise RuntimeError('person/obstacle too near; stop rather than blind retreat')
    return STEP_CM if range_cm >= MIN_PERSON_CM+BRAKE_MARGIN_CM+STEP_CM else 0


class ClassroomRuntime(Runtime):
    @staticmethod
    def configure_parser(p):
        p.add_argument('--approach-limit-cm',type=int,default=60,
                       help='bounded total approach, 20..100 cm; not distance to person')
        p.add_argument('--extra-up-cm',type=int,default=0,
                       help='optional ascent after takeoff; default 0, otherwise 20..60')
        p.add_argument('--signal-only',action='store_true',help='grounded person detection and matrix test')
        p.add_argument('--person-wait-seconds',type=int,default=30,
                       help='grounded startup wait for 3 distinct consistent person observations (5..60s)')

    @staticmethod
    def validate_args(p,args):
        if args.signal_only and args.arm:
            p.error('--signal-only cannot be combined with --arm')
        if args.diagnostics:
            p.error('use scene_runtime.py for --diagnostics')
        if not 20 <= args.approach_limit_cm <= 100 or args.approach_limit_cm%20:
            p.error('--approach-limit-cm must be 20,40,60,80,100')
        if args.extra_up_cm != 0 and not 20 <= args.extra_up_cm <= 60:
            p.error('--extra-up-cm must be 0 or 20..60')
        if not 5 <= args.person_wait_seconds <= 60:
            p.error('--person-wait-seconds must be 5..60')

    def wait_for_person(self):
        # Grounded setup only. Flight still uses strict target() checks.
        gate=PersonReadiness()
        deadline=time.monotonic()+getattr(self.args,'person_wait_seconds',30)
        next_log=0.
        while time.monotonic()<deadline:
            self.check()
            now=time.monotonic()
            result=self.results.get()
            fresh=bool(result and result.usable(now,self.after,min(self.args.max_age,MOTION_MAX_AGE)))
            count=len(result.people) if fresh else None
            ready=gate.update(result,now,self.after,min(self.args.max_age,MOTION_MAX_AGE))
            self.state=f'WAIT_PERSON count={count} stable={gate.votes}/3'
            if ready:
                self.log('person_ready',people_count=1,distinct_frames=gate.votes,
                         stationary_verified=False)
                return result,result.people[0]
            if now>=next_log:
                self.log('waiting_for_person',people_count=count,stable_frames=gate.votes,
                         remaining_seconds=max(0,round(deadline-now)))
                next_log=now+1.
            if self.stop.wait(.03): raise RuntimeError('stop requested during person setup')
        raise RuntimeError('person setup timeout: need 3 fresh frames with exactly one consistent person')

    def fresh(self,result):
        self.check()
        if not result.usable(time.monotonic(),self.after,min(self.args.max_age,MOTION_MAX_AGE)):
            raise RuntimeError('person observation expired; motion inhibited')

    def target(self,previous=None):
        result=self.observe()[0]
        if len(result.people)!=1:
            raise RuntimeError(f'need exactly one visible participant; detected={len(result.people)}')
        box=result.people[0]
        if previous is not None and not same_box(previous,box):
            raise RuntimeError('person association lost; no target switching')
        return result,box

    def ranges(self):
        self.drone.hover()
        values=[]
        for _ in range(2):
            self.check()
            value=self.drone.read_tof_cm()
            if value is None or not math.isfinite(value) or not 0<value<=MAX_VALID_TOF_CM:
                raise RuntimeError('ToF unavailable; no blind approach/return')
            values.append(value)
        if abs(values[0]-values[1])>10:
            raise RuntimeError('ToF unstable; participant/obstacle may be moving')
        return min(values)

    def advance(self,cm,record=True):
        # Only call AFTER the relevant person/return freshness and range gates.
        self.check()
        self.drone.move_forward_cm(cm)
        a=math.radians(self.pose[2])
        self.pose[0]+=cm*math.sin(a)
        self.pose[1]+=cm*math.cos(a)
        if record: self.route.append(('forward',cm))
        self.log('classroom_step',commanded_cm=cm,recorded=record,
                 position_quality='command_estimate_not_measured_position')
        self.barrier()

    def approach(self):
        self.state='CLASSROOM_PERSON_APPROACH'
        moved,turns=0,0
        previous=None
        for _ in range(12):
            result,box=self.target(previous)
            height,width=result.frame.image.shape[:2]
            if not centered(box,width,.06):
                if turns>=4: raise RuntimeError('person centering limit')
                self.fresh(result)
                self.yaw(10 if (box[0]+box[2])/2>width/2 else -10)
                turns+=1
                previous=box
                continue
            # Approximate camera-center/ToF association; NOT calibrated fusion.
            if not box[0]<width/2<box[2] or not box[1]<height/2<box[3]:
                raise RuntimeError('person does not cover forward sensor view; adjust setup on ground')
            if result.obstacles:
                raise RuntimeError('other detected surfaces in approach view')
            distance=self.ranges()
            self.fresh(result) # range query may have made the observation stale
            step=approach_step(distance)
            self.log('person_range_gate',tof_cm=distance,step_cm=step,
                     lower_limit_cm=MIN_PERSON_CM,extra_margin_cm=BRAKE_MARGIN_CM)
            if not step: return
            if moved+step>self.args.approach_limit_cm:
                raise RuntimeError('approach distance budget exhausted before signal position')
            self.advance(step)
            moved+=step
            previous=box
        raise RuntimeError('approach iteration limit')

    def signal(self):
        self.state='MATRIX_SIGNAL'
        self.drone.hover()
        # Test participants remain still: do not tell them to follow on this test.
        # The TT occasionally answers a command with someone else's/garbled reply
        # ('unknown command: matrix', seen like 'unknown command: tof'). Showing EXIT again is
        # harmless, so retry before treating it as a failure.
        response=None
        for attempt in range(1,4):
            response=self.drone.tello.send_read_command('EXT mled l r 2 EXIT')
            if matrix_ack_ok(response): break
            self.log('exit_signal_retry',attempt=attempt,response=response)
            if self.stop.wait(.4): raise RuntimeError('signal interrupted')
        else:
            raise RuntimeError('matrix acknowledgement failed: '+repr(response))
        self.log('exit_signal_ack',response=response,person_exit_verified=False)
        deadline=time.monotonic()+getattr(self.args,'exit_seconds',3)
        while time.monotonic()<deadline:
            self.check()
            if self.stop.wait(.05): raise RuntimeError('signal interrupted')

    def return_to_start(self):
        self.state='CLASSROOM_RETURN_ESTIMATE'
        actions=list(self.route)
        # Face reverse travel so forward camera/ToF can inspect it. Keep this
        # reverse heading across consecutive steps, rather than turn at each one.
        translated=any(kind=='forward' for kind,_ in actions)
        if translated:
            self.yaw(90,record=False)
            self.yaw(90,record=False)
        for kind,value in reversed(actions):
            if kind=='yaw':
                self.yaw(-value,record=False)
            elif kind=='forward':
                result=self.observe()[0]
                if result.people or result.obstacles:
                    raise RuntimeError('return view contains person/obstacle; no detour')
                distance=self.ranges()
                self.fresh(result)
                if distance<value+60:
                    raise RuntimeError('return clearance insufficient')
                self.advance(value,record=False)
            else:
                raise RuntimeError('unsupported classroom route action')
        if translated:
            self.yaw(90,record=False)
            self.yaw(90,record=False)
        self.route.clear()
        self.log('classroom_return_complete',exact_position_verified=False,person_exit_verified=False)

    def mission(self):
        airborne=False
        try:
            if not self.args.arm and not self.args.signal_only:
                self.state='CLASSROOM PREVIEW ONLY'
                self.stop.wait()
                return
            self.wait_for_person()
            if self.args.signal_only:
                if self.approval('Grounded matrix EXIT test; props stopped, participant stays still'):
                    self.after=time.monotonic() # no re-use of pre-approval observations
                    self.wait_for_person()
                    self.signal()
                return
            reason=('TAKEOFF: guards on, clear ceiling/rotation area, participant stationary; '
                    '50cm lower limit + margin; clear return path and landing area verified')
            if not self.approval(reason): return
            self.after=time.monotonic()
            self.wait_for_person() # still grounded: revalidate before takeoff
            airborne=True
            # Physical move commands must not be blindly retried after a timeout:
            # a command may have executed even if its acknowledgement was lost.
            self.drone.tello.retry_count=1
            self.drone.takeoff()
            self.drone.tello.set_speed(10)
            self.check()
            if self.args.extra_up_cm:
                self.drone.move_up_cm(self.args.extra_up_cm)
            self.barrier()
            self.target()
            if not self.approval('APPROACH: one stationary person; clear floor/flight path; 70..90cm nominal stop'):
                return
            self.approach()
            self.signal()
            if not self.approval('RETURN: signal seen; person stays STILL; cleared return/landing area unchanged'):
                return
            self.return_to_start()
        except Exception as exc:
            self.error=repr(exc)
            self.log('classroom_abort',error=self.error)
        finally:
            if airborne:
                try: self.drone.hover()
                except Exception: pass
                self.state='LANDING'
                try: self.drone.land()
                except Exception as exc: self.log('landing_unconfirmed',error=repr(exc))
            self.done.set()


if __name__=='__main__': main(ClassroomRuntime)
