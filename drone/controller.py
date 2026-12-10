            
from djitellopy import Tello


class DroneController:

    def __init__(self, drone_id, ip):

        self.drone_id = drone_id
        self.ip = ip

        self.tello = Tello(host=ip)

        # 논리적 위치
        self.x = 0
        self.y = 0

        # 0=N, 1=E, 2=S, 3=W
        self.direction = 0

        self.frame_reader = None

    # ==========================================
    # 연결
    # ==========================================

    def connect(self):

        print(
            f"[Drone {self.drone_id}] "
            f"연결 시작: {self.ip}"
        )

        self.tello.connect()

        battery = self.tello.get_battery()

        print(
            f"[Drone {self.drone_id}] "
            f"연결 성공"
        )

        print(
            f"[Drone {self.drone_id}] "
            f"Battery = {battery}%"
        )

        return battery

    # ==========================================
    # ToF
    # ==========================================

    def read_tof_cm(self):

        try:

            raw = self.tello.send_read_command(
                "EXT tof?"
            )

            parts = raw.split()

            if len(parts) < 2:
                return None

            mm = int(parts[1])

            # 센서 측정 범위 밖
            if mm >= 8190:
                return None

            return mm / 10.0

        except Exception as e:

            print(
                f"[Drone {self.drone_id}] "
                f"ToF ERROR: {e}"
            )

            return None

    # ==========================================
    # Camera
    # ==========================================

    def start_camera(self):

        print(
            f"[Drone {self.drone_id}] "
            "Camera ON"
        )

        self.tello.streamon()

        self.frame_reader = (
            self.tello.get_frame_read()
        )

    def get_frame(self):

        if self.frame_reader is None:
            return None

        return self.frame_reader.frame

    def stop_camera(self):

        try:
            self.tello.streamoff()
        except Exception:
            pass

    # ==========================================
    # Autonomous motion primitives
    def hover(self):
        """Stop translational and yaw velocity without landing."""
        self.tello.send_rc_control(0, 0, 0, 0)

    def takeoff(self):
        self.tello.takeoff()

    def land(self):
        self.tello.land()

    def move_up_cm(self, distance_cm=40):
        """Move vertically upward by a bounded amount."""
        if not 20 <= distance_cm <= 100:
            raise ValueError("vertical step must be between 20 and 100 cm")
        self.tello.move_up(int(distance_cm))
    def move_forward_cm(self, distance_cm=20):
        if not 20 <= distance_cm <= 200:
            raise ValueError("autonomous step must be between 20 and 200 cm")
        if distance_cm > 150:
            # Long entry at 10cm/s exceeds the SDK's 7s retry deadline.
            # Send once; a missing acknowledgement never authorizes a retry.
            command = f"forward {int(distance_cm)}"
            response = self.tello.send_command_with_return(command, timeout=30)
            if str(response).strip().lower() != 'ok':
                raise RuntimeError(f"{command} not acknowledged; movement uncertain: {response}")
            return
        self.tello.move_forward(int(distance_cm))

    def move_back_cm(self, distance_cm=20):
        """Move backward by a bounded distance (used to leave a room)."""
        if not 20 <= distance_cm <= 100:
            raise ValueError("autonomous step must be between 20 and 100 cm")
        self.tello.move_back(int(distance_cm))

    def move_left_cm(self, distance_cm=20):
        """Strafe left in the current body heading (bounded)."""
        if not 20 <= distance_cm <= 100:
            raise ValueError("autonomous step must be between 20 and 100 cm")
        self.tello.move_left(int(distance_cm))

    def move_right_cm(self, distance_cm=20):
        """Strafe right in the current body heading (bounded)."""
        if not 20 <= distance_cm <= 100:
            raise ValueError("autonomous step must be between 20 and 100 cm")
        self.tello.move_right(int(distance_cm))

    def rotate_clockwise(self, degrees=20):
        if not 10 <= degrees <= 90:
            raise ValueError("yaw scan must be between 10 and 90 degrees")
        self.tello.rotate_clockwise(int(degrees))

    def rotate_counter_clockwise(self, degrees=20):
        if not 10 <= degrees <= 90:
            raise ValueError("yaw scan must be between 10 and 90 degrees")
        self.tello.rotate_counter_clockwise(int(degrees))
    # 종료
    # ==========================================

    def close(self):

        self.stop_camera()

        try:
            self.tello.end()
        except Exception:
            pass



