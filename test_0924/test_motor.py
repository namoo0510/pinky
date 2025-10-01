#!/usr/bin/env python3
import time
import sys, os

# Pinky 라이브러리 임포트
HERE = os.path.abspath(os.path.dirname(__file__)) if '__file__' in globals() else os.getcwd()
for p in [HERE, os.path.abspath(os.path.join(HERE, "..")), os.path.expanduser("~"),
          os.path.join(os.path.expanduser("~"), "Templates"), os.path.join(os.path.expanduser("~"), "pinkylib")]:
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

Motor = None
try:
    from pinkylib import Motor
except Exception as e:
    print(f"Error importing Motor library: {e}")

# 모터 제어 클래스
class SimpleMotorControl:
    def __init__(self):
        self.motor = Motor() if Motor else None
        if self.motor is None:
            print("[WARN] Motor library not found; motor will not move.")
        else:
            self.motor.enable_motor()
            print("Motor is ready.")

    def move_forward(self, speed=40):
        if self.motor:
            self.motor.move(speed, speed)
            print(f"Moving forward at speed {speed}")

    def turn_right(self, speed=40):
        if self.motor:
            # 왼쪽 바퀴는 앞으로, 오른쪽 바퀴는 뒤로
            self.motor.move(speed, -speed)
            print(f"Turning right at speed {speed}")

    def turn_left(self, speed=40):
        if self.motor:
            # 오른쪽 바퀴는 앞으로, 왼쪽 바퀴는 뒤로
            self.motor.move(-speed, speed)
            print(f"Turning left at speed {speed}")

    def stop(self):
        if self.motor:
            self.motor.stop()
            print("Stopping motor")

    def close(self):
        if self.motor:
            self.motor.disable_motor()
            self.motor.close()
            print("Motor control closed.")

if __name__ == "__main__":
    motor_controller = SimpleMotorControl()
    
    try:
        # 1. 전진 3초
        motor_controller.move_forward()
        time.sleep(3)
        
        # 2. 정지 2초
        motor_controller.stop()
        time.sleep(2)
        
        # 3. 우회전 1초
        motor_controller.turn_right()
        time.sleep(1)
        
        # 4. 정지 2초
        motor_controller.stop()
        time.sleep(2)
        
        # 5. 좌회전 1초
        motor_controller.turn_left()
        time.sleep(1)
        
        # 6. 최종 정지
        motor_controller.stop()
        
    except KeyboardInterrupt:
        print("Program stopped by user.")
    finally:
        motor_controller.close()