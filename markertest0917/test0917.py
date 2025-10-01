# 필요한 라이브러리 임포트
import cv2
import time
from picamera2 import Picamera2
from libcamera import Transform

# 이전에 제공된 클래스들 임포트
from pinkylib import Camera
from pinkylib import Motor
from pinkylib import Buzzer

# 하드웨어 객체 생성
def setup_robot():
    try:
        picam2 = Picamera2()
        video_config = picam2.create_video_configuration(main={"size": (320, 240)}, transform=Transform(hflip=True, vflip=True))
        picam2.configure(video_config)
    except Exception as e:
        print(f"카메라 초기화 중 오류 발생: {e}")
        return None, None, None

    robot_camera = Camera()
    robot_camera.picam2 = picam2
    robot_camera.start()
    
    # 카메라 캘리브레이션 파일 로드
    try:
        robot_camera.set_calibration(file_path="camera_calibration.npz")
        print("카메라 캘리브레이션 파일 로드 성공.")
    except Exception as e:
        print(f"경고: 카메라 캘리브레이션 파일 로드 실패. 거리 정확도가 낮을 수 있습니다. 오류: {e}")

    robot_motor = Motor()
    robot_buzzer = Buzzer()
    robot_buzzer.buzzer_start()
    
    return robot_camera, robot_motor, robot_buzzer

# 메인 로봇 제어 로직
def robot_control_logic(robot_camera, robot_motor, robot_buzzer):
    # #0부터 시작하여 #9까지 순서대로 방문
    marker_sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    current_marker_index = 0
    
    print("미션을 시작합니다! 첫 목표는 마커 #0입니다.")
    robot_buzzer.buzzer(cnt=2, duration=0.2, duty=50)
    
    while current_marker_index < len(marker_sequence):
        target_marker_id = marker_sequence[current_marker_index]
        
        frame = robot_camera.get_frame()
        
        # 아루코 마커 감지 및 위치 추정
        pose, annotated_frame = robot_camera.detect_aruco_target(frame, target_marker_id)
        
        # 주피터 노트북에서 영상을 확인하는 경우 사용
        # robot_camera.display_jupyter(annotated_frame)
        
        if pose is not None:
            x_pos, y_pos, z_dist = pose
            
            # 마커가 충분히 가까이 있는지 확인 (6.5cm 이내)
            if z_dist < 6.5: 
                print(f"목표 마커 #{target_marker_id}에 도착! 다음 마커로 이동합니다.")
                robot_buzzer.buzzer(cnt=1, duration=0.1, duty=70)
                robot_motor.stop()
                
                current_marker_index += 1
                time.sleep(2) # 다음 마커로 이동 전 잠시 대기
                continue

            # 마커 위치에 따라 모터 제어
            # x축 위치로 좌우 조절, z축 위치로 전진
            if x_pos > 5: # 마커가 오른쪽에 있을 때
                robot_motor.move(L_speed=30, R_speed=20)
            elif x_pos < -5: # 마커가 왼쪽에 있을 때
                robot_motor.move(L_speed=20, R_speed=30)
            else: # 정렬 상태
                robot_motor.move(L_speed=25, R_speed=25)
        else:
            # 마커가 감지되지 않을 때, 제자리에서 회전하며 탐색
            robot_motor.move(L_speed=15, R_speed=-15)
            print("마커를 찾고 있습니다...")

        time.sleep(0.1)

    print("모든 임무 완료, 본부로 복귀했습니다!")
    robot_motor.stop()
    robot_buzzer.buzzer(cnt=3, duration=0.3, duty=50)

def main():
    robot_camera, robot_motor, robot_buzzer = setup_robot()
    
    if not all([robot_camera, robot_motor, robot_buzzer]):
        print("로봇 초기화 실패. 프로그램을 종료합니다.")
        return

    try:
        robot_control_logic(robot_camera, robot_motor, robot_buzzer)
    except KeyboardInterrupt:
        print("사용자에 의해 프로그램이 중단되었습니다.")
    finally:
        # 프로그램 종료 시 리소스 정리
        if robot_camera:
            robot_camera.close()
        if robot_motor:
            robot_motor.close()
        if robot_buzzer:
            robot_buzzer.clean()

if __name__ == '__main__':
    main()