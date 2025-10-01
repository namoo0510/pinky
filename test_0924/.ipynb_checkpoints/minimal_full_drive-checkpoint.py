#!/usr/bin/env python3
import time, threading, contextlib, sys, os
import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify
from picamera2 import Picamera2
from libcamera import Transform

# Pinky 라이브러리 임포트
HERE = os.path.abspath(os.path.dirname(__file__)) if '__file__' in globals() else os.getcwd()
for p in [HERE, os.path.abspath(os.path.join(HERE, "..")), os.path.expanduser("~"),
          os.path.join(os.path.expanduser("~"), "Templates"), os.path.join(os.path.expanduser("~"), "pinkylib")]:
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

try:
    # 💡 모터 드라이버만 임포트하여 다른 라이브러리 충돌을 피합니다.
    from pinkylib import Motor as MotorDriver
except Exception as e:
    print(f"Error importing Motor library: {e}")
    MotorDriver = None

# --- 아루코 마커 설정 ---
FRAME_SIZE=(800,600)
ARUCO_DICT=cv2.aruco.DICT_5X5_100
MARKER_LENGTH_CM=5.0
REF_CM=30.0

TRIGGER_CM=12.5 # 마커에 충분히 접근했다고 판단하는 거리
TOL_CM=0.5
LOST_DEBOUNCE_S=0.5
WAIT_LOSS_S=0.5
SEARCH_TIMEOUT_S=15.0

FWD_PWM,NEAR_FWD_PWM,SEARCH_PWM=48,44,18
CENTER_TOL_PX,HARD_TOL_PX=30,70
YAW_PWM,NUDGE_PWM=8,20
NUDGE_MS,NUDGE_PAUSE_MS=110,80
JPEG_QUALITY=60

SPEED_SCALE=0.40

# === 제자리 회전을 위한 변수 ===
TURN_PWM = 30
TURN_MS = 400
# ==============================


# --- 모터 및 하드웨어 초기화 ---
class MotorShim:
    def __init__(self):
        self.drv = MotorDriver() if MotorDriver else None
        if self.drv is None: print("[WARN] motor driver not found; dummy mode.")
    def _call_any(self,names,*a):
        if self.drv is None: return None
        for name in names:
            m=getattr(self.drv,name,None)
            if callable(m): return m(*a)
        return None
    def set_speed(self,L,R):
        L=int(L*SPEED_SCALE); R=int(R*SPEED_SCALE)
        if self._call_any(("move",),L,R) is not None: return
        if self._call_any(("set_speed",),L,R) is not None: return
        if self._call_any(("setLR","left_right","run","drive","go","power","setPWM","set_pwm","pwm","write"),L,R) is not None: return
        if self.drv is None: print(f"[MOTOR-NULL] L={L} R={R}")
    def stop(self):
        if self._call_any(("stop","brake","standby","disable","release")) is not None: return
        self.set_speed(0,0)
    def close(self): self._call_any(("close","deinit","__del__"))

motor=MotorShim()

picam2=Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size":FRAME_SIZE},transform=Transform(hflip=True,vflip=True)))
picam2.start()

aruco=cv2.aruco
aruco_dict=cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
params=cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco,"DetectorParameters_create") else cv2.aruco.DetectorParameters()
for k,v in dict(adaptiveThreshWinSizeMin=3,adaptiveThreshWinSizeMax=45,adaptiveThreshWinSizeStep=6,
                adaptiveThreshConstant=7,minMarkerPerimeterRate=0.02,maxMarkerPerimeterRate=4.0,
                polygonalApproxAccuracyRate=0.03,minCornerDistanceRate=0.02,minDistanceToBorder=1,
                cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX,cornerRefinementWinSize=5,
                cornerRefinementMaxIterations=30,cornerRefinementMinAccuracy=0.1).items():
    try: setattr(params,k,v)
    except: pass
detector=cv2.aruco.ArucoDetector(aruco_dict,params) if hasattr(cv2.aruco,"ArucoDetector") else None
def detect_markers(img): return detector.detectMarkers(img) if detector else cv2.aruco.detectMarkers(img,aruco_dict,parameters=params)

f_pixels=None
def side_pixels(c): p=c.reshape(4,2); return float(sum(np.linalg.norm(p[(i+1)%4]-p[i]) for i in range(4))/4)
def estimate_dist_cm(c):
    global f_pixels
    if f_pixels is None:
        s0=side_pixels(c)
        if s0>1: f_pixels=(REF_CM*s0)/MARKER_LENGTH_CM
    if f_pixels is None: return None
    s=side_pixels(c)
    if s<=1: return None
    return (f_pixels*MARKER_LENGTH_CM)/s
def marker_center_x(corners): p=corners.reshape(4,2); return float(p[:,0].mean())
def close_enough(pose): return pose["dist_cm"] is not None and pose["dist_cm"] < TRIGGER_CM

pose_lock=threading.Lock()
last_poses=[]
global_frame=None
frame_lock=threading.Lock()
clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

# --- 카메라 영상 캡처 스레드 ---
def capture_loop():
    global last_poses,global_frame
    fw,fh=FRAME_SIZE; cx_img=fw/2.0
    while True:
        try:
            rgb=picam2.capture_array()
            bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            gray=clahe.apply(gray)
            corners,ids,_=detect_markers(gray)
            poses=[]
            if ids is not None and len(ids)>0:
                for c,i in zip(corners,ids.flatten()):
                    try: d=estimate_dist_cm(c)
                    except: d=None
                    off=marker_center_x(c)-cx_img
                    poses.append({"id":int(i),"dist_cm":d,"off_px":off,"ts":time.time()})
                cv2.aruco.drawDetectedMarkers(bgr,corners,ids)
            with pose_lock: last_poses=poses
            ok,buf=cv2.imencode(".jpg",bgr,[cv2.IMWRITE_JPEG_QUALITY,JPEG_QUALITY])
            if ok:
                with frame_lock: global_frame=buf.tobytes()
        except Exception as e:
            print("[CAPTURE]",e); time.sleep(0.05)
        time.sleep(1/30)

def get_pose(id_,require_dist=False):
    with pose_lock:
        cand=[p for p in last_poses if p["id"]==id_ and (p["dist_cm"] is not None if require_dist else True)]
        return cand[0] if cand else None

def turn_left_90():
    motor.stop()
    motor.set_speed(-TURN_PWM, TURN_PWM)
    time.sleep(TURN_MS/1000.0)
    motor.stop()
    time.sleep(0.1)
    
def turn_right_90():
    motor.stop()
    motor.set_speed(TURN_PWM, -TURN_PWM)
    time.sleep(TURN_MS/1000.0)
    motor.stop()
    time.sleep(0.1)


# --- 주행 제어 루프 (수정됨) ---
def mission_control_loop():
    # 맵 순서에 따른 마커 ID
    path_sequence = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    current_target_index = 0
    state = "APPROACHING"

    while current_target_index < len(path_sequence):
        now = time.time()
        current_target_id = path_sequence[current_target_index]
        p = get_pose(current_target_id, require_dist=True)
        
        if state == "APPROACHING":
            print(f"상태: APPROACHING, 목표 마커: {current_target_id}")
            if p:
                off = p["off_px"]
                L, R = FWD_PWM, FWD_PWM
                
                # 마커와의 오차를 줄이기 위해 방향 조정
                if abs(off) > CENTER_TOL_PX:
                    if off > 0: # 마커가 오른쪽에 있으면 좌회전
                        L += YAW_PWM
                    else: # 마커가 왼쪽에 있으면 우회전
                        R += YAW_PWM
                motor.set_speed(L, R)

                # 마커에 충분히 가까워졌으면 다음 상태로 전환
                if close_enough(p):
                    motor.stop()
                    print(f"마커 {current_target_id}에 도착. 다음 마커를 찾습니다.")
                    current_target_index += 1
                    state = "TURNING"
                    time.sleep(1) # 잠시 멈춤

            else:
                # 마커가 보이지 않으면 제자리 회전하며 찾기
                motor.set_speed(0, SEARCH_PWM)
                print(f"마커 {current_target_id}를 찾고 있습니다...")

        elif state == "TURNING":
            if current_target_index >= len(path_sequence):
                state = "DONE"
                continue

            next_target_id = path_sequence[current_target_index]
            print(f"상태: TURNING, 목표 마커: {next_target_id}")
            
            # 다음 마커가 보일 때까지 제자리에서 회전
            p_next = get_pose(next_target_id)
            if p_next:
                print(f"다음 마커 {next_target_id} 발견! 전진 시작.")
                state = "APPROACHING"
            else:
                # 맵에 따라 회전 방향을 조정할 수 있습니다.
                # 지금은 오른쪽으로만 회전하도록 설정했습니다.
                motor.set_speed(0, SEARCH_PWM)
    
    if state == "DONE":
        motor.stop()
        print("모든 미션 완료! 로봇이 정지했습니다.")
        while True:
            time.sleep(1) # 영구 정지

# --- Flask 웹 서버 설정 ---
app=Flask(__name__)
HTML="""<!doctype html><html><head><meta charset=\"utf-8\"><title>Pinky ArUco</title>
<style>body{margin:0;background:#111;color:#eee;text-align:center}img{max-width:100vw;height:auto}</style></head>
<body><img src=\"/video\"></body></html>"""

def gen():
    while True:
        with frame_lock: f=global_frame
        if f is not None: yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n")
        time.sleep(0.01)

@app.route("/")
def index(): return render_template_string(HTML)

@app.route("/video")
def video(): return Response(gen(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/pose")
def pose():
    with pose_lock: return jsonify(last_poses)

# --- 메인 실행부 ---
if __name__ == "__main__":
    try:
        threading.Thread(target=app.run, kwargs={'host':'0.0.0.0', 'port':5000, 'debug':False, 'use_reloader':False}, daemon=True).start()
        threading.Thread(target=capture_loop, daemon=True).start()
        mission_control_loop()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        with contextlib.suppress(Exception): picam2.stop()
        with contextlib.suppress(Exception): motor.stop()
        with contextlib.suppress(Exception): motor.close()