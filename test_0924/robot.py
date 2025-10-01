#!/usr/bin/env python3
import time, threading, contextlib, sys, os
import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify, request
from picamera2 import Picamera2
from libcamera import Transform
from PIL import Image, ImageDraw, ImageFont

# Pinky 라이브러리 임포트
HERE = os.path.abspath(os.path.dirname(__file__)) if '__file__' in globals() else os.getcwd()
for p in [HERE, os.path.abspath(os.path.join(HERE, "..")), os.path.expanduser("~"),
          os.path.join(os.path.expanduser("~"), "Templates"), os.path.join(os.path.expanduser("~"), "pinkylib")]:
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

try:
    from pinkylib import Motor as MotorDriver, LCD, LED
except Exception as e:
    print(f"Error importing Pinky libraries: {e}")
    MotorDriver = None
    LCD = None
    LED = None

# --- 아루코 마커 설정 ---
FRAME_SIZE=(800,600)
ARUCO_DICT=cv2.aruco.DICT_5X5_100
MARKER_LENGTH_CM=5.0
REF_CM=30.0

TRIGGER_CM=12.5
TOL_CM=0.5

FWD_PWM=48
SEARCH_PWM=18
CENTER_TOL_PX=30
YAW_PWM=8

SPEED_SCALE=0.40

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
detector=cv2.aruco.ArucoDetector(aruco_dict,params) if hasattr(cv2.aruco,"ArucoDetector") else None
def detect_markers(img): return detector.detectMarkers(img) if detector else cv2.aruco.detectMarkers(img,aruco_dict,parameters=params)

pose_lock=threading.Lock()
last_poses=[]
global_frame=None
frame_lock=threading.Lock()
clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

def capture_loop():
    global last_poses,global_frame
    fw,fh=FRAME_SIZE; cx_img=fw/2.0
    while True:
        rgb=picam2.capture_array()
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        gray=clahe.apply(gray)
        corners,ids,_=detect_markers(gray)
        poses=[]
        if ids is not None and len(ids)>0:
            for c,i in zip(corners,ids.flatten()):
                off=marker_center_x(c)-cx_img
                poses.append({"id":int(i),"off_px":off})
            cv2.aruco.drawDetectedMarkers(bgr,corners,ids)
        with pose_lock: last_poses=poses
        ok,buf=cv2.imencode(".jpg",bgr,[cv2.IMWRITE_JPEG_QUALITY,60])
        if ok:
            with frame_lock: global_frame=buf.tobytes()
        time.sleep(1/30)

def marker_center_x(corners): p=corners.reshape(4,2); return float(p[:,0].mean())
def get_pose(id_):
    with pose_lock:
        cand=[p for p in last_poses if p["id"]==id_]
        return cand[0] if cand else None

# --- 주행 제어 루프 (단순화) ---
def mission_control_loop():
    state="APPROACH_1"
    while True:
        time.sleep(0.02)
        p = get_pose(1)

        if state == "APPROACH_1":
            if p:
                off = p["off_px"]
                L = R = FWD_PWM
                if abs(off) > CENTER_TOL_PX:
                    if off > 0: L += YAW_PWM
                    else: R += YAW_PWM
                motor.set_speed(L, R)
                print(f"마커 1번 발견! 전진 중... 오차: {off:.2f}px")
            else:
                motor.set_speed(0, SEARCH_PWM)
                print("마커 1번을 찾고 있습니다...")

# --- Flask 웹 서버 설정 ---
app=Flask(__name__)
HTML="""<!doctype html><html><head><meta charset=\"utf-8\"><title>Pinky ArUco</title>
<style>body{margin:0;background:#111;color:#eee;text-align:center}img{max-width:100vw;height:auto}</style></head>
<body><img src=\"/video\"></body></html>"""

def gen():
    while True:
        with frame_lock: f=global_frame
        if f is not None: yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+f+b"\r\n")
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