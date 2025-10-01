#!/usr/bin/env python3
import time, threading, contextlib, sys, os
import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify, request
from picamera2 import Picamera2
from libcamera import Transform
from PIL import Image, ImageDraw, ImageFont

# Pinky 라이브러리 임포트 (경로 설정)
HERE = os.path.abspath(os.path.dirname(__file__)) if '__file__' in globals() else os.getcwd()
for p in [HERE, os.path.abspath(os.path.join(HERE, "..")), os.path.expanduser("~"),
          os.path.join(os.path.expanduser("~"), "Templates"), os.path.join(os.path.expanduser("~"), "pinkylib")]:
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

try:
    from motor import Motor as MotorDriver
    from pinky_lcd import LCD
    from pinkylib import LED
except Exception:
    try:
        from pinkylib import Motor as MotorDriver, LCD, LED
    except Exception as e:
        print(f"Error importing Pinky libraries: {e}")
        MotorDriver = None
        LCD = None
        LED = None

# --- 기존 aruco.py 설정 및 변수 ---
FRAME_SIZE=(800,600)
ARUCO_DICT=cv2.aruco.DICT_5X5_100
MARKER_LENGTH_CM=5.0
REF_CM=30.0

TRIGGER_CM=9.5
TOL_CM=0.3
LOST_DEBOUNCE_S=0.5
WAIT_LOSS_S=0.5
SEARCH_TIMEOUT_S=10.0

FWD_PWM,NEAR_FWD_PWM,SEARCH_PWM=48,44,18
CENTER_TOL_PX,HARD_TOL_PX=30,70
YAW_PWM,NUDGE_PWM=8,20
NUDGE_MS,NUDGE_PAUSE_MS=110,80

# === 제자리 회전을 위한 변수 ===
TURN_PWM = 30  # 회전 속도 (PWM)
TURN_MS = 400  # 회전 시간 (ms)
# ==============================

JPEG_QUALITY=80
SPEED_SCALE=0.40

LOCK_MAX_S=2.5
DRIVE_18CM_MS=750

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
lcd = None
led = None
try:
    lcd = LCD()
    lcd.clear(color=0x0000)
except Exception:
    print("LCD 객체 생성 실패.")
    lcd = None
try:
    led = LED()
    led.fill((255, 0, 0)) # 초기 상태: 정지 (빨간색)
except Exception:
    print("LED 객체 생성 실패.")
    led = None

picam2=Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size":FRAME_SIZE},transform=Transform(hflip=True,vflip=True)))
picam2.start()

aruco=cv2.aruco
aruco_dict=aruco.getPredefinedDictionary(ARUCO_DICT)
params=aruco.DetectorParameters_create() if hasattr(aruco,"DetectorParameters_create") else aruco.DetectorParameters()
for k,v in dict(adaptiveThreshWinSizeMin=3,adaptiveThreshWinSizeMax=45,adaptiveThreshWinSizeStep=6,
                adaptiveThreshConstant=7,minMarkerPerimeterRate=0.02,maxMarkerPerimeterRate=4.0,
                polygonalApproxAccuracyRate=0.03,minCornerDistanceRate=0.02,minDistanceToBorder=1,
                cornerRefinementMethod=aruco.CORNER_REFINE_SUBPIX,cornerRefinementWinSize=5,
                cornerRefinementMaxIterations=30,cornerRefinementMinAccuracy=0.1).items():
    try: setattr(params,k,v)
    except: pass
detector=aruco.ArucoDetector(aruco_dict,params) if hasattr(aruco,"ArucoDetector") else None
def detect_markers(img): return detector.detectMarkers(img) if detector else aruco.detectMarkers(img,aruco_dict,parameters=params)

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

pose_lock=threading.Lock()
last_poses=[]
global_frame=None
frame_lock=threading.Lock()
clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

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
                aruco.drawDetectedMarkers(bgr,corners,ids)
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

def nudge_turn(off_px):
    if off_px is None: motor.stop(); return
    motor.stop()
    if off_px>0: motor.set_speed(NUDGE_PWM,0)
    else: motor.set_speed(0,NUDGE_PWM)
    time.sleep(NUDGE_MS/1000.0); motor.stop(); time.sleep(NUDGE_PAUSE_MS/1000.0)

def steer(base_pwm,off_px):
    L=R=base_pwm
    if off_px is not None and abs(off_px)>CENTER_TOL_PX:
        if off_px>0: L+=YAW_PWM
        else: R+=YAW_PWM
    motor.set_speed(L,R)

# === 수정된 제자리 회전 함수 ===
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
# =============================

def close_enough(p): return (p is not None) and (p.get("dist_cm") is not None) and (p["dist_cm"]<=TRIGGER_CM+TOL_CM)
def aligned(p): return (p is not None) and (abs(p["off_px"])<=CENTER_TOL_PX)

last_seen={i:None for i in range(0,11)}
def update_seen(now):
    pa=[(pid,get_pose(pid,False)) for pid in range(0,10)]
    for pid,pp in pa:
        if pp: last_seen[pid]=now
    return dict(pa)

def approach(pid):
    pa=get_pose(pid,False); p=get_pose(pid,True)
    if pa:
        off=pa["off_px"]
        if abs(off)>=HARD_TOL_PX: nudge_turn(off); return False
        base=NEAR_FWD_PWM if (p and p["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
        steer(base,off)
        if close_enough(p) and aligned(pa): motor.stop(); return True
        return False
    motor.set_speed(FWD_PWM,FWD_PWM); return False

def search_until(pid,dir_left):
    p=get_pose(pid,False)
    if p: motor.stop(); return True
    motor.set_speed(0,SEARCH_PWM) if dir_left else motor.set_speed(SEARCH_PWM,0)
    return False

# --- YOLO 결과 저장을 위한 전역 변수 및 락 추가 ---
global_yolo_count = {}
yolo_count_lock = threading.Lock()
mission_results = {}

# --- LCD에 텍스트를 그리는 함수 ---
def display_on_lcd(text, font_size=40, text_color=(255, 255, 255)):
    global lcd
    if lcd is None:
        try:
            lcd = LCD()
            lcd.clear(color=0x0000)
        except Exception:
            print("LCD 객체 생성 실패.")
            return

    img = Image.new('RGB', (lcd.w, lcd.h), color=(0, 0, 0)) # 검은 배경
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    # 텍스트 중앙 정렬
    bbox = d.textbbox((0, 0), text, font=font)
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (lcd.w - text_width) // 2
    y = (lcd.h - text_height) // 2
    
    d.text((x, y), text, font=font, fill=text_color)
    lcd.img_show(img)

# --- YOLO 결과를 수신하는 라우트 추가 ---
app = Flask(__name__)
@app.route('/yolo_result', methods=['POST'])
def receive_yolo_result():
    global global_yolo_count
    
    if request.is_json:
        data = request.get_json()
        with yolo_count_lock:
            global_yolo_count = data.get('counts', {})
        
        print(f"노트북으로부터 객체 수신: {global_yolo_count}")
        
        # LCD에 객체 수 표시
        report_text = ""
        for area, counts in global_yolo_count.items():
            report_text += f"{area}-Total:{counts.get('total',0)}-Bad:{counts.get('green',0)} "
        
        display_on_lcd(report_text.strip(), font_size=20)
        
        return {"status": "success"}, 200
    else:
        return {"status": "error", "message": "JSON 형식이 아닙니다."}, 400

# --- 아루코 마커 주행 상태를 위한 전역 변수 ---
state="APPROACH_0"
search_start=None
wait_loss_t=None
lock_start=None

# --- 주행 상태를 관리하는 새로운 제어 루프 ---
def mission_control_loop():
    global state, search_start, wait_loss_t, lock_start, mission_results, led
    
    while True:
        time.sleep(0.02); now=time.time()
        pa_map = update_seen(now)

        if state.startswith("APPROACH") or state.startswith("SEARCH") or state.startswith("TURN") or state.startswith("DRIVE"):
            if led: led.fill((0, 255, 0)) # 주행 중: 초록색
        else:
            if led: led.fill((255, 0, 0)) # 정지 중: 빨간색

        # 각 구역(마커)에 도착하면 사과 데이터 저장
        if state == "APPROACH_1" and close_enough(get_pose(1, True)):
            with yolo_count_lock:
                mission_results['A'] = global_yolo_count.get('A', {'total':0, 'green':0})
            print(f"구역 A 데이터 저장: {mission_results['A']}")

        if state == "APPROACH_4" and close_enough(get_pose(4, True)):
            with yolo_count_lock:
                mission_results['B'] = global_yolo_count.get('B', {'total':0, 'green':0})
            print(f"구역 B 데이터 저장: {mission_results['B']}")

        if state == "APPROACH_8" and close_enough(get_pose(8, True)):
            with yolo_count_lock:
                mission_results['C'] = global_yolo_count.get('C', {'total':0, 'green':0})
            print(f"구역 C 데이터 저장: {mission_results['C']}")
            
        if state == "APPROACH_0":
            if approach(0): state="SEARCH_1"; search_start=now; continue
        elif state=="SEARCH_1":
            if search_until(1,False): state="APPROACH_1"; continue
            if search_start and now-search_start>SEARCH_TIMEOUT_S: motor.stop(); continue
        elif state=="APPROACH_1":
            if approach(1): state="SEARCH_2"; search_start=now; continue
        elif state=="SEARCH_2":
            if search_until(2,True): state="APPROACH_2"; continue
            if search_start and now-search_start>SEARCH_TIMEOUT_S: motor.stop(); continue
        elif state=="APPROACH_2":
            if approach(2): state="SEARCH_3"; search_start=now; continue
        elif state=="SEARCH_3":
            if search_until(3,True): state="APPROACH_3"; continue
            if search_start and now-search_start>SEARCH_TIMEOUT_S: motor.stop(); continue
        elif state=="APPROACH_3":
            if approach(3): state="TURN_LEFT_TO_4_SEARCH"; continue
        elif state=="TURN_LEFT_TO_4_SEARCH":
            if pa_map.get(4): motor.stop(); state="APPROACH_4"; continue
            motor.set_speed(0,SEARCH_PWM)
        elif state=="APPROACH_4":
            if approach(4): state="TURN_4_LEFT_90"; continue
        elif state=="TURN_4_LEFT_90":
            turn_left_90(); state="LOCK5"; lock_start=now; wait_loss_t=None; continue
        elif state=="LOCK5":
            p=pa_map.get(5)
            if p is None:
                if wait_loss_t is None: wait_loss_t=now; motor.stop()
                elif now-wait_loss_t>=WAIT_LOSS_S: wait_loss_t=None; state="TURN_TO_6_LEFT"; continue
            else:
                wait_loss_t=None; steer(FWD_PWM,p["off_px"])
            if lock_start and now-lock_start>LOCK_MAX_S: state="TURN_TO_6_LEFT"; continue
        elif state=="TURN_TO_6_LEFT":
            if pa_map.get(6): motor.stop(); state="APPROACH_6"; continue
            motor.set_speed(0,SEARCH_PWM)
        elif state=="APPROACH_6":
            if approach(6): state="TURN_6_RIGHT_90"; continue
        elif state=="TURN_6_RIGHT_90":
            turn_right_90(); state="LOCK7"; lock_start=now; wait_loss_t=None; continue
        elif state=="LOCK7":
            p=pa_map.get(7)
            if p is None:
                if wait_loss_t is None: wait_loss_t=now; motor.stop()
                elif now-wait_loss_t>=WAIT_LOSS_S: wait_loss_t=None; state="TURN_TO_8_RIGHT"; continue
            else:
                wait_loss_t=None; steer(FWD_PWM,p["off_px"])
            if lock_start and now-lock_start>LOCK_MAX_S: state="TURN_TO_8_RIGHT"; continue
        elif state=="TURN_TO_8_RIGHT":
            if pa_map.get(8): motor.stop(); state="APPROACH_8"; continue
            motor.set_speed(TURN_PWM, -TURN_PWM)
            time.sleep(TURN_MS/1000.0)
            motor.stop()
            state="APPROACH_8"
            continue
        elif state=="APPROACH_8":
            if approach(8): state="TURN_8_RIGHT_90"; continue
        elif state=="TURN_8_RIGHT_90":
            turn_right_90(); state="DRIVE_18CM"; continue
        elif state=="DRIVE_18CM":
            motor.set_speed(FWD_PWM,FWD_PWM); time.sleep(DRIVE_18CM_MS/1000.0)
            motor.stop(); state="TURN_LEFT_TO_9"; continue
        elif state=="TURN_LEFT_TO_9":
            if pa_map.get(9): motor.stop(); state="DONE"; continue
            motor.set_speed(0,SEARCH_PWM)
        elif state=="DONE":
            motor.stop()
            # 최종 결과 LCD 출력
            final_report = ""
            for area in ['A', 'B', 'C']:
                counts = mission_results.get(area, {'total':0, 'green':0})
                final_report += f"{area}-Total:{counts['total']}-Bad:{counts['green']}/"
            display_on_lcd(final_report.strip('/'), font_size=20, text_color=(0, 255, 0)) # 최종 결과는 초록색
            print(f"미션 완료! 최종 결과: {final_report.strip('/')}")
            
            # 종료
            with contextlib.suppress(Exception): lcd.close()
            with contextlib.suppress(Exception): motor.close()
            with contextlib.suppress(Exception): led.fill((0,0,0)); led.close()
            with contextlib.suppress(Exception): os._exit(0)

# --- 기타 웹 서버 함수 ---
app=Flask(__name__)
HTML="""<!doctype html><html><head><meta charset="utf-8"><title>Pinky ArUco</title>
<style>body{margin:0;background:#111;color:#eee;text-align:center}img{max-width:100vw;height:auto}</style></head>
<body><img src="/video"></body></html>"""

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

# Flask 서버는 별도의 스레드에서 실행
def run_flask():
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# 메인 실행부
if __name__ == "__main__":
    try:
        threading.Thread(target=run_flask, daemon=True).start()
        threading.Thread(target=capture_loop, daemon=True).start()
        mission_control_loop()
    finally:
        with contextlib.suppress(Exception): picam2.stop()
        with contextlib.suppress(Exception): motor.stop()
        with contextlib.suppress(Exception): motor.close()
        if lcd:
            with contextlib.suppress(Exception): lcd.close()
        if led:
            with contextlib.suppress(Exception): led.fill((0,0,0)); led.close()