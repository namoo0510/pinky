#!/usr/bin/env python3
import os, time, threading
import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify
from picamera2 import Picamera2
from libcamera import Transform

# ========= 사용자 설정 =========
FRAME_SIZE       = (800, 600)
ARUCO_DICT       = cv2.aruco.DICT_5X5_100
MARKER_LENGTH_CM = 5.0
REF_CM           = 30.0

TRIGGER_CM       = 9.5          # 거리 트리거
TOL_CM           = 0.3

# “인식 끊김” 회전 디바운스
LOST_DEBOUNCE_S  = 1.0          # 0/1/2에서: 한 번이라도 본 뒤 1.0s 끊기면 회전 허용
MISS_3_TIMEOUT_S = 0.5          # 2→직진 구간에서: 3이 0.5s 안 보이면 4 탐색

# 살짝 감속된 주행/회전
FWD_PWM          = 48
NEAR_FWD_PWM     = 44
SEARCH_PWM       = 18

CENTER_TOL_PX    = 30
HARD_TOL_PX      = 70

YAW_PWM          = 8
NUDGE_PWM        = 20
NUDGE_MS         = 110
NUDGE_PAUSE_MS   = 80

# ▶ 2번 도달 시 고정 90도 좌회전 파라미터 (캘리브 필요)
TURN_90_PWM      = 20           # 좌회전 바퀴 PWM (오른쪽 바퀴만 굴림)
TURN_90_MS       = 600          # 90°에 맞게 현장 캘리브 (500~750ms 사이 튜닝)

JPEG_QUALITY     = 80
# ============================

# ---------- Motor ----------
class MotorWrap:
    def __init__(self):
        self._set_fn=None; self._stop_fn=None; self.ok=False
        try:
            from pinkylib import Motor
            self.m=Motor()
            for nm in ("enable","begin","init"):
                if hasattr(self.m,nm):
                    try: getattr(self.m,nm)()
                    except: pass; break
            for nm in ("set_speed","setSpeed","set_speeds","setSpeeds","speed",
                       "set_power","setPower","power","go","drive","run","move",
                       "set","write","setPWM","set_pwm","pwm","setLR","left_right"):
                if hasattr(self.m,nm): self._set_fn=getattr(self.m,nm); break
            for nm in ("stop","brake","standby","disable","release"):
                if hasattr(self.m,nm): self._stop_fn=getattr(self.m,nm); break
            self.ok = self._set_fn is not None
        except Exception as e:
            print("[WARN] pinkylib load fail:", e); self.m=None

    def set_speed(self, L, R):
        if not self._set_fn:
            print(f"[MOTOR] L={L} R={R}"); return
        try: self._set_fn(int(L), int(R))
        except Exception as e: print("[MOTOR] set_speed fail:", e)

    def stop(self):
        try:
            if self._stop_fn: self._stop_fn()
        except: pass

motor = MotorWrap()

# ---------- Camera & ArUco ----------
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": FRAME_SIZE},
    transform=Transform(hflip=True, vflip=True)
))
picam2.start()

aruco = cv2.aruco
aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)

# 감지 파라미터 튜닝
params = aruco.DetectorParameters_create() if hasattr(aruco,"DetectorParameters_create") else aruco.DetectorParameters()
try:
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 45
    params.adaptiveThreshWinSizeStep = 6
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    params.polygonalApproxAccuracyRate = 0.03
    params.minCornerDistanceRate = 0.02
    params.minDistanceToBorder = 1
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.1
except Exception as e:
    print("[WARN] aruco param tune skipped:", e)

detector = aruco.ArucoDetector(aruco_dict, params) if hasattr(aruco,"ArucoDetector") else None
def detect_markers(img_for_detect):
    return detector.detectMarkers(img_for_detect) if detector else aruco.detectMarkers(img_for_detect, aruco_dict, parameters=params)

# ---------- 거리(픽셀법) ----------
f_pixels = None
def side_pixels(c):
    p=c.reshape(4,2)
    return float(sum(np.linalg.norm(p[(i+1)%4]-p[i]) for i in range(4))/4)

def estimate_dist_cm(c):
    global f_pixels
    if f_pixels is None:
        s0=side_pixels(c)
        if s0>1:
            f_pixels=(REF_CM*s0)/MARKER_LENGTH_CM
            print(f"[INFO] f_pixels auto={f_pixels:.1f}")
    if f_pixels is None: return None
    s=side_pixels(c)
    if s<=1: return None
    return (f_pixels*MARKER_LENGTH_CM)/s

def marker_center_x(corners):
    p = corners.reshape(4,2)
    return float(p[:,0].mean())

# ---------- 공유 상태 ----------
pose_lock = threading.Lock()
# last_poses: [{id, dist_cm, off_px, ts}]
last_poses = []
global_frame = None
frame_lock = threading.Lock()

# CLAHE 대비 보정
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

def capture_loop():
    global last_poses, global_frame
    fw, fh = FRAME_SIZE
    cx_img = fw/2.0

    while True:
        try:
            rgb = picam2.capture_array()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = clahe.apply(gray)

            corners, ids, _ = detect_markers(gray)
            poses=[]
            if ids is not None and len(ids)>0:
                aruco.drawDetectedMarkers(bgr, corners, ids)
                cv2.line(bgr, (int(cx_img),0), (int(cx_img),fh), (0,255,0), 1)
                for c,i in zip(corners, ids.flatten()):
                    try:
                        d = estimate_dist_cm(c)
                    except:
                        d = None
                    off = marker_center_x(c) - cx_img
                    cx = int(marker_center_x(c)); cy = int(fh*0.1)
                    cv2.circle(bgr,(cx,cy),4,(0,0,255),-1)
                    dtxt = f"{d:.1f}" if (d is not None) else "-1"
                    cv2.putText(bgr, f"id={int(i)} d={dtxt} off={int(off)}",
                                (max(0,cx-60), cy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (220,255,220), 1, cv2.LINE_AA)
                    poses.append({"id":int(i), "dist_cm":d, "off_px":off, "ts":time.time()})

            with pose_lock:
                last_poses = poses

            ok,buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with frame_lock: global_frame = buf.tobytes()
        except Exception as e:
            print("[CAPTURE] exception:", e)
            time.sleep(0.05)
        time.sleep(1/30)

def get_pose(id_, require_dist=False):
    with pose_lock:
        if require_dist:
            cand=[p for p in last_poses if p["id"]==id_ and p["dist_cm"] is not None]
        else:
            cand=[p for p in last_poses if p["id"]==id_]
        return cand[0] if cand else None

# ---------- 제어 유틸 ----------
def nudge_turn(off_px):
    if off_px is None:
        motor.stop(); return
    motor.stop()
    if off_px > 0: motor.set_speed(NUDGE_PWM, 0)
    else:          motor.set_speed(0, NUDGE_PWM)
    time.sleep(NUDGE_MS/1000.0)
    motor.stop()
    time.sleep(NUDGE_PAUSE_MS/1000.0)

def drive_with_soft_steer(base_pwm, off_px):
    L = R = base_pwm
    if off_px is not None and abs(off_px) > CENTER_TOL_PX:
        if off_px > 0: L += YAW_PWM
        else:          R += YAW_PWM
    motor.set_speed(L, R)

def turn_left_90():
    """2번 도달 시 고정 90° 좌회전"""
    motor.stop()
    motor.set_speed(0, TURN_90_PWM)       # 오른쪽 바퀴만 가동 ⇒ 좌회전
    time.sleep(TURN_90_MS/1000.0)
    motor.stop()
    time.sleep(0.1)  # 안정화

# ---------- 상태 머신 ----------
# 0: APPROACH_0 → (dist<=9.5 or '본 뒤' 미검출≥1.0s) → SEARCH_1(우)
# 1: APPROACH_1 → (dist<=9.5 or '본 뒤' 미검출≥1.0s) → SEARCH_2(좌)
# 2: APPROACH_2 → (dist<=9.5 or '본 뒤' 미검출≥1.0s) → turn_left_90() → FORWARD_3
# FORWARD_3: 직진; 3이 0.5s 미검출이면 SEARCH_4(좌)
# 4: APPROACH_4 → dist<=9.5 → DONE
state = "APPROACH_0"
search_start = None

# “한 번이라도 봤는지” 플래그 + 끊긴 시각
seen0_once=False; lost_since_0=None
seen1_once=False; lost_since_1=None
seen2_once=False; lost_since_2=None
last_seen_3_ts=None

def control_loop():
    global state, search_start
    global seen0_once, seen1_once, seen2_once
    global lost_since_0, lost_since_1, lost_since_2, last_seen_3_ts

    while True:
        time.sleep(0.02)
        now = time.time()

        p0a = get_pose(0, require_dist=False); p0  = get_pose(0, require_dist=True)
        p1a = get_pose(1, require_dist=False); p1  = get_pose(1, require_dist=True)
        p2a = get_pose(2, require_dist=False); p2  = get_pose(2, require_dist=True)
        p3a = get_pose(3, require_dist=False)
        p4a = get_pose(4, require_dist=False); p4  = get_pose(4, require_dist=True)

        # ===== 0: 접근 =====
        if state=="APPROACH_0":
            if p0a:
                seen0_once=True; lost_since_0=None
            else:
                if seen0_once:
                    if lost_since_0 is None: lost_since_0=now
                    if now - lost_since_0 >= LOST_DEBOUNCE_S:
                        motor.stop(); state="SEARCH_1"; search_start=now; continue
                motor.set_speed(FWD_PWM, FWD_PWM); continue

            if p0 and p0["dist_cm"] <= TRIGGER_CM:
                motor.stop(); state="SEARCH_1"; search_start=now; continue

            off = p0a["off_px"]
            if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
            base = NEAR_FWD_PWM if (p0 and p0["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
            drive_with_soft_steer(base, off)

        elif state=="SEARCH_1":
            if p1a:
                motor.stop(); state="APPROACH_1"; continue
            if search_start and now-search_start > 10.0:
                motor.stop(); continue
            motor.set_speed(SEARCH_PWM, 0)  # 우회전 탐색

        # ===== 1: 접근 =====
        elif state=="APPROACH_1":
            if p1a:
                seen1_once=True; lost_since_1=None
            else:
                if seen1_once:
                    if lost_since_1 is None: lost_since_1=now
                    if now - lost_since_1 >= LOST_DEBOUNCE_S:
                        motor.stop(); state="SEARCH_2"; search_start=now; continue
                motor.set_speed(FWD_PWM, FWD_PWM); continue

            if p1 and p1["dist_cm"] <= TRIGGER_CM:
                motor.stop(); state="SEARCH_2"; search_start=now; continue

            off = p1a["off_px"]
            if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
            base = NEAR_FWD_PWM if (p1 and p1["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
            drive_with_soft_steer(base, off)

        elif state=="SEARCH_2":
            if p2a:
                motor.stop(); state="APPROACH_2"; continue
            if search_start and now-search_start > 10.0:
                motor.stop(); continue
            motor.set_speed(0, SEARCH_PWM)  # 좌회전 탐색

        # ===== 2: 접근 → 고정 90° 좌회전 → FORWARD_3 =====
        elif state=="APPROACH_2":
            if p2a:
                seen2_once=True; lost_since_2=None
            else:
                if seen2_once:
                    if lost_since_2 is None: lost_since_2=now
                    if now - lost_since_2 >= LOST_DEBOUNCE_S:
                        motor.stop(); turn_left_90()
                        last_seen_3_ts = now if p3a else now - MISS_3_TIMEOUT_S
                        state="FORWARD_3"; continue
                motor.set_speed(FWD_PWM, FWD_PWM); continue

            if p2 and p2["dist_cm"] <= TRIGGER_CM:
                motor.stop(); turn_left_90()
                last_seen_3_ts = now if p3a else now - MISS_3_TIMEOUT_S
                state="FORWARD_3"; continue

            off = p2a["off_px"]
            if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
            base = NEAR_FWD_PWM if (p2 and p2["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
            drive_with_soft_steer(base, off)

        # ===== 2 이후 직진; 3이 0.5s 미검출이면 좌회전 탐색 =====
        elif state=="FORWARD_3":
            if p3a: last_seen_3_ts = now
            if last_seen_3_ts is not None and (now - last_seen_3_ts) >= MISS_3_TIMEOUT_S:
                motor.stop(); state="SEARCH_4"; search_start=now; continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="SEARCH_4":
            if p4a:
                motor.stop(); state="APPROACH_4"; continue
            if search_start and now-search_start > 10.0:
                motor.stop(); continue
            motor.set_speed(0, SEARCH_PWM)  # 좌회전 탐색

        elif state=="APPROACH_4":
            if p4 and p4["dist_cm"] <= TRIGGER_CM:
                motor.stop(); state="DONE"; continue
            if not p4a:
                motor.stop(); state="SEARCH_4"; search_start=now; continue
            off = p4a["off_px"]
            if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
            base = NEAR_FWD_PWM if (p4 and p4["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
            drive_with_soft_steer(base, off)

        elif state=="DONE":
            motor.stop()

# ---------- 스트리밍 ----------
app = Flask(__name__)
HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>ArUco: 2번 도달→좌90°→직진→(3 미검출 0.5s)→4 탐색</title>
<style>body{margin:0;background:#111;color:#eee;text-align:center}img{max-width:100vw;height:auto}</style>
</head><body>
<h3>2 도달 시 좌 90° 고정 회전 → 직진, 3이 0.5s 미검출이면 4 탐색(좌회전) → 4 중앙 맞추며 전진</h3>
<img src="/video">
</body></html>"""

def gen():
    while True:
        with frame_lock:
            f = global_frame
        if f is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+f+b"\r\n")
        time.sleep(0.01)

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/video")
def video():
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/pose")
def pose():
    with pose_lock:
        return jsonify(last_poses)

# ---------- 실행 ----------
threading.Thread(target=capture_loop, daemon=True).start()
threading.Thread(target=control_loop, daemon=True).start()

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    finally:
        try: picam2.stop()
        except: pass
        motor.stop()
