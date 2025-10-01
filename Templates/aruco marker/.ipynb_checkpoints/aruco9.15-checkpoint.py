#!/usr/bin/env python3
import time, threading
import numpy as np
import cv2
from flask import Flask, Response, render_template_string, jsonify
from picamera2 import Picamera2
from libcamera import Transform

FRAME_SIZE = (800, 600)
ARUCO_DICT = cv2.aruco.DICT_5X5_100
MARKER_LENGTH_CM = 5.0
REF_CM = 30.0

TRIGGER_CM = 9.5
TOL_CM = 0.3
LOST_DEBOUNCE_S = 0.5
MISS_3_TIMEOUT_S = 0.5

FWD_PWM, NEAR_FWD_PWM, SEARCH_PWM = 48, 44, 18
CENTER_TOL_PX, HARD_TOL_PX = 30, 70
YAW_PWM, NUDGE_PWM = 8, 20
NUDGE_MS, NUDGE_PAUSE_MS = 110, 80

TURN_90_PWM, TURN_90_MS = 20, 600
JPEG_QUALITY = 80

class MotorWrap:
    def __init__(self):
        self._set_fn=None; self._stop_fn=None
        try:
            from pinkylib import Motor
            self.m=Motor()
            for nm in ("enable","begin","init"):
                if hasattr(self.m,nm):
                    try: getattr(self.m,nm)()
                    except: pass; break
            for nm in ("set_speed","setSpeed","set_speeds","setSpeeds","speed","set_power","setPower","power","go","drive","run","move","set","write","setPWM","set_pwm","pwm","setLR","left_right"):
                if hasattr(self.m,nm): self._set_fn=getattr(self.m,nm); break
            for nm in ("stop","brake","standby","disable","release"):
                if hasattr(self.m,nm): self._stop_fn=getattr(self.m,nm); break
        except Exception as e:
            print("[WARN] pinkylib load fail:", e); self.m=None
    def set_speed(self, L, R):
        if not self._set_fn: print(f"[MOTOR] L={L} R={R}"); return
        try: self._set_fn(int(L), int(R))
        except Exception as e: print("[MOTOR] set_speed fail:", e)
    def stop(self):
        try:
            if self._stop_fn: self._stop_fn()
        except: pass

motor = MotorWrap()

picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": FRAME_SIZE},
    transform=Transform(hflip=True, vflip=True)
))
picam2.start()

aruco = cv2.aruco
aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)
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
except: pass

detector = aruco.ArucoDetector(aruco_dict, params) if hasattr(aruco,"ArucoDetector") else None
def detect_markers(img_for_detect):
    return detector.detectMarkers(img_for_detect) if detector else aruco.detectMarkers(img_for_detect, aruco_dict, parameters=params)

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

pose_lock = threading.Lock()
last_poses = []
global_frame = None
frame_lock = threading.Lock()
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
                for c,i in zip(corners, ids.flatten()):
                    try: d = estimate_dist_cm(c)
                    except: d = None
                    off = marker_center_x(c) - cx_img
                    poses.append({"id":int(i), "dist_cm":d, "off_px":off, "ts":time.time()})
                aruco.drawDetectedMarkers(bgr, corners, ids)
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

def nudge_turn(off_px):
    if off_px is None: motor.stop(); return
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
    motor.stop()
    motor.set_speed(0, TURN_90_PWM)
    time.sleep(TURN_90_MS/1000.0)
    motor.stop()
    time.sleep(0.1)

state = "APPROACH_0"
search_start = None
last_seen = {0:None,1:None,2:None,3:None,4:None}

def close_enough(p):
    return (p is not None) and (p.get("dist_cm") is not None) and (p["dist_cm"] <= TRIGGER_CM + TOL_CM)
def lost_for(id_, now):
    t = last_seen.get(id_)
    return (t is not None) and (now - t >= LOST_DEBOUNCE_S)

def control_loop():
    global state, search_start, last_seen
    while True:
        time.sleep(0.02)
        now = time.time()
        p0a = get_pose(0, False); p0  = get_pose(0, True)
        p1a = get_pose(1, False); p1  = get_pose(1, True)
        p2a = get_pose(2, False); p2  = get_pose(2, True)
        p3a = get_pose(3, False)
        p4a = get_pose(4, False); p4  = get_pose(4, True)

        if p0a: last_seen[0]=now
        if p1a: last_seen[1]=now
        if p2a: last_seen[2]=now
        if p3a: last_seen[3]=now
        if p4a: last_seen[4]=now

        if state=="APPROACH_0":
            if close_enough(p0): motor.stop(); state="SEARCH_1"; search_start=now; continue
            if lost_for(0, now): motor.stop(); state="SEARCH_1"; search_start=now; continue
            if p0a:
                off = p0a["off_px"]
                if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
                base = NEAR_FWD_PWM if (p0 and p0["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
                drive_with_soft_steer(base, off); continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="SEARCH_1":
            if p1a: motor.stop(); state="APPROACH_1"; continue
            if search_start and now-search_start > 10.0: motor.stop(); continue
            motor.set_speed(SEARCH_PWM, 0)

        elif state=="APPROACH_1":
            if close_enough(p1): motor.stop(); state="SEARCH_2"; search_start=now; continue
            if lost_for(1, now): motor.stop(); state="SEARCH_2"; search_start=now; continue
            if p1a:
                off = p1a["off_px"]
                if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
                base = NEAR_FWD_PWM if (p1 and p1["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
                drive_with_soft_steer(base, off); continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="SEARCH_2":
            if p2a: motor.stop(); state="APPROACH_2"; continue
            if search_start and now-search_start > 10.0: motor.stop(); continue
            motor.set_speed(0, SEARCH_PWM)

        elif state=="APPROACH_2":
            if close_enough(p2):
                motor.stop(); turn_left_90()
                state="FORWARD_3"; continue
            if lost_for(2, now):
                motor.stop(); turn_left_90()
                state="FORWARD_3"; continue
            if p2a:
                off = p2a["off_px"]
                if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
                base = NEAR_FWD_PWM if (p2 and p2["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
                drive_with_soft_steer(base, off); continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="FORWARD_3":
            if not p3a and lost_for(3, now):
                motor.stop(); state="SEARCH_4"; search_start=now; continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="SEARCH_4":
            if p4a: motor.stop(); state="APPROACH_4"; continue
            if search_start and now-search_start > 10.0: motor.stop(); continue
            motor.set_speed(0, SEARCH_PWM)

        elif state=="APPROACH_4":
            if close_enough(p4): motor.stop(); state="DONE"; continue
            if lost_for(4, now): motor.stop(); state="SEARCH_4"; search_start=now; continue
            if p4a:
                off = p4a["off_px"]
                if abs(off) >= HARD_TOL_PX: nudge_turn(off); continue
                base = NEAR_FWD_PWM if (p4 and p4["dist_cm"]<=TRIGGER_CM+1.5) else FWD_PWM
                drive_with_soft_steer(base, off); continue
            motor.set_speed(FWD_PWM, FWD_PWM)

        elif state=="DONE":
            motor.stop()

app = Flask(__name__)
HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Pinky ArUco</title>
<style>body{margin:0;background:#111;color:#eee;text-align:center}img{max-width:100vw;height:auto}</style>
</head><body><img src="/video"></body></html>"""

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

threading.Thread(target=capture_loop, daemon=True).start()
threading.Thread(target=control_loop, daemon=True).start()

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    finally:
        try: picam2.stop()
        except: pass
        motor.stop()
