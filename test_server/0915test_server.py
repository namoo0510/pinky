import cv2
import time
import threading
from flask import Flask, Response, render_template, request
from picamera2 import Picamera2
from libcamera import Transform

# pinky_lcd 라이브러리 임포트
from pinky_lcd.pinky_lcd import LCD
from PIL import Image, ImageDraw, ImageFont
import numpy as np

app = Flask(__name__)

# 1. Picam2를 전역으로 한 번만 초기화
picam2 = Picamera2()
video_config = picam2.create_video_configuration(
    main={"size": (320, 240)},
    transform=Transform(hflip=True, vflip=True)
)
picam2.configure(video_config)
picam2.start()

# 2. 최신 프레임과 YOLO 결과를 저장할 전역 변수와 락 생성
global_frame = None
global_yolo_count_red = 0
global_yolo_count_green = 0
frame_lock = threading.Lock()
yolo_count_lock = threading.Lock()

# LCD 초기화 및 전역 객체 생성
lcd = LCD()
lcd.clear(color=0x0000) # LCD 화면 초기화 (검은색)

def capture_frames():
    """백그라운드 스레드에서 지속적으로 프레임을 캡처하여 global_frame 갱신"""
    global global_frame
    while True:
        frame_data = picam2.capture_array()
        frame_data = cv2.cvtColor(frame_data, cv2.COLOR_RGB2BGR)
        ret, buffer = cv2.imencode('.jpg', frame_data)
        if not ret:
            continue
        frame = buffer.tobytes()
        
        with frame_lock:
            global_frame = frame
        
        time.sleep(0.01)

def gen_frames():
    """각 클라이언트의 요청마다 호출되어 global_frame을 스트리밍"""
    while True:
        with frame_lock:
            frame = global_frame
        if frame is None:
            continue
        yield ( b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.01)

# 노트북에서 YOLO 결과를 수신하는 라우트 추가
@app.route('/yolo_result', methods=['POST'])
def receive_yolo_result():
    global global_yolo_count_red, global_yolo_count_green
    
    if request.is_json:
        data = request.get_json()
        red_count = data.get('red_count', 0)
        green_count = data.get('green_count', 0)
        
        with yolo_count_lock:
            global_yolo_count_red = red_count
            global_yolo_count_green = green_count
        
        print(f"노트북으로부터 객체 수신: red={red_count}개, green={green_count}개")
        
        # LCD에 객체 수 표시
        display_on_lcd(red_count, green_count)
        
        return {"status": "success"}, 200
    else:
        return {"status": "error", "message": "JSON 형식이 아닙니다."}, 400

# LCD에 텍스트를 그리는 함수
def display_on_lcd(red_count, green_count):
    # PIL(Pillow)을 사용해 LCD에 표시할 이미지 생성
    img = Image.new('RGB', (lcd.w, lcd.h), color = (0, 0, 0)) # 검은 배경
    d = ImageDraw.Draw(img)

    # 폰트 설정
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except IOError:
        font = ImageFont.load_default()

    # 'red' 객체 수 표시
    text_red = f"Red: {red_count}"
    d.text((10, 50), text_red, font=font, fill=(255, 0, 0)) # 빨간색 텍스트

    # 'green' 객체 수 표시
    text_green = f"Green: {green_count}"
    d.text((10, 150), text_green, font=font, fill=(0, 255, 0)) # 초록색 텍스트

    # LCD에 이미지 표시
    lcd.img_show(img)

@app.route('/')
def index():
    return '<h1>Raspberry Pi Video Streamer</h1>'

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    try:
        # 백그라운드 스레드 시작
        capture_thread = threading.Thread(target=capture_frames)
        capture_thread.daemon = True
        capture_thread.start()

        app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
    finally:
        picam2.stop()
        lcd.close() # 프로그램 종료 시 LCD를 안전하게 정리