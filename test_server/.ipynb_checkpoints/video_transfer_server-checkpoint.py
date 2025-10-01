# video_transfer_server.py
import cv2
import time
import threading
from flask import Flask, Response, render_template, request, jsonify
from picamera2 import Picamera2
from libcamera import Transform

# 'led_test.py' 파일에서 LED 클래스를 임포트합니다.
# 이 파일을 led_test.py 로 가정하고 import합니다.
from led_test import LED

app = Flask(__name__)

# 1. Picam2 초기화 및 설정
picam2 = Picamera2()
video_config = picam2.create_video_configuration(
    main={"size": (640, 480)},
    transform=Transform(hflip=True, vflip=True)
)
picam2.configure(video_config)
picam2.start()

# 2. LED 객체 초기화
try:
    # 8개의 LED가 GPIO 18번 핀에 연결되어 있다고 가정합니다.
    led_strip = LED(num=8, pin=18, brightness=0.5)
except Exception as e:
    print(f"LED 스트립 초기화 중 오류 발생: {e}")
    led_strip = None


# 3. 최신 프레임을 저장할 전역 변수 및 락
global_frame = None
frame_lock = threading.Lock()

def capture_frames():
    """백그라운드 스레드에서 프레임을 지속적으로 캡처합니다."""
    global global_frame
    while True:
        try:
            frame_data = picam2.capture_array()
            frame_data = cv2.cvtColor(frame_data, cv2.COLOR_RGB2BGR)
            ret, buffer = cv2.imencode('.jpg', frame_data)
            if not ret:
                continue
            frame = buffer.tobytes()
            with frame_lock:
                global_frame = frame
        except Exception as e:
            print(f"Error in capture_frames thread: {e}")
        time.sleep(0.01)

capture_thread = threading.Thread(target=capture_frames)
capture_thread.daemon = True
capture_thread.start()

# 4. 영상 스트리밍 및 웹 서버 기능
def gen_frames():
    """클라이언트에게 프레임을 스트리밍합니다."""
    while True:
        with frame_lock:
            frame = global_frame
        if frame is None:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.01)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# 5. 노트북으로부터 명령을 받는 엔드포인트
@app.route('/command', methods=['POST'])
def receive_command():
    try:
        data = request.json
        command = data.get('command')
        
        if not command:
            return jsonify({"status": "error", "message": "No command received"}), 400

        print(f"Received command: {command}")
        
        # --- 여기에 LED 제어 로직을 추가했습니다. ---
        if led_strip:
            if command == "LED_ON":
                print("LED를 켜는 중...")
                led_strip.fill((255, 255, 255))
            elif command == "LED_OFF":
                print("LED를 끄는 중...")
                led_strip.clear()
            elif command == "TAKE_PICTURE":
                 # 기존 코드와 동일한 동작
                print("사진을 촬영하는 중...")
            else:
                print(f"알 수 없는 명령: {command}")
        else:
            print("LED 스트립이 초기화되지 않았습니다.")
            
        return jsonify({"status": "success", "received_command": command})
    
    except Exception as e:
        print(f"명령 처리 중 오류 발생: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
    finally:
        picam2.stop()
        if led_strip:
            led_strip.clear()
            led_strip.show()
        print("서버가 종료되었습니다.")