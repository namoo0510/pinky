#!/usr/bin/env python3
import time
import sys, os

# pinkylib 임포트를 위한 경로 설정 (안전성 확보)
HERE = os.path.abspath(os.path.dirname(__file__)) if '__file__' in globals() else os.getcwd()
for p in [HERE, os.path.abspath(os.path.join(HERE, "..")), os.path.expanduser("~"),
          os.path.join(os.path.expanduser("~"), "Templates"), os.path.join(os.path.expanduser("~"), "pinkylib")]:
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

# LED 라이브러리 임포트
LED = None
try:
    from pinkylib import LED
    # rpi_ws281x 라이브러리에서 Color 함수를 가져옵니다.
    from rpi_ws281x import Color 
except Exception as e:
    print(f"[ERROR] LED 라이브러리 임포트 실패: {e}")

# 색상 정의 (RGB)
RED = Color(255, 0, 0)
GREEN = Color(0, 255, 0)
BLUE = Color(0, 0, 255)
OFF = Color(0, 0, 0)


def run_led_test():
    """LED 테스트 시퀀스를 실행합니다."""
    if LED is None:
        print("[SKIP] LED 테스트를 건너뜁니다. 라이브러리가 로드되지 않았습니다.")
        return

    led_strip = None
    try:
        # LED 객체 생성
        led_strip = LED()
        print("[INFO] LED 테스트 시작: 빨간색, 초록색, 파란색 순으로 켜집니다.")

        # 1. 빨간색 3초
        print("-> RED (3초)")
        led_strip.fill(RED)
        time.sleep(3)

        # 2. 초록색 3초
        print("-> GREEN (3초)")
        led_strip.fill(GREEN)
        time.sleep(3)

        # 3. 파란색 3초
        print("-> BLUE (3초)")
        led_strip.fill(BLUE)
        time.sleep(3)

        print("[INFO] LED 테스트 완료.")

    except Exception as e:
        print(f"[ERROR] LED 작동 중 오류 발생: {e}")
    finally:
        if led_strip:
            led_strip.fill(OFF) # 테스트 후 모든 LED 끄기
            led_strip.close()
            print("[INFO] LED 정리 완료.")


if __name__ == "__main__":
    run_led_test()