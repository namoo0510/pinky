from flask import Flask, jsonify
import threading
import time

app=Flask(__name__)
counter = 0

def counter_updater():
    global counter
    while True:
        time.sleep(1)
        counter += 1
        print(f"Counter updated: {counter}")

@app.route('/counter')
def get_counter():
    """현재 카운터 값을 JSON 형태로 반환"""
    return jsonify({"counter": counter})

if __name__ == '__main__':
    updater_thread= threading.Thread(target=counter_updater, daemon=True)
    updater_thread.start()

    app.run(host='0.0.0.0', port=5000)