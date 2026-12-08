"""舵机 + 语音盒子 联合测试（安全小幅摆动）。

用法：
  python3 hardware_test.py              # 舵机 1500→1560→1440→1500 + 语音一次
  python3 hardware_test.py --no-servo   # 只测语音
  python3 hardware_test.py --no-voice   # 只测舵机
注意：不要加 sudo（root 没有音频会话，语音会失败）
"""
import argparse
import subprocess
import time

SERVO_PIN = 17          # BCM17 = 物理第 11 脚
MID_US = 1500
FREQ_HZ = 50


def voice_test():
    print("=== 语音盒子 ===", flush=True)
    sink = ""
    try:
        out = subprocess.run(["pactl", "list", "short", "sinks"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and "usb" in parts[1].lower():
                sink = parts[1]
                break
    except Exception as exc:
        print("  查 sink 失败:", exc)
    print("  sink:", sink or "(默认)", flush=True)
    if sink:
        subprocess.run(["pactl", "set-sink-mute", sink, "0"], check=False)
        subprocess.run(["pactl", "set-sink-volume", sink, "100%"], check=False)
    cmd = ["paplay"] + ([f"--device={sink}"] if sink else []) + ["voice.mp3"]
    t0 = time.monotonic()
    rc = subprocess.run(cmd, timeout=20, check=False).returncode
    print(f"  播放 rc={rc} 用时={time.monotonic()-t0:.2f}s", flush=True)
    return rc == 0


def servo_test():
    import RPi.GPIO as GPIO

    print(f"=== 舵机 (BCM{SERVO_PIN} / 物理第 11 脚) ===", flush=True)
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SERVO_PIN, GPIO.OUT, initial=GPIO.LOW)
    pwm = GPIO.PWM(SERVO_PIN, FREQ_HZ)
    pwm.start(0)
    ok = True
    try:
        for label, us in (("中位", 1500), ("右摆", 1560), ("左摆", 1440), ("回中", 1500)):
            duty = us / 200.0
            print(f"  {label} {us}us duty={duty:.1f}%", flush=True)
            pwm.ChangeDutyCycle(duty)
            time.sleep(0.8)
        pwm.ChangeDutyCycle(MID_US / 200.0)
        time.sleep(0.4)
        pwm.ChangeDutyCycle(0)
    except Exception as exc:
        ok = False
        print("  舵机异常:", exc, flush=True)
    finally:
        try:
            pwm.stop()
        finally:
            GPIO.cleanup(SERVO_PIN)
    print("  完成，已停 PWM", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-servo", action="store_true")
    ap.add_argument("--no-voice", action="store_true")
    a = ap.parse_args()
    if not a.no_voice:
        voice_test()
    if not a.no_servo:
        servo_test()
    print("=== 结束 ===", flush=True)


if __name__ == "__main__":
    main()