"""Runtime contracts for lane tracking, bend detection, motion and alerts."""

import contextlib
import io
import threading
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

import light_strip_patrol_30fps as app
from disc_vision import DiscDetector
from vision_patched import BlackOnStripDetector
from wb_util import white_balance


class FakePwm:
    def __init__(self):
        self.duties = []
        self.stopped = False

    def ChangeDutyCycle(self, duty):
        self.duties.append(float(duty))

    def stop(self):
        self.stopped = True


class FakeGpio:
    def __init__(self):
        self.cleaned = []

    def cleanup(self, pin):
        self.cleaned.append(pin)


class FakeBuzzer:
    def __init__(self):
        self.error = None
        self.busy = False
        self.done = threading.Event()
        self.calls = 0

    def beep(self, times=3):
        self.calls += 1
        self.busy = True
        return True


class LaneVisionTests(unittest.TestCase):
    def test_near_wide_lane_wins_over_old_center_and_far_light(self):
        frame = np.full((480, 640, 3), 110, np.uint8)
        cv2.line(frame, (200, 479), (200, 80), (255, 255, 255), 24)
        cv2.line(frame, (450, 479), (450, 80), (255, 255, 255), 8)
        cv2.rectangle(frame, (400, 160), (530, 280), (255, 255, 255), -1)

        tracker = app.LightStripTracker()
        tracker.last_center = 450.0
        track = tracker.update(frame)

        self.assertTrue(track.valid)
        self.assertAlmostEqual(track.center_x, 200.0, delta=2.0)
        self.assertFalse(np.any(track.mask[:, 440:461]))
        self.assertFalse(np.any(track.mask[160:281, 400:531]))

    def test_horizontal_right_angle_survives_lane_selection(self):
        frame = np.full((480, 640, 3), 110, np.uint8)
        cv2.line(frame, (320, 479), (320, 360), (255, 255, 255), 20)
        cv2.line(frame, (320, 360), (550, 360), (255, 255, 255), 20)
        cv2.line(frame, (550, 360), (550, 60), (255, 255, 255), 20)
        cv2.line(frame, (100, 479), (100, 60), (255, 255, 255), 8)

        track = app.LightStripTracker().update(frame)
        offset, direction, detected = app.RowBendDetector().detect(track.mask)

        self.assertTrue(detected)
        self.assertGreater(direction, 0)
        self.assertGreater(abs(offset), 0.15 * frame.shape[1])
        self.assertTrue(np.all(track.mask[360, 320:551] > 0))


class MotionContractTests(unittest.TestCase):
    def motion(self):
        controller = app.MotionController(False, None, False)
        controller.pwm = FakePwm()
        controller.last_tick_at = 0.0
        return controller

    def test_straight_wave_uses_configured_amplitude_and_frequency(self):
        controller = self.motion()
        controller.set("forward", 0.0, 640, 0.0, False, False, True)
        controller.tick(0.25)

        self.assertAlmostEqual(
            controller.active_amplitude_us, app.STRAIGHT_WAVE_AMPLITUDE_US
        )
        self.assertAlmostEqual(
            controller.active_frequency_hz, app.STRAIGHT_WAVE_FREQUENCY_HZ
        )
        self.assertNotAlmostEqual(controller.commanded_pulse_us, app.SERVO_MID_US)

    def test_stop_returns_servo_to_neutral(self):
        controller = self.motion()
        controller.set("right3", 80.0)
        controller.set("stop")
        controller.tick(0.05)

        self.assertEqual(controller.commanded_pulse_us, app.SERVO_MID_US)
        self.assertEqual(controller.visual_trim_target_us, 0.0)
        self.assertEqual(controller.turn_bias_us, 0.0)

    def test_close_cleans_current_gpio_pin(self):
        controller = self.motion()
        gpio = FakeGpio()
        controller.gpio = gpio

        controller.close()

        self.assertTrue(controller.pwm.stopped)
        self.assertAlmostEqual(controller.pwm.duties[-1], 7.5)
        self.assertEqual(gpio.cleaned, [app.SERVO_PIN])


class BlackTargetTests(unittest.TestCase):
    def test_centerline_profile_finds_dark_spot_on_white_strip(self):
        frame = np.full((240, 320, 3), (90, 70, 50), np.uint8)
        mask = np.zeros((240, 320), np.uint8)
        cv2.line(frame, (160, 0), (160, 239), (255, 255, 255), 18)
        cv2.line(mask, (160, 0), (160, 239), 255, 18)
        cv2.circle(frame, (160, 190), 7, (220, 210, 180), -1)

        balanced = white_balance(frame)
        hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
        boxes = BlackOnStripDetector().find_candidates(
            hsv, SimpleNamespace(valid=True, mask=mask), bgr=balanced
        )

        self.assertTrue(boxes)
        self.assertTrue(any(box[1] <= 190 <= box[1] + box[3] for box in boxes))

    def test_queue_requires_identity_above_line_and_continuous_black_frames(self):
        queue = app.OilPointQueue()
        buzzer = FakeBuzzer()

        def step(y):
            box = (150, y - 5, 10, 10)
            decisions = {box: {"label": "black", "quality": 1.0}}
            with contextlib.redirect_stdout(io.StringIO()):
                queue.update([box], 240, buzzer, decisions=decisions)

        with contextlib.redirect_stdout(io.StringIO()):
            step(130)
            step(150)
        self.assertEqual(buzzer.calls, 0)

        with contextlib.redirect_stdout(io.StringIO()):
            step(185)
        self.assertEqual(buzzer.calls, 1)

        late_queue = app.OilPointQueue()
        late_buzzer = FakeBuzzer()
        for _ in range(3):
            box = (150, 185, 10, 10)
            with contextlib.redirect_stdout(io.StringIO()):
                late_queue.update(
                    [box], 240, late_buzzer,
                    decisions={box: {"label": "black", "quality": 1.0}},
                )
        self.assertEqual(late_buzzer.calls, 0)

    def test_bend_roi_is_not_reported_as_black(self):
        frame = np.full((240, 320, 3), 180, np.uint8)
        result = DiscDetector().evaluate_candidate(frame, (10, 20, 240, 180))
        self.assertEqual(result["label"], "unknown")
        self.assertEqual(result["reason"], "unbounded_or_bent_lane")


if __name__ == "__main__":
    unittest.main()
