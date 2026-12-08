"""由现场日志暴露的越线、碎片、证据与计算负载问题回归。"""
import contextlib
import io
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import light_strip_patrol_30fps as app
from disc_vision import DiscDetector
from test_disc_system import Buzzer,box


class FieldFailureTests(unittest.TestCase):
    def setUp(self):
        self.queue=app.OilPointQueue();self.buzzer=Buzzer()
        self.out=contextlib.redirect_stdout(io.StringIO());self.out.__enter__()
    def tearDown(self):self.out.__exit__(None,None,None)
    def step(self,y,label='black'):
        boxes=[] if y is None else [box(y)]
        self.queue.update(boxes,240,self.buzzer,decisions={
            b:dict(label=label,quality=1 if label!='unknown' else 0) for b in boxes})

    def test_two_black_observations_crossing_line_are_enough(self):
        self.step(160)
        self.assertEqual(self.buzzer.calls,0)
        self.step(180)
        self.assertEqual(self.buzzer.calls,1)
        self.step(175)
        self.assertEqual(self.buzzer.calls,1)

    def test_fragments_without_bright_lane_support_are_unknown(self):
        frame=np.full((240,320,3),(220,210,180),np.uint8)
        for candidate in [(181,172,13,2),(170,170,13,2),(196,168,13,3),(184,230,13,2)]:
            self.assertEqual(DiscDetector().evaluate_candidate(frame,candidate)['label'],'unknown')

    def test_two_black_votes_do_not_ignore_three_unknown_votes(self):
        for y,label in [(140,'black'),(145,'unknown'),(150,'black'),(155,'unknown'),(170,'unknown')]:
            self.step(y,label)
        self.assertEqual(self.buzzer.calls,0)
        self.assertEqual(self.queue.points[0].color_label,'unknown')

    def test_first_seen_below_line_never_arms(self):
        for y in [182,184,190,200,210,230]:self.step(y)
        self.assertEqual(self.buzzer.calls,0)

    def test_crossing_refragmentation_below_line_does_not_repeat(self):
        for y in [140,150,160,170,180]:self.step(y)
        self.assertEqual(self.buzzer.calls,1)
        announced_id=self.queue.announcing.track_id
        self.buzzer.complete();self.step(185)
        self.assertEqual(self.queue.passed[0].track_id,announced_id)
        # 故意让新碎片远离旧框，匹配不到旧身份，仍不能在线下重新武装。
        for y in [225,225,225,225,225]:self.step(y)
        self.assertEqual(self.buzzer.calls,1)

    def test_current_unknown_cannot_use_old_black_votes_to_start_buzzer(self):
        for y in [140,150,160]:self.step(y)
        self.step(175,'unknown')
        self.assertEqual(self.buzzer.calls,0)
        self.step(180,'black')
        self.assertEqual(self.buzzer.calls,0)
        self.step(185,'black')
        self.assertEqual(self.buzzer.calls,1)

    def test_multiple_tracks_use_one_forward_backward_flow_pair(self):
        rng=np.random.default_rng(5)
        frame=rng.integers(0,255,(240,320,3),dtype=np.uint8)
        self.queue.points=[app.OilPoint((x,100,16,16)) for x in range(20,280,30)]
        self.queue._follow_visible_points(frame)
        with patch.object(cv2,'calcOpticalFlowPyrLK',wraps=cv2.calcOpticalFlowPyrLK) as lk:
            self.queue._follow_visible_points(frame)
        self.assertEqual(lk.call_count,2)


if __name__=='__main__':unittest.main()
