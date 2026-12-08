"""现场整合入口回归；摄像头、GPIO和运动输出全部替换为测试对象。"""
import ast
import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import light_strip_patrol_30fps as app
from disc_vision import classify_color,DiscDetector

ROOT=Path(__file__).resolve().parent


class DiscTests(unittest.TestCase):
    def test_only_conversation_samples(self):
        detector=DiscDetector()
        labels=json.loads((ROOT/'labels.json').read_text(encoding='utf-8'))
        self.assertEqual(len(labels),21)
        for row in labels:
            with self.subTest(id=row['id']):
                frame=cv2.imdecode(np.fromfile(ROOT/row['file'],np.uint8),1)
                if row['class_name']!='bend':
                    expected='black' if row['class_name']=='black_disc' else 'other'
                    self.assertEqual(classify_color(frame,row['box'])['label'],expected)
                final=detector.evaluate_candidate(frame,row['box'])
                self.assertEqual(final['label']=='black',row['class_name']=='black_disc')

    def test_clipped_and_achromatic_pixels_are_unknown(self):
        for value in [0,128,255]:
            frame=np.full((60,60,3),value,np.uint8)
            self.assertEqual(classify_color(frame,(10,10,40,40))['label'],'unknown')

    def test_bend_crop_does_not_generate_black_votes(self):
        row=next(r for r in json.loads((ROOT/'labels.json').read_text(encoding='utf-8')) if r['class_name']=='bend')
        frame=cv2.imdecode(np.fromfile(ROOT/row['file'],np.uint8),1)
        detector=DiscDetector();track=app.LightStripTracker(scan_stride=1).update(frame)
        for _ in range(2):
            detector.find_candidates(frame,track)
            self.assertTrue(all(d['label']!='black' for d in detector.decisions.values()))

    def test_movement_contract_snapshot(self):
        expected=json.loads((ROOT/'movement_ast_hashes.json').read_text())
        tree=ast.parse((ROOT/'light_strip_patrol_30fps.py').read_text(encoding='utf-8'))
        for node in tree.body:
            if getattr(node,'name',None) in expected:
                self.assertEqual(hashlib.sha256(ast.dump(node).encode()).hexdigest(),expected[node.name])


class EvidenceTests(unittest.TestCase):
    def step(self,q,b,observations,frame=None):
        boxes=[box(y) for y,label in observations]
        decisions={box(y):dict(label=label,quality=0. if label=='unknown' else 1.) for y,label in observations}
        q.update(boxes,240,b,frame=frame,decisions=decisions)

    def test_two_good_frames_and_unknown_at_line_do_not_announce(self):
        q,b=app.OilPointQueue(),Buzzer()
        with contextlib.redirect_stdout(io.StringIO()):
            self.step(q,b,[(145,'black')]);self.step(q,b,[(160,'black')])
            self.assertEqual(b.calls,0)
            self.step(q,b,[(185,'unknown')])
        self.assertEqual(b.calls,0)

    def test_one_good_frame_is_not_enough(self):
        q,b=app.OilPointQueue(),Buzzer()
        with contextlib.redirect_stdout(io.StringIO()):
            for y,label in [(180,'black'),(185,'unknown'),(190,'unknown')]:self.step(q,b,[(y,label)])
        self.assertEqual(b.calls,0)

    def test_other_point_does_not_block_black_point(self):
        q,b=app.OilPointQueue(),Buzzer()
        with contextlib.redirect_stdout(io.StringIO()):
            for y in [145,150,160,185]:self.step(q,b,[(220,'other'),(y,'black')])
        self.assertEqual(b.calls,1)
        self.assertEqual(q.announcing.y,185)

    def test_unknown_history_expires_and_dropout_resets(self):
        q,b=app.OilPointQueue(),Buzzer()
        with contextlib.redirect_stdout(io.StringIO()):
            self.step(q,b,[(140,'black')]);self.step(q,b,[(145,'black')])
            for _ in range(5):self.step(q,b,[(150,'unknown')])
            self.step(q,b,[(185,'unknown')])
            self.assertEqual(b.calls,0)
            self.step(q,b,[]);self.step(q,b,[(190,'black')])
        self.assertEqual(b.calls,0)

    def test_retired_point_and_next_point(self):
        q,b=app.OilPointQueue(),Buzzer();frame=np.full((240,320,3),100,np.uint8)
        with contextlib.redirect_stdout(io.StringIO()):
            for y in [145,160,180,200,210]:self.step(q,b,[(y,'black')],frame)
            b.complete();self.step(q,b,[(210,'black')],frame)
            for _ in range(12):self.step(q,b,[],frame)
            for _ in range(3):self.step(q,b,[(210,'black')],frame)
            self.assertEqual(b.calls,1)
            self.step(q,b,[],frame)
            for y in [140,150,160,175,180]:self.step(q,b,[(y,'black')],frame)
        self.assertEqual(b.calls,2)


if __name__=='__main__':unittest.main()


class Buzzer:
    def __init__(self):
        self.done=threading.Event()
        self.error=None
        self.busy=False
        self.calls=0
    def beep(self,times=3):
        if self.busy:return False
        self.calls+=1
        self.busy=True
        self.done.clear()
        return True
    def complete(self):
        self.busy=False
        self.done.set()
    def close(self):pass


def box(y):return (150,y-5,10,10)


