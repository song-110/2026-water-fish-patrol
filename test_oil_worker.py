"""独立快照、来源序号、异常传播与完整候选/跟踪回归。"""
import ast
import copy
import io
import json
from pathlib import Path
import threading
import unittest
import tempfile
import contextlib
from unittest.mock import MagicMock,patch
import cv2
import numpy as np
import light_strip_patrol_30fps as app


class Detector:
    def __init__(self):
        self.decisions={};self.diagnostics=[];self.new_detection=False
    def find_candidates(self,frame,track):
        boxes=[(10,10+i*15,10,8) for i in range(6)]
        self.decisions={b:dict(label='black',quality=1.) for b in boxes}
        self.diagnostics=[dict(stage='classified' if track.valid else 'strip_lost',
                               source=int(frame[0,0,0]),candidates=[dict(box=b) for b in boxes])]
        return boxes


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.detector=Detector()
        self.queue=MagicMock(points=[],passed=[],completed=0,announcing=None)
        self.buzzer=MagicMock(busy=False)
        self.buzzer.done=threading.Event()
        self.worker=app.OilWorker(self.detector,self.queue,self.buzzer)
        self.worker.start()
    def tearDown(self):self.worker.close()
    def submit(self,seq,valid=True):
        frame=np.full((120,160,3),seq,np.uint8)
        mask=np.full((120,160),255,np.uint8)
        self.assertTrue(self.worker.submit(frame,mask,valid,seq))
        with self.worker.condition:
            self.assertTrue(self.worker.condition.wait_for(
                lambda:self.worker.result['seq']==seq or self.worker.error is not None,timeout=3))
        return self.worker.latest()

    def test_source_sequence_and_diagnostics_advance(self):
        for seq in [1,4,6]:
            result=self.submit(seq)
            self.assertEqual(result['seq'],seq)
            self.assertEqual(result['diagnostics'][0]['source'],seq)
        self.assertEqual(self.worker.latest()['worked'],3)

    def test_reading_old_result_does_not_run_detection_or_confirm_again(self):
        result=self.submit(1)
        for _ in range(10):self.assertEqual(self.worker.latest()['seq'],result['seq'])
        self.assertEqual(self.worker.latest()['worked'],1)
        self.assertEqual(self.queue.update.call_count,1)

    def test_snapshot_is_deeply_detached_from_detector_and_next_reader(self):
        result=self.submit(1)
        result['diagnostics'][0]['candidates'].clear()
        result['decisions'].clear()
        self.assertEqual(len(self.detector.diagnostics[0]['candidates']),6)
        self.assertEqual(len(self.worker.latest()['diagnostics'][0]['candidates']),6)

    def test_no_four_candidate_truncation(self):
        self.assertEqual(len(self.submit(1)['boxes']),6)
        self.assertEqual(len(self.queue.update.call_args.args[0]),6)

    def test_tracking_frame_and_passed_identities_preserved_when_many(self):
        self.queue.points=[app.OilPoint((10,10,10,10),track_id=i) for i in range(4)]
        self.queue.passed=[app.OilPoint((20,20,10,10),track_id=i+4) for i in range(4)]
        self.submit(1)
        self.assertIsNotNone(self.queue.update.call_args.kwargs['frame'])
        self.assertEqual(len(self.queue.passed),4)

    def test_duplicate_submission_not_counted_as_another_observation(self):
        self.submit(1)
        self.assertFalse(self.worker.submit(np.zeros((120,160,3),np.uint8),np.zeros((120,160),np.uint8),True,1))
        self.assertEqual(self.worker.latest()['submitted'],1)

    def test_overwritten_pending_frames_are_counted(self):
        entered=threading.Event();release=threading.Event()
        original=self.detector.find_candidates
        def blocked(frame,track):
            if frame[0,0,0]==1:
                entered.set()
                if not release.wait(3):raise RuntimeError('test barrier not released')
            return original(frame,track)
        self.detector.find_candidates=blocked
        frame=np.zeros((120,160,3),np.uint8);mask=np.zeros((120,160),np.uint8)
        try:
            self.worker.submit(frame+1,mask,True,1)
            self.assertTrue(entered.wait(3))
            self.worker.submit(frame+2,mask,True,2)
            self.worker.submit(frame+3,mask,True,3)
        finally:release.set()
        with self.worker.condition:
            self.assertTrue(self.worker.condition.wait_for(lambda:self.worker.result['seq']==3,timeout=3))
        result=self.worker.latest()
        self.assertEqual(result['submitted'],3)
        self.assertEqual(result['worked'],2)
        self.assertEqual(result['replaced'],1)

    def test_error_is_reported_to_main_instead_of_silent_continuation(self):
        self.detector.find_candidates=MagicMock(side_effect=ValueError('sentinel'))
        self.worker.submit(np.zeros((120,160,3),np.uint8),np.zeros((120,160),np.uint8),True,1)
        with self.worker.condition:
            self.assertTrue(self.worker.condition.wait_for(lambda:self.worker.error is not None,timeout=3))
        with self.assertRaisesRegex(RuntimeError,'后台失败'):self.worker.latest()

    def test_completed_detections_have_separate_source_aligned_log(self):
        self.worker.log_file=io.StringIO()
        self.submit(1);self.submit(3,valid=False)
        rows=[json.loads(s) for s in self.worker.log_file.getvalue().splitlines()]
        self.assertEqual([r['seq'] for r in rows],[1,3])
        self.assertEqual([r['strip'] for r in rows],[True,False])

    def test_main_never_reads_or_overwrites_worker_owned_objects(self):
        tree=ast.parse(Path(app.__file__).read_text(encoding='utf-8'))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        for node in ast.walk(main):
            if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name):
                self.assertNotIn(node.value.id,('detector','oil_queue'))




class MainThreadIntegrationTests(unittest.TestCase):
    def test_patched_proxy_main_log_uses_result_sequence_and_fresh_contract(self):
        frames=[np.full((240,320,3),value,np.uint8) for value in range(1,7)]

        class FakeProxy:
            def __init__(self,*args,**kwargs):
                self.calls=0;self.submitted=0;self.closed=False
            def submit(self,frame,track):
                self.submitted+=1
            def latest(self):
                self.calls+=1
                if self.calls>5:raise KeyboardInterrupt('test completed')
                seq=-1 if self.calls==1 else self.calls-1
                return dict(seq=seq,boxes=[],completed=max(0,seq),
                            new_detection=False,announcing=None,busy=False,done=True,
                            fresh=self.calls>1)
            def close(self):
                self.closed=True

        proxy=FakeProxy()
        index=0
        def latest():
            nonlocal index
            if index==len(frames):raise KeyboardInterrupt('test completed')
            index+=1
            return frames[index-1],index
        grabber=MagicMock(error=None)
        grabber.latest.side_effect=latest
        cap=MagicMock()
        cap.isOpened.return_value=True
        cap.get.side_effect=lambda prop:320 if prop==cv2.CAP_PROP_FRAME_WIDTH else 240
        motion=MagicMock(command='forward',motion_mode='straight',turn_direction=1,
                         bend_id=0,status='TEST',pwm=None)
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/'diag.jsonl'
            with patch('sys.argv',['field','--headless','--drive-buzzer','--stats','--diag-log',str(log)]), \
                 patch.object(app.cv2,'VideoCapture',return_value=cap), \
                 patch.object(app.cv2,'destroyAllWindows'), \
                 patch.object(app,'FrameGrabber',return_value=grabber), \
                 patch.object(app,'PatchedOilProxy',return_value=proxy), \
                 patch.object(app,'MotionController',return_value=motion), \
                 patch.object(app,'VoiceNotifier'),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):app.main()
            rows=[json.loads(s) for s in log.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['capture_seq'] for r in rows],[1,2,3,4,5])
            self.assertEqual([r['worker_seq'] for r in rows],[-1,1,2,3,4])
            self.assertEqual(rows[0]['diagnostics'],[])
            self.assertFalse(rows[0]['detected'])
            self.assertTrue(all(r['detected'] for r in rows[1:]))
            self.assertTrue(proxy.closed)
            cap.set.assert_any_call(cv2.CAP_PROP_FPS,20.0)


if __name__=='__main__':unittest.main()
