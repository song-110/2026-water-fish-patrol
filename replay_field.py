"""同一现场JPEG序列：同步计算与修复后后台计算逐帧一致性检查。"""
import argparse
import collections
import contextlib
import io
import json
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import light_strip_patrol_30fps as app


class Buzzer:
    def __init__(self):
        self.done=threading.Event();self.error=None;self.busy=False
        self.now=0.;self.until=0.;self.calls=0
    def beep(self,*args):
        if self.busy:return False
        self.calls+=1;self.busy=True;self.done.clear();self.until=self.now+.75
        return True
    def tick(self,t):
        self.now=t
        if self.busy and t>=self.until:self.busy=False;self.done.set()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('frames',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('field_replay_validation.json'))
    parser.add_argument('--capture-log',type=Path)
    args=parser.parse_args()
    if args.capture_log:
        indices=[json.loads(s)['capture_seq'] for s in args.capture_log.read_text(encoding='utf-8').splitlines() if s.strip()]
    else:indices=[int(p.stem.split('_')[-1]) for p in sorted(args.frames.glob('raw_*.jpg'))]
    if not indices:raise ValueError('No input frames')
    worker=app.OilWorker(app.BlackOnStripDetector(),app.OilPointQueue(),Buzzer())
    tracker=app.LightStripTracker(scan_stride=1)
    synchronous=app.OilWorker(app.BlackOnStripDetector(),app.OilPointQueue(),Buzzer())
    counters=collections.Counter();events=[];last_calls=0
    started=time.perf_counter()
    worker.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for seq in indices:
                file=args.frames/f'raw_{seq:06d}.jpg'
                frame=cv2.imdecode(np.fromfile(file,np.uint8),1)
                if frame is None:raise ValueError(str(file))
                track=tracker.update(frame)
                for b in [worker.buzzer,synchronous.buzzer]:b.tick((seq-1)/20)
                boxes=synchronous.detector.find_candidates(frame,track)
                synchronous.queue.update(boxes,frame.shape[0],synchronous.buzzer,frame=frame,
                                         decisions=synchronous.detector.decisions)
                worker.submit(frame,track.mask,track.valid,seq)
                with worker.condition:
                    if not worker.condition.wait_for(lambda:worker.result['seq']==seq or worker.error is not None,timeout=5):
                        raise RuntimeError(f'Worker did not finish source frame {seq}')
                result=worker.latest()
                assert result['seq']==seq
                assert result['boxes']==boxes,seq
                assert result['diagnostics']==synchronous.detector.diagnostics,seq
                assert worker.buzzer.calls==synchronous.buzzer.calls,seq
                assert result['completed']==synchronous.queue.completed,seq
                expected=[(p.track_id,p.box,p.armed,p.ready,p.misses,p.color_label,list(p.color_votes)) for p in synchronous.queue.points]
                observed=[(p['id'],p['box'],p['armed'],p['ready'],p['misses'],p['color'],p['evidence']) for p in result['queue']]
                assert observed==expected,seq
                counters['images']+=1;counters['strip_valid']+=bool(track.valid)
                for d in result['diagnostics']:
                    counters['stage:'+d['stage']]+=1
                    for c in d['candidates']:counters[c['label']+'/'+c['reason']]+=1
                if worker.buzzer.calls>last_calls:
                    events.append(dict(image=seq,id=worker.queue.announcing.track_id,box=worker.queue.announcing.box))
                last_calls=worker.buzzer.calls
    finally:worker.close()
    report=dict(images=len(indices),synchronous_and_worker_identical=True,counters=dict(counters),
                simulated_buzzer_events=events,identities=worker.queue.next_track_id-1,
                submitted=worker.submitted,worked=worker.worked,replaced=worker.replaced,
                elapsed_seconds=time.perf_counter()-started,
                scope='JPEG replay with a completion barrier per submitted image; compares algorithm state, not real-time scheduling or hardware throughput. Assumes source at 20fps and simulated 0.75s buzzer. No independent physical target/color ground truth; event count is not detection accuracy.')
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
