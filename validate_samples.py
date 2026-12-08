"""只回放本次对话附件中的人工目标框，并记录真实执行平台与耗时。"""
import json
import platform
from pathlib import Path
import time
import cv2
import numpy as np
from disc_vision import DiscDetector,classify_color

ROOT=Path(__file__).resolve().parent


def main():
    labels=json.loads((ROOT/'labels.json').read_text(encoding='utf-8'))
    detector=DiscDetector();rows=[];frames=[]
    for row in labels:
        frame=cv2.imdecode(np.fromfile(ROOT/row['file'],np.uint8),1)
        frames.append(frame)
        rows.append(dict(id=row['id'],expected=row['class_name'],
                         color=classify_color(frame,row['box']),
                         final=detector.evaluate_candidate(frame,row['box'])))
    times=[]
    for _ in range(30):
        t=time.perf_counter()
        for frame,row in zip(frames,labels):detector.evaluate_candidate(frame,row['box'])
        times.append((time.perf_counter()-t)*1000/len(frames))
    model=Path('/proc/device-tree/model')
    board=model.read_text().strip('\x00') if model.exists() else None
    result=dict(scope='Only the 21 original attachments in this conversation; manually located ROIs.',
                results=rows,black_pass=sum(r['expected']=='black_disc' and r['final']['label']=='black' for r in rows),
                other_color_correct=sum(r['expected']=='other_disc' and r['color']['label']=='other' for r in rows),
                nonblack_accepted=sum(r['expected']!='black_disc' and r['final']['label']=='black' for r in rows),
                platform=platform.platform(),board_model=board,pi4_measured=bool(board and 'Raspberry Pi 4' in board),
                median_ms_per_manual_roi=float(np.median(times)),p95_ms_per_manual_roi=float(np.percentile(times,95)),
                limitations='Calibration playback, not independent field accuracy. ROI timings exclude camera, automatic target localization, tracking, file I/O and motion control. Optical improvements need physical installation.')
    (ROOT/'sample_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items() if k not in ['results','limitations']})
    assert result['black_pass']==13 and result['other_color_correct']==7 and result['nonblack_accepted']==0


if __name__=='__main__':main()
