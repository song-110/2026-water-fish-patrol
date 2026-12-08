"""HSV候选定位＋人工标注训练的CPU分类器；不驱动运动。"""
import cv2
import numpy as np
from hsv_candidates import DiscDetector as GeometryDetector, classify_color
from point_model import PointModel
from proposals import hsv_gap_candidates


def merge_proposals(frame,base):
    found=[dict(box=tuple(box),center=[box[0]+(box[2]-1)/2,box[1]+(box[3]-1)/2],source='original_hsv_geometry') for box in base]
    scale=min(frame.shape[1]/320,frame.shape[0]/240)
    for candidate in hsv_gap_candidates(frame):
        if not any(np.linalg.norm(np.array(candidate['center'])-np.array(p['center']))<max(2,3*scale) for p in found):found.append(candidate)
    return found


def predict_candidates(frame,proposals,model):
    probabilities=model.probabilities(frame,[p['center'] for p in proposals])
    decisions=[]
    for proposal,votes in zip(proposals,probabilities):
        if votes[1]>=.65:label,reason='black','learned_black'
        elif votes[2]>=.55:label,reason='other','learned_other'
        elif votes[0]>=.50:label,reason='unknown','learned_background_rejected'
        else:label,reason='unknown','learned_uncertain'
        decisions.append(dict(**proposal,label=label,reason=reason,
                              accepted=reason!='learned_background_rejected',
                              quality=float(max(votes)),votes=dict(background=float(votes[0]),black=float(votes[1]),other=float(votes[2]))))
    # 同一缺口的两种HSV提案只保留置信票更高的一份，避免重复入队。
    kept=[]
    for decision in sorted(decisions,key=lambda p:max(p['votes']['black'],p['votes']['other']),reverse=True):
        x,y,w,h=decision['box'];center=np.array(decision['center'])
        duplicate=False
        for old in kept:
            xx,yy,ww,hh=old['box']
            intersection=max(0,min(x+w,xx+ww)-max(x,xx))*max(0,min(y+h,yy+hh)-max(y,yy))
            if intersection>.3*min(w*h,ww*hh) and np.linalg.norm(center-np.array(old['center']))<max(3,.5*max(w,h,ww,hh)):
                duplicate=True;break
        if not duplicate:kept.append(decision)
    return sorted(kept,key=lambda p:p['center'][1])


class DiscDetector:
    def __init__(self):
        self.geometry=GeometryDetector();self.model=PointModel()
        self.diagnostics=[];self.decisions={};self.new_detection=False

    def evaluate_candidate(self, frame, box):
        """Evaluate one caller-supplied ROI for sample validation.

        The production path uses the centerline detector in vision_patched.py.
        This method exposes the RGB color classifier for the retained sample
        suite; it does not restore the original random-forest proposal flow.
        """
        height, width = frame.shape[:2]
        x, y, w, h = (int(v) for v in box)
        if w >= 0.55 * width and h >= 0.50 * height:
            return dict(label="unknown", quality=0.0,
                        reason="unbounded_or_bent_lane")
        pad = max(4, round(min(height, width) * 0.02))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
        roi = frame[y0:y1, x0:x1]
        if roi.size:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            bright = (hsv[:, :, 2] >= 245) & (hsv[:, :, 1] <= 60)
            min_support = max(4, int(np.ceil(0.02 * bright.size)))
            if int(np.count_nonzero(bright)) < min_support:
                return dict(label="unknown", quality=0.0,
                            reason="no_bright_strip_support")
        return classify_color(frame, (x, y, w, h))

    def find_candidates(self,frame,track=None):
        base=self.geometry.find_candidates(frame)
        proposals=merge_proposals(frame,base)
        results=predict_candidates(frame,proposals,self.model)
        self.decisions={tuple(r['box']):{k:v for k,v in r.items() if k!='box'} for r in results if r['accepted']}
        geometry_info=self.geometry.diagnostics[0]
        self.diagnostics=[dict(stage='learned_classified' if results else geometry_info['stage'],
                               segments=geometry_info['segments'],candidates=results)]
        return list(self.decisions)
