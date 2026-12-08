"""运动中薄目标身份连续性和真正两帧确认的针对性回归。"""
import contextlib
import io
import unittest
import cv2
import numpy as np
import light_strip_patrol_30fps as app
from disc_vision import DiscDetector
from test_disc_system import Buzzer


class TrackingRepairTests(unittest.TestCase):
    def test_two_black_frames_recover_after_earlier_unknown(self):
        point=app.OilPoint((150,140,13,3))
        for label in ['unknown','unknown','black','black']:
            app.OilPointQueue._record_color(point,dict(label=label,quality=0 if label=='unknown' else 1))
        self.assertEqual(point.color_label,'black')

    def test_thin_moving_target_keeps_identity_and_announces_once(self):
        queue,buzzer=app.OilPointQueue(),Buzzer()
        identities=[]
        with contextlib.redirect_stdout(io.StringIO()):
            for cy in [130,150,173,183]:
                box=(150,cy-1,13,3)
                queue.update([box],240,buzzer,decisions={box:dict(label='black',quality=1)})
                identities.append(queue.points[0].track_id)
            self.assertEqual(buzzer.calls,1)
            self.assertEqual(len(set(identities)),1)
            buzzer.complete()
            box=(150,176,13,3)
            for _ in range(5):
                queue.update([box],240,buzzer,decisions={box:dict(label='black',quality=1)})
            self.assertEqual(buzzer.calls,1)

    def test_blurred_two_row_target_with_real_color_and_lane_support_is_allowed(self):
        frame=np.full((240,320,3),(160,120,90),np.uint8)
        frame[:,150:171]=255
        frame[150:152,154:167]=(220,210,180)
        result=DiscDetector().evaluate_candidate(frame,(154,150,13,2))
        self.assertEqual(result['label'],'black')


if __name__=='__main__':unittest.main()
