import math
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from hero_recognizer.core import DEFAULT_ASSETS, read_image
from vision_rt import FrameTracker
from playback import boxes_at
from evaluate import evaluate


class TrackingTests(unittest.TestCase):
    def test_moving_icons(self):
        bg=read_image(DEFAULT_ASSETS/"background/base1.jpg")
        names=["上官婉儿","亚瑟","不知火舞"]
        teams=["我方英雄","敌方英雄","用户英雄"]
        icons=[cv2.resize(read_image(DEFAULT_ASSETS/t/(n+".png"),-1),(38,38),
                          interpolation=cv2.INTER_AREA) for n,t in zip(names,teams)]
        tracker=FrameTracker(30,"cpu",15)
        hits=0
        for i in range(30):
            image=bg.copy()
            for j,icon in enumerate(icons):
                x=35+j*105+round(15*math.sin(i/12+j))
                y=45+j*95+round(12*math.cos(i/14+j))
                alpha=icon[:,:,3:4].astype(np.float32)/255
                image[y:y+38,x:x+38]=(icon[:,:,:3]*alpha+image[y:y+38,x:x+38]*(1-alpha)).astype(np.uint8)
            heroes=tracker.process(image,detect_now=i%15==0)
            self.assertEqual(set(h["name"] for h in heroes),set(names))
            hits+=len(heroes)
        self.assertEqual(hits,90)

    def test_evaluation_and_playback(self):
        h={"name":"小乔","team":"我方","box_in_minimap":[0,0,20,20]}
        rows=[{"frame":0,"heroes":[h]},{"frame":10,"heroes":[dict(h,estimated=True)]}]
        self.assertTrue(boxes_at(rows,10,15)[0]["estimated"])
        result=evaluate({"samples":rows},{"frames":[{"frame":0,"heroes":[h]}]})
        self.assertEqual(result["precision"],1)
        self.assertEqual(result["recall"],1)


if __name__=="__main__":
    unittest.main()
