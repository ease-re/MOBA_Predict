import time
import unittest
from pathlib import Path
import sys
import numpy as np
from PyQt6.QtCore import QCoreApplication
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from video import LiveVideoWorker


class CausalTests(unittest.TestCase):
    def test_read_then_process_in_order(self):
        app=QCoreApplication.instance() or QCoreApplication([])
        events=[]
        class Capture:
            def __init__(self):
                self.i=0
            def read(self):
                if self.i>=12:
                    return False,None
                i=self.i
                self.i+=1
                events.append(("read",i))
                return True,np.full((20,20,3),i,np.uint8)
            def release(self):
                pass
        class Tracker:
            def __init__(self,*args):
                self.matcher=type("Device",(),{"device":"test"})()
            def process(self,crop,detect_now=False):
                i=int(crop[0,0,0])
                events.append(("process",i))
                return []
        rows=[]
        worker=LiveVideoWorker("unused",(0,0,20,20),100,12,.5,"cpu")
        def receive(frame,row,speed,lag):
            rows.append(row)
            worker.acknowledge()
        worker.live_frame.connect(receive)
        with patch("video.open_video",return_value=Capture()), patch("vision_rt.FrameTracker",Tracker):
            worker.start()
            deadline=time.monotonic()+10
            while worker.isRunning() and time.monotonic()<deadline:
                app.processEvents()
                time.sleep(.002)
            worker.requestInterruption()
            worker.wait()
            app.processEvents()
        self.assertEqual([r["frame"] for r in rows],list(range(12)))
        self.assertEqual(events,[(kind,i) for i in range(12) for kind in ("read","process")])


if __name__=="__main__":
    unittest.main()
