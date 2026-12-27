import unittest
import numpy as np
from live_replay import *
class TestReplay(unittest.TestCase):
    def test_toggle(self):
        sent=[]
        menu_once(sent.append,lambda _:None)
        self.assertEqual([struct.unpack(">i",b[-4:])[0] for b in sent],[0,0,0,1,0,0,0])
    def test_release_after_error(self):
        sent=[]
        def send(p):
            sent.append(p)
            if p==packet(1):raise OSError("test")
        with self.assertRaises(OSError):menu_once(send,lambda _:None)
        self.assertEqual(sent[-3:],[packet(0)]*3)
    def test_look_pulse(self):
        sent=[]
        look_once(sent.append,"right",lambda _:None)
        self.assertEqual([struct.unpack(">f",b[-4:])[0] for b in sent],[0.,0.,0.,.25,0.,0.,0.,0.,0.])
        with self.assertRaises(ValueError):look_once(sent.append,"up",lambda _:None)
    def test_look_release_on_error(self):
        sent=[]
        def send(p):
            sent.append(p)
            if p==look_packet(-.25):raise OSError("test")
        with self.assertRaises(OSError):look_once(send,"left",lambda _:None)
        self.assertEqual(sent[-5:],[look_packet(0.)]*5)
    def test_digital_look(self):
        out=[]
        digital_look_once(out.append,"left",lambda _:None)
        self.assertEqual([struct.unpack(">i",b[-4:])[0] for b in out],[0,0,0,1,0,0,0,0,0])
        self.assertTrue(all(b.startswith(b"/input/LookLeft") for b in out))
    def test_roles(self):
        self.assertEqual(classify_role([" LAUNCH PAD "]),"quick_menu")
        self.assertEqual(classify_role(["世界","unknown"]), "unknown")
        self.assertEqual(classify_role(["Worlds","Avatars"]),"unknown")
    def test_change(self):
        a=np.zeros((90,120),dtype=np.float32)
        b=a.copy();b[:10,:10]=1
        self.assertFalse(structural_change(a,b)["observable_change"])
        self.assertTrue(structural_change(a,np.ones_like(a))["observable_change"])
    def test_grade(self):
        self.assertEqual(grade("quick_menu","unknown",True,"tool_live"),"unverified")
        self.assertEqual(grade("quick_menu","gameplay",True,"tool_live"),"mismatch")
        self.assertEqual(grade("quick_menu","quick_menu",True,"skydive_teacher"),"matched")
        self.assertEqual(grade("quick_menu","quick_menu",False,"tool_live"),"unverified")
if __name__=="__main__":unittest.main()
