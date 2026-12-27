import unittest
from connection_state import parse
class ConnectionTest(unittest.TestCase):
    def test_disconnect_and_rejoin(self):
        x=b"[Behaviour] Entering Room hidden\n[Behaviour] Joining hidden\nWorld loaded\n[Behaviour] Entering world hidden\n"
        a=parse(x,"test");self.assertEqual(a["state"],"IN_WORLD")
        self.assertEqual(parse(x+b"[Behaviour] Disconnected\n","test")["state"],"DISCONNECTED")
        b=parse(x+b"[Behaviour] Disconnected\n"+x,"test");self.assertEqual(b["state"],"IN_WORLD");self.assertNotEqual(a["epoch"],b["epoch"])
        self.assertEqual(parse(b"[Behaviour] Entering Room hidden\n")["state"],"TRANSITION")
if __name__=="__main__":unittest.main()
