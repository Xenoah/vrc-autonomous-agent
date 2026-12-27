import unittest
from dashboard import lan_config,allowed_client
class LanTest(unittest.TestCase):
    def test_allow(self):
        b,n=lan_config("192.168.0.2","192.168.0.0/24")
        self.assertTrue(allowed_client("192.168.0.2:8765","192.168.0.31",b,n))
        self.assertFalse(allowed_client("192.168.0.2:8765","192.168.1.31",b,n))
        self.assertFalse(allowed_client("evil.example","192.168.0.31",b,n))
        self.assertFalse(allowed_client("192.168.0.2:8765","8.8.8.8",b,n))
    def test_disallow(self):
        for i,n in (("0.0.0.0","0.0.0.0/0"),("8.8.8.8","8.8.8.0/24"),("192.168.0.2","192.168.1.0/24"),("10.0.0.2","10.0.0.0/8"),("192.168.0.0","192.168.0.0/24")):
            with self.assertRaises(ValueError):lan_config(i,n)
if __name__=="__main__":unittest.main()
