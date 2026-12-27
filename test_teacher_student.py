import unittest
from teacher_student import compare
class PairTest(unittest.TestCase):
    def test_partial(self):
        t=dict(source="skydive_teacher",before="gameplay",actual="look_right",pose_same=False)
        s=dict(source="tool_live",before="gameplay",actual="look_right",grade="matched")
        self.assertEqual(compare(t,s)["grade"],"direction_or_role_match")
        self.assertEqual(compare(dict(t,actual="unknown"),s)["grade"],"unverified")
        self.assertEqual(compare(t,dict(s,actual="look_left"))["grade"],"mismatch")
if __name__=="__main__":unittest.main()
