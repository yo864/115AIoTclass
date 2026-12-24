import unittest
from types import SimpleNamespace
import torch
from ppe.infer import analyze
from ppe.prepare import class_mapping, parse_rows

def result(ids):
    return SimpleNamespace(names={0:'helmet',1:'head'},boxes=[SimpleNamespace(cls=torch.tensor(i),conf=torch.tensor(.9),xyxy=torch.tensor([[0.,0.,20.,20.]])) for i in ids])
class HelmetTest(unittest.TestCase):
    def test_empty_unknown(self): self.assertFalse(analyze(result([]))['review_required'])
    def test_helmet_only(self): self.assertFalse(analyze(result([0]))['review_required'])
    def test_head_alert(self): self.assertTrue(analyze(result([1]))['review_required'])
    def test_mixed(self): self.assertEqual(analyze(result([0,1,1]))['head_boxes'],2)
    def test_mapping(self): self.assertEqual(class_mapping({'names':['head','helmet']}),{0:1,1:0})
    def test_invalid_box(self):
        with self.assertRaises(ValueError): parse_rows('0 .5 .5 0 .2',{0:0})
    def test_old_model_rejected(self):
        with self.assertRaises(ValueError): analyze(SimpleNamespace(names={0:'helmet',1:'vest'},boxes=[]))
if __name__=='__main__': unittest.main()
