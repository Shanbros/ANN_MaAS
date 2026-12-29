import unittest
from scripts.hard_reviewed import splits,reviewed_source,EDITS
from scripts.hard_trained_report import score


class ReviewedTest(unittest.TestCase):
    def test_extra_training(self):
        from scripts.hard_trained import extension
        data=splits()
        extra=extension(data)
        self.assertEqual(len({r['id'] for r in extra}),8)
        self.assertFalse({r['id'] for r in extra} & {r['id'] for group in data.values() for r in group})
        self.assertEqual(extra[1]['target'],3*5+4*4884838+5*4+4884838*7-(5+4884838+4+7))

    def test_labels(self):
        rows=splits()['test']
        original=reviewed_source()[:50]
        self.assertEqual([r['index'] for r in rows],[r['index'] for r in original])
        self.assertEqual([n for n,(old,new) in enumerate(zip(original,rows),1) if old['target']!=new['target']],
                         [1,3,16,27,29,30,34,37,40,45,48])
        stan=rows[2]['target']
        self.assertEqual(stan+5+stan+(stan+13)/4,780783)
        self.assertEqual(rows[28]['target'],1615657115893500)
        self.assertEqual(rows[47]['target'],25885044402075)

    def test_alignment(self):
        data=splits()
        rows=[dict(id=r['id'],position=i,edited=i in EDITS,status='correct',answer=r['target']) for i,r in enumerate(data['test'],1)]
        self.assertEqual(sum(score(data,rows)),50)
        rows[0]['status']='missing'
        self.assertEqual(sum(score(data,rows)),49)
        with self.assertRaises(ValueError):score(data,rows[::-1])
        rows[2]['answer']=147
        with self.assertRaises(ValueError):score(data,rows)
