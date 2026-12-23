import sqlite3
import unittest
from build import database, evaluate, example


class Backtest(unittest.TestCase):
    def open_db(self, factory):
        db = factory()
        self.addCleanup(db.close)
        return db

    def test_one_percent_counts(self):
        a, b = evaluate(self.open_db(example), 100)
        self.assertEqual((a['tp'], a['fp'], a['fn'], a['tn']), (6, 4, 4, 986))
        self.assertEqual((a['precision'], a['recall'], a['base_rate']), (.6, .6, .01))
        self.assertEqual((b['tp'], b['fp'], b['fn'], b['tn']), (3, 7, 9, 981))

    def test_all_budgets(self):
        for budget in range(50, 501, 50):
            for d in evaluate(self.open_db(example), budget):
                self.assertEqual(d['tp'] + d['fp'], d['k'])
                self.assertEqual(d['tp'] + d['fn'], d['positives'])
                self.assertEqual(d['fp'] + d['tn'], d['n'] - d['positives'])

    def test_ties_and_floor(self):
        db = self.open_db(database)
        db.executemany('INSERT INTO scores VALUES (?,1,0.5)', [('b',), ('a',), ('c',)])
        db.executemany('INSERT INTO outcomes VALUES (?,?)', [('a',0), ('b',1), ('c',1)])
        d, = evaluate(db, 5000)
        self.assertEqual((d['k'], d['tp']), (1, 0))

    def test_empty_denominators(self):
        db = self.open_db(database)
        db.execute("INSERT INTO scores VALUES ('x',1,0.5)")
        db.execute("INSERT INTO outcomes VALUES ('x',0)")
        d, = evaluate(db, 100)
        self.assertIsNone(d['precision'])
        self.assertIsNone(d['recall'])

    def test_incomplete_labels(self):
        db = self.open_db(example)
        db.execute('DELETE FROM outcomes')
        with self.assertRaises(ValueError):
            list(evaluate(db, 100))

    def test_duplicate(self):
        db = self.open_db(example)
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("INSERT INTO scores SELECT * FROM scores LIMIT 1")

    def test_bad_budgets(self):
        for b in [-1, 0.5, 10001, True]:
            with self.assertRaises(ValueError):
                list(evaluate(self.open_db(database), b))
