import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import threading
import time
from types import SimpleNamespace

from profile_driving import export_systems, number, METRICS, Recorder


class ProfileTests(unittest.TestCase):
    def test_step_and_source_ranges_balance_at_end_of_loader(self):
        root = Path(__file__).absolute().parents[1]/'tmp'
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(root)) as folder:
            ranges = []
            cuda = SimpleNamespace(nvtx=SimpleNamespace(RangePush=ranges.append, RangePop=ranges.pop),
                get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None))
            args = SimpleNamespace(output=folder, mode='monitor', warmup=0)
            resource = SimpleNamespace(lock=threading.Lock(), latest={'perf_ns':time.perf_counter_ns()}, errors=[])
            rec = Recorder(args, SimpleNamespace(cuda=cuda), resource)
            rec.train_source, rec.active, rec.epoch = 'train', True, 1
            batch = [SimpleNamespace(data=SimpleNamespace(shape=(2,3,66,200)))]
            rec.next_batch(lambda _:batch, None)
            def exhausted(_): raise StopIteration
            with self.assertRaises(StopIteration):
                rec.next_batch(exhausted, None)
            self.assertEqual(ranges, [])
            self.assertEqual(rec.stack, [])
            self.assertEqual(len(rec.steps), 1)
            self.assertGreater(rec.steps[0]['step_ms'], 0)
            rec.close()

    def test_unavailable_hardware_values_are_not_zero(self):
        self.assertIsNone(number('[N/A]'))
        self.assertIsNone(number('[Not Supported]'))
        self.assertEqual(number(' 0 '), 0.0)
        self.assertEqual(len(set(METRICS)), 12)

    def test_cuda_api_correlates_to_innermost_source_on_same_thread(self):
        root = Path(__file__).absolute().parents[1]/'tmp'
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(root)) as folder:
            output = Path(folder)
            (output/'sources.json').write_text(json.dumps({
                'outer': {'file':'outer.py','line':10}, 'inner':{'file':'inner.py','line':20}}))
            database = output/'timeline.sqlite'
            db = sqlite3.connect(str(database))
            db.executescript('''
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                INSERT INTO StringIds VALUES(1,'test_kernel');
                CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
                INSERT INTO NVTX_EVENTS VALUES(0,1000,1,'step:1:1',NULL);
                INSERT INTO NVTX_EVENTS VALUES(10,900,1,'src:outer',NULL);
                INSERT INTO NVTX_EVENTS VALUES(20,400,1,'src:inner',NULL);
                INSERT INTO NVTX_EVENTS VALUES(50,60,2,'src:outer',NULL);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,globalTid INTEGER,correlationId INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(55,1,100);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(600,1,101);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,correlationId INTEGER,demangledName INTEGER,shortName INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(100,200,100,1,1);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(700,800,101,1,1);
            ''')
            db.commit()
            db.close()
            export_systems(database, output)
            import csv
            with (output/'kernel_sources.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['file'] for r in rows], ['inner.py','outer.py'])
            self.assertEqual([r['step'] for r in rows], ['step:1:1']*2)
            self.assertEqual(rows[0]['kernel'], 'test_kernel')


if __name__ == '__main__':
    unittest.main()
