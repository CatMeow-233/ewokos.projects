"""threading/queue/concurrent.futures on EwokOS kernel threads."""
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor


class TestThreading(unittest.TestCase):
    def test_thread_join(self):
        out = []
        t = threading.Thread(target=lambda: out.append(1))
        t.start()
        t.join(5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(out, [1])

    def test_lock(self):
        lock = threading.Lock()
        counter = [0]
        def worker():
            for _ in range(1000):
                with lock:
                    counter[0] += 1
        ts = [threading.Thread(target=worker) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10.0)
        self.assertEqual(counter[0], 4000)

    def test_event(self):
        ev = threading.Event()
        self.assertFalse(ev.wait(0.01))
        ev.set()
        self.assertTrue(ev.wait(0.01))


class TestQueue(unittest.TestCase):
    def test_producer_consumer(self):
        q = queue.Queue()
        got = []
        def consumer():
            while True:
                item = q.get()
                if item is None:
                    break
                got.append(item)
        t = threading.Thread(target=consumer)
        t.start()
        for i in range(50):
            q.put(i)
        q.put(None)
        t.join(5.0)
        self.assertEqual(got, list(range(50)))


class TestThreadPool(unittest.TestCase):
    def test_executor_map(self):
        with ThreadPoolExecutor(max_workers=3) as ex:
            self.assertEqual(list(ex.map(lambda x: x * x, range(6))),
                             [0, 1, 4, 9, 16, 25])

    def test_submit_result(self):
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut = ex.submit(sum, range(101))
            self.assertEqual(fut.result(5.0), 5050)


if __name__ == "__main__":
    unittest.main()