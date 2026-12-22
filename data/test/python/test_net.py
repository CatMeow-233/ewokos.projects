"""socket/select/asyncio - exercises the libsocket additions (socketpair
over TCP loopback, if_nameindex) and the _asyncio builtin."""
import asyncio
import select
import socket
import unittest


class TestSocket(unittest.TestCase):
    def test_create_close(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.close()
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        u.close()

    def test_socketpair_roundtrip(self):
        # EwokOS has no AF_UNIX; libsocket emulates socketpair over TCP
        # loopback.  Both directions must carry data.
        a, b = socket.socketpair()
        try:
            a.sendall(b"ping")
            self.assertEqual(b.recv(4), b"ping")
            b.sendall(b"pong!")
            self.assertEqual(a.recv(5), b"pong!")
        finally:
            a.close()
            b.close()

    def test_select_on_socketpair(self):
        a, b = socket.socketpair()
        try:
            r, _, _ = select.select([b], [], [], 0.0)
            self.assertEqual(r, [])
            a.sendall(b"x")
            r, _, _ = select.select([b], [], [], 2.0)
            self.assertEqual(r, [b])
            self.assertEqual(b.recv(1), b"x")
        finally:
            a.close()
            b.close()

    def test_loopback_connect(self):
        # netd does not allocate ephemeral ports on bind(0) and has no
        # getsockname, so bind a fixed port outside socketpair's range.
        srv = socket.socket()
        for port in (39217, 39218, 39219, 39220):
            try:
                srv.bind(("127.0.0.1", port))
                break
            except OSError:
                continue
        else:
            srv.close()
            self.skipTest("no free fixed loopback port")
        srv.listen(1)
        cli = socket.socket()
        cli.connect(("127.0.0.1", port))
        conn, _ = srv.accept()
        cli.sendall(b"hi")
        self.assertEqual(conn.recv(2), b"hi")
        conn.close()
        cli.close()
        srv.close()

    def test_if_nameindex(self):
        pairs = socket.if_nameindex()
        self.assertTrue(pairs)
        for idx, name in pairs:
            self.assertIsInstance(idx, int)
            self.assertIsInstance(name, str)


class TestAsyncio(unittest.TestCase):
    def test_run_sleep(self):
        async def main():
            await asyncio.sleep(0.01)
            return 42
        self.assertEqual(asyncio.run(main()), 42)

    def test_gather(self):
        async def one(x):
            await asyncio.sleep(0.001)
            return x * 2
        async def main():
            return await asyncio.gather(one(1), one(2), one(3))
        self.assertEqual(asyncio.run(main()), [2, 4, 6])

    def test_wait_for_timeout(self):
        async def main():
            try:
                await asyncio.wait_for(asyncio.sleep(5), timeout=0.05)
            except asyncio.TimeoutError:
                return "timeout"
            return "no-timeout"
        self.assertEqual(asyncio.run(main()), "timeout")

    def test_event_loop_socketpair_wakeup(self):
        # The self-pipe wakeup path is exactly what socketpair provides.
        async def main():
            fut = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_later(0.01, fut.set_result, 7)
            return await fut
        self.assertEqual(asyncio.run(main()), 7)


if __name__ == "__main__":
    unittest.main()