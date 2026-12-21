import asyncio
import importlib.util
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apply as engine  # noqa: E402


def load_pair():
    meta, diff = engine.parse_patch_file(engine.PATCH_DIR / "cc-dual-tp4.patch")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ok, message = engine.py_apply_diff(root, diff)
        assert ok, message
        path = root / meta["creates"]
        module = ModuleType("cc_dual_tp4")
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module


pair = load_pair()

# Answer one request per connection, then hold it open until the peer closes.
FAKE_ENGINE = """
import asyncio, sys

async def handle(r, w):
    try:
        await r.readuntil(b"\\r\\n\\r\\n")
        w.write(b"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\n\\r\\n")
        await w.drain()
        await r.read()
    except (OSError, asyncio.IncompleteReadError):
        pass
    finally:
        w.close()

async def main():
    server = await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1]))
    await server.serve_forever()

asyncio.run(main())
"""


def free_port():
    with socket.socket() as sock:
        sock.bind((pair.HOST, 0))
        return sock.getsockname()[1]


class PairTests(unittest.IsolatedAsyncioTestCase):
    def test_disjoint_workers(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(pair, "Path", lambda p: Path(root) / Path(p).name),
        ):
            workers = [pair.engine(i, ["--model", "/models/model"]) for i in range(2)]
        for i, (cmd, env) in enumerate(workers):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3" if i == 0 else "4,5,6,7")
            self.assertEqual(
                cmd[-6:],
                [
                    "--tensor-parallel-size",
                    "4",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(pair.PORTS[i]),
                ],
            )
        for key in ("VLLM_PORT", "HOME", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR"):
            self.assertNotEqual(workers[0][1][key], workers[1][1][key])
        self.assertEqual(workers[0][1]["HF_HOME"], workers[1][1]["HF_HOME"])
        self.assertNotIn("/tmp/replica-", workers[0][1]["HF_HOME"])

    def test_hf_home_kept(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(pair, "Path", lambda p: Path(root) / Path(p).name),
            patch.dict(pair.os.environ, {"HF_HOME": "/models/hf"}),
        ):
            _, env = pair.engine(0, [])
        self.assertEqual(env["HF_HOME"], "/models/hf")

    def test_reject_conflicts(self):
        ok = dict(
            uds=None,
            headless=False,
            grpc=False,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        )
        pair.check_args(SimpleNamespace(**ok))
        for key, value in [
            ("uds", "/tmp/sock"),
            ("headless", True),
            ("grpc", True),
            ("pipeline_parallel_size", 2),
            ("data_parallel_size", 2),
        ]:
            with self.assertRaises(ValueError):
                pair.check_args(SimpleNamespace(**{**ok, key: value}))

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "needs vLLM")
    def test_parse_like_vllm_serve(self):
        ns = pair.parse_engine_args(
            ["/models/model", "--tensor_parallel_size=8", "-pp", "2", "--shutdown-timeout", "60"]
        )
        self.assertEqual(ns.model_tag, "/models/model")
        self.assertEqual(ns.tensor_parallel_size, 4)
        self.assertEqual(ns.shutdown_timeout, 60)
        with self.assertRaises(ValueError):
            pair.check_args(ns)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as config:
            config.write("uds: /tmp/engine.sock\n")
            config.flush()
            with self.assertRaises(ValueError):
                pair.check_args(pair.parse_engine_args(["/models/model", "--config", config.name]))

    async def test_stream(self):
        async def backend(r, w):
            try:
                self.assertEqual(await r.readexactly(5), b"req\r\n")
                w.write(b"first")
                await w.drain()
                self.assertEqual(await r.read(), b"last")
                w.write(b"done")
            finally:
                w.close()

        async with asyncio.timeout(5), await asyncio.start_server(backend, pair.HOST, 0) as server:
            port = server.sockets[0].getsockname()[1]

            async def proxy(r, w):
                await pair.relay(r, w, port)

            async with await asyncio.start_server(proxy, pair.HOST, 0) as relay:
                r, w = await asyncio.open_connection(pair.HOST, relay.sockets[0].getsockname()[1])
                w.write(b"req\r\n")
                self.assertEqual(await r.readexactly(5), b"first")
                w.write(b"last")
                w.write_eof()
                self.assertEqual(await r.read(), b"done")
                w.close()
                await w.wait_closed()

    def test_is_health_check(self):
        for line in (b"GET /health HTTP/1.1\r\n", b"HEAD /health?x=1 HTTP/1.1\r\n"):
            self.assertTrue(pair.is_health_check(line))
        for line in (b"POST /health HTTP/1.1\r\n", b"GET /healthz HTTP/1.1\r\n", b""):
            self.assertFalse(pair.is_health_check(line))

    async def test_combined_health(self):
        async def backend(r, w):
            # Health checks must be answered by the launcher, not forwarded.
            self.assertEqual(await r.read(), b"")
            w.close()

        async with await asyncio.start_server(backend, pair.HOST, 0) as server:
            port = server.sockets[0].getsockname()[1]
            for ok, status in ((True, b"200"), (False, b"503")):

                async def proxy(r, w, ok=ok):
                    await pair.relay(r, w, port, lambda: ok)

                async with await asyncio.start_server(proxy, pair.HOST, 0) as relay:
                    r, w = await asyncio.open_connection(
                        pair.HOST, relay.sockets[0].getsockname()[1]
                    )
                    w.write(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                    async with asyncio.timeout(5):
                        self.assertEqual((await r.read()).split()[1], status)
                    w.close()
                    await w.wait_closed()

    async def test_engine_close_ends_relay(self):
        async def backend(r, w):
            w.close()

        done = asyncio.Event()

        async def proxy(r, w):
            await pair.relay(r, w, port)
            done.set()

        async with await asyncio.start_server(backend, pair.HOST, 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with await asyncio.start_server(proxy, pair.HOST, 0) as relay:
                # The client stays idle and never closes its side.
                _, w = await asyncio.open_connection(
                    pair.HOST, relay.sockets[0].getsockname()[1]
                )
                async with asyncio.timeout(5):
                    await done.wait()
                w.close()
                await w.wait_closed()

    async def test_shutdown_with_idle_client(self):
        ports = (free_port(), free_port())
        listen = (pair.HOST, free_port())
        real_sleep = asyncio.sleep

        def fake_engine(i, args):
            return [sys.executable, "-c", FAKE_ENGINE, str(ports[i])], dict(os.environ)

        async def fast_sleep(delay):
            await real_sleep(min(delay, 0.05))

        with (
            patch.object(pair, "PORTS", ports),
            patch.object(pair, "LISTEN", listen),
            patch.object(pair, "engine", fake_engine),
            patch.object(pair, "parse_engine_args", lambda args: None),
            patch.object(pair, "check_args", lambda ns: None),
            patch.object(asyncio, "sleep", fast_sleep),
        ):
            task = asyncio.create_task(pair.serve([]))
            async with asyncio.timeout(30):
                while True:
                    try:
                        _, w = await asyncio.open_connection(*listen)
                        break
                    except OSError:
                        await real_sleep(0.05)
            # Shut down while a pooled keep-alive connection sits idle.
            task.cancel()
            async with asyncio.timeout(15):
                with self.assertRaises(asyncio.CancelledError):
                    await task
            w.close()

    async def test_health(self):
        for status in (200, 503):

            async def backend(r, w, code=status):
                await r.readuntil(b"\r\n\r\n")
                w.write(f"HTTP/1.1 {code} Test\r\n\r\n".encode())
                w.close()

            async with await asyncio.start_server(backend, pair.HOST, 0) as server:
                self.assertEqual(
                    await pair.healthy(server.sockets[0].getsockname()[1]), status == 200
                )


if __name__ == "__main__":
    unittest.main()
