import asyncio
import os
import time

from Aevolve.core.io import atomic_json, read

from .r6_services import configure_resources, services


async def guard(config, directory, token):
    cfg = configure_resources(read(config), "target")
    if cfg != read(config):
        raise ValueError("GPU allocation changed after experiment freeze")
    ready = directory / (token + ".ready.json")

    async def serve():
        async with services(cfg, "target", directory):
            atomic_json(ready, dict(state="READY", pid=os.getpid(), token=token))
            await asyncio.Future()

    async def eof():
        loop = asyncio.get_running_loop()
        ended = loop.create_future()

        def readable():
            if not os.read(0, 4096) and not ended.done():
                ended.set_result(None)

        loop.add_reader(0, readable)
        try:
            await ended
        finally:
            loop.remove_reader(0)

    running, watching = asyncio.create_task(serve()), asyncio.create_task(eof())
    try:
        done, _ = await asyncio.wait([running, watching], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        running.cancel()
        watching.cancel()
        outcomes = await asyncio.gather(running, watching, return_exceptions=True)
        failures = [
            r for r in outcomes if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError)
        ]
        atomic_json(
            directory / (token + ".closed.json"),
            dict(state="CLEANUP_FAILED" if failures else "CLOSED", time=time.time()),
        )
        if failures:
            raise failures[0]
