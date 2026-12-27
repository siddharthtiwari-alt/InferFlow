"""Bridge synchronous token callbacks and the asyncio event loop."""
import asyncio


async def run_stream_worker(fn, *args):
    """Deliver scheduled token callbacks before consumers see completion."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.to_thread(fn, *args)
    finally:
        # A fast worker can finish before to_thread suspends the caller.
        # Put a marker behind its call_soon_threadsafe callbacks and wait
        # for the loop to dispatch them before returning the final result.
        delivered = asyncio.Event()
        loop.call_soon(delivered.set)
        await delivered.wait()
