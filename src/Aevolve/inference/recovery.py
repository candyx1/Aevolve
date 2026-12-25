import uuid


def recover_local_pending(cache):
    # Entry point holds the run lock; all clients here are owned local services.
    for p in cache.glob("*.pending.json"):
        p.rename(p.with_suffix(".interrupted-" + uuid.uuid4().hex))
