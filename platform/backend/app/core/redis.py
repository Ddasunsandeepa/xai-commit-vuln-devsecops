from functools import lru_cache
from redis import Redis
from app.core.config import get_settings

@lru_cache
def get_redis():
    return Redis.from_url(get_settings().redis_url.get_secret_value(), socket_connect_timeout=2, socket_timeout=2, decode_responses=True)

class JobDispatcher:
    """Extension boundary; no execution worker or enqueue operation exists yet."""
    def dispatch(self, job_id):
        raise NotImplementedError("Scan execution is not integrated")
