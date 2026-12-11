"""Cache client used by the fixture service."""
import redis

CLIENT = redis.Redis(host='localhost', port=6379, db=0)
