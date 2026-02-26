import time
import logging

logging.basicConfig(filename="logs/system.log", level=logging.INFO)

def monitor(event, data):
    logging.info(f"{event}: {data}")

def timed(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        monitor("latency", end - start)
        return result
    return wrapper