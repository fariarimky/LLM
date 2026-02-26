import hashlib

cache = {}

def hash_query(text):
    return hashlib.sha256(text.encode()).hexdigest()

def get_cache(query):
    key = hash_query(query)
    return cache.get(key, None)

def set_cache(query, response):
    key = hash_query(query)
    cache[key] = response