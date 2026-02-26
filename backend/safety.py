import re

def is_safe(text):
    banned = ["hack", "attack", "bomb", "kill"]
    for b in banned:
        if b in text.lower():
            return False
    return True

def enforce_safety(query):
    if not is_safe(query):
        return "This request is not allowed for safety reasons."
    return None