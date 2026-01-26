import re

def contains_pii(text: str) -> bool:
    if text is None:
        return False

    t = str(text).strip()
    if not t:
        return False

    tl = t.lower()

    phrase_triggers = [
        "my name is",
        "i am ",
        "i'm ",
        "call me ",
        "this is ",
        "patient ",
        "patient:",
        "pt ",
        "pt:",
        "mr ",
        "mr.",
        "mrs ",
        "mrs.",
        "ms ",
        "ms.",
        "miss ",
        "name:",
        "named ",
        "for ",
        "to ",
        "share with",
        "send to",
        "email is",
        "my email",
        "phone is",
        "my phone",
        "address is",
        "my address",
        "date of birth",
        "dob",
        "ssn",
        "social security",
        "passport",
        "driver's license",
        "drivers license",
    ]

    for p in phrase_triggers:
        if p in tl:
            return True

    if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", t):
        return True

    digits_only = re.sub(r"\D", "", t)
    if len(digits_only) >= 10:
        if re.search(r"(\+?\d{1,3}[\s.-]?)?(\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}", t):
            return True

    if re.search(r"\b\d{3}-\d{2}-\d{4}\b", t):
        return True

    if re.search(r"\b(0?[1-9]|1[0-2])[\/\-\.](0?[1-9]|[12]\d|3[01])[\/\-\.](19|20)\d{2}\b", t):
        return True

    if re.search(r"\b(19|20)\d{2}[\/\-\.](0?[1-9]|1[0-2])[\/\-\.](0?[1-9]|[12]\d|3[01])\b", t):
        return True

    if re.search(r"\b(?:\d[ -]*?){13,19}\b", t):
        return True

    if re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", t):
        return True

    address_pattern = r"\b\d{1,6}\s+[A-Za-z0-9]+(?:\s+[A-Za-z0-9]+){0,4}\s+(st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive|ct|court|cir|circle|pkwy|parkway|way)\b"
    if re.search(address_pattern, tl):
        return True

    if re.search(r"\b(po box|p\.o\. box)\s*\d+\b", tl):
        return True

    if re.search(r"\b\d{5}(?:-\d{4})\b", t):
        return True

    name_context = re.search(r"\b(for|patient|name|mr|mrs|ms|miss)\b\.?\s+([A-Z][a-z]{1,})(\s+[A-Z][a-z]{1,})?\b", t)
    if name_context:
        return True

    if re.search(r"\b(patient|pt)\s*[:#]?\s*\d{3,}\b", tl):
        return True

    if re.search(r"\b(mrn|medical record number)\s*[:#]?\s*[A-Za-z0-9\-]{4,}\b", tl):
        return True

    if re.search(r"\b(passport|driver's license|drivers license|dl)\s*[:#]?\s*[A-Za-z0-9\-]{4,}\b", tl):
        return True

    return False
