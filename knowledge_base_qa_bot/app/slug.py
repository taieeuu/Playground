import re


def to_anchor(heading: str) -> str:
    lowered = heading.lower()
    no_punct = re.sub(r'[^\w\s]', '', lowered)
    return re.sub(r'\s+', '-', no_punct.strip())
