"""Arabic text normalisation shared by training and prediction."""
import re

DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", str(text))
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ة", "ه", text)
    return re.sub(r"\s+", " ", text).strip()
