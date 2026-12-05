"""Генератор крошечного искусственного CSV с теми же колонками, что у Metacritic.

Нужен ТОЛЬКО для автотестов и проверки пайплайна — не для обучения боевой модели.
"""
import random
import sys

import pandas as pd

POS = "great amazing loved masterpiece fantastic brilliant awesome perfect beautiful excellent".split()
NEG = "terrible boring awful worst bugs broken waste crashes disappointing garbage".split()
NEU = "okay average decent fine mixed repetitive ordinary playable meh alright".split()
FILL = "the game story graphics music gameplay and but is was with really very quite".split()


def make(n=1500, seed=0):
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        kind = rnd.choice(["pos", "neg", "neu"])
        words = {"pos": POS, "neg": NEG, "neu": NEU}[kind]
        score = {"pos": rnd.choice([8, 9, 10]), "neg": rnd.choice([0, 1, 2, 3, 4]),
                 "neu": rnd.choice([5, 6, 7])}[kind]
        text = " ".join(rnd.choices(words, k=4) + rnd.choices(FILL, k=6) + [str(rnd.random())[2:6]])
        rows.append({"Title": "x", "Platform": "PC", "Userscore": score, "Comment": text, "Username": "u"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    make().to_csv(sys.argv[1], index=False)
