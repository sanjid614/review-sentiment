"""Generate a small SYNTHETIC toy dataset so the project runs without any download.

It is only for checking that the code works. Use a real dataset for real results (see README).
"""
import csv
import random

random.seed(42)
nouns = ["app", "phone case", "keyboard", "headphones", "blender", "backpack", "game", "website", "charger", "jacket"]
pos_open = ["I love this", "Really happy with this", "Great value", "Works perfectly", "Excellent quality",
            "Highly recommend this", "Very easy to use", "Fantastic", "Better than I expected", "Does exactly what it says"]
neg_open = ["I hate this", "Very disappointed", "Terrible quality", "Stopped working after a week", "Waste of money",
            "Would not recommend this", "Hard to use", "Awful", "Worse than I expected", "Broke on the first day"]
pos_adj = ["great", "reliable", "well made", "worth the price", "a pleasure to use"]
neg_adj = ["poorly made", "unreliable", "overpriced", "a disappointment", "frustrating"]
pos_end = ["Battery lasts all day.", "Support was helpful.", "Looks great too.", "Setup took two minutes.", "Would buy again.", "Delivery was fast."]
neg_end = ["Support never replied.", "Battery dies quickly.", "Looks cheap.", "Setup was a nightmare.", "I want a refund.", "Delivery took weeks."]

hand = [
    ("Not bad at all, I actually like it.", "positive"),
    ("It is not good, I would not buy it again.", "negative"),
    ("Nothing special but it does the job well.", "positive"),
    ("I expected more, it feels cheap and slow.", "negative"),
    ("Surprisingly good for the price.", "positive"),
    ("Never works when I need it.", "negative"),
    ("Can't complain, it has been reliable.", "positive"),
    ("Not worth the money, honestly.", "negative"),
    ("Five stars, exactly what I needed.", "positive"),
    ("One star, it arrived broken.", "negative"),
]

rows = set()
while len(rows) < 400:
    n = random.choice(nouns)
    if random.random() < 0.5:
        rows.add((f"{random.choice(pos_open)}: the {n} is {random.choice(pos_adj)}. {random.choice(pos_end)}", "positive"))
    else:
        rows.add((f"{random.choice(neg_open)}: the {n} is {random.choice(neg_adj)}. {random.choice(neg_end)}", "negative"))
rows = sorted(rows) + hand
random.shuffle(rows)

with open("data/sample_reviews.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "label"])
    w.writerows(rows)
print(len(rows), "rows written")
