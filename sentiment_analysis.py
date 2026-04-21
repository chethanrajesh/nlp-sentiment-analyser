# ─────────────────────────────────────────
#   Sentiment Analyser  |  NLP Beginner
# ─────────────────────────────────────────

import string
import nltk, pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

nltk.download("stopwords", quiet=True)
SW = set(stopwords.words("english"))

# ── Dataset (more data = better accuracy) ─
reviews = [
    # Positive
    ("I loved this movie, it was absolutely fantastic!",       1),
    ("Great film, brilliant story and outstanding acting.",    1),
    ("Amazing! One of the best movies I have ever seen.",      1),
    ("Wonderful, heartwarming, and beautifully directed.",     1),
    ("Highly recommended. Stunning visuals and great cast.",   1),
    ("A real masterpiece. I was blown away.",                  1),
    ("Incredible film, kept me on the edge of my seat.",       1),
    ("So good! I will definitely watch this again.",           1),
    ("Brilliant performances from start to finish.",           1),
    ("One of those rare movies that leaves you speechless.",   1),
    ("Loved every second of it. Truly magical.",               1),
    ("Perfect movie. Emotional and entertaining.",             1),
    ("Beautiful story with amazing cinematography.",           1),
    ("Superb direction and a gripping storyline.",             1),
    ("Fantastic! Exceeded every expectation I had.",           1),
    # Negative
    ("This was terrible, a complete waste of my time.",        0),
    ("Awful acting and an incredibly boring plot.",            0),
    ("Worst film I have ever seen. Very disappointing.",       0),
    ("I hated it. The story made absolutely no sense.",        0),
    ("Terrible and very predictable. Do not watch this.",      0),
    ("Simply unwatchable. I walked out halfway through.",      0),
    ("A disaster from start to finish. Avoid at all costs.",   0),
    ("Dull, slow, and painfully boring throughout.",           0),
    ("Bad acting, bad script, bad everything.",                0),
    ("I cannot believe how bad this movie was.",               0),
    ("Horrible film. The worst I have seen in years.",         0),
    ("Completely pointless and utterly forgettable.",          0),
    ("A total mess. No plot, no characters, nothing.",         0),
    ("Waste of money. Fell asleep within 20 minutes.",         0),
    ("Dreadful. One of the most boring films ever made.",      0),
]

df = pd.DataFrame(reviews, columns=["review", "label"])

# ── Preprocessing ────────────────────────
def clean(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in text.split() if w not in SW)

df["clean"] = df["review"].apply(clean)

# ── Train Model ──────────────────────────
# Pipeline bundles vectoriser + model into one clean object
pipeline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000),
)

# 5-fold cross-validation gives a reliable accuracy on small datasets
scores = cross_val_score(pipeline, df["clean"], df["label"], cv=5)
acc    = scores.mean()

# Train on ALL data so predictions use every example
pipeline.fit(df["clean"], df["label"])
vec   = pipeline.named_steps["tfidfvectorizer"]
model = pipeline.named_steps["logisticregression"]

# ── Predict Function ─────────────────────
def predict(text):
    prob  = model.predict_proba(vec.transform([clean(text)]))[0]
    label = "POSITIVE" if prob[1] > prob[0] else "NEGATIVE"
    return label, round(max(prob) * 100, 1)

# ── Program UI ───────────────────────────
print("=" * 45)
print("      SENTIMENT ANALYSER  |  NLP Project")
print("=" * 45)
print(f"  Model  : Logistic Regression + TF-IDF (bigrams)")
print(f"  Data   : {len(df)} movie reviews")
print(f"  Score  : {acc*100:.0f}% accuracy (5-fold CV)")
print("=" * 45)
print("  Type a sentence  |  'quit' to exit")
print("=" * 45)

while True:
    text = input("\n>> ").strip()
    if text.lower() in ("quit", "exit", "q"):
        print("\n  Goodbye!\n")
        break
    if text:
        label, conf = predict(text)
        bar = "#" * int(conf // 5)
        print(f"  {label}  ({conf}%)  [{bar}]")
