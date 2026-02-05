import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

print("Starting training...")

df = pd.read_csv("fake_news_data.csv")
print("CSV loaded")

print(df)

X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

print("Vectorization done")

model = MultinomialNB()
model.fit(X_vec, y)

print("Model trained")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("FILES SAVED SUCCESSFULLY")
