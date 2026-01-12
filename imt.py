
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

nltk.download('stopwords')
from nltk.corpus import stopwords
# Load Enron dataset
df = pd.read_csv(
    r"C:\Users\medha\Downloads\spamdetection\enron_spam_data.csv",
    encoding="latin-1"
)

# Combine Subject + Message as text
df["text"] = df["Subject"].fillna("") + " " + df["Message"].fillna("")

# Select only required columns
df = df[["Spam/Ham", "text"]]

# Renaming columns
df.columns = ["label", "text"]

print(df.head())
print(df["label"].value_counts())

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)
df["label"] = df["label"].map({"ham": 0, "spam": 1})
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42
)
tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
lr = LogisticRegression()
lr.fit(X_train_tfidf, y_train)
models = {
    "Naive Bayes": nb,
    "Logistic Regression": lr
}

results = []

for name, model in models.items():
    y_pred = model.predict(X_test_tfidf)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)
print(results_df)
results_df.set_index("Model").plot(kind="bar", figsize=(10,5))
plt.title("Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.show()
cm = confusion_matrix(y_test, lr.predict(X_test_tfidf))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()
def predict_spam(text):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    prediction = lr.predict(vector)[0]
    return "Spam" if prediction == 1 else "Not Spam"

print(predict_spam("Congratulations! You won a free gift card. Click here to claim."))
print(predict_spam("Are we meeting today at 5 PM?"))
import streamlit as st
import pickle   
import re
from nltk.corpus import stopwords

st.title(" Spam Detection System")

text = st.text_area("Enter SMS message:")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words("english")]
    return " ".join(words)

if st.button("Predict"):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    prediction = nb.predict(vector)[0]
    
    if prediction == 1:
        st.error(" Spam Message")
    else:
        st.success(" Not Spam")

