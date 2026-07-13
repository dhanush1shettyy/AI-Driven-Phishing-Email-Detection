import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- Load Dataset ----------------

spam = pd.read_csv("dataset/spam.csv", encoding="latin-1")

spam = spam[['v1', 'v2']]

spam.columns = ['label', 'text']

spam['label'] = spam['label'].map({
    'ham': 0,
    'spam': 1
})

print(spam.head())

print("\nDataset Shape:", spam.shape)

print("\nLabels:")
print(spam["label"].value_counts())

# ---------------- TF-IDF ----------------

X = spam["text"]
y = spam["label"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X = vectorizer.fit_transform(X)

print("\nText converted into numbers successfully!")
print("Shape of feature matrix:", X.shape)

# ---------------- Train Test Split ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ---------------- Compare Models ----------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = {}

best_accuracy = 0
best_model = None
best_predictions = None

for name, model in models.items():

    print("\n" + "="*60)
    print(f"Training {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy

    print(f"\n{name} Accuracy : {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_predictions = predictions

# ---------------- Accuracy Comparison ----------------

print("\n" + "="*60)
print("Accuracy Comparison")

for name, score in results.items():
    print(f"{name}: {score:.4f}")

print(f"\nBest Model: {type(best_model).__name__}")
print(f"Best Accuracy: {best_accuracy:.4f}")

# ---------------- Confusion Matrix ----------------

cm = confusion_matrix(y_test, best_predictions)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6,5))

plt.imshow(cm, cmap="Blues")

plt.title("Random Forest Confusion Matrix")

plt.colorbar()

plt.xticks([0,1], ["Ham","Spam"])
plt.yticks([0,1], ["Ham","Spam"])

plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i,j], ha="center", va="center")

plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.close()

# ---------------- Accuracy Graph ----------------

model_names = list(results.keys())
accuracies = list(results.values())

plt.figure(figsize=(8,5))

plt.bar(model_names, accuracies)

plt.title("Model Accuracy Comparison")

plt.xlabel("Machine Learning Models")

plt.ylabel("Accuracy")

for i, value in enumerate(accuracies):
    plt.text(i, value, f"{value:.4f}", ha="center", va="bottom")

plt.ylim(0.85,1.00)

plt.tight_layout()

plt.savefig("model_accuracy_comparison.png")
plt.close()

# ---------------- Save Best Model ----------------

with open("model/model.pkl", "wb") as model_file:
    pickle.dump(best_model, model_file)

with open("model/vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\nBest Model and Vectorizer saved successfully!")