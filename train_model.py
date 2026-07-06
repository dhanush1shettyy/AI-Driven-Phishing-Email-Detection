import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Load the dataset
spam = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only required columns
spam = spam[['v1', 'v2']]

# Rename columns
spam.columns = ['label', 'text']

# Convert labels into numbers
spam['label'] = spam['label'].map({
    'ham': 0,
    'spam': 1
})

# Display first 5 rows
print(spam.head())

# Dataset information
print("\nDataset Shape:", spam.shape)

print("\nLabels:")
print(spam["label"].value_counts())

from sklearn.feature_extraction.text import TfidfVectorizer

# Select Features and Labels
X = spam["text"]
y = spam["label"]

# Convert text into numbers using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)

X = vectorizer.fit_transform(X)

print("\nText converted into numbers successfully!")
print("Shape of feature matrix:", X.shape)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the trained model
with open("model/model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

# Save the TF-IDF vectorizer
with open("model/vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\nModel and Vectorizer saved successfully!")