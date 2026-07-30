import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================================
#           MOVIE RECOMMENDATION (BEGINNER KNN PROJECT)
# ==========================================================

# Load Dataset
df = pd.read_csv("movies.csv")

# ---------------------- DATA OVERVIEW ----------------------

print("\nFirst 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nData Types")
print(df.dtypes)

print("\nDataset Info")
df.info()

print("\nStatistical Summary")
print(df.describe(include="all"))

# ------------------ MISSING VALUES -------------------------

print("\nMissing Values")
print(df.isnull().sum())

df.dropna(inplace=True)

# ------------------ DUPLICATE VALUES -----------------------

print("\nDuplicate Rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# ---------------- ENCODE CATEGORICAL DATA ------------------

gender_encoder = LabelEncoder()
genre_encoder = LabelEncoder()
like_encoder = LabelEncoder()

df["Gender"] = gender_encoder.fit_transform(df["Gender"])
df["Genre"] = genre_encoder.fit_transform(df["Genre"])
df["Like"] = like_encoder.fit_transform(df["Like"])

# ---------------------- FEATURES ---------------------------

X = df.drop("Like", axis=1)
y = df["Like"]

# ------------------ TRAIN TEST SPLIT -----------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# -------------------- FEATURE SCALING ----------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------- BUILD MODEL -------------------------

model = KNeighborsClassifier(n_neighbors=5)

# --------------------- TRAIN MODEL -------------------------

model.fit(X_train, y_train)

# ---------------------- PREDICTION -------------------------

y_pred = model.predict(X_test)

# ---------------------- EVALUATION -------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy Score")
print(accuracy)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# --------------- DIFFERENT K VALUES ------------------------

print("\nAccuracy for Different K Values")
for k in range(1, 11):
    temp_model = KNeighborsClassifier(n_neighbors=k)
    temp_model.fit(X_train, y_train)
    pred = temp_model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"K = {k:<2} Accuracy = {acc:.2f}")

# --------------------- VISUALIZATION -----------------------

plt.figure(figsize=(5,4))
df["Like"].value_counts().plot(kind="bar")
plt.title("Like Distribution")
plt.xlabel("Like")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
df["Genre"].value_counts().plot(kind="bar")
plt.title("Genre Distribution")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
plt.hist(df["Rating"], bins=5)
plt.title("Movie Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ---------------- USER PREDICTION --------------------------

print("\nEnter New User Details")

age = int(input("Age: "))
gender = input("Gender (Male/Female): ")
genre = input("Favourite Genre: ")
rating = float(input("Movie Rating (1-5): "))

gender = gender_encoder.transform([gender])[0]
genre = genre_encoder.transform([genre])[0]

sample = pd.DataFrame({
    "Age":[age],
    "Gender":[gender],
    "Genre":[genre],
    "Rating":[rating]
})

sample = scaler.transform(sample)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("\nResult: Movie Recommended")
else:
    print("\nResult: Movie Not Recommended")

print("\nProject Completed Successfully!")
