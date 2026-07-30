import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("movies.csv")

# -----------------------------
# Preprocessing
# -----------------------------

le_gender = LabelEncoder()
df["Gender"] = le_gender.fit_transform(df["Gender"])

le_genre = LabelEncoder()
df["Genre"] = le_genre.fit_transform(df["Genre"])

le_like = LabelEncoder()
df["Like"] = le_like.fit_transform(df["Like"])

# Features
X = df[["Age", "Gender", "Genre", "Rating"]]

# Target
y = df["Like"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Model
# -----------------------------

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy :", accuracy_score(y_test, y_pred))
print()

print(confusion_matrix(y_test, y_pred))
print()

print(classification_report(y_test, y_pred))
