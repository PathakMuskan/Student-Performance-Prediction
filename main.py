import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("student_data.csv")

print("Dataset:")
print(data.head())

X = data[['StudyHours', 'Attendance', 'PreviousScore']]
y = data['Pass']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)

sample = [[6, 85, 80]]
result = model.predict(sample)

if result[0] == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")