import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("salary.csv")

X = df[['YearsExperience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy calculation
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)

print("R2 Score:", score)

# User input prediction
experience = float(input("Enter years of experience: "))

prediction = model.predict(
    pd.DataFrame({'YearsExperience':[experience]})
)

print("Predicted Salary:", prediction[0])
import matplotlib.pyplot as plt

plt.scatter(X, y)

plt.plot(X, model.predict(X), linewidth=2)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Employee Salary Prediction")

plt.show()