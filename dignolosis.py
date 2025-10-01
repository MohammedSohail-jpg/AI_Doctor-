import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("symptoms.csv")
X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

model = DecisionTreeClassifier()
model.fit(X, y)

def predict_disease(symptoms):
    input_vector = [list(symptoms.values())]
    return model.predict(input_vector)[0]
