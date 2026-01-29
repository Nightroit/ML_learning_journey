import numpy as np
from sklearn.linear_model import LinearRegression

# A dummy data of experience and the corresponding salary
X = np.array([[1], [2], [3], [4], [5]]) 
y = np.array([4, 6, 9, 11, 15])

model = LinearRegression()

# Fitting the variables in the model
model.fit(X, y)

for years_of_experience in range(10): 
    expected_salary = model.predict([[years_of_experience]])
    print(f"The expected salary in lakhs: {expected_salary[0]} for {years_of_experience} years of experience")
