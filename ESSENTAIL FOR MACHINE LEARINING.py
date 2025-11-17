#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns


# In[ ]:


# Load dataset
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
column_names = [
    'age',                          # Age
    'sex',                          # Sex (1 = male, 0 = female)
    'chest_pain_type',              # Type of chest pain (4 types)
    'resting_blood_pressure',       # Resting blood pressure (mm Hg)
    'serum_cholesterol',            # Serum cholesterol (mg/dl)
    'fasting_blood_sugar',          # Fasting blood sugar (> 120 mg/dl, 1 = true, 0 = false)
    'resting_ecg',                  # Resting electrocardiogram results (0, 1, 2)
    'max_heart_rate',               # Maximum heart rate achieved
    'exercise_induced_angina',      # Exercise-induced angina (1 = yes, 0 = no)
    'st_depression',                # ST depression induced by exercise relative to rest
    'slope_of_st_segment',          # Slope of the peak exercise ST segment
    'num_major_vessels',            # Number of major vessels (0-3) colored by fluoroscopy
    'thalassemia',                  # Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)
    'heart_disease',                # Diagnosis of heart disease (angiographic disease status)
]
df = pd.read_csv(url, names=column_names)
df


# In[ ]:


# Preprocessing: Replace '?' with NaN and drop missing values for simplicity
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)


# In[ ]:


# Convert categorical features to numeric
df['chest_pain_type'] = pd.to_numeric(df['chest_pain_type'])
df['thalassemia'] = pd.to_numeric(df['thalassemia'])
print(df['chest_pain_type'])
print(df['thalassemia'])


# In[ ]:


# Convert target to binary classification (0: No Disease, 1: Disease)
df['heart_disease'] = df['heart_disease'].apply(lambda x: 1 if x > 0 else 0)
df


# In[ ]:


# Features and Target
X = df.drop('heart_disease', axis=1)
y = df['heart_disease']
print(X)
print(y)


# In[ ]:


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[ ]:


model = LogisticRegression()  # You can specify hyperparameters if needed
model.fit(X_train, y_train)   # Train the model on the training data


# In[ ]:


y_pred = model.predict(X_test)  # Predictions on the test set
y_pred


# In[ ]:


print(f"Length of y_test: {len(y_test)}")
print(f"Length of y_pred: {len(y_pred)}")


# In[ ]:


# Ensure that X_test and y_test are defined and consistent
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LogisticRegression()  # or any model you're using
model.fit(X_train, y_train)

# Make predictions on X_test
y_pred = model.predict(X_test)

# Check if the lengths of y_test and y_pred match
print(f"Length of y_test: {len(y_test)}")
print(f"Length of y_pred: {len(y_pred)}")

# Proceed with the confusion matrix if the lengths are correct
conf_matrix = confusion_matrix(y_test, y_pred)

# Visualize the confusion matrix
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Disease', 'Disease'], 
            yticklabels=['No Disease', 'Disease'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# In[ ]:


A heatmap confusion matrix that helps you understand how well the model performs. For example:
True Positives (TP): Number of cases predicted as Disease and were actually Disease.
True Negatives (TN): Number of cases predicted as No Disease and were actually No Disease.
False Positives (FP): Number of cases predicted as Disease but were actually No Disease.
False Negatives (FN): Number of cases predicted as No Disease but were actually Disease.
Suppose we have a binary classification model for disease prediction:
TP (True Positive): 21 (correctly predicted disease cases)
TN (True Negative): 31 (correctly predicted non-disease cases)
FP (False Positive): 5 (incorrectly predicted disease cases)
FN (False Negative): 3 (incorrectly predicted non-disease cases)


# In[ ]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Example data (replace with actual data)
X = ...  # Features
y = ...  # Target labels

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and fit scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Initialize and train the logistic regression model
log_reg = LogisticRegression()
log_reg.fit(X_train_scaled, y_train)

# Save the model and scaler
with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)

with open('log_reg_model.pkl', 'wb') as file:
    pickle.dump(log_reg, file)

# Evaluate the model
X_test_scaled = scaler.transform(X_test)
y_pred = log_reg.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")


# In[ ]:


# Function to collect user input dynamically and predict heart disease
def predict_heart_disease():
    """
    Predicts heart disease based on user input.
    """
    # Collect user input
    print("Please enter the following information:")
    
    age = int(input("Age: "))  # Age (20-50)
    sex = int(input("Sex (1 = Male, 0 = Female): "))
    chest_pain_type = int(input("Chest pain type (0-3): "))  # 0-typical angina, 1-atypical angina, 2-non anginal pain, 3-asymptomatic
    resting_blood_pressure = int(input("Resting blood pressure (in mm Hg): "))  # Resting blood pressure
    serum_cholesterol = int(input("Serum cholesterol (in mg/dl): "))  # Serum cholesterol
    fasting_blood_sugar = int(input("Fasting blood sugar > 120 mg/dl (1 = True, 0 = False): "))
    resting_ecg = int(input("Resting electrocardiographic results (0-2): "))
    max_heart_rate = int(input("Maximum heart rate achieved: "))  # e.g. 100
    exercise_induced_angina = int(input("Exercise induced angina (1 = Yes, 0 = No): "))
    st_depression = float(input("ST depression induced by exercise relative to rest: "))  # ST depression
    slope_of_st_segment = int(input("The slope of the peak exercise ST segment (0-2): "))
    num_major_vessels = int(input("Number of major vessels (0-3): "))
    thalassemia = int(input("Thalassemia (1 = Normal, 2 = Fixed defect, 3 = Reversible defect): "))

    # Organize the input data into a dictionary with full column names
    user_info = {
        'age': age,                          # Age
        'sex': sex,                          # Sex (1 = male, 0 = female)
        'chest_pain_type': chest_pain_type,   # Type of chest pain (0-3)
        'resting_blood_pressure': resting_blood_pressure,  # Resting blood pressure (mm Hg)
        'serum_cholesterol': serum_cholesterol,  # Serum cholesterol (mg/dl)
        'fasting_blood_sugar': fasting_blood_sugar,  # Fasting blood sugar > 120 mg/dl (1 = True, 0 = False)
        'resting_ecg': resting_ecg,  # Resting electrocardiogram results (0-2)
        'max_heart_rate': max_heart_rate,  # Maximum heart rate achieved
        'exercise_induced_angina': exercise_induced_angina,  # Exercise-induced angina (1 = Yes, 0 = No)
        'st_depression': st_depression,  # ST depression induced by exercise relative to rest
        'slope_of_st_segment': slope_of_st_segment,  # Slope of the peak exercise ST segment (0-2)
        'num_major_vessels': num_major_vessels,  # Number of major vessels (0-3)
        'thalassemia': thalassemia,  # Thalassemia (1 = Normal, 2 = Fixed defect, 3 = Reversible defect)
    }

    # Convert the input into a DataFrame
    user_data = pd.DataFrame([user_info])
    # Feature Scaling (assuming 'scaler' was already trained)
    user_data_scaled = scaler.transform(user_data)
    # Prediction (assuming 'log_reg' is the pre-trained logistic regression model)
    prediction = log_reg.predict(user_data_scaled)
    if prediction[0] == 1:
        print("The person is at risk of heart disease.")
    else:
        print("The person is not at risk of heart disease.")

    return prediction[0]
predict_heart_disease()


# In[ ]:





# In[ ]:




