# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 12:49:54 2025

@author: jafre
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math

#Read data file
data = pd.read_csv("wavelength_data_e_detail.csv")

data["Electron Summary"] = data[["R3 e detail (numerical value)", "R1 e detail (numerical value)", "R5 e detail (numerical value)"]].mode(axis=1)[0]
data["Electron Summary"] = (
    data["R3 e detail (numerical value)"].astype(str) + "-" +
    data["R1 e detail (numerical value)"].astype(str) + "-" +
    data["R5 e detail (numerical value)"].astype(str)
    )

#Rmove Outliers
z_scores = np.abs((data["Abs Wavelength (nm)"] - data["Abs Wavelength (nm)"].mean()) / data["Abs Wavelength (nm)"].std())

data = data[z_scores < 3] #This keeps only the values within 3 standard deviations

#Molecular Descriptors
molecular_descriptors = [
    "R3 Hammett Parameters sigma-m (calculated)", 
    "R3 Hammett Parameters sigma-p (calculated)", 
    "R1 Hammett Parameters sigma-m (calculated)", 
    "R1 Hammett Parameters sigma-p (calculated)", 
    "R5 Hammett Parameters sigma-m (calculated)", 
    "R5 Hammett Parameters sigma-p (calculated)", 
    "Solvent (Numerical Value)"
]

x = pd.DataFrame(data, columns = molecular_descriptors)

#Wavelengths
y = data["Abs Wavelength (nm)"]

#############################
#Baseline Random Forest Model
############################# 

iterations = 50

r2_scores = []
rmse_list = []

#Predict Vector
for i in range(iterations):
    
    #Split the dataset into train and test
    x_train, x_test, y_train, y_test, e_train, e_test = train_test_split(
        x, y, data["Electron Summary"], test_size = 0.2, shuffle = True
    )
    
    RF = RandomForestRegressor(random_state=42)
    
    #Parameter grid 
    param_grid = {
        'n_estimators': [200, 500], 
        'max_depth': [10, 15, None],
        'min_samples_split': [2, 5, 10], 
        'min_samples_leaf': [1, 3, 5],
        'max_features': ['sqrt', 'log2']            
        }
    
    #Grid Search CV
    grid_search = GridSearchCV(
        estimator = RF, 
        param_grid = param_grid, 
        cv=5, 
        scoring="neg_root_mean_squared_error", 
        n_jobs = -1, 
        verbose = 1
    )
    
    grid_search.fit(x_train, y_train)
    
    y_prediction = grid_search.predict(x_test)
    
    mse = mean_squared_error(y_test, y_prediction)
    rmse = math.sqrt(mse)
    
    rmse_list.append(rmse)
    
    r2 = r2_score(y_test, y_prediction)
    r2_scores.append(r2)

#print results
print("Baseline Model")
print("RMSE Mean:", np.mean(rmse_list))
print("R2 Mean:", np.mean(r2_scores))

########################################
#PERMUTATION IMPORTANCE (BASELINE MODEL)
########################################

importance = permutation_importance(
    grid_search,
    x_test,
    y_test,
    n_repeats=100,
    random_state=42
)

importance_series = pd.Series(
    importance.importances_mean,
    index=x.columns
)

print("\nPERMUTATION IMPORTANCE")
print(importance_series.sort_values(ascending=False))

###################
#Plotting DataFrame
###################

plot_df = pd.DataFrame({
    "Observed": y_test.values.ravel(),
    "Predicted": y_prediction,
    "Residuals": y_test.values.ravel() - y_prediction,
    "Electron Summary": e_test.values
})

################################
# Residual Plot (Baseline Model)
################################

sns.scatterplot(data = plot_df, x="Observed", y="Residuals", hue = "Electron Summary")
plt.axhline(0)
plt.grid(True)
plt.title("Residual Plot")
plt.xlabel("Observed Wavelength")
plt.ylabel("Residuals")
plt.show()

###########
# MDI Plot
###########

plt.figure(figsize=(10, 6))
importance_series.plot(kind="barh")

plt.title("Feature Importance (Permutation Importance)")
plt.xlabel("Importance (Decrease in Model Performance)")
plt.ylabel("Features")
plt.grid(True)

plt.tight_layout()
plt.show()  



