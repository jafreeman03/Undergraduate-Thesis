# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 13:44:27 2026

@author: jafre
"""

import numpy as np
import matplotlib.pyplot as plt

rf = np.array([0.95, 0.91, 0.92, 0.94])
ridge = np.array([0.43, 0.44, 0.49, 0.5])
svr = np.array([0.43, 0.52, 0.53, 0.45])
xgb = np.array([0.95, 0.99, 0.97, 0.99])

models = [rf, ridge, svr, xgb]

names = ["Random Forest", "Ridge", "SVR", "XGBoost"]

means = [np.mean(m) for m in models]

std_devs = [np.std(m) for m in models]

#Bar plot 
x = np.arange(len(names))
plt.figure
plt.bar(x, means, yerr=std_devs, capsize = 5, width = 0.4)
plt.xticks(x, names)
plt.xlabel('Model Type')
plt.ylabel('Average Score')
plt.title('Model Performance Comparison')
plt.show() 
               