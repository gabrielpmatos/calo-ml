import numpy as np
import utils
import tensorflow as tf

MODEL_DIR = "saved_models"
MODEL_NAME = "your_model_name"  # Adjust based on how you saved it
model_path = f"{MODEL_DIR}/{MODEL_NAME}"

model = tf.keras.models.load_model(model_path)




'''
import uproot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

# Plot ROC
fpr, tpr, thresholds = roc_curve(y_test, test_predictions)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots()
ax.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.2f}')
ax.plot([0, 1], [0, 1], color='red', linestyle='--')
ax.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], 
       xlabel="False Positive Rate", ylabel="True Positive Rate",
       title="Receiver Operating Characteristic (ROC) Curve")
ax.legend(loc="lower right")
ax.grid()
plt.show()
'''