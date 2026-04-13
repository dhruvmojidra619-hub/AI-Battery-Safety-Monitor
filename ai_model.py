from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

print("Loading Battery Sensor Data...")
df = pd.read_csv('battery_data.csv')

X = df[['Temp', 'SOC', 'Voltage']]
y = df['Is_Critical']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the XGBoost AI Model...")
model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions) * 100

print("\n--- AI PERFORMANCE REPORT ---")
print(f"Prediction Accuracy: {accuracy:.2f}%\n")
print(classification_report(y_test, predictions))

print("Generating Visualization...")
plt.figure(figsize=(8, 6))
sns.scatterplot(x='SOC', y='Temp', hue='Is_Critical', palette='coolwarm', data=df)
plt.title("Battery Safety Analysis: Temp vs. SOC")
plt.xlabel("State of Charge (%)")
plt.ylabel("Cell Temperature (°C)")
plt.show()
# --- NEW FEATURE IMPORTANCE CHART ---
print("Generating Feature Importance Chart...")

# Get the importance scores from the AI's brain
importances = model.feature_importances_
features = X.columns

# Create the bar chart
plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=features, hue=features, palette='viridis', legend=False)
plt.title("AI Decision Making: Which Clues Matter Most?")
plt.xlabel("Impact on Predicting Thermal Runaway (0 to 1.0)")
plt.ylabel("Sensor Data")
plt.tight_layout()
plt.show()
# --- NEW: CONFUSION MATRIX (THE AI REPORT CARD) ---
print("Generating Confusion Matrix...")
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))
# fmt='d' ensures it shows whole numbers instead of scientific notation
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predicted Safe', 'Predicted Danger'], 
            yticklabels=['Actually Safe', 'Actually Danger'])
plt.title("AI Report Card: False Alarms vs. Missed Warnings")
plt.show()


# --- NEW: 3D SCATTER PLOT (THE HOLOGRAM) ---
print("Generating 3D Hologram...")
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Separate the safe vs dangerous data to color them properly
safe = df[df['Is_Critical'] == 0]
danger = df[df['Is_Critical'] == 1]

# Plot the safe points (blue) and danger points (red and slightly larger)
ax.scatter(safe['SOC'], safe['Temp'], safe['Voltage'], c='blue', label='Safe', alpha=0.3)
ax.scatter(danger['SOC'], danger['Temp'], danger['Voltage'], c='red', label='Danger', s=50)

ax.set_xlabel('State of Charge (%)')
ax.set_ylabel('Cell Temp (°C)')
ax.set_zlabel('Voltage (V)')
ax.set_title('3D Battery Safety Map')
ax.legend()
plt.show()