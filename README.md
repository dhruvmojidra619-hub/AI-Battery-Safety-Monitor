# AI-Enhanced Battery Safety Monitoring System 🔋🤖

## Project Overview
As an Automotive Engineer with a background in Heat Transfer CFD and Battery Management Systems (BMS), I built this Machine Learning pipeline to predict **Thermal Runaway** in EV battery cells. 

While traditional CFD and FEA simulations are highly accurate, they are computationally expensive and time-consuming. This project bridges the gap by using an **XGBoost AI algorithm** to act as a real-time "virtual sensor," predicting critical battery failures instantly based on Cell Temperature and State of Charge (SOC).

## Technical Stack
* **Language:** Python
* **Machine Learning:** XGBoost, Scikit-Learn (Classification, Confusion Matrix)
* **Data Processing:** Pandas, NumPy
* **Data Visualization:** Seaborn, Matplotlib (3D Scatter Plots, Feature Importance)

## Engineering Highlights
1. **Explainable AI:** Generated Feature Importance charts to mathematically prove the AI relies on thermodynamics (Temp & SOC) rather than random noise (Voltage).
2. **Safety-Critical Validation:** Utilized Confusion Matrices to track False Positives vs. False Negatives, prioritizing the minimization of "Missed Warnings."
3. **Synthetic Data Generation:** Programmed a Python script to simulate realistic battery sensor distributions.