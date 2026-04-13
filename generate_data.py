import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

temp = np.random.normal(35, 12, n)
soc = np.random.uniform(10, 95, n)
voltage = np.random.normal(3.7, 0.2, n)

critical = ((temp > 45) & (soc > 70)).astype(int)

df = pd.DataFrame({'Temp': temp, 'SOC': soc, 'Voltage': voltage, 'Is_Critical': critical})
df.to_csv('battery_data.csv', index=False)
print("Dataset Created!")
