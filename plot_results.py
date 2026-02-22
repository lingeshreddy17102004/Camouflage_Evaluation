import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/baseline_results.csv")

df = df.dropna()

# Set correct order
distance_order = ["far", "mid", "close"]

df["Distance"] = pd.Categorical(df["Distance"], categories=distance_order, ordered=True)

avg = df.groupby(["Environment", "Distance"])["Confidence"].mean().unstack()

# reorder columns
avg = avg[distance_order]

print(avg)

avg.T.plot(marker='o')

plt.title("Camouflage Effectiveness vs Detection Confidence")
plt.xlabel("Distance")
plt.ylabel("Average YOLO Confidence")
plt.grid(True)

plt.show()
