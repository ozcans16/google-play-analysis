
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("googleplaystore.csv")



df["Installs"] = pd.to_numeric(
    df["Installs"].astype(str).str.replace(",", "", regex=False).str.replace("+", "", regex=False),
    errors="coerce"
)


df["Price"] = pd.to_numeric(
    df["Price"].astype(str).str.replace("$", "", regex=False),
    errors="coerce"
)


df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")


df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")


df = df[df["Size"] != "Varies with device"]


df["Last Updated"] = pd.to_datetime(df["Last Updated"], errors="coerce")
df["Year"] = df["Last Updated"].dt.year

df = df.dropna()


sns.histplot(df["Rating"], bins=20)
plt.title("Rating Dagilimi")
plt.show()

sns.scatterplot(x="Installs", y="Rating", data=df)
plt.title("Installs vs Rating")
plt.show()

sns.boxplot(x="Type", y="Rating", data=df)
plt.title("Free vs Paid")
plt.show()


category_mean = df.groupby("Category")["Rating"].mean()
df["Category_encoded"] = df["Category"].map(category_mean)

df["Review_to_Install"] = df["Reviews"] / df["Installs"]


X = df[["Installs", "Reviews", "Category_encoded"]]
y = df["Rating"]

model = LinearRegression()
model.fit(X, y)


tahmin = model.predict([[100000, 5000, 4.2]])
print("Tahmini Rating:", tahmin)


print("\nKategoriye gore ortalama rating:")
print(df.groupby("Category")["Rating"].mean().sort_values(ascending=False))
