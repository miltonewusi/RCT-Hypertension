# %%
import pandas as pd

# Load dataset
df = pd.read_csv("htp_clinical_trial_data.csv")

# Quick look
print(df.head())
print(df.info())


# %%
# Convert dates
df['Enrollment_Date'] = pd.to_datetime(df['Enrollment_Date'])

# Standardize categories
df['Treatment_Group'] = df['Treatment_Group'].astype('category')
df['Gender'] = df['Gender'].astype('category')

# Check missing values
print(df.isnull().sum())


# %%
# Group summaries
summary = df.groupby("Treatment_Group")[["Age","Systolic_BP","Diastolic_BP","Cholesterol_Level"]].mean()
print(summary)

# Adverse events & dropout rates
events = df.groupby("Treatment_Group")[["Adverse_Events","Dropout"]].mean()
print(events)


# %%
import statsmodels.api as sm
from statsmodels.formula.api import ols

model = ols("Systolic_BP ~ C(Treatment_Group)", data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)


# %%
import statsmodels.formula.api as smf

logit_model = smf.logit("Dropout ~ C(Treatment_Group) + Age + Gender", data=df).fit()
print(logit_model.summary())


# %%
poisson_model = smf.poisson("Adverse_Events ~ C(Treatment_Group) + Age + Gender", data=df).fit()
print(poisson_model.summary())


# %%
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x="Treatment_Group", y="Systolic_BP", data=df)
plt.title("Systolic BP by Treatment Group")
plt.show()

sns.barplot(x="Treatment_Group", y="Adverse_Events", data=df)
plt.title("Adverse Events by Treatment Group")
plt.show()



