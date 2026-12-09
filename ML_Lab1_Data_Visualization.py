# ML Lab – Experiment 1: Data Visualization
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Step 0: Import libraries and load the data =====
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('StudentsPerformance.csv')
print('Shape:', df.shape)
display(df.head())


# ===== Step 1: Basic exploration =====
df.info()

print('Missing values:\n', df.isnull().sum())
print('\nDuplicate rows:', df.duplicated().sum())

display(df.describe())


# ===== Step 2: Add an average score column =====
subjects = ['math score', 'reading score', 'writing score']
df['average'] = df[subjects].mean(axis=1).round(2)
display(df.head())


# ===== Q1. What is the proportion of students by gender? =====
print(df['gender'].value_counts())
df['gender'].value_counts().plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title('Proportion of students by gender'); plt.ylabel('')
plt.show()


# ===== Q2. How many students are there in each race/ethnicity group? =====
order = sorted(df['race/ethnicity'].unique())
print(df['race/ethnicity'].value_counts().sort_index())
ax = sns.countplot(x='race/ethnicity', data=df, order=order)
for c in ax.containers:
    ax.bar_label(c)
plt.title('Students in each race/ethnicity group')
plt.show()


# ===== Q3. What is the parents' level of education? =====
print(df['parental level of education'].value_counts())
df['parental level of education'].value_counts().plot(kind='barh')
plt.title('Parental level of education'); plt.xlabel('Number of students')
plt.show()


# ===== Q4. What type of lunch do students take? =====
print(df['lunch'].value_counts())
df['lunch'].value_counts().plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title('Lunch type'); plt.ylabel('')
plt.show()


# ===== Q5. How many students completed the test preparation course? =====
print(pd.crosstab(df['test preparation course'], df['gender']))
ax = sns.countplot(x='test preparation course', hue='gender', data=df)
for c in ax.containers:
    ax.bar_label(c)
plt.title('Test preparation course by gender')
plt.show()


# ===== Q6. What is the distribution of the scores? =====
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, s in enumerate(subjects):
    sns.histplot(df[s], kde=True, ax=ax[i])
    ax[i].set_title(s)
plt.tight_layout(); plt.show()

sns.boxplot(data=df[subjects])
plt.title('Score distribution'); plt.show()


# ===== Q7, Q8, Q9. Which gender did better in math, writing and reading? =====
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, s in enumerate(subjects):
    sns.boxplot(x='gender', y=s, data=df, ax=ax[i])
    ax[i].set_title(s + ' by gender')
plt.tight_layout(); plt.show()

means = df.groupby('gender')[subjects].mean().round(2)
print(means)
means.plot(kind='bar')
plt.title('Mean score by gender'); plt.ylabel('Mean score'); plt.xticks(rotation=0)
plt.show()


# ===== Q10. How are the different scores related? =====
print(df[subjects].corr().round(3))
sns.heatmap(df[subjects].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation between scores'); plt.show()

sns.pairplot(df[subjects], plot_kws={'s': 10})
plt.show()


# ===== Q11. Do gender and race/ethnicity affect the scores? =====
print(df.groupby(['race/ethnicity', 'gender'])['average'].mean().round(2).unstack())
sns.barplot(x='race/ethnicity', y='average', hue='gender', data=df, errorbar=None, order=order)
plt.title('Average score by race/ethnicity and gender')
plt.show()


# ===== Q12. Do gender and parental education affect the scores? =====
edu_order = ['some high school', 'high school', 'some college', "associate's degree",
             "bachelor's degree", "master's degree"]
print(df.groupby('parental level of education')['average'].mean().round(2).reindex(edu_order))
sns.barplot(y='parental level of education', x='average', hue='gender', data=df,
            errorbar=None, order=edu_order)
plt.title('Average score by parental education and gender')
plt.show()


# ===== Q13. Do gender and the test preparation course affect the scores? =====
print(df.groupby('test preparation course')[subjects].mean().round(2))
sns.barplot(x='test preparation course', y='average', hue='gender', data=df, errorbar=None)
plt.title('Average score by test preparation course and gender')
plt.show()
