# ML Lab – Assignment 3: Regression Analysis
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Step 0: Import libraries =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ===== Step 1: Load the datasets =====
df1 = pd.read_csv('01Students.csv')
df2 = pd.read_csv('02Students.csv')
print('01Students shape:', df1.shape)
print(df1.head())
print('\n02Students shape:', df2.shape)
print(df2.head())

print('01Students summary:')
print(df1.describe().round(2))
print('\n02Students summary:')
print(df2.describe().round(2))
print('\nMissing values:', df1.isnull().sum().sum(), 'in df1,', df2.isnull().sum().sum(), 'in df2')


# ===== Step 2: Helper function for evaluation =====
def evaluate(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f'{name:10s} -> MSE = {mse:8.3f} | RMSE = {rmse:6.3f} | R2 = {r2:.4f}')
    return mse, rmse, r2


# ===== A.1 Scatter plot of the data =====
plt.figure(figsize=(6, 4))
plt.scatter(df1['Hours'], df1['Marks'], color='steelblue')
plt.xlabel('Hours studied')
plt.ylabel('Marks')
plt.title('Hours vs Marks (01Students)')
plt.grid(alpha=0.3)
plt.show()
print('Correlation between Hours and Marks:', round(df1['Hours'].corr(df1['Marks']), 4))


# ===== A.2 Split into training and testing data (80% / 20%) =====
X = df1[['Hours']]      # input feature (2-D)
y = df1['Marks']        # target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('Training rows:', len(X_train), '| Testing rows:', len(X_test))


# ===== A.3 Train the model =====
slr = LinearRegression()
slr.fit(X_train, y_train)
b0, b1 = slr.intercept_, slr.coef_[0]
print(f'Intercept (b0) = {b0:.4f}')
print(f'Slope     (b1) = {b1:.4f}')
print(f'Regression equation: Marks = {b0:.2f} + {b1:.2f} x Hours')


# ===== A.4 Check the slope and intercept using the formula (least squares) =====
x, yv = X_train['Hours'].values, y_train.values
b1_manual = np.sum((x - x.mean()) * (yv - yv.mean())) / np.sum((x - x.mean()) ** 2)
b0_manual = yv.mean() - b1_manual * x.mean()
print(f'Manual b1 = {b1_manual:.4f}, Manual b0 = {b0_manual:.4f}  (same as sklearn)')


# ===== A.5 Predict and evaluate =====
y_train_pred = slr.predict(X_train)
y_test_pred = slr.predict(X_test)

print(pd.DataFrame({'Hours': X_test['Hours'], 'Actual Marks': y_test,
                    'Predicted Marks': y_test_pred.round(2)}))
print()
slr_train = evaluate('Train', y_train, y_train_pred)
slr_test = evaluate('Test', y_test, y_test_pred)


# ===== A.6 Regression line and residual plot =====
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(X_train, y_train, color='steelblue', label='Train data')
axes[0].scatter(X_test, y_test, color='orange', label='Test data')
xs = np.linspace(df1['Hours'].min(), df1['Hours'].max(), 50).reshape(-1, 1)
axes[0].plot(xs, slr.predict(pd.DataFrame(xs, columns=['Hours'])), color='red', label='Regression line')
axes[0].set_xlabel('Hours'); axes[0].set_ylabel('Marks'); axes[0].set_title('Simple Linear Regression')
axes[0].legend(); axes[0].grid(alpha=0.3)

residuals = y_train - y_train_pred
axes[1].scatter(y_train_pred, residuals, color='purple')
axes[1].axhline(0, color='red', linestyle='--')
axes[1].set_xlabel('Predicted Marks'); axes[1].set_ylabel('Residual (Actual - Predicted)')
axes[1].set_title('Residual plot'); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ===== A.7 Predict marks for a new student =====
new = pd.DataFrame({'Hours': [5, 8, 12]})
for h, m in zip(new['Hours'], slr.predict(new)):
    print(f'A student who studies {h} hours is expected to score about {m:.1f} marks')


# ===== B.1 Correlation between the features and Marks =====
print(df2.corr().round(3))
plt.figure(figsize=(5, 4))
sns.heatmap(df2.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation matrix (02Students)')
plt.show()


# ===== B.2 Split, train and get the equation =====
X2 = df2[['Hours', 'sHours']]
y2 = df2['Marks']
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

mlr = LinearRegression()
mlr.fit(X2_train, y2_train)
print(f'Intercept (b0)      = {mlr.intercept_:.4f}')
print(f'Coef Hours  (b1)    = {mlr.coef_[0]:.4f}')
print(f'Coef sHours (b2)    = {mlr.coef_[1]:.4f}')
print(f'Regression equation: Marks = {mlr.intercept_:.2f} + {mlr.coef_[0]:.2f} x Hours + {mlr.coef_[1]:.2f} x sHours')


# ===== B.3 Predict and evaluate =====
y2_train_pred = mlr.predict(X2_train)
y2_test_pred = mlr.predict(X2_test)

print(pd.DataFrame({'Hours': X2_test['Hours'], 'sHours': X2_test['sHours'],
                    'Actual Marks': y2_test, 'Predicted Marks': y2_test_pred.round(2)}))
print()
mlr_train = evaluate('Train', y2_train, y2_train_pred)
mlr_test = evaluate('Test', y2_test, y2_test_pred)


# ===== B.4 Actual vs predicted plot =====
plt.figure(figsize=(6, 5))
plt.scatter(y2_train, y2_train_pred, color='steelblue', label='Train')
plt.scatter(y2_test, y2_test_pred, color='orange', label='Test')
lims = [y2.min() - 5, y2.max() + 5]
plt.plot(lims, lims, 'r--', label='Perfect prediction')
plt.xlabel('Actual Marks'); plt.ylabel('Predicted Marks')
plt.title('Multiple Linear Regression: Actual vs Predicted')
plt.legend(); plt.grid(alpha=0.3)
plt.show()


# ===== B.5 Predict marks for a new student =====
new2 = pd.DataFrame({'Hours': [5, 8], 'sHours': [6, 8]})
for (h, s), m in zip(new2.values, mlr.predict(new2)):
    print(f'Study {h} h + sleep {s} h -> expected marks = {m:.1f}')


# ===== Part C: Comparison of the two models =====
print('Hours and Marks identical in both files:',
      df1['Hours'].equals(df2['Hours']) and df1['Marks'].equals(df2['Marks']))

results = pd.DataFrame({
    'Model': ['Simple LR (Hours)', 'Multiple LR (Hours + sHours)'],
    'Train MSE': [slr_train[0], mlr_train[0]],
    'Test MSE': [slr_test[0], mlr_test[0]],
    'Train RMSE': [slr_train[1], mlr_train[1]],
    'Test RMSE': [slr_test[1], mlr_test[1]],
    'Train R2': [slr_train[2], mlr_train[2]],
    'Test R2': [slr_test[2], mlr_test[2]],
}).round(4)
print(results.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
labels = ['Simple LR', 'Multiple LR']
axes[0].bar(labels, results['Test RMSE'], color=['steelblue', 'orange'])
axes[0].set_title('Test RMSE (lower is better)'); axes[0].set_ylabel('RMSE (marks)')
axes[1].bar(labels, results['Test R2'], color=['steelblue', 'orange'])
axes[1].set_title('Test R2 (higher is better)'); axes[1].set_ylim(0, 1)
for ax, col in zip(axes, ['Test RMSE', 'Test R2']):
    for i, v in enumerate(results[col]):
        ax.text(i, v, f'{v:.3f}', ha='center', va='bottom')
plt.tight_layout()
plt.show()
