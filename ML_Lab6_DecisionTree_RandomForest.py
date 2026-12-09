# ML Lab – Assignment 5: Decision Tree and Random Forest
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== Step 0: Import libraries =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', None)


# ===== Step 1: Load and explore the dataset =====
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print('Shape of X:', X.shape)
print('Classes   :', dict(enumerate(data.target_names)))
print('Class counts:', y.value_counts().to_dict())
print('Missing values:', X.isnull().sum().sum())
print('\nFirst 5 rows (first 6 features):')
print(X.iloc[:5, :6])


# ===== Step 2: Train-test split =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('Training samples:', len(X_train), '| Testing samples:', len(X_test))


# ===== 1.1 Train a default (fully grown) decision tree =====
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print('Tree depth           :', dt.get_depth())
print('Number of leaves     :', dt.get_n_leaves())
print(f'Train accuracy       : {dt.score(X_train, y_train):.4f}')
print(f'Test accuracy        : {accuracy_score(y_test, dt_pred):.4f}')


# ===== 1.2 Visualise the tree (top 3 levels shown for readability) =====
plt.figure(figsize=(20, 8))
plot_tree(dt, max_depth=3, feature_names=data.feature_names, class_names=data.target_names,
          filled=True, rounded=True, fontsize=9)
plt.title('Decision Tree (first 3 levels)')
plt.show()

small_tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
print('Rules of a depth-3 tree:')
print(export_text(small_tree, feature_names=list(data.feature_names)))


# ===== 1.3 Feature importance (Decision Tree) =====
dt_imp = pd.Series(dt.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print(dt_imp.head(10).round(4))
plt.figure(figsize=(8, 4.5))
dt_imp.head(10).sort_values().plot(kind='barh', color='steelblue')
plt.title('Decision Tree – top 10 important features')
plt.xlabel('Importance')
plt.show()


# ===== 2.1 Train a random forest (100 trees) =====
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print('Number of trees      :', len(rf.estimators_))
print(f'Train accuracy       : {rf.score(X_train, y_train):.4f}')
print(f'Test accuracy        : {accuracy_score(y_test, rf_pred):.4f}')
print(f'Out-of-bag (OOB) score: {rf.oob_score_:.4f}   (accuracy on rows each tree did not see)')


# ===== 2.2 Feature importance (Random Forest) =====
rf_imp = pd.Series(rf.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print(rf_imp.head(10).round(4))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
dt_imp.head(10).sort_values().plot(kind='barh', color='steelblue', ax=axes[0])
axes[0].set_title('Decision Tree – top 10 features')
rf_imp.head(10).sort_values().plot(kind='barh', color='seagreen', ax=axes[1])
axes[1].set_title('Random Forest – top 10 features')
plt.tight_layout()
plt.show()


# ===== 3.1 Confusion matrices =====
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, pred) in zip(axes, [('Decision Tree', dt_pred), ('Random Forest', rf_pred)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=data.target_names).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()


# ===== 3.2 Classification reports =====
for name, pred in [('Decision Tree', dt_pred), ('Random Forest', rf_pred)]:
    print('=' * 60)
    print(name)
    print(classification_report(y_test, pred, target_names=data.target_names, digits=4))


# ===== 3.3 Comparison table, including 5-fold cross-validation =====
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, model, pred in [('Decision Tree', DecisionTreeClassifier(random_state=42), dt_pred),
                          ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), rf_pred)]:
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    rows.append({'Model': name,
                 'Test Accuracy': accuracy_score(y_test, pred),
                 'Precision': precision_score(y_test, pred),
                 'Recall': recall_score(y_test, pred),
                 'F1-score': f1_score(y_test, pred),
                 'Recall (malignant)': recall_score(y_test, pred, pos_label=0),
                 'CV mean acc': cv_scores.mean(),
                 'CV std': cv_scores.std()})
comparison = pd.DataFrame(rows).set_index('Model').round(4)
print(comparison)

comparison[['Test Accuracy', 'Precision', 'Recall', 'F1-score', 'CV mean acc']].plot(
    kind='bar', figsize=(9, 4.5), colormap='Set2', edgecolor='black')
plt.ylim(0.85, 1.0)
plt.title('Decision Tree vs Random Forest')
plt.ylabel('Score'); plt.xticks(rotation=0); plt.legend(loc='lower right'); plt.grid(axis='y', alpha=0.3)
plt.show()


# ===== Part 4: Effect of hyperparameters on training and testing accuracy =====
SEEDS = [0, 1, 2, 3, 4]
splits = [train_test_split(X, y, test_size=0.2, random_state=s, stratify=y) for s in SEEDS]

def sweep(make_model, values):
    tr, te = [], []
    for v in values:
        a, b = [], []
        for Xtr, Xte, ytr, yte in splits:
            m = make_model(v).fit(Xtr, ytr)
            a.append(m.score(Xtr, ytr)); b.append(m.score(Xte, yte))
        tr.append(np.mean(a)); te.append(np.mean(b))
    return np.array(tr), np.array(te)

def show(values, tr, te, label):
    df = pd.DataFrame({label: values, 'Train acc': tr, 'Test acc': te, 'Gap (Train - Test)': tr - te}).round(4)
    print(df.to_string(index=False))


# ===== 4.1 Decision Tree – `max_depth` =====
depths = list(range(1, 16))
dt_d_tr, dt_d_te = sweep(lambda d: DecisionTreeClassifier(max_depth=d, random_state=42), depths)
show(depths, dt_d_tr, dt_d_te, 'max_depth')


# ===== 4.2 Decision Tree – `min_samples_leaf` =====
leaves = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
dt_l_tr, dt_l_te = sweep(lambda l: DecisionTreeClassifier(min_samples_leaf=l, random_state=42), leaves)
show(leaves, dt_l_tr, dt_l_te, 'min_samples_leaf')


# ===== 4.3 Decision Tree – `criterion` (Gini vs Entropy) =====
for crit in ['gini', 'entropy']:
    tr, te = sweep(lambda d: DecisionTreeClassifier(criterion=crit, max_depth=d, random_state=42), [4, None])
    print(f'{crit:8s}: max_depth=4 -> train {tr[0]:.4f}, test {te[0]:.4f} | full depth -> train {tr[1]:.4f}, test {te[1]:.4f}')


# ===== 4.4 Random Forest – `n_estimators` (number of trees) =====
n_trees = [1, 2, 5, 10, 20, 50, 100, 200, 300]
rf_n_tr, rf_n_te = sweep(lambda n: RandomForestClassifier(n_estimators=n, random_state=42, n_jobs=-1), n_trees)
show(n_trees, rf_n_tr, rf_n_te, 'n_estimators')


# ===== 4.5 Random Forest – `max_depth` =====
rf_d_tr, rf_d_te = sweep(lambda d: RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42, n_jobs=-1), depths)
show(depths, rf_d_tr, rf_d_te, 'max_depth')


# ===== 4.6 Random Forest – `max_features` (features tried at each split) =====
feats = [1, 2, 'sqrt', 'log2', 10, 20, None]
rf_f_tr, rf_f_te = sweep(lambda f: RandomForestClassifier(n_estimators=100, max_features=f, random_state=42, n_jobs=-1), feats)
show([str(f) for f in feats], rf_f_tr, rf_f_te, 'max_features')


# ===== 4.7 Training and testing accuracy curves =====
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

axes[0, 0].plot(depths, dt_d_tr, 'o-', label='Train'); axes[0, 0].plot(depths, dt_d_te, 's-', label='Test')
axes[0, 0].set_title('Decision Tree: accuracy vs max_depth'); axes[0, 0].set_xlabel('max_depth')

axes[0, 1].plot(leaves, dt_l_tr, 'o-', label='Train'); axes[0, 1].plot(leaves, dt_l_te, 's-', label='Test')
axes[0, 1].set_title('Decision Tree: accuracy vs min_samples_leaf'); axes[0, 1].set_xlabel('min_samples_leaf')

axes[1, 0].semilogx(n_trees, rf_n_tr, 'o-', label='Train'); axes[1, 0].semilogx(n_trees, rf_n_te, 's-', label='Test')
axes[1, 0].set_title('Random Forest: accuracy vs n_estimators'); axes[1, 0].set_xlabel('n_estimators (log scale)')

axes[1, 1].plot(depths, rf_d_tr, 'o-', label='RF Train'); axes[1, 1].plot(depths, rf_d_te, 's-', label='RF Test')
axes[1, 1].plot(depths, dt_d_te, '^--', color='grey', label='DT Test (for comparison)')
axes[1, 1].set_title('Random Forest vs Decision Tree: accuracy vs max_depth'); axes[1, 1].set_xlabel('max_depth')

for ax in axes.ravel():
    ax.set_ylabel('Accuracy'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ===== 4.8 Tuned models =====
best_d = depths[int(np.argmax(dt_d_te))]
dt_best = DecisionTreeClassifier(max_depth=best_d, random_state=42).fit(X_train, y_train)
rf_best = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train, y_train)

final = pd.DataFrame({
    'Model': ['Decision Tree (default)', f'Decision Tree (max_depth={best_d})', 'Random Forest (100 trees)', 'Random Forest (200 trees)'],
    'Train acc': [dt.score(X_train, y_train), dt_best.score(X_train, y_train), rf.score(X_train, y_train), rf_best.score(X_train, y_train)],
    'Test acc': [dt.score(X_test, y_test), dt_best.score(X_test, y_test), rf.score(X_test, y_test), rf_best.score(X_test, y_test)],
    'Test F1': [f1_score(y_test, m.predict(X_test)) for m in [dt, dt_best, rf, rf_best]],
}).round(4)
print(final.to_string(index=False))
