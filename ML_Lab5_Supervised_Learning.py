# ML Lab – Assignment 4: Implement Supervised Learning Algorithms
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)
pd.set_option('display.width', 200)


# ===== Step 1: Load and explore the dataset =====
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print('Shape of X:', X.shape)
print('Classes   :', dict(enumerate(data.target_names)))
print('\nClass counts:')
print(y.value_counts().rename(index={0: 'malignant (0)', 1: 'benign (1)'}))
print('\nMissing values:', X.isnull().sum().sum())
print('\nFirst 5 rows (first 6 features):')
print(X.iloc[:5, :6])

plt.figure(figsize=(5, 3.5))
sns.countplot(x=y.map({0: 'malignant', 1: 'benign'}), palette='Set2')
plt.title('Class distribution')
plt.xlabel('Diagnosis')
plt.show()


# ===== Step 2: Train-test split and feature scaling =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print('Training samples:', X_train_s.shape[0], '| Testing samples:', X_test_s.shape[0])


# ===== Part (a): Apply the three classifiers =====
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'k-NN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'SVM (RBF kernel)': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
}

predictions = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    predictions[name] = model.predict(X_test_s)
    train_acc = accuracy_score(y_train, model.predict(X_train_s))
    test_acc = accuracy_score(y_test, predictions[name])
    print(f'{name:20s} -> Train accuracy = {train_acc:.4f} | Test accuracy = {test_acc:.4f}')


# ===== (b).1 Confusion matrices =====
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=data.target_names).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()

for name, y_pred in predictions.items():
    tn_m, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[1, 0]).ravel()
    print(f'{name:20s} -> malignant correctly found = {tp}, malignant missed = {fn}, benign wrongly flagged = {fp}')


# ===== (b).2 Classification report for each model =====
for name, y_pred in predictions.items():
    print('=' * 60)
    print(name)
    print(classification_report(y_test, y_pred, target_names=data.target_names, digits=4))


# ===== (b).3 Comparison table and chart =====
rows = []
for name, y_pred in predictions.items():
    rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred),
        'Recall (malignant)': recall_score(y_test, y_pred, pos_label=0),
    })
results = pd.DataFrame(rows).set_index('Model').round(4)
print('(Precision, Recall, F1 are for the positive class = benign; last column is recall for malignant)')
print(results)

results[['Accuracy', 'Precision', 'Recall', 'F1-score']].plot(kind='bar', figsize=(9, 4.5), colormap='Set2', edgecolor='black')
plt.ylim(0.9, 1.0)
plt.title('Comparison of classifiers on test data')
plt.ylabel('Score')
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.grid(axis='y', alpha=0.3)
plt.show()


# ===== (c).1 Helper function: train for N epochs and record accuracy =====
def epoch_curve(loss, epochs=50, alpha=0.0001, eta0=0.01, learning_rate='constant', seed=42):
    clf = SGDClassifier(loss=loss, alpha=alpha, learning_rate=learning_rate, eta0=eta0, random_state=seed)
    classes = np.unique(y_train)
    train_acc, test_acc = [], []
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        idx = rng.permutation(len(X_train_s))          # shuffle every epoch
        clf.partial_fit(X_train_s[idx], y_train.values[idx], classes=classes)
        train_acc.append(accuracy_score(y_train, clf.predict(X_train_s)))
        test_acc.append(accuracy_score(y_test, clf.predict(X_test_s)))
    return train_acc, test_acc


# ===== (c).2 Training and testing accuracy vs epochs =====
EPOCHS = 50
ep = range(1, EPOCHS + 1)
lr_tr, lr_te = epoch_curve('log_loss', EPOCHS)
svm_tr, svm_te = epoch_curve('hinge', EPOCHS)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(ep, lr_tr, label='Train'); axes[0].plot(ep, lr_te, label='Test')
axes[0].set_title('Logistic Regression (SGD) – accuracy vs epochs')
axes[1].plot(ep, svm_tr, label='Train'); axes[1].plot(ep, svm_te, label='Test')
axes[1].set_title('Linear SVM (SGD) – accuracy vs epochs')
for ax in axes:
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy'); ax.set_ylim(0.85, 1.005); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(f'Logistic Regression: epoch 1 test acc = {lr_te[0]:.4f}, final test acc = {lr_te[-1]:.4f}')
print(f'Linear SVM         : epoch 1 test acc = {svm_te[0]:.4f}, final test acc = {svm_te[-1]:.4f}')


# ===== (c).3 k-NN: training and testing accuracy vs k =====
k_values = range(1, 31)
knn_tr, knn_te = [], []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
    knn_tr.append(knn.score(X_train_s, y_train))
    knn_te.append(knn.score(X_test_s, y_test))

plt.figure(figsize=(8, 4.5))
plt.plot(k_values, knn_tr, marker='o', label='Train')
plt.plot(k_values, knn_te, marker='s', label='Test')
plt.xlabel('Number of neighbours (k)'); plt.ylabel('Accuracy')
plt.title('k-NN: accuracy vs k'); plt.legend(); plt.grid(alpha=0.3)
plt.show()

best_k = list(k_values)[int(np.argmax(knn_te))]
print(f'k = 1  -> train acc = {knn_tr[0]:.4f}, test acc = {knn_te[0]:.4f}')
print(f'Best k = {best_k} with test accuracy = {max(knn_te):.4f}')


# ===== (c).4 Effect of learning rate on the SGD (epoch) curves =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for eta in [0.0001, 0.001, 0.01, 0.1]:
    _, te = epoch_curve('log_loss', EPOCHS, eta0=eta)
    axes[0].plot(ep, te, label=f'eta0 = {eta}')
    _, te = epoch_curve('hinge', EPOCHS, eta0=eta)
    axes[1].plot(ep, te, label=f'eta0 = {eta}')
axes[0].set_title('Logistic Regression – test accuracy for different learning rates')
axes[1].set_title('Linear SVM – test accuracy for different learning rates')
for ax in axes:
    ax.set_xlabel('Epoch'); ax.set_ylabel('Test accuracy'); ax.set_ylim(0.88, 1.005); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ===== (c).5 Effect of hyperparameters on each algorithm =====
C_values = [0.001, 0.01, 0.1, 1, 10, 100]
lr_rows = []
for C in C_values:
    m = LogisticRegression(C=C, max_iter=5000).fit(X_train_s, y_train)
    lr_rows.append({'C': C, 'Train acc': m.score(X_train_s, y_train), 'Test acc': m.score(X_test_s, y_test),
                    'Test F1': f1_score(y_test, m.predict(X_test_s))})
lr_df = pd.DataFrame(lr_rows).round(4)
print(lr_df.to_string(index=False))

knn_rows = []
for weights in ['uniform', 'distance']:
    for metric in ['euclidean', 'manhattan']:
        m = KNeighborsClassifier(n_neighbors=5, weights=weights, metric=metric).fit(X_train_s, y_train)
        knn_rows.append({'weights': weights, 'metric': metric, 'Train acc': m.score(X_train_s, y_train),
                         'Test acc': m.score(X_test_s, y_test), 'Test F1': f1_score(y_test, m.predict(X_test_s))})
print(pd.DataFrame(knn_rows).round(4).to_string(index=False))

svm_rows = []
for kernel in ['linear', 'rbf', 'poly', 'sigmoid']:
    for C in [0.1, 1, 10]:
        m = SVC(kernel=kernel, C=C, gamma='scale').fit(X_train_s, y_train)
        svm_rows.append({'kernel': kernel, 'C': C, 'Train acc': m.score(X_train_s, y_train),
                         'Test acc': m.score(X_test_s, y_test)})
svm_df = pd.DataFrame(svm_rows).round(4)
print(svm_df.to_string(index=False))

pivot = svm_df.pivot(index='kernel', columns='C', values='Test acc')
plt.figure(figsize=(6, 3.8))
sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGn')
plt.title('SVM test accuracy: kernel vs C')
plt.show()

gammas = [0.0001, 0.001, 0.01, 0.1, 1, 10]
g_tr, g_te = [], []
for g in gammas:
    m = SVC(kernel='rbf', C=1, gamma=g).fit(X_train_s, y_train)
    g_tr.append(m.score(X_train_s, y_train)); g_te.append(m.score(X_test_s, y_test))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].semilogx(C_values, lr_df['Train acc'], marker='o', label='Train')
axes[0].semilogx(C_values, lr_df['Test acc'], marker='s', label='Test')
axes[0].set_title('Logistic Regression: accuracy vs C'); axes[0].set_xlabel('C (log scale)')
axes[1].semilogx(gammas, g_tr, marker='o', label='Train')
axes[1].semilogx(gammas, g_te, marker='s', label='Test')
axes[1].set_title('SVM (RBF): accuracy vs gamma'); axes[1].set_xlabel('gamma (log scale)')
for ax in axes:
    ax.set_ylabel('Accuracy'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
for g, a, b in zip(gammas, g_tr, g_te):
    print(f'gamma = {g:<7} train = {a:.4f}  test = {b:.4f}')
