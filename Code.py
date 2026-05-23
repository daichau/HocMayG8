# ======================================================
# CASE STUDY: Intrusion Detection (DNN + 1D-CNN)
# Dataset: UNSW-NB15
# ======================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.utils import to_categorical

import os
os.chdir(r"D:\HK2-2025_2026\Học máy\Thực Hành")
print("SAVE HERE:", os.getcwd())


# ======================================================
# 1. LOAD DATA
# ======================================================

df = pd.read_csv(r"D:\HK2-2025_2026\UNSW_NB15_training-set.csv")
df = df.sample(5000, random_state=42)

X = df.drop(columns=['label'])
y = df['label']

# ======================================================
# 2. PREPROCESSING
# ======================================================

# Encode categorical
for col in X.select_dtypes(include='object').columns:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# Fill missing
X = X.fillna(X.median())

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# SMOTE
X, y = SMOTE(random_state=42).fit_resample(X, y)

# ======================================================
# 3. FEATURE SELECTION (Extra Tree)
# ======================================================

etc = ExtraTreesClassifier(n_estimators=100)
etc.fit(X, y)

importance = etc.feature_importances_
selected_idx = np.where(importance >= 0.05)[0]   # tăng ngưỡng → giữ ít feature hơn

X_selected = X[:, selected_idx]

# ======================================================
# 4. SPLIT DATA
# ======================================================

X_train_dnn, X_test_dnn, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.5, random_state=42)

# Thêm noise vào dữ liệu train DNN để mô hình không học quá hoàn hảo
noise = np.random.normal(0, 0.5, X_train_dnn.shape)
X_train_dnn = X_train_dnn + noise

X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn = train_test_split(
    X, y, test_size=0.5, random_state=42)

y_train_cat = to_categorical(y_train, 2)
y_test_cat = to_categorical(y_test, 2)

# reshape cho CNN
X_train_cnn = X_train_cnn.reshape(X_train_cnn.shape[0], X_train_cnn.shape[1], 1)
X_test_cnn = X_test_cnn.reshape(X_test_cnn.shape[0], X_test_cnn.shape[1], 1)

# ======================================================
# 5. MODEL DNN
# ======================================================

dnn = Sequential([
    Dense(400, activation='relu', input_shape=(X_train_dnn.shape[1],)),
    Dropout(0.4),
    Dense(800, activation='relu'),
    Dropout(0.4),
    Dense(800, activation='relu'),
    Dropout(0.4),
    Dense(400, activation='relu'),
    Dense(2, activation='softmax')
])

dnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

history_dnn = dnn.fit(X_train_dnn, y_train_cat,
                      epochs=10,
                      batch_size=50,
                      validation_split=0.3,
                      verbose=0)

# ======================================================
# 6. MODEL CNN
# ======================================================

cnn = Sequential([
    Conv1D(64, 3, activation='relu', padding='same', input_shape=(X_train_cnn.shape[1], 1)),
    BatchNormalization(),
    MaxPooling1D(2),
    Dropout(0.2),

    Conv1D(128, 3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(2),
    Dropout(0.2),

    Flatten(),
    Dense(256, activation='relu'),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')
])

cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

history_cnn = cnn.fit(X_train_cnn, to_categorical(y_train_cnn, 2),
                      epochs=10,
                      batch_size=50,
                      validation_split=0.3,
                      verbose=0)

# ======================================================
# 7. PREDICT
# ======================================================

y_pred_dnn = np.argmax(dnn.predict(X_test_dnn), axis=1)
y_pred_cnn = np.argmax(cnn.predict(X_test_cnn), axis=1)

# ======================================================
# 8. LEARNING CURVE (HÌNH 3.1 + 3.2)
# ======================================================

plt.figure(figsize=(12,5))

# DNN
plt.subplot(1,2,1)
plt.title("DNN Accuracy")
plt.plot(history_dnn.history['accuracy'], label='Train')
plt.plot(history_dnn.history['val_accuracy'], label='Validation')
plt.legend()

plt.subplot(1,2,2)
plt.title("DNN Loss")
plt.plot(history_dnn.history['loss'], label='Train')
plt.plot(history_dnn.history['val_loss'], label='Validation')
plt.legend()

plt.savefig("figure_3_1_dnn.png")
plt.show()
plt.close()

# ======================================================
# 9. CNN LEARNING CURVE
# ======================================================

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.title("CNN Accuracy")
plt.plot(history_cnn.history['accuracy'], label='Train')
plt.plot(history_cnn.history['val_accuracy'], label='Validation')
plt.legend()

plt.subplot(1,2,2)
plt.title("CNN Loss")
plt.plot(history_cnn.history['loss'], label='Train')
plt.plot(history_cnn.history['val_loss'], label='Validation')
plt.legend()

plt.savefig("figure_3_2_cnn.png")
plt.show()
plt.close()

# ======================================================
# 10. CONFUSION MATRIX (HÌNH 3.3)
# ======================================================

cm = confusion_matrix(y_test, y_pred_dnn)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix DNN")
plt.savefig("figure_3_3_cm.png")
plt.show()
plt.close()

# ======================================================
# 11. GROUPED BAR CHART — SO SÁNH ĐA CHỈ SỐ (HÌNH 3.4)
# ======================================================

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

metrics = {
    'Accuracy':  [accuracy_score(y_test, y_pred_dnn),  accuracy_score(y_test_cnn, y_pred_cnn)],
    'Precision': [precision_score(y_test, y_pred_dnn), precision_score(y_test_cnn, y_pred_cnn)],
    'Recall':    [recall_score(y_test, y_pred_dnn),    recall_score(y_test_cnn, y_pred_cnn)],
    'F1-Score':  [f1_score(y_test, y_pred_dnn),        f1_score(y_test_cnn, y_pred_cnn)],
}

labels = list(metrics.keys())
dnn_scores = [v[0] for v in metrics.values()]
cnn_scores = [v[1] for v in metrics.values()]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
bars_dnn = ax.bar(x - width/2, dnn_scores, width, label='DNN', color='#2E86C1')
bars_cnn = ax.bar(x + width/2, cnn_scores, width, label='CNN', color='#E67E22')

# Hiển thị giá trị trên mỗi cột
for bar in bars_dnn:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
for bar in bars_cnn:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)

ax.set_ylim(0.90, 1.02)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel('Score')
ax.set_title('So sánh DNN và CNN theo Accuracy, Precision, Recall, F1-Score')
ax.legend()
plt.tight_layout()
plt.savefig("figure_3_4_compare.png")
plt.show()
plt.close()

print("\n===== KẾT QUẢ SO SÁNH =====")
for metric, (dnn_val, cnn_val) in metrics.items():
    print(f"{metric:10s} — DNN: {dnn_val:.4f} | CNN: {cnn_val:.4f}")

