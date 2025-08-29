
import itertools
import cv2
import os
import time

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras.applications.efficientnet import EfficientNetB7  as PretrainedModel, preprocess_input
from tensorflow.keras.layers import Input, Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from glob import glob

import sys
import tensorflow as tf
import keras
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print(f"Python version: {sys.version}")
print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")
print(f"scikit-learn version: {sklearn.__version__}")
print(f"Matplotlib version: {matplotlib.__version__}")

from tensorflow.python.client import device_lib
print("\nAvailable devices:")
print(device_lib.list_local_devices())

import sys
import platform

print("Python Version:")
print(f"{platform.python_version()} (sys.version: {sys.version})")

import subprocess

try:
    cuda_output = subprocess.check_output(["nvcc", "--version"]).decode()
    print("CUDA Version Info:")
    print(cuda_output)
except FileNotFoundError:
    print("CUDA not found. 'nvcc' is not installed or not in PATH.")

import platform

print("OS Version:", platform.version())

import subprocess
from ast import literal_eval

def run(command):
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE)
    out, err = process.communicate()
    print(out.decode('utf-8').strip())

print('# CPU')
run('cat /proc/cpuinfo | egrep -m 1 "^model name"')
run('cat /proc/cpuinfo | egrep -m 1 "^cpu MHz"')
run('cat /proc/cpuinfo | egrep -m 1 "^cpu cores"')

print('# OS')
run('uname -a')

print('# GPU')
run('lspci | grep VGA')

"""# **Data Preparation**"""
!mkdir ./LungColon

print('Copying files...')
!cp -R ../input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/colon_image_sets/* ./LungColon
!cp -R ../input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/* ./LungColon
print('All files copied successfully!')

folders = glob('./LungColon' + '/*')
print('New Paths: ', folders)

IMAGE_FILES = glob('./LungColon' + '/*/*.jpeg')
print('Images Count: ', len(IMAGE_FILES))

"""# **Showing Sample Images**"""

import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

SAMPLES = [
    './LungColon/lung_scc/lungscc1.jpeg',
    './LungColon/lung_n/lungn1.jpeg',
    './LungColon/lung_aca/lungaca1.jpeg',
    './LungColon/colon_n/colonn1.jpeg',
    './LungColon/colon_aca/colonca1.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/colon_image_sets/colon_aca/colonca1012.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/colon_image_sets/colon_n/colonn1006.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_aca/lungaca1004.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_n/lungn1008.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_scc/lungscc1017.jpeg'
]

num_images = len(SAMPLES)
num_rows = (num_images + 4) //

plt.figure(figsize=(22, 4 * num_rows))

for idx, img_path in enumerate(SAMPLES):
    plt.subplot(num_rows, 5, idx + 1)
    img_title = img_path.split('/')[-2]
    plt.title(img_title)
    img = image.load_img(img_path)
    plt.imshow(img)
    plt.axis('off')

plt.tight_layout()
plt.savefig("lung_colon_samples.pdf")
plt.show()

import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

SAMPLES = [
    './LungColon/lung_scc/lungscc1.jpeg',
    './LungColon/lung_n/lungn1.jpeg',
    './LungColon/lung_aca/lungaca1.jpeg',
    './LungColon/colon_n/colonn1.jpeg',
    './LungColon/colon_aca/colonca1.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/colon_image_sets/colon_aca/colonca1012.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/colon_image_sets/colon_n/colonn1006.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_aca/lungaca1004.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_n/lungn1008.jpeg',
    '/kaggle/input/lung-and-colon-cancer-histopathological-images/lung_colon_image_set/lung_image_sets/lung_scc/lungscc1017.jpeg'
]


num_images = len(SAMPLES)
num_rows = (num_images + 4) // 5

plt.figure(figsize=(22, 4 * num_rows))

for idx, img_path in enumerate(SAMPLES):
    plt.subplot(num_rows, 5, idx + 1)
    img_title = img_path.split('/')[-2]
    plt.title(img_title)
    img = image.load_img(img_path)
    plt.imshow(img)
    plt.axis('off')

plt.tight_layout()
plt.show()

"""# **Generating Data**"""

data_dir = './LungColon'


data = ImageDataGenerator(validation_split = 0.2)

BATCH_SIZE = 128

X = Y = 224

training = data.flow_from_directory(data_dir,
                                    class_mode = "categorical",
                                    target_size = (X, Y),
                                    color_mode="rgb",
                                    batch_size = BATCH_SIZE,
                                    shuffle = False,
                                    subset='training',
                                    seed = 42)

validation = data.flow_from_directory(data_dir,
                                      class_mode = "categorical",
                                      target_size = (X, Y),
                                      color_mode="rgb",
                                      batch_size = BATCH_SIZE,
                                      shuffle = False,
                                      subset='validation',
                                      seed = 42)

ptm = PretrainedModel(
    input_shape=(X, Y, 3),
    weights='imagenet',
    include_top=False)

ptm.trainable = False

K = len(folders)

x = GlobalAveragePooling2D()(ptm.output)
x = Flatten()(x)
x = Dense(128, activation='relu')(x)
x = Dense(64, activation='relu')(x)

y = Dense(K, activation='softmax')(x)

model = Model(inputs=ptm.input, outputs=y)

model.compile(
  loss='categorical_crossentropy',
  optimizer='adam',
  metrics=['accuracy']
)

# model.summary()

early_stopping = EarlyStopping(monitor='val_loss', patience=3)

history = model.fit(
    training,
    validation_data=validation,
    epochs=1,
    callbacks=[early_stopping])

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(10, 10))
plt.subplot(2, 1, 1)

plt.plot(acc, label='Training Accuracy', color='r')
plt.plot(val_acc, label='Validation Accuracy', color='b')


plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower right', fontsize=13)
plt.ylabel('Accuracy', fontsize=16, weight='bold')
plt.title('Training & Validation Acc.', fontsize=16, weight='bold')

plt.subplot(2, 1, 2)
plt.plot(loss, label='Training Loss', color='r')
plt.plot(val_loss, label='Validation Loss', color='b')
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper right', fontsize=13)
plt.ylabel('Cross Entropy', fontsize=16, weight='bold')
plt.title('Training & Validation Loss', fontsize=15, weight='bold')
plt.xlabel('Epoch', fontsize=15, weight='bold')
plt.show()

"""# **Classification Report**"""

from sklearn.metrics import classification_report

Y_pred = model.predict(validation)
y_pred = np.argmax(Y_pred, axis=1)

print(classification_report(validation.classes, y_pred))

"""# **Confusion Matrix**"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

data = {
    'precision': [1.00, 0.99, 0.86, 1.00, 0.99, 0.97, 0.97],
    'recall': [0.98, 1.00, 0.99, 1.00, 0.85, 0.96, 0.96],
    'f1-score': [0.99, 0.99, 0.92, 1.00, 0.92, 0.96, 0.96],
    'support': [1000, 1000, 1000, 1000, 1000, 5000, 5000]
}
labels = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4', 'macro avg', 'weighted avg']

df = pd.DataFrame(data, index=labels)
plt.figure(figsize=(12, 7))
sns.heatmap(df.iloc[:, :-1], annot=True, cmap="YlGnBu", cbar=True, fmt='.2f')
plt.title('Classification Report Heatmap')
plt.ylabel('Classes')
plt.xlabel('Metrics')
plt.show()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion Matrix', cmap='Oranges'):
    """
    Plots a visually appealing confusion matrix.

    Parameters:
        cm (array): Confusion matrix.
        classes (list): List of class names.
        normalize (bool): Whether to normalize values.
        title (str): Title of the plot.
        cmap (str): Color map for the heatmap.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap=cmap,
                xticklabels=classes, yticklabels=classes, linewidths=0.5, linecolor='black')

    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.show()

cnf_matrix = confusion_matrix(validation.classes, y_pred)

plot_confusion_matrix(cnf_matrix, classes=['colon_aca', 'colon_n', 'lung_aca', 'lung_n', 'lung_scc'], normalize=True)

from sklearn.metrics import mean_squared_error, mean_absolute_error

Y_pred = model.predict(validation)
y_pred = np.argmax(Y_pred, axis=1)

lb = LabelBinarizer()
y_true_bin = lb.fit_transform(validation.classes)
y_pred_bin = lb.transform(y_pred)

mse = mean_squared_error(y_true_bin, Y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true_bin, Y_pred)

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)

from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

Y_pred = model.predict(validation)
y_pred = np.argmax(Y_pred, axis=1)
y_true_bin = label_binarize(validation.classes, classes=[0,1,2,3,4])
n_classes = y_true_bin.shape[1]
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], Y_pred[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])


plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red', 'cyan', 'magenta']
for i, color in enumerate(colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of class {0} (area = {1:0.2f})'.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('Multi-class ROC Curve', fontsize=16)
plt.legend(loc="lower right")
plt.show()

print("AUC scores by class:")
for i in range(n_classes):
    print(f"Class {i}: {roc_auc[i]:.2f}")

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

predictions = model.predict(validation)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = validation.classes

misclassified_indices = np.where(predicted_classes != true_classes)[0]

num_misclassified_display = 5
plt.figure(figsize=(15, 5))

for i, mis_idx in enumerate(misclassified_indices[:num_misclassified_display]):
    plt.subplot(1, num_misclassified_display, i + 1)
    img_path = validation.filepaths[mis_idx]
    img = image.load_img(img_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title(f"Pred: {predicted_classes[mis_idx]}, True: {true_classes[mis_idx]}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("misclassified_images.pdf", format="pdf")
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

predictions = model.predict(validation)
predicted_classes = np.argmax(predictions, axis=1)

true_classes = validation.classes
misclassified_indices = np.where(predicted_classes != true_classes)[0]
num_misclassified_display = 5
plt.figure(figsize=(15, 5))

for i, mis_idx in enumerate(misclassified_indices[:num_misclassified_display]):
    plt.subplot(1, num_misclassified_display, i + 1)
    img_path = validation.filepaths[mis_idx]
    img = image.load_img(img_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title(f"Pred: {predicted_classes[mis_idx]}, True: {true_classes[mis_idx]}")
    plt.axis('off')

plt.tight_layout()
plt.show()
plt.tight_layout()
plt.savefig("misclassified_images.pdf", format="pdf")
plt.close()

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

predictions = model.predict(validation)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = validation.classes

misclassified_indices = np.where(predicted_classes != true_classes)[0]

num_misclassified_display = 5
plt.figure(figsize=(15, 5))

for i, mis_idx in enumerate(misclassified_indices[:num_misclassified_display]):
    plt.subplot(1, num_misclassified_display, i + 1)
    img_path = validation.filepaths[mis_idx]
    img = image.load_img(img_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title(f"Pred: {predicted_classes[mis_idx]}, True: {true_classes[mis_idx]}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("misclassified_images.pdf", format="pdf")
plt.close()

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

predictions = model.predict(validation)
predicted_classes = np.argmax(predictions, axis=1)

true_classes = validation.classes

misclassified_indices = np.where(predicted_classes != true_classes)[0]
num_misclassified_display = 5
plt.figure(figsize=(15, 5))

for i, mis_idx in enumerate(misclassified_indices[:num_misclassified_display]):
    plt.subplot(1, num_misclassified_display, i + 1)
    img_path = validation.filepaths[mis_idx]
    img = image.load_img(img_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title(f"Pred: {predicted_classes[mis_idx]}, True: {true_classes[mis_idx]}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("misclassified_images.pdf", format="pdf")
plt.close()

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

predictions = model.predict(validation)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = validation.classes


misclassified_indices = np.where(predicted_classes != true_classes)[0]


num_misclassified_display = 5
plt.figure(figsize=(15, 5))

for i, mis_idx in enumerate(misclassified_indices[:num_misclassified_display]):
    plt.subplot(1, num_misclassified_display, i + 1)
    img_path = validation.filepaths[mis_idx]
    img = image.load_img(img_path, target_size=(224, 224))
    plt.imshow(img)
    plt.title(f"Pred: {predicted_classes[mis_idx]}, True: {true_classes[mis_idx]}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("lmisclassified_images.pdf")
plt.show()





