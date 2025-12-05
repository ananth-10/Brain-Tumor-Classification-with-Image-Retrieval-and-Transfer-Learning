# Dependencies
# Import necessary libraries
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import Bidirectional, LSTM

# Check TensorFlow version
print(tf.__version__)

############ settings ############
data_dir = r"training"

batch_size = 32
img_height = 128
img_width = 128


# Data preprocessing
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size)


# EDA - Plot the distribution of data
def plot_distribution(y, title):
    a = Counter(y)
    y = ['glioma', 'meningioma', 'notumor','pituitary']
    x = [a[i] for i in range(4)]
    plt.figure(figsize=(8, 4))
    plt.barh(y, x, color='blue')
    plt.title(title)
    return plt.show()

y_train = np.concatenate([y for x, y in train_ds], axis=0)
y_val = np.concatenate([y for x, y in val_ds], axis=0)

plot_distribution(y_train, title="Train images")
plot_distribution(y_val, title="Validation images")

# Target distribution
y_train = np.concatenate([y for x, y in train_ds], axis=0)
y_val = np.concatenate([y for x, y in val_ds], axis=0)

plot_distribution(y_train, title="Train images")
plot_distribution(y_val, title="Validation images")


# Sample images
class_names = train_ds.class_names
for class_name in class_names:
    imgs = os.listdir(os.path.join(data_dir, class_name))[:4]
    plt.figure(figsize=(10, 10))
    for i, img in enumerate(imgs):
        ax = plt.subplot(3, 3, i+1)
        plt.imshow(plt.imread(os.path.join(data_dir, class_name, img)))
        plt.title(class_name)
        plt.axis('off')


# Configure the dataset for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Model architecture - Fusing VGG-19 with additional CNN layers and Bi-LSTM
num_classes = 4  # Update the number of classes to match your dataset

# Create VGG-19 model with pre-trained ImageNet weights
base_model = tf.keras.applications.VGG19(
    weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze the layers of the pre-trained VGG-19 model
base_model.trainable = False

# Building the fused model
model = tf.keras.Sequential([
    base_model,
    # Add custom CNN layers
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    # Add another CNN layer
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    
    # Flatten the output from the CNN layers
    tf.keras.layers.Flatten(),
    
    # Add a Bi-LSTM layer
    tf.keras.layers.Reshape((-1, 128)),  # Reshape for Bi-LSTM
    Bidirectional(LSTM(64, return_sequences=True)),
    Bidirectional(LSTM(64)),
    
    # Dense layers
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    
    # Output layer
    tf.keras.layers.Dense(num_classes, activation='softmax')
])


# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Summary of the model
model.summary()

# Early stopping callback
earlystop_callback = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy',
                                                      min_delta=0.0001,
                                                      patience=5)

# Train the model
history = model.fit(train_ds,
                    validation_data=val_ds,
                    epochs=5,
                    callbacks=[earlystop_callback])


# Plot accuracy and loss
train_loss = history.history['loss']
train_acc = history.history['accuracy']
valid_loss = history.history['val_loss']
valid_acc = history.history['val_accuracy']

# Accuracy plots
plt.figure(figsize=(8, 4))
plt.plot(train_acc, color='green', linestyle='-', label='train accuracy')
plt.plot(valid_acc, color='blue', linestyle='-', label='val accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Loss plots
plt.figure(figsize=(8, 4))
plt.plot(train_loss, color='orange', linestyle='-', label='train loss')
plt.plot(valid_loss, color='red', linestyle='-', label='val loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Evaluate the model
loss, acc = model.evaluate(val_ds, batch_size=batch_size)
print("Validation accuracy:", round(acc, 2))
print("Validation loss:", round(loss, 2))

# Confusion matrix
y_pred = []  # store predicted labels
y_true = []  # store true labels

# Iterate over the dataset
for image_batch, label_batch in val_ds:
    # Append true labels
    y_true.append(label_batch)
    # Compute predictions
    preds = model.predict(image_batch)
    # Append predicted labels
    y_pred.append(np.argmax(preds, axis=-1))

# Convert the true and predicted labels into tensors
correct_labels = tf.concat([item for item in y_true], axis=0)
predicted_labels = tf.concat([item for item in y_pred], axis=0)
cm = confusion_matrix(correct_labels, predicted_labels, normalize='true')

# Plot the confusion matrix
sns.heatmap(cm, annot=True, cmap='viridis', cbar=None)
plt.title("Confusion matrix", fontweight='bold')
plt.ylabel("True", fontsize=14)
plt.xlabel("Predicted", fontsize=14)
plt.show()

# Additional imports for metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Compute accuracy, precision, recall, and F1 score
y_pred = []  # store predicted labels
y_true = []  # store true labels

# Iterate over the validation dataset
for image_batch, label_batch in val_ds:
    # Append true labels
    y_true.append(label_batch)
    # Compute predictions
    preds = model.predict(image_batch)
    # Append predicted labels
    y_pred.append(np.argmax(preds, axis=-1))

# Flatten the arrays to get them into a single list
y_true = tf.concat([item for item in y_true], axis=0).numpy()
y_pred = tf.concat([item for item in y_pred], axis=0).numpy()

# Calculate accuracy, precision, recall, and F1 score
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (weighted): {precision:.4f}")
print(f"Recall (weighted): {recall:.4f}")
print(f"F1 Score (weighted): {f1:.4f}")

model.save("vgg19_bilstm_model.h5")


def prediction(img):
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    my_image = load_img(img, target_size=(img_height, img_width))
    my_image = img_to_array(my_image)
    my_image = np.expand_dims(my_image, 0)
    
    out = np.round(model.predict(my_image)[0], 2)
    fig = plt.figure(figsize=(7, 4))
    plt.barh(class_names, out, color='lightgray', edgecolor='red', linewidth=1, height=0.5)
    
    for index, value in enumerate(out):
        plt.text(value/2 + 0.1, index, f"{100*value:.2f}%", fontweight='bold')

    plt.xticks([])
    plt.yticks([0, 1, 2, 3], labels=class_names, fontweight='bold')
    plt.xlabel('Prediction Probability', fontweight='bold')
    plt.title(f'Prediction result for {img.split("/")[-1]}', fontsize=14, fontweight='bold')
    plt.show()
