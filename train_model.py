import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
import os

# --- 1. CONFIGURATION ---
# MobileNetV2 expects images of size 224x224
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = 'datasets'  # The folder we just organized

# --- 2. LOAD DATA ---
print("Loading data...")
# This automatically splits your data: 80% for training, 20% for validation
train_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Get the names of the folders (e.g., 'Fresh_Apple', 'Rotten_Apple')
class_names = train_ds.class_names
print(f"Classes found: {class_names}")

# Optimization: Prefetch data so the GPU/CPU doesn't wait
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. BUILD THE MODEL ---
print("Building MobileNetV2 model...")

# A. Download the base MobileNetV2 model (pre-trained on ImageNet)
# include_top=False means we chop off the last layer (the classification layer)
base_model = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,),
                                               include_top=False,
                                               weights='imagenet')

# B. Freeze the base model
# We don't want to retrain the millions of parameters in MobileNet, just our new layers.
base_model.trainable = False

# C. Add our custom layers on top
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
# Preprocess input to range [-1, 1] as MobileNet expects
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs) 
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x) # Condense features
x = tf.keras.layers.Dropout(0.2)(x) # Prevent overfitting
outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x) # Output layer

model = tf.keras.Model(inputs, outputs)

# --- 4. COMPILE THE MODEL ---
# Optimizer: Adam is a standard, efficient optimizer
# Loss: SparseCategoricalCrossentropy is used when classes are integers (0, 1, 2...)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])

model.summary()

# --- 5. TRAIN THE MODEL ---
print("Starting training...")
EPOCHS = 20 # Number of times to go through the dataset. You can increase this.
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# --- 6. SAVE THE MODEL ---
# We save the trained model so we can load it later without retraining
model.save('freshness_model.keras') # <--- Changed extension
print("Model saved as freshness_model.keras")

# Save class names to a file so we know what 0, 1, 2 map to later
with open('class_names.txt', 'w') as f:
    for name in class_names:
        f.write(name + '\n')