import tensorflow as tf
from tensorflow.keras import layers, models
import os

# 1. SETUP & CONFIGURATION
# ------------------------
BATCH_SIZE = 32
IMG_SIZE = (160, 160)
DATA_DIR = "New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"

# Check if data exists
if not os.path.exists(DATA_DIR):
    print(f"ERROR: Cannot find data at {DATA_DIR}")
    print("Please check your folder name. It might be nested differently.")
    exit()

print("Loading Data...")

# 2. LOAD DATA
# ------------
# We use a special feature that loads images on-the-fly so we don't crash RAM
train_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'train'),
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'valid'),
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

# Optimize performance (loads data faster)
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# 3. BUILD THE MODEL (TRANSFER LEARNING)
# --------------------------------------
print("Building Model...")

# Load the Base Model (MobileNetV2) pre-trained on ImageNet
# include_top=False means "chop off the head" so we can add our own
base_model = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,),
                                               include_top=False,
                                               weights='imagenet')

# Freeze the base model so we don't destroy the pre-trained knowledge
base_model.trainable = False

# Create our new model on top
model = tf.keras.Sequential([
    # The input layer (rescales 0-255 pixel values to -1 to 1 range)
    tf.keras.layers.Rescaling(1./127.5, offset=-1, input_shape=IMG_SIZE + (3,)),
    
    # The Base Model
    base_model,
    
    # The "Head" (Our custom classifier)
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(38, activation='softmax') # 38 neurons for 38 plant diseases
])

# 4. COMPILE AND TRAIN
# --------------------
base_learning_rate = 0.0001
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=base_learning_rate),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])

print("Starting Training...")
history = model.fit(train_dataset,
                    epochs=5,
                    validation_data=validation_dataset)

# 5. SAVE THE MODEL
# -----------------
print("Saving Model...")
model.save('plant_classifier.h5')
print("Done! Model saved as plant_classifier.h5")