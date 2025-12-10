import tensorflow as tf
import numpy as np
import os

# --- 1. SETUP & DATABASE ---
MODEL_PATH = 'freshness_model.keras' # <--- Changed extension
CLASS_NAMES_PATH = 'class_names.txt'

# This is your "Internal Database"
# format: 'fruit_name': {'base_days': X, 'ideal_temp': Y}
SHELF_LIFE_DB = {
    'Apple': {'base_days': 21, 'ideal_temp': 4},   # Apples last ~3 weeks at 4°C
    'Banana': {'base_days': 7, 'ideal_temp': 13},  # Bananas hate cold
    'Orange': {'base_days': 14, 'ideal_temp': 5},
    # Add more fruits here as needed
}

# Load the class names we saved earlier
with open(CLASS_NAMES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]

print("Loading model... (this might take a moment)")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# --- 2. THE SHELF LIFE MATH ---
def calculate_days_remaining(fruit_name, is_rotten, current_temp):
    """
    Calculates shelf life based on the user's rules:
    - Rotten? 0 days.
    - +1°C above ideal = -10% life
    - -1°C below ideal = +5% life
    """
    if is_rotten:
        return 0, "It is already spoiled! Remove it immediately."

    # Find the fruit in our database (handle case sensitivity)
    # We strip 'Fresh_' or 'Rotten_' to get just 'Apple'
    clean_name = fruit_name.replace("Fresh_", "").replace("Rotten_", "")
    
    data = SHELF_LIFE_DB.get(clean_name)
    
    if not data:
        return 5, "Unknown fruit default (5 days)" # Default if fruit not in DB

    base_life = data['base_days']
    ideal_temp = data['ideal_temp']
    
    # Calculate difference
    temp_diff = current_temp - ideal_temp

    if temp_diff == 0:
        final_days = base_life
        msg = "Temperature is perfect."
        
    elif temp_diff > 0: # It is too hot
        # for every 1 degree above, decrease by 10%
        percent_decrease = temp_diff * 0.10
        # Cap it so we don't get negative life (if it's 20 degrees too hot, it's 0 days)
        if percent_decrease > 1.0: percent_decrease = 1.0
        
        final_days = base_life * (1 - percent_decrease)
        msg = f"Warning: Too warm by {temp_diff}°C. Shelf life reduced."

    else: # It is colder than ideal
        # for every 1 degree below, increase by 5%
        # temp_diff is negative, so abs(temp_diff) gives us the positive number
        percent_increase = abs(temp_diff) * 0.05
        final_days = base_life * (1 + percent_increase)
        msg = f"Good: Cooler by {abs(temp_diff)}°C. Shelf life extended."

    return round(final_days, 1), msg

# --- 3. PREDICTION FUNCTION ---
def predict_freshness(image_path, current_fridge_temp):
    print(f"\nAnalyzing image: {image_path}...")
    
    # Load and preprocess the image
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create a batch
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

    # Make prediction
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    # Get the highest confidence class
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    print(f"Detected: {predicted_class} ({confidence:.2f}% confidence)")

    # Check if it is rotten
    is_rotten = "Rotten" in predicted_class
    
    # Calculate Shelf Life
    days, msg = calculate_days_remaining(predicted_class, is_rotten, current_fridge_temp)
    
    print("-" * 30)
    print(f"RESULT: {predicted_class}")
    print(f"Status: {msg}")
    print(f"Estimated Shelf Life: {days} days")
    print("-" * 30)
    
    return days

# --- 4. TEST RUN ---
# Let's test it on a real image from your dataset!
# CHANGE THIS PATH to point to a real image inside your dataset folder
test_image = "datasets/Fresh_Apple/rotated_by_15_Screen Shot 2018-06-08 at 5.09.47 PM.png" 
# (Note: Go into your folder and copy the name of ONE actual image file to replace the line above)

# Simulate a fridge temperature of 6°C
predict_freshness(test_image, current_fridge_temp=6)