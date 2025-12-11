import tensorflow as tf
import numpy as np
from twilio.rest import Client
import os

# --- 1. CONFIGURATION ---
MODEL_PATH = 'freshness_model.keras'
CLASS_NAMES_PATH = 'class_names.txt'

# --- TWILIO SETUP (PASTE YOUR KEYS HERE) ---
ACCOUNT_SID = os.getenv('TWILIO_SID', 'YOUR_SID_HERE') 
AUTH_TOKEN = os.getenv('TWILIO_TOKEN', 'YOUR_TOKEN_HERE')  # <--- PASTE TOKEN HERE
FROM_WHATSAPP = 'whatsapp:+14155238886'       # Twilio Sandbox Number
TO_WHATSAPP = 'whatsapp:+916363207943'        # <--- YOUR PHONE NUMBER

# --- DATABASE ---
SHELF_LIFE_DB = {
    'Apple': {'base_days': 21, 'ideal_temp': 4},
    'Banana': {'base_days': 7, 'ideal_temp': 13},
    'Orange': {'base_days': 14, 'ideal_temp': 5},
}

# Load Model & Classes
print("Loading model...")
with open(CLASS_NAMES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded!")

# --- 2. ALERT FUNCTION ---
def send_whatsapp_alert(fruit, status):
    print("\nTriggering WhatsApp Alert...")
    try:
        client = Client(ACCOUNT_SID, AUTH_TOKEN)
        msg_body = f"🚨 *SMART FRIDGE ALERT* 🚨\nItem: {fruit}\nStatus: {status}\nPlease check the fridge!"
        
        message = client.messages.create(
            body=msg_body,
            from_=FROM_WHATSAPP,
            to=TO_WHATSAPP
        )
        print(f"✅ Alert Sent Successfully! SID: {message.sid}")
    except Exception as e:
        print(f"⚠️ Failed to send alert: {e}")

# --- 3. CALCULATOR LOGIC ---
def calculate_days_remaining(fruit_name, is_rotten, current_temp):
    if is_rotten:
        return 0, "It is already spoiled! Remove it immediately."

    clean_name = fruit_name.replace("Fresh_", "").replace("Rotten_", "")
    data = SHELF_LIFE_DB.get(clean_name)
    
    if not data: return 5, "Unknown fruit default"

    base_life = data['base_days']
    temp_diff = current_temp - data['ideal_temp']

    if temp_diff == 0:
        return base_life, "Temperature is perfect."
    elif temp_diff > 0:
        percent_decrease = min(temp_diff * 0.10, 1.0)
        return round(base_life * (1 - percent_decrease), 1), f"Warning: Too warm by {temp_diff}°C."
    else:
        percent_increase = abs(temp_diff) * 0.05
        return round(base_life * (1 + percent_increase), 1), f"Good: Cooler by {abs(temp_diff)}°C."

# --- 4. MAIN PREDICTION ---
def predict_freshness(image_path, current_fridge_temp):
    print(f"\nAnalyzing image: {image_path}...")
    
    # Load Image
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) 
    
    # Predict
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    print(f"Detected: {predicted_class} ({confidence:.2f}% confidence)")

    is_rotten = "Rotten" in predicted_class
    days, msg = calculate_days_remaining(predicted_class, is_rotten, current_fridge_temp)
    
    print("-" * 30)
    print(f"RESULT: {predicted_class}")
    print(f"Status: {msg}")
    print(f"Estimated Shelf Life: {days} days")
    print("-" * 30)
    
    # SEND ALERT IF ROTTEN
    if is_rotten:
        send_whatsapp_alert(predicted_class, msg)
    
    return days

# --- 5. RUN IT ---
# Replace this with your test image path (Use forward slashes / )
test_image = "datasets/Rotten_Apple/rotated_by_15_Screen Shot 2018-06-07 at 2.15.50 PM.png"

predict_freshness(test_image, current_fridge_temp=6)