import cv2
import tensorflow as tf
import numpy as np

# --- CONFIGURATION ---
CONFIDENCE_THRESHOLD = 45.0  # Threshold to filter weak guesses
BOX_SIZE = 350               # Size of the "Sniper Scope" box (pixels)

MODEL_PATH = 'freshness_model.keras'
CLASS_NAMES_PATH = 'class_names.txt'
FRIDGE_TEMP = 6 

SHELF_LIFE_DB = {
    'Apple': {'base_days': 21, 'ideal_temp': 4},
    'Banana': {'base_days': 7, 'ideal_temp': 13},
    'Orange': {'base_days': 14, 'ideal_temp': 5},
}

# Load Brain
print("Loading model...")
with open(CLASS_NAMES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded! Starting Camera...")

def get_shelf_life(fruit_name, is_rotten):
    if is_rotten: return 0, "SPOILED"
    clean_name = fruit_name.replace("Fresh_", "").replace("Rotten_", "")
    data = SHELF_LIFE_DB.get(clean_name)
    if not data: return 5, "Unknown"
    
    temp_diff = FRIDGE_TEMP - data['ideal_temp']
    base_life = data['base_days']
    if temp_diff > 0:
        decrease = min(temp_diff * 0.10, 1.0)
        days = base_life * (1 - decrease)
    else:
        increase = abs(temp_diff) * 0.05
        days = base_life * (1 + increase)
    return round(days, 1), "OK"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. DEFINE THE "SNIPER SCOPE" ZONE
    height, width, _ = frame.shape
    x1 = (width - BOX_SIZE) // 2
    y1 = (height - BOX_SIZE) // 2
    x2 = x1 + BOX_SIZE
    y2 = y1 + BOX_SIZE

    # 2. CROP THE IMAGE (Digital Zoom)
    # We only send this specific square to the AI
    roi = frame[y1:y2, x1:x2]

    # 3. PREPROCESS THE CROPPED SQUARE
    if roi.size != 0:
        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        input_frame = cv2.resize(rgb_roi, (224, 224))
        input_array = tf.keras.utils.img_to_array(input_frame)
        input_array = tf.expand_dims(input_array, 0)

        # 4. PREDICT
        predictions = model.predict(input_array, verbose=0)
        score = tf.nn.softmax(predictions[0])
        class_idx = np.argmax(score)
        predicted_class = class_names[class_idx]
        confidence = 100 * np.max(score)
    else:
        confidence = 0

    # 5. DRAW THE VISUALS
    # Draw the Green Box (The "Zone")
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "PLACE FRUIT HERE", (x1 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Debug print to terminal
    print(f"Seeing: {predicted_class} ({confidence:.1f}%)")

    # Only show result if confident
    if confidence > CONFIDENCE_THRESHOLD:
        is_rotten = "Rotten" in predicted_class
        days_left, status = get_shelf_life(predicted_class, is_rotten)
        
        color = (0, 255, 0) if not is_rotten else (0, 0, 255)
        label = f"{predicted_class} ({confidence:.1f}%)"
        info = f"Life: {days_left} days"
        
        # Display text just above the box
        cv2.putText(frame, label, (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, info, (x1, y2 + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        cv2.putText(frame, "Waiting...", (x1, y2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow('Smart Fridge AI', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()