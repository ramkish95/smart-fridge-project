from twilio.rest import Client

# --- CONFIGURATION ---
# REPLACE THESE WITH YOUR REAL KEYS FROM TWILIO WEBSITE
ACCOUNT_SID = "HIDDEN_SID"
AUTH_TOKEN = "HIDDEN_TOKEN"
FROM_WHATSAPP = 'whatsapp:+14155238886'  # This is usually the same for everyone
TO_WHATSAPP = 'whatsapp:+919999999999'   # YOUR real number

def send_whatsapp_alert(fruit_name, status_msg):
    try:
        client = Client(ACCOUNT_SID, AUTH_TOKEN)
        
        message_body = (
            f"🚨 *SMART FRIDGE ALERT* 🚨\n"
            f"------------------------\n"
            f"🍎 Item: *{fruit_name}*\n"
            f"⚠️ Status: {status_msg}\n"
            f"------------------------\n"
            f"Please check your fridge!"
        )

        message = client.messages.create(
            body=message_body,
            from_=FROM_WHATSAPP,
            to=TO_WHATSAPP
        )
        print(f"✅ WhatsApp Alert Sent! (SID: {message.sid})")
        return True
    except Exception as e:
        print(f"❌ Failed to send alert. Error: {e}")
        return False

# Test it immediately if you want!
if __name__ == "__main__":
    print("Testing WhatsApp connection...")
    send_whatsapp_alert("Test Apple", "This is a test message from your laptop.")