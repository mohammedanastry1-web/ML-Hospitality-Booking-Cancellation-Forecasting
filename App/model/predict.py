import pickle
import pandas as pd

# -------------------------------
# 1. LOAD SAVED BUNDLE
# -------------------------------
with open("hotel_booking_model_bundle.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
label_encoders = bundle["label_encoders"]
features = bundle["features"]

print(" Model loaded successfully")

# -------------------------------
# 2. USER INPUT (EDIT THIS)
# -------------------------------
# Example input (you can change values)
input_data = {
    'hotel': 'Resort Hotel',
    'lead_time': 50,
    'arrival_date_year': 2017,
    'arrival_date_month': 7,
    'arrival_date_week_number': 30,
    'arrival_date_day_of_month': 15,
    'stays_in_weekend_nights': 2,
    'stays_in_week_nights': 3,
    'adults': 2,
    'children': 0,
    'babies': 0,
    'meal': 'BB',
    'country': 'PRT',
    'market_segment': 'Online TA',
    'distribution_channel': 'TA/TO',
    'is_repeated_guest': 0,
    'previous_cancellations': 4,
    'previous_bookings_not_canceled': 0,
    'reserved_room_type': 'A',
    'assigned_room_type': 'A',
    'booking_changes': 0,
    'deposit_type': 'No Deposit',
    'agent': 0,
    'days_in_waiting_list': 0,
    'customer_type': 'Transient',
    'adr': 100.0,
    'required_car_parking_spaces': 0,
    'total_of_special_requests': 1,
    'total_stay': 5,
    'total_guests': 2
}

# -------------------------------
# 3. CONVERT TO DATAFRAME
# -------------------------------
input_df = pd.DataFrame([input_data])

# -------------------------------
# 4. APPLY LABEL ENCODING
# -------------------------------
for col, le in label_encoders.items():
    if col in input_df.columns:
        try:
            input_df[col] = le.transform(input_df[col])
        except ValueError:
            print(f" Unknown category in column '{col}'. Please check input.")
            exit()

# -------------------------------
# 5. ENSURE COLUMN ORDER
# -------------------------------
input_df = input_df[features]

# -------------------------------
# 6. PREDICTION
# -------------------------------
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0]

# -------------------------------
# 7. OUTPUT RESULT
# -------------------------------
print("\n Prediction Result:")

if prediction == 1:
    print(" Booking will likely be CANCELED")
else:
    print(" Booking will likely NOT be canceled")

print(f"\n Probability:")
print(f"Not Canceled (0): {probability[0]:.4f}")
print(f"Canceled (1): {probability[1]:.4f}")