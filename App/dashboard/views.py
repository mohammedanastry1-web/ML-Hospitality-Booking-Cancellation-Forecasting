from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from .models import Prediction
from django.db.models import Count

import pickle
import pandas as pd

with open("model/hotel_booking_model_bundle.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
label_encoders = bundle["label_encoders"]
features = bundle["features"]

@login_required
def dashboard_view(request):
    return render(request, 'dashboard/dashboard.html')

@login_required
def predict_view(request):
    result = None

    if request.method == "POST":
        try:
            input_data = {
                'hotel': request.POST.get('hotel'),
                'lead_time': int(request.POST.get('lead_time')),
                'arrival_date_year': int(request.POST.get('arrival_date_year')),
                'arrival_date_month': int(request.POST.get('arrival_date_month')),
                'arrival_date_week_number': int(request.POST.get('arrival_date_week_number')),
                'arrival_date_day_of_month': int(request.POST.get('arrival_date_day_of_month')),
                'stays_in_weekend_nights': int(request.POST.get('stays_in_weekend_nights')),
                'stays_in_week_nights': int(request.POST.get('stays_in_week_nights')),
                'adults': int(request.POST.get('adults')),
                'children': int(request.POST.get('children')),
                'babies': int(request.POST.get('babies')),
                'meal': request.POST.get('meal'),
                'country': request.POST.get('country'),
                'market_segment': request.POST.get('market_segment'),
                'distribution_channel': request.POST.get('distribution_channel'),
                'is_repeated_guest': int(request.POST.get('is_repeated_guest')),
                'previous_cancellations': int(request.POST.get('previous_cancellations')),
                'previous_bookings_not_canceled': int(request.POST.get('previous_bookings_not_canceled')),
                'reserved_room_type': request.POST.get('reserved_room_type'),
                'assigned_room_type': request.POST.get('assigned_room_type'),
                'booking_changes': int(request.POST.get('booking_changes')),
                'deposit_type': request.POST.get('deposit_type'),
                'agent': int(request.POST.get('agent')),
                'days_in_waiting_list': int(request.POST.get('days_in_waiting_list')),
                'customer_type': request.POST.get('customer_type'),
                'adr': float(request.POST.get('adr')),
                'required_car_parking_spaces': int(request.POST.get('required_car_parking_spaces')),
                'total_of_special_requests': int(request.POST.get('total_of_special_requests')),
                'total_stay': int(request.POST.get('total_stay')),
                'total_guests': int(request.POST.get('total_guests')),
            }

            df = pd.DataFrame([input_data])

            for col, le in label_encoders.items():
                if col in df.columns:
                    df[col] = le.transform(df[col])

            df = df[features]

            prediction = model.predict(df)[0]
            prob = model.predict_proba(df)[0]

            if prediction == 1:
                result = "Canceled"
                confidence = float(prob[1])
            else:
                result = "Not Canceled"
                confidence = float(prob[0])

            Prediction.objects.create(
                user=request.user,
                input_data=input_data,
                predicted_class=result,
                confidence=confidence
            )

        except Exception as e:
            result = f"Error: {str(e)}"

    return render(request, 'dashboard/predict.html', {"result": result})

@login_required
def history_view(request):
    qs = Prediction.objects.filter(user=request.user)

    # Count per class
    class_counts = qs.values('predicted_class').annotate(count=Count('id'))

    labels = [item['predicted_class'] for item in class_counts]
    data = [item['count'] for item in class_counts]

    return render(request, 'dashboard/history.html', {'labels': labels,'data': data,})

@login_required
def profile_page(request):
    profile = request.user.profile
    return render(request, 'dashboard/profile.html', {'profile': profile})

@login_required
def my_predictions(request):
    predictions = Prediction.objects.filter(user=request.user)
    return render(request, 'dashboard/my_predictions.html', {'predictions': predictions})
