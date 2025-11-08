from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
import time
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'  # Required for session

# Load model and scaler
model = joblib.load("sleep_model.pkl")
scaler = joblib.load("scaler.pkl")

def calculate_health_score(age, sleep_duration, activity_level, stress_level, heart_rate, bp_systolic, bp_diastolic):
    """Calculate overall health score based on health metrics (0-100)"""
    score = 0
    
    # Sleep Duration Score (30 points) - Optimal: 7-9 hours
    if 7 <= sleep_duration <= 9:
        score += 30
    elif 6 <= sleep_duration < 7 or 9 < sleep_duration <= 10:
        score += 20
    elif 5 <= sleep_duration < 6 or 10 < sleep_duration <= 11:
        score += 10
    else:
        score += 5
    
    # Activity Level Score (20 points) - Higher is better (5-10 is good)
    if activity_level >= 7:
        score += 20
    elif activity_level >= 5:
        score += 15
    elif activity_level >= 3:
        score += 10
    else:
        score += 5
    
    # Stress Level Score (20 points) - Lower is better
    if stress_level <= 3:
        score += 20
    elif stress_level <= 5:
        score += 15
    elif stress_level <= 7:
        score += 10
    else:
        score += 5
    
    # Heart Rate Score (15 points) - Optimal: 60-100 bpm (lower is generally better for resting)
    if 40 <= heart_rate <= 60:
        score += 15
    elif 60 < heart_rate <= 80:
        score += 12
    elif 80 < heart_rate <= 100:
        score += 8
    else:
        score += 5
    
    # Blood Pressure Score (15 points) - Optimal: <120/80
    if bp_systolic < 120 and bp_diastolic < 80:
        score += 15
    elif bp_systolic < 130 and bp_diastolic < 85:
        score += 12
    elif bp_systolic < 140 and bp_diastolic < 90:
        score += 8
    else:
        score += 5
    
    return min(score, 100)  # Cap at 100

def generate_recommendations(age, sleep_duration, workout, phone, work, caffeine, relax):
    """Generate personalized health recommendations based on actual inputs"""
    recommendations = []
    
    # Sleep Duration Recommendations
    if 7 <= sleep_duration <= 9:
        recommendations.append({
            "title": "Good Sleep Duration",
            "message": f"Your sleep duration of {sleep_duration:.1f} hours is within the recommended range of 7-9 hours."
        })
    elif sleep_duration < 7:
        recommendations.append({
            "title": "Insufficient Sleep",
            "message": f"Your predicted sleep of {sleep_duration:.1f} hours is below optimal. Consider increasing your sleep to 7-9 hours for optimal health."
        })
    else:
        recommendations.append({
            "title": "Excessive Sleep",
            "message": f"Your predicted sleep of {sleep_duration:.1f} hours may be too much. Aim for 7-9 hours per night."
        })
    
    # Workout/Activity Recommendations
    if workout >= 1.5:
        recommendations.append({
            "title": "Great Workout Routine",
            "message": f"Your {workout} hours of daily workout is excellent for maintaining good health and sleep quality."
        })
    elif workout >= 0.5:
        recommendations.append({
            "title": "Moderate Activity",
            "message": f"You're doing {workout} hours of workout. Consider increasing to 1-2 hours daily for better sleep."
        })
    else:
        recommendations.append({
            "title": "Low Physical Activity",
            "message": f"Your workout time of {workout} hours is low. Aim for at least 30-60 minutes of daily exercise."
        })
    
    # Phone Time Recommendations
    if phone <= 2:
        recommendations.append({
            "title": "Healthy Screen Time",
            "message": f"Your phone usage of {phone} hours per day is within healthy limits."
        })
    elif phone <= 4:
        recommendations.append({
            "title": "Moderate Screen Time",
            "message": f"Your {phone} hours of phone time is moderate. Try to reduce it before bedtime for better sleep."
        })
    else:
        recommendations.append({
            "title": "High Screen Time",
            "message": f"Your {phone} hours of phone time is high. Excessive screen time can affect sleep quality."
        })
    
    # Work Hours Recommendations
    if work <= 8:
        recommendations.append({
            "title": "Balanced Work Hours",
            "message": f"Your {work} hours of work per day allows for good work-life balance."
        })
    else:
        recommendations.append({
            "title": "Long Work Hours",
            "message": f"Your {work} hours of work is quite high. Ensure you take breaks and maintain work-life balance."
        })
    
    # Caffeine Recommendations
    if caffeine <= 200:
        recommendations.append({
            "title": "Moderate Caffeine Intake",
            "message": f"Your caffeine intake of {caffeine}mg is within moderate limits."
        })
    else:
        recommendations.append({
            "title": "High Caffeine Intake",
            "message": f"Your {caffeine}mg caffeine intake is high. Consider reducing it, especially in the afternoon."
        })
    
    # Relaxation Recommendations
    if relax >= 1:
        recommendations.append({
            "title": "Good Relaxation Time",
            "message": f"Your {relax} hours of daily relaxation helps maintain good mental health and sleep quality."
        })
    else:
        recommendations.append({
            "title": "Limited Relaxation",
            "message": f"Your {relax} hours of relaxation is low. Try to dedicate more time for relaxation and stress relief."
        })
    
    return recommendations[:3]  # Return top 3 recommendations

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Get inputs
            age = int(request.form["age"])
            workout = float(request.form["workout"])
            reading = float(request.form["reading"])
            phone = float(request.form["phone"])
            work = float(request.form["work"])
            caffeine = float(request.form["caffeine"])
            relax = float(request.form["relax"])
            
            # Use ML model to predict sleep hours
            features = np.array([[workout, reading, phone, work, caffeine, relax]])
            arr_scaled = scaler.transform(features)
            predicted_sleep = model.predict(arr_scaled)[0]
            
            # Derive health metrics from inputs
            # Activity Level: Based on workout time (0-3 hours mapped to 1-10)
            activity_level = min(10, max(1, int((workout / 3.0) * 10)))
            
            # Stress Level: Based on work hours and phone time (inverse relationship)
            stress_factor = (work / 10.0) + (phone / 5.0) - (relax / 2.0)
            stress_level = min(10, max(1, int(stress_factor * 2)))
            
            # Heart Rate: Estimate based on activity and stress (40-100 bpm range)
            # Lower activity and higher stress = higher heart rate
            base_hr = 60
            hr_adjustment = (10 - activity_level) * 2 + stress_level * 2
            heart_rate = int(base_hr + hr_adjustment - 20)
            heart_rate = min(100, max(40, heart_rate))
            
            # Blood Pressure: Estimate based on caffeine, stress, and activity
            # Base: 110/70, adjusted by factors
            bp_systolic = int(110 + (caffeine / 300 * 20) + (stress_level * 2) - (activity_level * 1.5))
            bp_diastolic = int(70 + (caffeine / 300 * 10) + (stress_level * 1) - (activity_level * 0.5))
            bp_systolic = min(140, max(90, bp_systolic))
            bp_diastolic = min(90, max(60, bp_diastolic))
            
            # Calculate health score
            health_score = calculate_health_score(
                age, predicted_sleep, activity_level, stress_level, 
                heart_rate, bp_systolic, bp_diastolic
            )
            
            # Generate recommendations based on actual inputs
            recommendations = generate_recommendations(
                age, predicted_sleep, workout, phone, work, caffeine, relax
            )
            
            # Store in session for dashboard
            session['health_metrics'] = {
                'age': age,
                'sleep_duration': round(predicted_sleep, 1),
                'activity_level': activity_level,
                'stress_level': stress_level,
                'heart_rate': heart_rate,
                'blood_pressure': f"{bp_systolic}/{bp_diastolic}",
                'health_score': health_score,
                'recommendations': recommendations,
                'timestamp': datetime.now().strftime("%m/%d/%Y")
            }
            
            prediction = health_score
            
        except Exception as e:
            prediction = f"Invalid input: {str(e)}"
    return render_template("index.html", prediction=prediction)


@app.route("/predict")
def predict():
    # You can also use: return render_template("index.html") or your input page
    return redirect(url_for("index"))

@app.route("/dashboard")
def dashboard():
    try:
        # Get health metrics from session
        health_metrics = session.get('health_metrics', None)
        
        if not health_metrics:
            return render_template(
                "dashboard.html",
                error="No health data available. Please complete the health assessment first.",
                health_metrics=None
            )
        
        # Pass health metrics to dashboard
        return render_template(
            "dashboard.html",
            health_metrics=health_metrics
        )
    
    except Exception as e:
        return render_template(
            "dashboard.html",
            error=f"Error loading dashboard: {str(e)}",
            health_metrics=None
        )

if __name__ == "__main__":
    app.run(debug=True)
