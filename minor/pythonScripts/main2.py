import numpy as np
import pandas as pd
import pickle
import requests
import joblib


# Load RandomForest model for crop recommendation
model_path = r"C:\Users\DELL\Desktop\minor\Crop_RecommendationAndYield\test_models\RandomForest.pkl"
with open(model_path, 'rb') as model_file:
    RF = pickle.load(model_file)


def weather_fetch(city_name):
    """
    Fetches weather data (temperature in °C and humidity) for a given city
    from OpenWeatherMap.
    """
    try:
        api_key = "f0f4a9c0d15f97e35404b8ad91615c53"
        base_url = "https://api.openweathermap.org/data/2.5/weather"
        complete_url = f"{base_url}?q={city_name}&appid={api_key}"
        
        response = requests.get(complete_url)
        data = response.json()
        
        print(f"URL: {complete_url}")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {data}")

        if response.status_code == 200 and "main" in data:
            main_data = data["main"]
            temperature = round(main_data["temp"] - 273.15, 2)  # Kelvin to Celsius
            humidity = main_data["humidity"]
            return temperature, humidity
        else:
            print(f"Weather data not available: {data.get('message', 'Unknown error')}")
            return 25.0, 65.0  # Default fallback values

    except Exception as e:
        print(f"Error fetching weather data: {str(e)}")
        return 25.0, 65.0  # Default fallback values


def recommend_crop(N, P, K, temperature, humidity, ph, rainfall):
    """
    Predicts the best crop to grow based on input features.
    """
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
    try:
        prediction = RF.predict(input_data)
        print(f"Recommended crop: {prediction[0]}")
        return prediction[0]
    except Exception as e:
        print(f"Error in crop recommendation: {str(e)}")
        return "Unknown"


def yield_predict(crop, temperature, rainfall, humidity, ph):
    """
    Predicts expected crop yield based on environmental factors.
    """
    try:
        pipeline = joblib.load(r"C:\Users\DELL\Desktop\minor\Crop_RecommendationAndYield\test_models\crop_yield_model.pkl")
        user_data = pd.DataFrame({
            'Crop': [crop],
            'Temperature': [temperature],
            'Rainfall': [rainfall * 10],  # Assuming rainfall scaling needed
            'Humidity': [humidity],
            'Soil pH': [ph]
        })
        predicted_yield = pipeline.predict(user_data)
        return round(predicted_yield[0], 2)
    except Exception as e:
        print(f"Error in yield prediction: {str(e)}")
        return 0.0


# Example Test
if __name__ == "__main__":
    city = "Kokrajhar"
    temp, hum = weather_fetch(city)
    crop = recommend_crop(90, 40, 40, temp, hum, 6.5, 150)
    yield_result = yield_predict(crop, temp, 150, hum, 6.5)
    print(f"Predicted yield for {crop}: {yield_result} tons/hectare")
