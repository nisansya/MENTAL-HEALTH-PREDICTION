import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
from fastapi.responses import FileResponse

model= joblib.load('model/mental_health_model.pkl')

app= FastAPI()
top_countries= ['Other', 'USA', 'India', 'UK', 'Canada', 'Australia', 'Germany', 'France', 'Mexico', 'Turkey']
    
@app.get('/')
def get_home():
    return FileResponse('template/index.html')

@app.post('/predict')
async def predict(request: Request):
    d = await request.json()
    print("FRONTEND SE AAYA:", d)

    clean = {}
    clean["Age"] = int(float(d.get("Age", 0)))
    clean["Gender"] = str(d.get("Gender", "Female"))
    clean["Country"] = str(d.get("Country", "India"))
    clean["Academic_Level"] = str(d.get("Academic_Level", "Undergraduate"))
    clean["Most_Used_Platform"] = str(d.get("Most_Used_Platform", "Instagram"))
    clean["Purpose_Of_Use"] = str(d.get("Purpose_Of_Use", "Entertainment"))
    clean["Avg_Daily_Usage_Hours"] = float(d.get("Avg_Daily_Usage_Hours", 0))
    clean["Daily_Unlocks"] = int(float(d.get("Daily_Unlocks", 0)))
    clean["Study_Hours"] = float(d.get("Study_Hours", 0))
    clean["Physical_Activity_Hours"] = float(d.get("Physical_Activity_Hours", 0))
    clean["Sleep_Hours_Per_Night"] = float(d.get("Sleep_Hours_Per_Night", 0))
    clean["Stress_Level"] = str(d.get("Stress_Level", 'Medium'))

    if clean["Country"] not in top_countries:
        clean["Grouped_country"] = "Other"
    else:
        clean["Grouped_country"] = clean["Country"]

    df = pd.DataFrame([clean])
    if hasattr(model, 'feature_names_in_'):
        df = df[model.feature_names_in_]

    score = float(model.predict(df)[0])
    print("SCORE:", score)
    score = max(0, min(10, score))
    if score >= 6.0:
        return {"score": score, "risk": "✅ Low Risk", "tips": "Sleep & study both are balanced ."}
    elif score >= 4.0:
        return {"score": score, "risk": "⚠️ Moderate Risk", "tips": "Reduce the usage of social media and increase physical activity."}
    else:
        return {"score": score, "risk": "🔴 High Risk", "tips": "Talk to somebody."}

