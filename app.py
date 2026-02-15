import gradio as gr
import pandas as pd
import pickle as pkl
import numpy as np

with open("best_model.pkl", "rb") as f:
    model = pkl.load(f)

# Feature order (VERY IMPORTANT — must match training dataset)
feature_names = [
    "battery_power","blue","clock_speed","dual_sim","fc","four_g",
    "int_memory","m_dep","mobile_wt","n_cores","pc","px_height",
    "px_width","ram","sc_h","sc_w","talk_time","three_g","touch_screen","wifi"
]

# Prediction function
def predict_price(
    battery_power, blue, clock_speed, dual_sim, fc, four_g,
    int_memory, m_dep, mobile_wt, n_cores, pc, px_height,
    px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi
):
    
    data = pd.DataFrame([[ 
        battery_power, blue, clock_speed, dual_sim, fc, four_g,
        int_memory, m_dep, mobile_wt, n_cores, pc, px_height,
        px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi
    ]], columns=feature_names)

    prediction = model.predict(data)[0]

    # friendly label
    labels = {
        0: "Low Cost",
        1: "Medium Cost",
        2: "High Cost",
        3: "Very High Cost"
    }

    return f"Predicted Category: {labels[prediction]}"

# Gradio UI
interface = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Number(label="Battery Power (mAh)"),
        gr.Radio([0,1], label="Bluetooth (0=No,1=Yes)"),
        gr.Number(label="Clock Speed"),
        gr.Radio([0,1], label="Dual SIM"),
        gr.Number(label="Front Camera MP"),
        gr.Radio([0,1], label="4G Support"),
        gr.Number(label="Internal Memory (GB)"),
        gr.Number(label="Mobile Depth"),
        gr.Number(label="Mobile Weight"),
        gr.Number(label="Number of CPU Cores"),
        gr.Number(label="Primary Camera MP"),
        gr.Number(label="Pixel Height"),
        gr.Number(label="Pixel Width"),
        gr.Number(label="RAM"),
        gr.Number(label="Screen Height"),
        gr.Number(label="Screen Width"),
        gr.Number(label="Talk Time"),
        gr.Radio([0,1], label="3G Support"),
        gr.Radio([0,1], label="Touch Screen"),
        gr.Radio([0,1], label="WiFi")
    ],
    outputs="text",
    title="Mobile Price Range Predictor",
    description="Enter mobile phone specifications to predict its price category."
)

interface.launch()
