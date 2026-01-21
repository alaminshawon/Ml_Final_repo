import gradio as gr
import pandas as pd
import pickle

with open("social_ads_best_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_click(gender, age, salary):
    input_df = pd.DataFrame([{
        "Gender": 0 if gender == "Male" else 1,
        "Age": int(age),
        "EstimatedSalary": int(salary)
    }])

    pred = model.predict(input_df)[0]

    return "YES (Purchased)" if pred == 1 else "NO (Not Purchased)"

app = gr.Interface(
    fn=predict_click,
    inputs=[
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Number(label="Age", value=30),
        gr.Number(label="Estimated Salary", value=50000)
    ],
    outputs="text",
    title="Social Network Ads Click Prediction"
)

app.launch(share=True)
