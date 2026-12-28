"""Small demo for the video: python app.py"""
import os

import gradio as gr
import joblib

from predict import predict
from zse.reader import make_reader

reader = make_reader(os.getenv("ZSE_READER", "patram"), load_4bit=bool(os.getenv("ZSE_4BIT")))
path = os.getenv("ZSE_CALIBRATOR", "runs/report/calibrator.joblib")
calibrator = joblib.load(path) if os.path.exists(path) else None
ICON = {"accept": "✅ accept", "review": "🟡 review", "abstain": "⛔ abstain"}


def run(image):
    if image is None:
        return []
    return [[r["field"], r["answer"] or "-", ICON[r["status"]], r["reason"]]
            for r in predict(reader, image, calibrator)]


gr.Interface(run, gr.Image(type="pil"), gr.Dataframe(headers=["field", "answer", "status", "why"]),
             title="Zero Silent Errors", description=f"Reader: {reader.name}").launch(share=bool(os.getenv("ZSE_SHARE")))
