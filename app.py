import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL = "Maheentouqeer1/translation-model"

# Load tokenizer + model for inference
tokenizer = AutoTokenizer.from_pretrained(MODEL)
# Use trust_remote_code=True if the model saved its architecture in a custom way.
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, trust_remote_code=True)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def translate(text, max_length=128, num_beams=4):
    if not text or text.strip() == "":
        return "Please enter English text."
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k,v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=max_length, num_beams=num_beams)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

css = """
#title {font-size:28px; font-weight:700; color: #0b57d0; margin-bottom: 8px;}
"""

with gr.Blocks(css=css, title="English → Urdu Translator") as demo:
    gr.Markdown("<div id='title'>🌍 English → Urdu Translator</div>")
    with gr.Row():
        inp = gr.Textbox(lines=5, placeholder="Type English text here...", label="English")
    with gr.Row():
        out = gr.Textbox(label="Urdu Translation")
    with gr.Row():
        btn = gr.Button("Translate")
    btn.click(translate, inputs=inp, outputs=out)

if __name__ == "__main__":
    demo.launch()
