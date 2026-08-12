import gradio as gr
from model import BaselineClassifier, BertClassifier

baseline = BaselineClassifier()
bert = BertClassifier()


def classify(text):
    baseline_label, baseline_conf = baseline.predict(text)
    bert_label, bert_conf = bert.predict(text)
    return (
        f"{baseline_label} ({baseline_conf:.1%})",
        f"{bert_label} ({bert_conf:.1%})",
    )


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(label="Текст комментария", lines=3, placeholder="Введите текст..."),
    outputs=[
        gr.Textbox(label="Baseline (TF-IDF + LogReg)"),
        gr.Textbox(label="BERT (DistilBERT fine-tuned)"),
    ],
    title="tox-guard — классификатор токсичных комментариев",
    description="Сравнение классического TF-IDF+LogReg baseline с дообученным DistilBERT.",
)

if __name__ == "__main__":
    demo.launch()