import re
from pathlib import Path

import gradio as gr
import pandas as pd

from src.scorer import CRITERIA, MODEL, score_essay

ROOT = Path(__file__).resolve().parents[1]
DATA = pd.read_csv(ROOT / "data" / "train.csv")
HUMAN = {row["full_text"].strip(): row for _, row in DATA.iterrows()}

TEST_IDS = sorted((ROOT / "splits" / "test_ids.txt").read_text().split())
SUBSET = set((ROOT / "splits" / "test_subset_ids.txt").read_text().split())
UNSEEN = DATA.set_index("text_id").loc[[i for i in TEST_IDS if i not in SUBSET], "full_text"]


def example_essays() -> list[str]:
    essay = UNSEEN.iloc[0].strip()
    no_punctuation = re.sub(r"[^\w\s]", "", essay).lower()
    return [essay, no_punctuation]


def random_essay() -> str:
    return UNSEEN.sample(1).iloc[0].strip()


def score(essay: str, condition: str) -> pd.DataFrame:
    scores = score_essay(essay, condition)
    table = pd.DataFrame(
        [{"criterion": c, **scores[c]} for c in CRITERIA]
    )[["criterion", "score", "confidence", "quote"]]

    human = HUMAN.get(essay.strip())
    if human is not None:
        table.insert(2, "human", [human[c] for c in CRITERIA])
    return table


with gr.Blocks(title="Criterion-level essay scoring") as demo:
    gr.Markdown(f"# Criterion-level essay scoring\nModel: `{MODEL}` (local, via Ollama)")
    essay = gr.Textbox(label="Essay", lines=12)
    condition = gr.Radio(["full", "names", "shuffled"], value="full", label="Prompt condition")
    with gr.Row():
        random_button = gr.Button("Random test essay")
        button = gr.Button("Score", variant="primary")
    output = gr.Dataframe(label="Scores (1.0-5.0)", wrap=True)

    gr.Examples(
        examples=[[e, "full"] for e in example_essays()],
        inputs=[essay, condition],
        example_labels=["Unseen test essay", "Same essay, no punctuation"],
    )
    random_button.click(random_essay, outputs=essay)
    button.click(score, inputs=[essay, condition], outputs=output)


if __name__ == "__main__":
    demo.launch()
