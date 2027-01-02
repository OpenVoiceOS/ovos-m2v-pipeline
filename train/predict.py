#!/usr/bin/env python3
"""Print the most probable intent labels of sentences, to check a trained model.

    python train/predict.py <model> "do you know the time"
"""
import argparse
from time import monotonic

from model2vec.inference import StaticModelPipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="folder that train.py wrote, or a Hugging Face model name")
    ap.add_argument("sentence", nargs="+")
    ap.add_argument("--top", type=int, default=5, help="labels to print for each sentence")
    args = ap.parse_args()

    start = monotonic()
    model = StaticModelPipeline.from_pretrained(args.model)
    print(f"took {monotonic() - start} seconds to load model")

    start = monotonic()
    probs = model.predict_proba(args.sentence)  # shape: (n_samples, n_classes)
    print(f"took {monotonic() - start} seconds to predict")

    for sentence, row in zip(args.sentence, probs):
        print(f"\nInput: {sentence}")
        ranked = sorted(zip(model.classes_, row), key=lambda x: x[1], reverse=True)
        for label, prob in ranked[:args.top]:
            print(f"  {label}: {prob:.4f}")


if __name__ == "__main__":
    main()
