# run_module4_demo.py  (works with the placeholder helper_lib)
from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_model
from helper_lib.evaluator import evaluate_model

def main():
    dl = get_data_loader()             # dummy loader
    model = get_model("CNN")           # dummy model
    model = train_model(model, dl)     # dummy "training"
    metrics = evaluate_model(model, dl)
    print(metrics)                     # {'loss': 0.0, 'acc': 0.0}

if __name__ == "__main__":
    main()
