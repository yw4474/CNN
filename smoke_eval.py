from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.evaluator import evaluate_model
import torch.nn as nn

test_loader = get_data_loader(dataset="mnist", train=False, batch_size=256)
model = get_model("CNN", dataset="mnist")  # untrained; just to test eval path
crit  = nn.CrossEntropyLoss()

metrics = evaluate_model(model, test_loader, crit, device="cpu")
print(metrics)
