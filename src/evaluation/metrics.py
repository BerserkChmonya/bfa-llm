"""Evaluation helpers shared by all attacks."""
import torch


@torch.no_grad()
def evaluate(model, dataloader, device) -> float:
    """Classification accuracy of `model` on `dataloader`."""
    was_training = model.training
    model.eval()
    correct, total = 0, 0
    for batch in dataloader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        labels = batch["labels"].to(device)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)
    if was_training:
        model.train()
    return correct / total
