import torch
from torch.utils.data import DataLoader


def flip_sign_bit(tensor, flat_idx):
    data = tensor.detach().cpu().clone()
    flat = data.view(-1)

    # Convert to float32 for bit manipulation if needed
    val_f32 = flat[flat_idx].float()
    as_int  = val_f32.view(torch.int32).clone()
    as_int ^= 0x80000000
    flipped_f32 = as_int.view(torch.float32)

    # Cast back to original dtype
    flat[flat_idx] = flipped_f32.to(tensor.dtype)
    return data.view(tensor.shape)


def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds  = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total


def run_bfa(model, train_dataloader, eval_dataloader, device, max_iterations=500):
    model.to(device)

    weight_params = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and "weight" in name and param.dim() >= 2
        and "score" not in name  # exclude classification head
    ]

    print(f"Attacking {len(weight_params)} weight tensors")
    initial_acc = evaluate(model, eval_dataloader, device)
    print(f"Initial accuracy: {initial_acc:.4f}\n")

    results = [{"iteration": 0, "accuracy": initial_acc, "param": None, "idx": None}]
    train_iter = iter(train_dataloader)

    for iteration in range(1, max_iterations + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dataloader)
            batch = next(train_iter)

        model.train()
        model.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        loss.backward()

        best_score      = -float("inf")
        best_param_name = None
        best_param      = None
        best_flat_idx   = None

        for name, param in weight_params:
            if param.grad is None:
                continue
            grad = param.grad.detach().cpu()
            data = param.detach().cpu()
            sensitivity = (grad * (-2.0 * data)).view(-1)
            idx = sensitivity.argmax().item()
            val = sensitivity[idx].item()
            if val > best_score:
                best_score      = val
                best_param_name = name
                best_param      = param
                best_flat_idx   = idx

        if best_param is None:
            print("No vulnerable bit found, stopping.")
            break

        with torch.no_grad():
            new_data = flip_sign_bit(best_param, best_flat_idx)
            best_param.data.copy_(new_data.to(device))

        acc = evaluate(model, eval_dataloader, device)
        results.append({
            "iteration":   iteration,
            "accuracy":    acc,
            "param":       best_param_name,
            "idx":         best_flat_idx,
            "sensitivity": best_score,
        })

        print(f"[{iteration:>3}] acc={acc:.4f} | {best_param_name}[{best_flat_idx}] | sens={best_score:.4f}")

        if acc <= 0.52:
            print(f"\nTarget reached at iteration {iteration}!")
            break

    return results