"""
train_teacher.py
-----------------
Fine-tunes the TeacherModel (ResNet50) on the pumpkin leaf disease
dataset. Run this FIRST, before distillation.

Usage:
    python train_teacher.py
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim

import config
from dataset import get_dataloaders
from models import TeacherModel, count_parameters


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_names = get_dataloaders()

    model = TeacherModel(num_classes=len(class_names), pretrained=True).to(device)

    

    print(f"Teacher parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.TEACHER_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.TEACHER_EPOCHS)

    best_val_acc = 0.0
    for epoch in range(1, config.TEACHER_EPOCHS + 1):
        model.train()
        start = time.time()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        elapsed = time.time() - start

        print(f"Epoch {epoch:02d}/{config.TEACHER_EPOCHS} "
              f"| train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"| {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
            }, config.TEACHER_WEIGHTS)
            print(f"  -> Saved new best teacher (val_acc={val_acc:.4f}) to {config.TEACHER_WEIGHTS}")

    # Final test evaluation using best saved checkpoint
    checkpoint = torch.load(config.TEACHER_WEIGHTS, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc = evaluate(model, test_loader, device, criterion)
    print(f"\nFinal TEACHER test accuracy: {test_acc:.4f} (loss={test_loss:.4f})")


if __name__ == "__main__":
    main()
