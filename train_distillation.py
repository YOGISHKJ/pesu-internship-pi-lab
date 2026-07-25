"""
train_distillation.py
----------------------
Performs Knowledge Distillation: trains the small StudentModel to mimic
the soft probability outputs of the already-trained TeacherModel, in
addition to learning from the true (hard) labels.

Distillation loss (Hinton et al., 2015):

    L = alpha * T^2 * KL( softmax(student_logits/T) || softmax(teacher_logits/T) )
        + (1 - alpha) * CrossEntropy(student_logits, true_labels)

Run this AFTER train_teacher.py has produced model/teacher.pth.

Usage:
    python train_distillation.py
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import config
from dataset import get_dataloaders
from models import TeacherModel, StudentModel, count_parameters


def distillation_loss(student_logits, teacher_logits, true_labels,
                       temperature=config.DISTILL_TEMPERATURE,
                       alpha=config.DISTILL_ALPHA):
    """Combined soft-target (KD) + hard-label loss."""
    # Soft loss: KL divergence between softened student & teacher distributions.
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)

    # Hard loss: standard cross-entropy against ground-truth labels.
    hard_loss = F.cross_entropy(student_logits, true_labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    total_loss = 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = F.cross_entropy(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_names = get_dataloaders()

    # ---- Load trained teacher (frozen, eval mode) ----
    teacher_checkpoint = torch.load(config.TEACHER_WEIGHTS, map_location=device)
    teacher = TeacherModel(num_classes=len(class_names), pretrained=False).to(device)
    teacher.load_state_dict(teacher_checkpoint["model_state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Loaded teacher from {config.TEACHER_WEIGHTS}")

    # ---- Build student ----
    student = StudentModel(num_classes=len(class_names)).to(device)
    teacher_param_count = sum(p.numel() for p in teacher.parameters())
    print(f"Teacher params: {teacher_param_count:,} | "
          f"Student params: {count_parameters(student):,} "
          f"({count_parameters(student) / teacher_param_count * 100:.1f}% of teacher size)")
    optimizer = optim.AdamW(student.parameters(), lr=config.DISTILL_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.DISTILL_EPOCHS)

    best_val_acc = 0.0
    for epoch in range(1, config.DISTILL_EPOCHS + 1):
        student.train()
        start = time.time()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            with torch.no_grad():
                teacher_logits = teacher(imgs)

            optimizer.zero_grad()
            student_logits = student(imgs)
            loss = distillation_loss(student_logits, teacher_logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = student_logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(student, val_loader, device)
        elapsed = time.time() - start

        print(f"Epoch {epoch:02d}/{config.DISTILL_EPOCHS} "
              f"| distill_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"| {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": student.state_dict(),
                "class_names": class_names,
            }, config.STUDENT_WEIGHTS)
            print(f"  -> Saved new best student (val_acc={val_acc:.4f}) to {config.STUDENT_WEIGHTS}")

    # Final test evaluation using best saved checkpoint
    checkpoint = torch.load(config.STUDENT_WEIGHTS, map_location=device)
    student.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc = evaluate(student, test_loader, device)
    print(f"\nFinal STUDENT (distilled) test accuracy: {test_acc:.4f} (loss={test_loss:.4f})")

    # For comparison, report teacher's test accuracy too
    _, teacher_test_acc = evaluate(teacher, test_loader, device)
    print(f"Teacher test accuracy (reference):           {teacher_test_acc:.4f}")


if __name__ == "__main__":
    main()
