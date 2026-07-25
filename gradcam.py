import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def _find_target_conv_layer(model: nn.Module):
    # Find the last convolutional layer in the model by scanning modules in reverse
    for m in reversed(list(model.modules())):
        if isinstance(m, nn.Conv2d):
            return m
    return None


def generate_gradcam(model: nn.Module, input_tensor: torch.Tensor, target_class: int = None, device=None):
    """Generate Grad-CAM heatmap (0..1) for a single input tensor.

    Args:
        model: nn.Module in eval mode
        input_tensor: single-batch tensor (1,C,H,W) on the same device as model
        target_class: index of the class for which to compute Grad-CAM. If None,
                      uses the model's predicted class.
        device: torch.device or None

    Returns:
        heatmap: numpy array HxW normalized 0..1
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # locate last conv layer
    target_layer = _find_target_conv_layer(model)
    if target_layer is None:
        raise RuntimeError("Could not find a Conv2d layer in the model for Grad-CAM.")

    activations = {}
    gradients = {}

    def forward_hook(module, inp, out):
        activations['value'] = out.detach()

    def backward_hook(module, grad_in, grad_out):
        # grad_out is a tuple; take first
        gradients['value'] = grad_out[0].detach()

    # Register hooks
    fh = target_layer.register_forward_hook(forward_hook)
    # Use register_full_backward_hook for newer PyTorch if available
    try:
        bh = target_layer.register_full_backward_hook(lambda m, gi, go: backward_hook(m, gi, go))
    except Exception:
        bh = target_layer.register_backward_hook(backward_hook)

    # Ensure input is on device
    inp = input_tensor.to(device)
    inp.requires_grad = True

    # Forward
    outputs = model(inp)
    if target_class is None:
        target_class = int(outputs.argmax(dim=1).item())

    # Backward on the score for target_class
    model.zero_grad()
    score = outputs[0, target_class]
    score.backward(retain_graph=False)

    # Retrieve
    fmap = activations.get('value')  # shape (1, C, Hf, Wf)
    grads = gradients.get('value')   # shape (1, C, Hf, Wf)

    # Remove hooks
    try:
        fh.remove()
    except Exception:
        pass
    try:
        bh.remove()
    except Exception:
        pass

    if fmap is None or grads is None:
        raise RuntimeError("Failed to capture activations or gradients for Grad-CAM.")

    # Global-average-pool gradients over spatial dims -> weights
    weights = grads.mean(dim=(2, 3), keepdim=True)  # shape (1, C, 1, 1)
    # Weighted combination
    cam = (weights * fmap).sum(dim=1, keepdim=True)  # shape (1,1,Hf,Wf)
    cam = torch.relu(cam)
    cam = cam.squeeze().cpu().numpy()  # Hf x Wf

    # Normalize
    cam -= cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    else:
        cam = np.zeros_like(cam)

    # Upsample to input size
    _, _, H, W = inp.shape
    cam_resized = cv2.resize(cam, (W, H))

    return cam_resized


def overlay_heatmap(pil_image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4):
    """Overlay heatmap (HxW, 0..1) onto a PIL image and return a PIL image.

    Uses a red-yellow color map via OpenCV's COLORMAP_JET for visibility.
    """
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')

    img = np.array(pil_image)  # H x W x 3 (RGB)
    h, w = heatmap.shape
    if (img.shape[0], img.shape[1]) != (h, w):
        # resize heatmap to image size
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR

    # Convert original to BGR for blending
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(heatmap_color, alpha, img_bgr, 1 - alpha, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(overlay_rgb)
