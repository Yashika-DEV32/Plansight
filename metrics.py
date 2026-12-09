import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

def compute_box_metrics(pred_boxes, gt_boxes, iou_threshold=0.5):
    """
    Compute Precision, Recall, F1, and mean IoU for bounding boxes.
    Enhanced with better empty case handling and device compatibility.
    """
    # Handle empty cases more robustly
    if pred_boxes is None or gt_boxes is None:
        return 0.0, 0.0, 0.0, 0.0
        
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 1.0, 1.0, 1.0, 1.0
    if len(pred_boxes) == 0:
        return 0.0, 0.0, 0.0, 0.0
    if len(gt_boxes) == 0:
        return 0.0, 0.0, 0.0, 0.0

    try:
        # Ensure boxes are on same device
        if pred_boxes.device != gt_boxes.device:
            gt_boxes = gt_boxes.to(pred_boxes.device)
            
        ious = box_iou(pred_boxes, gt_boxes)
        max_ious, assignments = ious.max(dim=1)  # Assign each prediction to the best GT box

        TP = (max_ious > iou_threshold).sum().float()
        FP = len(pred_boxes) - TP
        FN = len(gt_boxes) - TP

        precision = TP / (TP + FP + 1e-6)
        recall = TP / (TP + FN + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
        mean_iou = max_ious[max_ious > iou_threshold].mean() if TP > 0 else torch.tensor(0.0)

        return precision.item(), recall.item(), f1.item(), mean_iou.item()
    except Exception as e:
        print(f"Box metrics calculation error: {e}")
        return 0.0, 0.0, 0.0, 0.0

def merge_instance_masks(instance_masks, image_shape):
    """Combine multiple instance masks into one binary mask."""
    if isinstance(instance_masks, (list, tuple)) and len(instance_masks) == 0:
        return torch.zeros(image_shape, dtype=torch.float32)
    
    merged = torch.zeros(image_shape, dtype=torch.float32)
    if isinstance(instance_masks, (list, tuple)):
        for mask in instance_masks:
            if mask.numel() > 0:  # Only process non-empty masks
                mask = (mask > 0.5).float()
                merged = torch.maximum(merged, mask)
    elif instance_masks.numel() > 0:
        merged = (instance_masks > 0.5).float()
    return merged

def dice_coefficient(pred_masks, gt_masks, iou_threshold=0.5):
    """
    Compute Dice coefficient with enhanced error handling and shape validation.
    """
    try:
        # Handle empty cases
        if pred_masks is None or gt_masks is None:
            return torch.tensor(0.0)
        if pred_masks.numel() == 0 and gt_masks.numel() == 0:
            return torch.tensor(1.0)
        if pred_masks.numel() == 0 or gt_masks.numel() == 0:
            return torch.tensor(0.0)
        
        # Ensure same device
        pred_masks = pred_masks.to(gt_masks.device)
        
        # Handle single mask case
        if pred_masks.ndim == 2:
            pred_masks = pred_masks.unsqueeze(0)
        if gt_masks.ndim == 2:
            gt_masks = gt_masks.unsqueeze(0)
            
        # Binarize masks
        pred_masks = (pred_masks > 0.5).float()
        gt_masks = (gt_masks > 0.5).float() 
        
        # Resize if shape mismatch (use nearest to preserve binary nature)
        if pred_masks.shape[1:] != gt_masks.shape[1:]:
            # Resize to the larger of the two shapes
            target_shape = (max(pred_masks.shape[1], gt_masks.shape[1]), 
                          max(pred_masks.shape[2], gt_masks.shape[2]))
            
            pred_masks = F.interpolate(pred_masks.unsqueeze(1), size=target_shape, mode='nearest').squeeze(1)
            gt_masks = F.interpolate(gt_masks.unsqueeze(1), size=target_shape, mode='nearest').squeeze(1)
        
        # Compute intersection and union
        intersection = (pred_masks * gt_masks).sum(dim=(1, 2))
        union = pred_masks.sum(dim=(1, 2)) + gt_masks.sum(dim=(1, 2))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        
        return dice.mean().item() if dice.numel() > 0 else 0.0
        
    except Exception as e:
        print(f"Dice calculation error: {e}")
        return 0.0
    
def pixel_accuracy(pred_mask, gt_mask):
    """
    Compute pixel-level accuracy with enhanced error handling.
    """
    try:
        if pred_mask is None or gt_mask is None:
            return 0.0
        if pred_mask.numel() == 0 and gt_mask.numel() == 0:
            return 1.0
        if pred_mask.numel() == 0 or gt_mask.numel() == 0:
            return 0.0
            
        pred_mask = (pred_mask > 0.5).float()
        gt_mask = (gt_mask > 0.5).float()

        # Ensure same device
        pred_mask = pred_mask.to(gt_mask.device)

        # Resize if shape mismatch
        if pred_mask.shape != gt_mask.shape:
            # Resize to the larger shape
            if len(pred_mask.shape) == 2 and len(gt_mask.shape) == 2:
                target_shape = (max(pred_mask.shape[0], gt_mask.shape[0]), 
                              max(pred_mask.shape[1], gt_mask.shape[1]))
                pred_mask = F.interpolate(pred_mask.unsqueeze(0).unsqueeze(0), 
                                        size=target_shape, mode='nearest').squeeze()
                gt_mask = F.interpolate(gt_mask.unsqueeze(0).unsqueeze(0), 
                                      size=target_shape, mode='nearest').squeeze()

        total = gt_mask.numel()
        correct = (pred_mask == gt_mask).float().sum()
        return (correct / total).item()
        
    except Exception as e:
        print(f"Pixel accuracy calculation error: {e}")
        return 0.0

def evaluate(pred_boxes, gt_boxes, pred_masks, gt_masks, iou_threshold=0.5):
    """
    Compute all metrics at once for a single image.
    Enhanced with better error handling.
    """
    try:
        # Handle empty inputs
        if (pred_boxes is None or len(pred_boxes) == 0) and (gt_boxes is None or len(gt_boxes) == 0):
            # Both empty - perfect score
            return {"Precision": 1.0, "Recall": 1.0, "F1": 1.0, "IoU": 1.0, "Dice": 1.0, "Pixel Acc": 1.0}
        
        # Get target shape for mask merging
        if gt_masks is not None and len(gt_masks) > 0:
            target_shape = gt_masks[0].shape
        elif pred_masks is not None and len(pred_masks) > 0:
            target_shape = pred_masks[0].shape
        else:
            target_shape = (1, 1)  # Fallback
            
        # Merge masks for pixel accuracy
        merged_pred_mask = merge_instance_masks(pred_masks, target_shape) if pred_masks is not None else torch.zeros(target_shape)
        merged_gt_mask = merge_instance_masks(gt_masks, target_shape) if gt_masks is not None else torch.zeros(target_shape)
        
        # Compute metrics
        precision, recall, f1, mean_iou = compute_box_metrics(
            pred_boxes if pred_boxes is not None else torch.tensor([]),
            gt_boxes if gt_boxes is not None else torch.tensor([]), 
            iou_threshold
        )
        
        dice = dice_coefficient(
            torch.stack(pred_masks) if pred_masks is not None and len(pred_masks) > 0 else torch.tensor([]),
            torch.stack(gt_masks) if gt_masks is not None and len(gt_masks) > 0 else torch.tensor([]), 
            iou_threshold
        )
        
        pixel_acc = pixel_accuracy(merged_pred_mask, merged_gt_mask)
        
        return {
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1),
            "IoU": float(mean_iou),
            "Dice": float(dice),
            "Pixel Acc": float(pixel_acc)
        }
        
    except Exception as e:
        print(f"Evaluation error: {e}")
        return {"Precision": 0.0, "Recall": 0.0, "F1": 0.0, "IoU": 0.0, "Dice": 0.0, "Pixel Acc": 0.0}