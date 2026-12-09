import torch #Core PyTorch library; brings tensors, autograd, and deep learning tools
from torch.utils.data import Dataset #Gives tools to handle datasets and create custom ones
from torchvision.models.detection import maskrcnn_resnet50_fpn #Imports a ready-made Mask R-CNN model with a ResNet-50 backbone and FPN for feature extraction
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor #Lets you customize the classifier head of Faster R-CNN-based models (used under the hood of Mask R-CNN)
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor #Allows you to tweak the mask prediction head for custom class numbers
import os #basic os import
import json #for json handling
import cv2 #handles image reading, drawing boxes/masks, and preprocessing
import numpy as np #to handle numerical operations
from PIL import Image #to handle image operations
import argparse #to handle command line operations
from torch.utils.data import DataLoader #Creates iterable batches from your dataset for training or inference
import matplotlib.pyplot as plt #For plotting images, masks, losses, metrics—helps you “see” what the model is doing
from metrics import compute_box_metrics, dice_coefficient, pixel_accuracy #for calculating precision, recall, F1, IoU, Dice, Pixel Accuracy
import torchvision.transforms.functional as F #for functional image transformations
import random #for random operations like flipping images
from torch import amp as torch_amp #for mixed precision training
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
class ToTensor:
    def __call__(self, image, target):
        if not isinstance(image, torch.Tensor):
            image = F.to_tensor(image)
        return image, target
class ResizeTransform:
    def __init__(self, size=(1024, 1024)):
        self.size = size
    def __call__(self, image, target):
        image = F.resize(image, self.size)
        if "masks" in target:
            target["masks"] = F.resize(target["masks"].unsqueeze(0).float(), self.size, interpolation=F.InterpolationMode.NEAREST).squeeze(0).byte()
        return image, target
class Normalize:
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std
        
    def __call__(self, image, target):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, target
class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob
        
    def __call__(self, image, target):
        if isinstance(image, Image.Image):
            image = F.to_tensor(image)
        if random.random() < self.prob:
            image = F.hflip(image)
            target['masks'] = target['masks'].flip(-1)
            w = image.shape[-1]
            boxes = target['boxes']
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target['boxes'] = boxes
        return image, target

class RandomVerticalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, target):
        if random.random() < self.prob:
            image = F.vflip(image)
            target['masks'] = target['masks'].flip(-2)
            h = image.shape[-2]
            boxes = target['boxes']
            boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
            target['boxes'] = boxes
        return image, target

class RandomRotation:
    def __init__(self, angles=(0, 90, 180, 270)):
        self.angles = angles
    def __call__(self, image, target):
        angle = random.choice(self.angles)
        image = F.rotate(image, angle)
        if "masks" in target:
            target["masks"] = F.rotate(target["masks"], angle)
        return image, target
    
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
        
    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

def get_train_transforms():
    return Compose([
        ResizeTransform((1024, 1024)),
        RandomHorizontalFlip(0.5),
        RandomVerticalFlip(0.3),
        RandomRotation((0, 90, 180, 270)),
        ToTensor(),
        Normalize(),
    ])
    
def get_val_transforms():
    return Compose([
        ResizeTransform((1024, 1024)),
        ToTensor(),
        Normalize(),
    ])
class FloorplanDataset(Dataset):
    '''We're building a custom dataset class for PyTorch that reads the floorplan data stored in COCO JSON format and prepares it
    for use with models like Mask R-CNN. The data includes images and annotations (like where the rooms are in the image).'''
    def __init__(self, coco_json_path, images_dir, transforms=None): # Loads the COCO-format JSON and maps each image to its annotations.
        self.images_dir = images_dir
        self.transforms = transforms

        with open(coco_json_path, 'r') as f:
            self.coco_data = json.load(f)

        self.images = self.coco_data['images']
        self.annotations = self.coco_data['annotations']

        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

    def __getitem__(self, idx):
        '''This function takes an index and returns one training sample (image + annotation/target) in the format PyTorch's Mask R-CNN expects. Opens the 
        corresponding image-> Collects its bounding boxes, masks, and other info from annotations->Converts everything into PyTorch tensors (model-friendly).'''
        img_info = self.images[idx]
        img_path = os.path.join(self.images_dir, img_info['file_name'])

        Image.MAX_IMAGE_PIXELS = None
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)

        img_id = img_info['id']
        anns = self.img_to_anns.get(img_id, [])

        boxes = []
        labels = []
        masks = []

        for ann in anns:
            bbox = ann['bbox']
            boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
            labels.append(1)
            segmentation = ann['segmentation'][0]
            mask = self.create_mask_from_polygon(segmentation, img_info['height'], img_info['width'])
            masks.append(mask)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)

        image_id = torch.tensor([idx])
        area = torch.as_tensor([ann['area'] for ann in anns], dtype=torch.float32)
        iscrowd = torch.zeros((len(anns),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd
        }
        if self.transforms is not None:
            image, target = self.transforms(Image.fromarray(image), target)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, target

    def create_mask_from_polygon(self, segmentation, height, width):
        '''This function takes a polygon (usually a list of points like [x1, y1, x2, y2, ..., xn, yn]) and creates a binary mask the same size as the image.
        It actually takes polygon points and fills them to create a binary mask (1 = room, 0 = background).'''
        polygon = np.array(segmentation).reshape(-1, 2)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
        return mask

    def __len__(self):
        return len(self.images)

def get_model(num_classes):
    '''This loads a pretrained maskrcnn_resnet50_fpn model from torchvision.
    1. Replaces the classification head (box_predictor) to match num_classes (the custom number of object classes).
    2. Replaces the mask prediction head (mask_predictor) to also align with num_classes.
    So basically, we're fine-tuning a COCO-trained model to work on our custom dataset with our own number of classes.'''
    model = maskrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model

def collate_fn(batch): #Helps the DataLoader properly batch the (image, target) pairs.
    return tuple(zip(*batch))

def move_targets_to_device(targets, device): #Move all target tensors to the specified device.
    moved = []
    for t in targets:
        td = dict(t)
        for k, v in t.items():
            if hasattr(v, 'to'):
                td[k] = v.to(device)
            else:
                td[k] = v
        moved.append(td)
    return moved

def compactness_loss(mask_logits):
    """Encourages smooth, closed shapes by penalizing mask edge irregularities."""
    if isinstance(mask_logits, dict):
        mask_logits = mask_logits.get('masks', None)
        if mask_logits is None:
            return torch.tensor(0.0)
    masks = torch.sigmoid(mask_logits)
    grad_x = masks[:, :, :, 1:] - masks[:, :, :, :-1]
    grad_y = masks[:, :, 1:, :] - masks[:, :, :-1, :]
    return torch.mean(torch.abs(grad_x)) + torch.mean(torch.abs(grad_y))

def train_one_epoch(model, optimizer, data_loader, device, epoch, scaler, args=None, num_batches_per_epoch=0, warmup_iters=0, warmup_factor=0.0):
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    global_iteration = (epoch - 1) * num_batches_per_epoch
    
    for i, (images, targets) in enumerate(data_loader):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)
        iteration = global_iteration + i
        
        # Learning rate warmup
        if iteration < warmup_iters:
            alpha = iteration / warmup_iters
            new_lr = warmup_factor * args.lr + (1.0 - warmup_factor) * args.lr * alpha
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
        
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed precision training
        if device.type == 'cuda' and scaler is not None:
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                loss_dict = model(images, targets)
                loss_classifier = loss_dict.get('loss_classifier', torch.tensor(0.0, device=device))
                loss_box_reg = loss_dict.get('loss_box_reg', torch.tensor(0.0, device=device))
                loss_mask = loss_dict.get('loss_mask', torch.tensor(0.0, device=device))
                loss_objectness = loss_dict.get('loss_objectness', torch.tensor(0.0, device=device))
                loss_rpn_box_reg = loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0, device=device))
                losses = (
                    0.5 * loss_classifier +
                    0.5 * loss_box_reg +
                    2.0 * loss_mask +
                    0.5 * loss_objectness +
                    0.5 * loss_rpn_box_reg
                    )
                if 'masks' in loss_dict:
                    losses += 0.2 * compactness_loss(loss_dict['masks'])
            
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            #Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            #Standard training (CPU or no mixed precision)
            loss_dict = model(images, targets)
            loss_classifier = loss_dict.get('loss_classifier', torch.tensor(0.0, device=device))
            loss_box_reg = loss_dict.get('loss_box_reg', torch.tensor(0.0, device=device))
            loss_mask = loss_dict.get('loss_mask', torch.tensor(0.0, device=device))
            loss_objectness = loss_dict.get('loss_objectness', torch.tensor(0.0, device=device))
            loss_rpn_box_reg = loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0, device=device))
            losses = (
                    0.5 * loss_classifier +
                    0.5 * loss_box_reg +
                    2.0 * loss_mask +
                    0.5 * loss_objectness +
                    0.5 * loss_rpn_box_reg
                   )
            if 'masks' in loss_dict:
                losses += 0.2 * compactness_loss(loss_dict['masks'])
            losses.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += float(losses.item())
        num_batches += 1
        
        if i % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch}, Batch {i}/{len(data_loader)}, Loss: {losses.item():.4f}, LR: {current_lr:.6f}')

    avg_loss = total_loss / max(1, num_batches)
    print(f'Epoch {epoch} completed. Average Loss: {avg_loss:.4f}')
    return avg_loss

def validate_model(model, data_loader, device):
    model.eval()
    total_loss = 0
    num_batches = 0
    all_precisions, all_recalls, all_f1s, all_ious, all_dice, all_pix_acc = [], [], [], [], [], []

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = move_targets_to_device(targets, device)
            
            #Mixed precision for validation if available
            if device.type == 'cuda':
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    loss_dict = model(images, targets)
                    outputs = model(images)
            else:
                loss_dict = model(images, targets)
                outputs = model(images)
                
            if isinstance(loss_dict, dict):
                losses = sum(loss for loss in loss_dict.values())
            else:
                losses = torch.tensor(0.0)
        
            total_loss += losses.item()
            num_batches += 1
            
            #Calculate metrics
            for out, tgt in zip(outputs, targets):
                p, r, f1, mean_iou = compute_box_metrics(out['boxes'].cpu(), tgt['boxes'].cpu())
                all_precisions.append(p)
                all_recalls.append(r)
                all_f1s.append(f1)
                all_ious.append(mean_iou)
                
                if len(out['masks']) > 0 and len(tgt['masks']) > 0:
                    h, w = tgt['masks'][0].shape[-2:]
                    
                    merged_gt = torch.zeros((h, w), dtype=torch.float32)
                    for gt_mask in tgt['masks']:
                        merged_gt = torch.maximum(merged_gt, gt_mask.cpu().float())
                    
                    merged_pred = torch.zeros((h, w), dtype=torch.float32)
                    for i in range(len(out['masks'])):
                        if out['scores'][i] > 0.1:
                            pred_mask = (out['masks'][i, 0] > 0.3).float().cpu()
                            if pred_mask.shape[-2:] != (h, w):
                                pred_mask = F.interpolate(
                                    pred_mask.unsqueeze(0).unsqueeze(0), 
                                    size=(h, w), 
                                    mode='nearest'
                                ).squeeze()
                            merged_pred = torch.maximum(merged_pred, pred_mask)
                    
                    if merged_gt.sum() > 0 or merged_pred.sum() > 0:
                        all_dice.append(dice_coefficient(merged_pred, merged_gt))
                        all_pix_acc.append(pixel_accuracy(merged_pred, merged_gt))

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    metrics = {'Val_Loss': avg_loss}
    print(f'Validation Loss: {avg_loss:.4f}')
    
    if all_precisions:
        def safe_mean(lst):
            return sum(lst) / len(lst) if lst else 0.0
        
        avg_precision = safe_mean(all_precisions)
        avg_recall = safe_mean(all_recalls)
        avg_f1 = safe_mean(all_f1s)
        avg_iou = safe_mean(all_ious)
        avg_dice = safe_mean(all_dice)
        avg_pix_acc = safe_mean(all_pix_acc)
        print(f"Val Metrics: Precision: {avg_precision:.3f}, Recall: {avg_recall:.3f}, F1: {avg_f1:.3f}, IoU: {avg_iou:.3f}, Dice: {avg_dice:.3f}, Pixel Acc: {avg_pix_acc:.3f}")
        metrics.update({
            'Precision': avg_precision,
            'Recall': avg_recall,
            'F1': avg_f1,
            'IoU': avg_iou,
            'Dice': avg_dice,
            'Pixel_Acc': avg_pix_acc
        })
    return avg_loss, metrics
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
            print(f"Initial best validation loss set at {val_loss:.4f}")
            
        elif val_loss < self.best_loss - self.min_delta:
            print(f"Validation improved: {self.best_loss:.4f} → {val_loss:.4f}")
            self.best_loss = val_loss
            self.counter = 0
            
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

def main():
    parser = argparse.ArgumentParser(description='Train Mask R-CNN using torchvision')
    parser.add_argument('--train_json', required=True, help='Path to training COCO JSON file')
    parser.add_argument('--val_json', required=True, help='Path to validation COCO JSON file')
    parser.add_argument('--images_dir', required=True, help='Directory containing images')
    parser.add_argument('--output_dir', default='./output_torchvision', help='Output directory')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='Weight decay')
    args = parser.parse_args()

    #Validate paths
    if not os.path.exists(args.train_json):
        print(f"Error: Training JSON not found: {args.train_json}")
        return
    if not os.path.exists(args.val_json):
        print(f"Error: Validation JSON not found: {args.val_json}")
        return
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device setup
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # Load datasets
    print("Loading datasets...")
    train_dataset = FloorplanDataset(args.train_json, args.images_dir, transforms=get_train_transforms())
    val_dataset = FloorplanDataset(args.val_json, args.images_dir, transforms=get_val_transforms())
    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")
    
    num_workers = 0 if torch.cuda.is_available() else 2
    pin_memory = True if torch.cuda.is_available() else False

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory)
    num_batches_per_epoch = len(train_loader)
    warmup_iters = 500  #Warmup for first 500 iterations
    warmup_factor = 1.0 / 1000

    #Model & optimizer
    print("Loading model...")
    model = get_model(num_classes=2)
    model.to(device)
    
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)  #or StepLR(optimizer, step_size=8, gamma=0.5)
    
    #Mixed precision scaler (CUDA only)
    scaler = torch_amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    # Training setup
    print("Starting training...")
    train_losses, val_losses = [], []
    early_stopper = EarlyStopping(patience=5, min_delta=0.001)
    best_val_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, 'model_best.pth')
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)

        #Train + Validate
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch + 1, scaler, args, num_batches_per_epoch, warmup_iters, warmup_factor)
        val_loss, val_metrics = validate_model(model, val_loader, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        lr_scheduler.step()
        checkpoint_path = os.path.join(args.output_dir, f'model_epoch_{epoch+1}.pth')
        torch.save({
            'epoch': epoch+1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_metrics': val_metrics,
        }, checkpoint_path)

        #Save best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved (Val Loss: {val_loss:.4f})")

        #Early stopping check
        early_stopper(val_loss)
        if early_stopper.early_stop:
            print("Early stopping triggered. Restoring best model...")
            model.load_state_dict(torch.load(best_model_path))
            break

    #Save final (best) model
    final_model_path = os.path.join(args.output_dir, 'model_final.pth')
    torch.save(model.state_dict(), final_model_path)
    
    compact_model_path = os.path.join(args.output_dir, "model_final_fp16.pth")
    state_dict = model.state_dict()
    half_state_dict = {k: (v.half() if v.is_floating_point() else v) for k, v in state_dict.items()}
    torch.save(half_state_dict, compact_model_path)
    print(f"Compact FP16 model saved to: {compact_model_path}")

    #Plot losses
    plt.figure(figsize=(12, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(args.output_dir, 'loss_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nTraining completed!")
    print(f"Final model saved to: {final_model_path}")
    print(f"Best model saved to: {best_model_path}")
    print(f"FP16 model saved to: {compact_model_path}")
    print(f"Loss plot saved to: {os.path.join(args.output_dir, 'loss_plot.png')}")

if __name__ == "__main__":
    main()