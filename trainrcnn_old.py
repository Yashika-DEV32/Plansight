import torch #Core PyTorch library; brings tensors, autograd, and deep learning tools
import torch.utils.data #Gives tools to handle datasets and create custom ones
import torchvision #contains pretraiied models, datasets and image transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn #Imports a ready-made Mask R-CNN model with a ResNet-50 backbone and FPN for feature extraction
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor #Lets you customize the classifier head of Faster R-CNN-based models (used under the hood of Mask R-CNN)
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor #Allows you to tweak the mask prediction head for custom class numbers
import torchvision.transforms as T #Used to apply image transformations like resizing, normalization, etc.
import os #basic os import
import json #for json handling
import cv2 #handles image reading, drawing boxes/masks, and preprocessing
import numpy as np #to handle numerical operations
from PIL import Image #to handle image operations
import argparse #to handle command line operations
from torch.utils.data import DataLoader #Creates iterable batches from your dataset for training or inference
import matplotlib.pyplot as plt #For plotting images, masks, losses, metrics—helps you “see” what the model is doing
from metrics import compute_box_metrics, dice_coefficient, pixel_accuracy

class FloorplanDataset(torch.utils.data.Dataset):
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
        '''This function takes an index and returns one training sample (image + annotation/target) in the format 
        PyTorch's Mask R-CNN expects. Opens the corresponding image-> Collects its bounding boxes, masks, and other info 
        from annotations->Converts everything into PyTorch tensors (model-friendly).'''
        img_info = self.images[idx]
        img_path = os.path.join(self.images_dir, img_info['file_name'])

        image_pil = Image.open(img_path).convert("RGB")
        image_np = np.array(image_pil)

        img_id = img_info['id']
        anns = self.img_to_anns.get(img_id, [])

        boxes, labels, masks = [], [], []

        for ann in anns:
            bbox = ann['bbox']
            boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
            labels.append(1)
            segmentation = ann['segmentation'][0]
            mask = self.create_mask_from_polygon(segmentation, img_info['height'], img_info['width'])
            masks.append(mask)
            
        if len(boxes) == 0:
            boxes   = torch.zeros((0, 4), dtype=torch.float32)
            labels  = torch.zeros((0,), dtype=torch.int64)
            masks   = torch.zeros((0, img_info['height'], img_info['width']), dtype=torch.uint8)
            area    = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes   = torch.as_tensor(boxes, dtype=torch.float32)
            labels  = torch.as_tensor(labels, dtype=torch.int64)
            masks   = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            area    = torch.as_tensor([ann['area'] for ann in anns], dtype=torch.float32)
            iscrowd = torch.zeros((len(anns),), dtype=torch.int64)
            
        MAX_INST = 150
        N = boxes.shape[0]
        if N > MAX_INST:
            keep = torch.randperm(N)[:MAX_INST]
            boxes   = boxes[keep]
            labels  = labels[keep]
            masks   = masks[keep]
            area    = area[keep]
            iscrowd = iscrowd[keep]
            
        image_id = torch.tensor([idx], dtype=torch.int64)
        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
            "file_name": img_info.get("file_name", "")}

        if self.transforms is not None:
            image_pil, target = self.transforms(image_pil, target)
            image = T.functional.to_tensor(image_pil)
        else:
            image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0

        return image, target

    def create_mask_from_polygon(self, segmentation, height, width):
        '''This function takes a polygon (usually a list of points like 
        [x1, y1, x2, y2, ..., xn, yn]) and creates a binary mask the same size as the image.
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
    model = maskrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model

def collate_fn(batch):
    #Helps the DataLoader properly batch the (image, target) pairs.
    return tuple(zip(*batch))

def train_one_epoch(model, optimizer, data_loader, device, epoch):
    #Training functions start from here. This sends images and annotations to GPU/CPU, calculates losses and performs back propagation.
    model.train()
    total_loss = 0
    num_batches = 0

    for i, (images, targets) in enumerate(data_loader):
        images = [image.to(device) for image in images]
        targets = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]
        
        batch = [(im, tg) for im, tg in zip(images, targets) if tg["boxes"].numel() > 0]
        if not batch:
            continue
        images, targets = map(list, zip(*batch))

        loss_dict = model(images, targets)

        if isinstance(loss_dict, dict):
            losses = sum(loss for loss in loss_dict.values())
        elif isinstance(loss_dict, list):
            losses = sum(sum(v.detach().sum().item() if isinstance(v, torch.Tensor) else float(v) for v in d.values()) for d in loss_dict)
        else:
            raise TypeError(f"Unexpected loss_dict type: {type(loss_dict)}")

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

        if i % 10 == 0:
            print(f'Epoch {epoch}, Batch {i}/{len(data_loader)}, Loss: {losses.item():.4f}')

    avg_loss = total_loss / num_batches
    print(f'Epoch {epoch} completed. Average Loss: {avg_loss:.4f}')
    return avg_loss

def validate_model(model, data_loader, device):
    model.train()  # Need training mode to get proper loss dict
    total_loss = 0.0
    num_loss_imgs = 0

    # For metrics
    all_precisions, all_recalls, all_f1s, all_ious, all_dice, all_pix_acc = [], [], [], [], [], []

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]
            
            for j in range(len(images)):
                tj= targets[j]
                if tj["boxes"].numel() == 0:
                    continue
                try:
                    loss_dict_j = model([images[j]], [tj])
                    loss_j = sum(loss for loss in loss_dict_j.values())
                    total_loss += loss_j.item()
                    num_loss_imgs += 1
                    
                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        fname = tj.get("file_name", "<unknown>")
                        print(f"[VAL OOM] Skipping {fname} (boxes={tj['boxes'].shape[0]}, masks={tuple(tj['masks'].shape)})")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise
                    
            # Get predictions separately for metrics
            model.eval()
            with torch.inference_mode():
                outputs = model(images)
                model.train()
            
            for out, tgt in zip(outputs, targets):
                p, r, f1, mean_iou = compute_box_metrics(out.get('boxes', torch.empty(0)).detach().cpu(), tgt['boxes'].detach().cpu())
                all_precisions.append(p); all_recalls.append(r); all_f1s.append(f1); all_ious.append(mean_iou)
                
                pm= out.get('masks', None)
                if pm is not None and pm.shape[0] > 0 and tgt['masks'].shape[0] > 0:
                    pred_mask = (pm[0, 0] > 0.5).cpu()
                    gt_mask = tgt['masks'][0].cpu()
                    all_dice.append(dice_coefficient(pred_mask, gt_mask).item())
                    all_pix_acc.append(pixel_accuracy(pred_mask, gt_mask))
            avg_loss = (total_loss / num_loss_imgs) if num_loss_imgs > 0 else float('nan')
            if num_loss_imgs > 0:
                print(f'Validation Loss (per-image avg over {num_loss_imgs} imgs): {avg_loss:.4f}')
            else:
                print('Validation Loss: (no non-empty or all skipped due to OOM)')
                
            if all_precisions:
                print(f"Val Metrics — "
                      f"Precision: {sum(all_precisions)/len(all_precisions):.3f}, "
                      f"Recall: {sum(all_recalls)/len(all_recalls):.3f}, "
                      f"F1: {sum(all_f1s)/len(all_f1s):.3f}, "
                      f"IoU: {sum(all_ious)/len(all_ious):.3f}, "
                      f"Dice: {sum(all_dice)/len(all_dice):.3f}, "
                      f"Pixel Acc: {sum(all_pix_acc)/len(all_pix_acc):.3f}")
            return avg_loss
 
class EarlyStopping:
    #Stops training early if validation loss stops improving after a few epochs. Prevents overfitting.
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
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
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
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
    print(f"Using device: {device}")

    # Load datasets
    print("Loading datasets...")
    train_dataset = FloorplanDataset(args.train_json, args.images_dir)
    val_dataset = FloorplanDataset(args.val_json, args.images_dir)
    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=4)

    #Model & optimizer
    print("Loading model...")
    model = get_model(num_classes=2)  #Adjust classes if needed
    model.transform.min_size = (600,)
    model.transform.max_size = 1000
    
    model.rpn.post_nms_top_n_train = 1000
    model.rpn.post_nms_top_n_test = 500
    model.roi_heads.batch_size_per_image = 128
    model.roi_heads.detections_per_img = 100
    
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # Training setup
    print("Starting training...")
    train_losses, val_losses = [], []
    early_stopper = EarlyStopping(patience=3, min_delta=0.001)
    best_val_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, 'model_best.pth')

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 30)

        #Train + Validate
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch+1)
        val_loss = validate_model(model, val_loader, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        lr_scheduler.step()

        #Save checkpoint each epoch
        checkpoint_path = os.path.join(args.output_dir, f'model_epoch_{epoch+1}.pth')
        torch.save({
            'epoch': epoch+1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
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

    # Plot losses
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig(os.path.join(args.output_dir, 'loss_plot.png'))
    plt.close()

    print(f"\nTraining completed!")
    print(f"Final model saved to: {final_model_path}")
    print(f"Best model saved to: {best_model_path}")
    print(f"Loss plot saved to: {os.path.join(args.output_dir, 'loss_plot.png')}")

if __name__ == "__main__":
    main()