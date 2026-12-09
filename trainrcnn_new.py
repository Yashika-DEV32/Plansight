import torch
import torch.utils.data
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import torchvision.transforms as T
import os
import json
import cv2
import numpy as np
from PIL import Image
import argparse
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

class FloorplanDataset(torch.utils.data.Dataset):
    def __init__(self, coco_json_path, images_dir, transforms=None):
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
        img_info = self.images[idx]
        img_path = os.path.join(self.images_dir, img_info['file_name'])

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
            image, target = self.transforms(image, target)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, target

    def create_mask_from_polygon(self, segmentation, height, width):
        polygon = np.array(segmentation).reshape(-1, 2)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
        return mask

    def __len__(self):
        return len(self.images)

def get_model(num_classes):
    model = maskrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model

def collate_fn(batch):
    return tuple(zip(*batch))

def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0
    num_batches = 0

    for i, (images, targets) in enumerate(data_loader):
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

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
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)

            if isinstance(loss_dict, dict):
                losses = sum(loss.detach().sum().item() for loss in loss_dict.values())
            elif isinstance(loss_dict, list):
                losses = 0.0
                for d in loss_dict:
                    for loss in d.values():
                        if isinstance(loss, torch.Tensor):
                            losses += loss.detach().sum().item()
                        else:
                            losses += float(loss)
            else:
                raise TypeError(f"Unexpected loss_dict type: {type(loss_dict)}")

            total_loss += losses
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    print(f'Validation Loss: {avg_loss:.4f}')
    return avg_loss

class EarlyStopping:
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

    if not os.path.exists(args.train_json):
        print(f"Error: Training JSON not found: {args.train_json}")
        return
    if not os.path.exists(args.val_json):
        print(f"Error: Validation JSON not found: {args.val_json}")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    print("Loading datasets...")
    train_dataset = FloorplanDataset(args.train_json, args.images_dir)
    val_dataset = FloorplanDataset(args.val_json, args.images_dir)
    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    print("Loading model...")
    model = get_model(num_classes=2)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    print("Starting training...")
    train_losses = []
    val_losses = []
    early_stopper = EarlyStopping(patience=3, min_delta=0.001)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 30)

        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch+1)
        train_losses.append(train_loss)

        val_loss = validate_model(model, val_loader, device)
        val_losses.append(val_loss)

        lr_scheduler.step()

        checkpoint_path = os.path.join(args.output_dir, f'model_epoch_{epoch+1}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, checkpoint_path)

        early_stopper(val_loss)
        if early_stopper.early_stop:
            print("⏹️ Early stopping triggered. Training halted.")
            break

    final_model_path = os.path.join(args.output_dir, 'model_final.pth')
    torch.save(model.state_dict(), final_model_path)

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
    print(f"Loss plot saved to: {os.path.join(args.output_dir, 'loss_plot.png')}")

if __name__ == "__main__":
    main()