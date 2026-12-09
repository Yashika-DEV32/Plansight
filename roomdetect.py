import torch #loads the python library used for deep learning
import torchvision.transforms as T #Imports image transformation tools from torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn #Imports a pre-built Mask R-CNN model for object detection and segmentation.
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor #for object detection
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor #for instance segmentation
import cv2 #for image processing
import numpy as np #for numerical operations
import os #for file and directory operations
import json #for json file handling
import argparse #for command line argument parsing
from PIL import Image #for image handling
import matplotlib.pyplot as plt #for plotting images
import random #for generating random colors
from metrics import compute_box_metrics, dice_coefficient, pixel_accuracy #for evaluation metrics
from shapely.geometry import shape, mapping
from shapely import wkb, wkt as shapely_wkt
import rasterio.features

class RoomDetector:
    def __init__(self, model_path, confidence_threshold=0.7, min_area_frac=0.001, max_area_frac=0.40):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = None
        self.setup_model()
    
    def get_model(self, num_classes):
        #Creates a Mask R-CNN model for your task, replacing its head so it can detect rooms.
        model = maskrcnn_resnet50_fpn(pretrained=False)  #Load a pretrained model but not pretrained weights
        in_features = model.roi_heads.box_predictor.cls_score.in_features #Get the number of input features for the classifier
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes) #Replace the pre-trained head with a new one
        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels  #Get the number of input features for the mask classifier
        hidden_layer = 256
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes) #Replace the mask predictor with a new one
        return model
    
    def setup_model(self): #Setup the trained Mask R-CNN model
        print(f"Loading model from: {self.model_path}")
        print(f"Using device: {self.device}")
        
        #Load model
        num_classes = 2  #Background + room
        self.model = self.get_model(num_classes)
        
        #Load trained weights
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            #Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print("Loaded checkpoint with training info")
            else:
                self.model.load_state_dict(checkpoint)
                print("Loaded model state dict")
        else:
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded successfully")
        print(f"Confidence threshold: {self.confidence_threshold}")
    
    def preprocess_image(self, image): #Preprocess image for inference to the format the model expects (RGB, PIL, then tensor). Convert to RGB if needed.
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) #BGR to RGB
        
        #Convert to PIL Image and then to tensor
        image_pil = Image.fromarray(image)
        transform = T.Compose([T.ToTensor()])
        image_tensor = transform(image_pil)
        return image_tensor
    
    def resolve_mask_overlaps(self, masks, scores, boxes=None, iou_thresh=0.4):
        if len(masks) == 0:
            return np.array([]), np.array([]), (np.array([]) if boxes is not None else None), np.array([], dtype=np.int64)
        
        masks_bin = []
        for m in masks:
            mm = m[0] if m.ndim == 3 else m
            masks_bin.append((mm > 0.5).astype(np.uint8))
        masks_bin = np.array(masks_bin)
        
        order = np.argsort(-scores)
        suppressed = set()
        keep_indices = []
        
        for i in order:
            if i in suppressed:
                continue
            keep_indices.append(i)
            mask_i = masks_bin[i]
            
            for j in order:
                if j == i or j in suppressed:
                    continue
                mask_j = masks_bin[j]
                inter = np.logical_and(mask_i, mask_j).sum()
                union = np.logical_or(mask_i, mask_j).sum()
                if union == 0:
                    continue
                iou = float(inter) / float(union)
                if iou > iou_thresh:
                    suppressed.add(j)
        
        kept_masks = masks[keep_indices]
        kept_scores = scores[keep_indices]
        kept_boxes = boxes[keep_indices] if (boxes is not None and len(boxes) > 0) else (None)
        
        print(f"[Overlap Resolution] {len(masks)} → {len(kept_masks)} masks after IoU filtering")
        return np.array(kept_masks), np.array(kept_scores), (np.array(kept_boxes) if kept_boxes is not None else None), np.array(keep_indices, dtype=np.int64)  
    
    def detect_rooms(self, image_path): #Detect rooms in a floorplan image
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        #Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        print(f"Processing image: {image_path}")
        print(f"Image shape: {image.shape}")
        
        #Preprocess
        image_tensor = self.preprocess_image(image)
        
        #Run inference
        with torch.no_grad():
            prediction = self.model([image_tensor.to(self.device)])
        
        pred = prediction[0] #Extract results
        
        #Filter by confidence
        scores = pred['scores'].cpu().numpy()
        masks = pred['masks'].cpu().numpy()   #shape typically (N,1,H,W)
        boxes = pred['boxes'].cpu().numpy()   #shape (N,4)
        
        print("\n--- Raw Model Outputs ---")
        print("Total detections:", len(scores))
        print("All mask scores:", np.round(scores, 3))
        print("Mean score:", np.mean(scores) if len(scores)>0 else 0.0)
        print("Kept indices (>= threshold):", np.where(scores >= self.confidence_threshold)[0])
        print("--------------------------\n")
        
        conf_indices = np.where(scores >= self.confidence_threshold)[0]

        if len(conf_indices) == 0:
            results = {
                'image': image,
                'masks': np.array([]),
                'boxes': np.array([]),
                'scores': np.array([]),
                'num_rooms': 0
            }
            print(f"Detected {results['num_rooms']} rooms (confidence >= {self.confidence_threshold})")
            return results
        
        scores_f = scores[conf_indices]
        masks_f = masks[conf_indices]
        boxes_f = boxes[conf_indices] if len(boxes) > 0 else np.array([])
        
        m_arr = masks_f[:, 0] if masks_f.ndim == 4 else masks_f  #(N, H, W)
        H, W = m_arr.shape[-2], m_arr.shape[-1]
        areas = (m_arr > 0.5).sum(axis=(1,2)).astype(np.float32)
        area_frac = areas / float(H * W)
        area_keep_mask = (area_frac >= self.min_area_frac) & (area_frac <= self.max_area_frac)
        if np.sum(area_keep_mask) == 0:
            results = {
                'image': image,
                'masks': np.array([]),
                'boxes': np.array([]),
                'scores': np.array([]),
                'num_rooms': 0
            }
            print(f"Detected {results['num_rooms']} rooms (confidence >= {self.confidence_threshold})")
            return results
        
        scores_f = scores_f[area_keep_mask]
        masks_f = masks_f[area_keep_mask]
        boxes_f = boxes_f[area_keep_mask] if boxes_f.size else np.array([])
        
        orig_indices = conf_indices[area_keep_mask]
        masks_kept, scores_kept, boxes_kept, kept_rel_indices = self.resolve_mask_overlaps(masks_f, scores_f, boxes=boxes_f, iou_thresh=0.4)
        if len(kept_rel_indices) == 0:
            results = {
                'image': image,
                'masks': np.array([]),
                'boxes': np.array([]),
                'scores': np.array([]),
                'num_rooms': 0
            }
            print(f"Detected {results['num_rooms']} rooms (confidence >= {self.confidence_threshold})")
            return results
        
        kept_orig_indices = orig_indices[kept_rel_indices]
        final_masks = []
        final_scores = []
        final_boxes = []
        final_orig_indices = []
        
        for idx_rel, (mask, score) in enumerate(zip(masks_kept, scores_kept)):
            mm = mask[0] if mask.ndim == 3 else mask
            mask_bin = (mm > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            
            if area > 200 and circularity < 0.92:
                final_masks.append(mask)
                final_scores.append(score)
                if boxes_kept is not None and len(boxes_kept) > 0:
                    final_boxes.append(boxes_kept[idx_rel])
                final_orig_indices.append(kept_orig_indices[idx_rel])
        
        final_masks = np.array(final_masks)
        final_scores = np.array(final_scores)
        final_boxes = np.array(final_boxes) if len(final_boxes) > 0 else np.array([])
        
        results = {
            'image': image,
            'masks': final_masks,
            'boxes': final_boxes,
            'scores': final_scores,
            'num_rooms': len(final_masks)
        }
        
        print(f"Detected {results['num_rooms']} rooms (confidence >= {self.confidence_threshold})")
        return results
    
    def highlight_rooms(self, results, save_path=None, show_boundaries=True,  show_filled=True, outer_geometry_wkb_hex=None, outer_geometry_wkt=None,):
        """Create highlighted room visualization"""
        image = results['image'].copy()
        masks = results['masks']
        scores = results['scores']
        
        if len(masks) == 0:
            print("No rooms detected!")
            return image
        
        outer_mask = None
        if outer_geometry_wkb_hex or outer_geometry_wkt:
            if outer_geometry_wkb_hex:
                polygon = wkb.loads(bytes.fromhex(outer_geometry_wkb_hex))
            else:
                polygon = shapely_wkt.loads(outer_geometry_wkt)

            h, w = masks[0, 0].shape if masks.ndim == 4 else masks[0].shape
            outer_mask = rasterio.features.rasterize([(mapping(polygon), 1)], out_shape=(h, w), fill=0, dtype=np.uint8)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, outer_mask = cv2.threshold(gray, 230, 1, cv2.THRESH_BINARY_INV)
        #Generate random colors for each room
        np.random.seed(42)  #For consistent colors
        colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(masks))]
        result_image = image.copy()
        
        for i, (mask, score, color) in enumerate(zip(masks, scores, colors)):
            print(f"Room {i+1}: Confidence {score:.2f}")

            m = mask[0] if mask.ndim == 3 else mask
            mask_binary = (m > 0.5).astype(np.uint8)

            if outer_mask is not None:
                mask_binary = cv2.bitwise_and(mask_binary, outer_mask)
            
            kernel = np.ones((3, 3), np.uint8)
            mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            epsilon = 0.001 * cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, epsilon, True)
            
            if show_filled:
                colored_mask = np.zeros_like(image)
                cv2.drawContours(colored_mask, [cnt], -1, color, thickness=cv2.FILLED)
                result_image = cv2.addWeighted(result_image, 1.0, colored_mask, 0.35, 0)
            
            if show_boundaries:
                cv2.drawContours(result_image, [cnt], -1, color, 3)
                
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(result_image, f"Room {i+1}", (cx - 30, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(result_image, f"Room {i+1}", (cx - 30, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        if save_path:
            cv2.imwrite(save_path, result_image)
            print(f"Highlighted image saved to: {save_path}")
        return result_image
    
    def extract_boundaries_only(self, results, save_path=None):
        #Extract only room boundaries (edges)
        image = results['image']
        masks = results['masks']
        
        if len(masks) == 0:
            print("No rooms detected!")
            return np.zeros(image.shape[:2], dtype=np.uint8)
        
        #Create boundary image
        boundary_image = np.zeros(image.shape[:2], dtype=np.uint8)
        
        for i, mask in enumerate(masks):
            #Process mask
            if len(mask.shape) == 3:
                mask = mask[0]  #Take first channel
            
            #Threshold mask
            mask_binary = (mask > 0.5).astype(np.uint8)
            if len(mask.shape) == 3:
                mask = mask[0]
            mask_binary = (mask > 0.5).astype(np.uint8)
            
            #Extract contours (boundaries)
            contours, _ = cv2.findContours(
                mask_binary, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(boundary_image, contours, -1, 255, 2)
        
        if save_path:
            cv2.imwrite(save_path, boundary_image)
            print(f"Boundary image saved to: {save_path}")
        
        return boundary_image
    
    def create_comparison_view(self, image_path, results, save_path=None, outer_geometry_wkb_hex=None, outer_geometry_wkt=None, show_boundaries=True, show_filled=True):
        """Create side-by-side comparison view"""
        original = results['image']
        boundaries = self.extract_boundaries_only(results)
        highlighted = self.highlight_rooms(results, show_boundaries=show_boundaries, show_filled=show_filled, outer_geometry_wkb_hex=outer_geometry_wkb_hex, outer_geometry_wkt=outer_geometry_wkt)
        
        boundaries_3ch = cv2.cvtColor(boundaries, cv2.COLOR_GRAY2BGR)
        comparison = cv2.hconcat([original, boundaries_3ch, highlighted])
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        h, w = original.shape[:2]
        
        cv2.putText(comparison, "Original", (20, 40), font, 1.2, (255, 255, 255), 2)
        cv2.putText(comparison, "Boundaries", (w + 20, 40), font, 1.2, (255, 255, 255), 2)
        cv2.putText(comparison, "Highlighted", (2 * w + 20, 40), font, 1.2, (255, 255, 255), 2)
                
        if save_path:
            cv2.imwrite(save_path, comparison)
            print(f"Comparison view saved to: {save_path}")
        return comparison

def main():
    parser = argparse.ArgumentParser(description='Detect rooms using trained torchvision Mask R-CNN')
    parser.add_argument('--model_path', required=True, help='Path to trained model weights (.pth file)')
    parser.add_argument('--image_path', required=True, help='Path to input floorplan image')
    parser.add_argument('--output_dir', default='./results', help='Output directory for results')
    parser.add_argument('--confidence', type=float, default=0.6, help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--show_filled', action='store_true', help='Show filled room areas')
    parser.add_argument('--show_boundaries', action='store_true', default=True, help='Show room boundaries')
    parser.add_argument('--create_comparison', action='store_true', help='Create comparison view')
    parser.add_argument('--annotation_json', help='(Optional) COCO JSON with ground truth annotations for metrics')
    parser.add_argument('--external_geometry_wkb', help='Optional external polygon in WKB hex')
    parser.add_argument('--external_geometry_wkt', help='Optional external polygon in WKT')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 50)
    print("FLOORPLAN ROOM DETECTION (TORCHVISION)")
    print("=" * 50)
    
    try:
        detector = RoomDetector(args.model_path, args.confidence)
        results = detector.detect_rooms(args.image_path)
        
        if results['num_rooms'] == 0:
            print("No rooms detected! Try lowering the confidence threshold.")
            return
        
        #Visualization outputs
        base_name = os.path.splitext(os.path.basename(args.image_path))[0]
        highlighted_path = os.path.join(args.output_dir, f"{base_name}_highlighted.jpg")
        boundaries_path = os.path.join(args.output_dir, f"{base_name}_boundaries.jpg")
        comparison_path = os.path.join(args.output_dir, f"{base_name}_comparison.jpg")
        detector.highlight_rooms(results, highlighted_path, show_boundaries=args.show_boundaries, show_filled=args.show_filled, outer_geometry_wkb_hex=args.external_geometry_wkb, outer_geometry_wkt=args.external_geometry_wkt)
        detector.extract_boundaries_only(results, boundaries_path)
        if args.create_comparison:
            detector.create_comparison_view(args.image_path, results, comparison_path, outer_geometry_wkb_hex=args.external_geometry_wkb, outer_geometry_wkt=args.external_geometry_wkt, show_boundaries=args.show_boundaries, show_filled=args.show_filled)
        
        print("\n" + "=" * 50)
        print("DETECTION COMPLETED!")
        print("=" * 50)
        print(f"Results saved in: {args.output_dir}")
        print(f"Rooms detected: {results['num_rooms']}")
        for i, score in enumerate(results['scores']):
            print(f"  Room {i+1}: {score:.1%} confidence")
        
        #Compute metrics if annotation JSON is provided
        if args.annotation_json:
            with open(args.annotation_json, 'r') as f:
                coco_data = json.load(f)
            #Get ground truth for this image
            img_name = os.path.basename(args.image_path)
            img_entry = next((img for img in coco_data['images'] if img['file_name'] == img_name), None)
            if img_entry:
                gt_boxes = []
                gt_masks = []
                for ann in [a for a in coco_data['annotations'] if a['image_id'] == img_entry['id']]:
                    bbox = ann['bbox']
                    gt_boxes.append([bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]])
                    polygon = np.array(ann['segmentation'][0]).reshape(-1,2)
                    mask = np.zeros((img_entry['height'], img_entry['width']), dtype=np.uint8)
                    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                    gt_masks.append(mask)
                
                gt_boxes = torch.as_tensor(gt_boxes, dtype=torch.float32)
                pred_boxes = torch.as_tensor(results['boxes'], dtype=torch.float32)
                precision, recall, f1, iou = compute_box_metrics(pred_boxes, gt_boxes)
                print(f"\nMetrics for {img_name}:")
                print(f" Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}, IoU: {iou:.3f}")
                
                if len(gt_masks) > 0 and len(results['masks']) > 0:
                    gt_mask = torch.as_tensor(gt_masks[0])
                    pred_mask = torch.as_tensor((results['masks'][0,0] > 0.5).astype(np.uint8))
                    dice = dice_coefficient(pred_mask, gt_mask)
                    pix_acc = pixel_accuracy(pred_mask, gt_mask)
                    print(f" Dice: {dice:.3f}, Pixel Acc: {pix_acc:.3f}")
            else:
                print("No matching ground truth found for this image in the annotation JSON.")
    
    except Exception as e:
        print(f"Error during detection: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()