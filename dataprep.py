import json #for reading and writing json files
import os #for handling directory and file paths
import numpy as np #for handling numerical operations
from PIL import Image #for handling image files
import argparse #for handling commmand line arguments

def calculate_bbox(points):
    """Calculate bounding box [x, y, width, height] from a list of polygon points"""
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    return [min(x_coords), min(y_coords), 
            max(x_coords) - min(x_coords), 
            max(y_coords) - min(y_coords)]

def calculate_area(points):
    """Calculate the area of a polygon using the Shoelace formula"""
    x = [p[0] for p in points]
    y = [p[1] for p in points]
    return 0.5 * abs(sum(x[i]*y[i+1] - x[i+1]*y[i] for i in range(-1, len(x)-1)))

def labelme_to_coco(labelme_dir, output_file, images_dir):
    """
    Convert annotation data from LabelMe format to COCO format.
    Args:
        labelme_dir: path to JSON annotation files
        output_file: where to save the COCO output
        images_dir: where the actual image files are"""
     
    print(f"Converting LabelMe annotations from {labelme_dir} to COCO format...")
    
    coco_format = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "room", "supercategory": "room"}]
    }
    
    annotation_id = 1
    img_id = 0
    
    # Process each JSON files
    json_files = [f for f in os.listdir(labelme_dir) if f.endswith('.json')]
    print(f"Found {len(json_files)} annotation files")
    
    for filename in json_files:
        json_path = os.path.join(labelme_dir, filename)  
        
        try:
            with open(json_path, 'r') as f:
                labelme_data = json.load(f)

            image_filename = labelme_data.get("imagePath", None)
            if image_filename is None or not os.path.exists(os.path.join(images_dir, image_filename)):
                base = os.path.splitext(filename)[0]
                for ext in ['.jpg', '.jpeg', '.png']:
                    test_path = os.path.join(images_dir, base + ext)
                    if os.path.exists(test_path):
                        image_filename = base + ext
                        break
                    
            image_path = os.path.join(images_dir, image_filename)
            if not os.path.exists(image_path):
                print(f"Warning: Image {image_filename} not found, skipping...")
                continue
            
            # Check if image exists
            if not os.path.exists(image_path):
                print(f"Warning: Image {image_filename} not found, skipping...")
                continue
            
            # Get image dimensions
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
            except:
                width = labelme_data.get("imageWidth", 0)
                height = labelme_data.get("imageHeight", 0)
            
            # Image info
            img_info = {
                "id": img_id,
                "file_name": image_filename,
                "height": height,
                "width": width
            }
            coco_format["images"].append(img_info)
            
            # Process annotations
            shapes_processed = 0
            for shape in labelme_data.get("shapes", []):
                if shape["shape_type"] == "polygon" and len(shape["points"]) >= 3:
                    raw_label = shape.get("label", "").strip()
                    if raw_label.isdigit():
                        label = "room"
                    else:
                        label = "room"
                    points = [[round(x, 2), round(y, 2)] for x, y in shape["points"]]
                    points_flat = np.array(points).flatten()
                    
                    # Skip if polygon is too small
                    area = calculate_area(points)   
                    if area < 100:  # Skip very small polygons
                        continue
                    
                    annotation = {
                        "id": annotation_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "segmentation": [points_flat.tolist()],
                        "area": area,
                        "bbox": calculate_bbox(points),
                        "iscrowd": 0
                    }
                    coco_format["annotations"].append(annotation)
                    annotation_id += 1
                    shapes_processed += 1
            
            print(f"Processed {filename}: {shapes_processed} room annotations")
            img_id += 1
            
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")
            continue
    
    # Save COCO format file
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(coco_format, f, indent=2)
    
    print(f"Conversion complete!")
    print(f"Total images: {len(coco_format['images'])}")
    print(f"Total annotations: {len(coco_format['annotations'])}")
    print(f"Saved to: {output_file}")

def split_dataset(coco_file, train_ratio=0.8):
    """Split COCO dataset into train and validation sets"""
    print(f"Splitting dataset with {train_ratio:.1%} for training...")
    
    with open(coco_file, 'r') as f:
        coco_data = json.load(f)
    
    images = coco_data['images']
    annotations = coco_data['annotations']
    
    # Shuffle images
    np.random.seed(42)
    np.random.shuffle(images)
    
    # Split images
    split_idx = int(len(images) * train_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    # Get image IDs
    train_img_ids = {img['id'] for img in train_images}
    val_img_ids = {img['id'] for img in val_images}
    
    # Split annotations
    train_annotations = [ann for ann in annotations if ann['image_id'] in train_img_ids]
    val_annotations = [ann for ann in annotations if ann['image_id'] in val_img_ids]
    
    # Create train set
    train_data = {
        'images': train_images,
        'annotations': train_annotations,
        'categories': coco_data['categories']
    }
    
    # Create validation sett
    val_data = {
        'images': val_images,
        'annotations': val_annotations,
        'categories': coco_data['categories']
    }
    
    # Save splits
    train_file = coco_file.replace('.json', '_train.json')
    val_file = coco_file.replace('.json', '_val.json')
    
    with open(train_file, 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open(val_file, 'w') as f:
        json.dump(val_data, f, indent=2)
    
    print(f"Train set: {len(train_images)} images, {len(train_annotations)} annotations")
    print(f"Val set: {len(val_images)} images, {len(val_annotations)} annotations")
    print(f"Saved train set to: {train_file}")
    print(f"Saved val set to: {val_file}")
    
    return train_file, val_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert LabelMe to COCO format')
    parser.add_argument('--labelme_dir', required=True, help='Directory containing LabelMe JSON files')
    parser.add_argument('--images_dir', required=True, help='Directory containing images')
    parser.add_argument('--output_dir', required=True, help='Output directory for COCO files')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Training set ratio (default: 0.8)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Convert to COCO format
    coco_file = os.path.join(args.output_dir, 'annotations.json')
    labelme_to_coco(args.labelme_dir, coco_file, args.images_dir)
    
    # Split dataset
    train_file, val_file = split_dataset(coco_file, args.train_ratio)
    
    print("\nData preparation complete!")
    print(f"Use these files for training:")
    print(f"  Train annotations: {train_file}")
    print(f"  Val annotations: {val_file}")
    print(f"  Images directory: {args.images_dir}")