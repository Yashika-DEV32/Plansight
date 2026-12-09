import torch
import torchvision.transforms as T
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import cv2
import numpy as np
import os
import argparse
from PIL import Image
import json
import re
from shapely.geometry import Polygon
from shapely import wkb
from shapely import wkt

class RoomGeometryExtractor:
    def parse_external_geometry_wkb(self, wkb_hex_string):
        try:
            geom = wkb.loads(bytes.fromhex(wkb_hex_string))
            return list(geom.exterior.coords)
        
        except Exception as e:
            print(f"[!] Failed to parse external geometry WKB: {e}")
            return None
    
    def polygon_to_wkb_hex(self, wkt_polygon):
        """Convert WKT polygon to WKB hex format"""
        try:
            from shapely import wkt
            # Parse the WKT string to create a Shapely polygon
            polygon = wkt.loads(wkt_polygon)
            # Convert to WKB hex format
            wkb_hex = polygon.wkb_hex
            return wkb_hex
        except Exception as e:
            print(f"Error converting WKT to WKB hex: {e}")
            return None

    def __init__(self, model_path, confidence_threshold=0.7):
        """Initialize room geometry extractor with trained model"""
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = None
        self.setup_model()
    
    def get_model(self, num_classes):
        """Get Mask R-CNN model"""
        model = maskrcnn_resnet50_fpn(pretrained=False)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        hidden_layer = 256
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
        return model
    
    def setup_model(self):
        """Setup the trained Mask R-CNN model"""
        print(f"Loading model from: {self.model_path}")
        print(f"Using device: {self.device}")
        
        num_classes = 2  # background + room
        self.model = self.get_model(num_classes)
        
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
        else:
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded successfully")
    
    def preprocess_image(self, image):
        """Preprocess image for inference"""
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image_pil = Image.fromarray(image)
        transform = T.Compose([T.ToTensor()])
        image_tensor = transform(image_pil)
        return image_tensor
    
    def detect_rooms(self, image_path):
        """Detect rooms in a floorplan image"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        print(f"Processing image: {image_path}")
        print(f"Image shape: {image.shape}")
        
        image_tensor = self.preprocess_image(image)
        
        with torch.no_grad():
            prediction = self.model([image_tensor.to(self.device)])
        
        pred = prediction[0]
        scores = pred['scores'].cpu().numpy()
        masks = pred['masks'].cpu().numpy()
        boxes = pred['boxes'].cpu().numpy()
        
        keep_indices = scores >= self.confidence_threshold
        
        results = {
            'image': image,
            'masks': masks[keep_indices] if len(masks) > 0 else np.array([]),
            'boxes': boxes[keep_indices] if len(boxes) > 0 else np.array([]),
            'scores': scores[keep_indices] if len(scores) > 0 else np.array([]),
            'num_rooms': np.sum(keep_indices),
            'image_shape': image.shape
        }
        
        print(f"Detected {results['num_rooms']} rooms (confidence >= {self.confidence_threshold})")
        return results
    
    def parse_external_geometry_wkt(self, wkb_hex_string):
        """Parse the external geometry from WKB HEX format"""
        try:
             geometry = wkb.loads(bytes.fromhex(wkb_hex_string))
             if geometry.geom_type == 'Polygon':
                 coords = list(geometry.exterior.coords)
                 print(f"External geometry: {len(coords)} points")
                 return coords
             else:
                 raise ValueError(f"Expected Polygon, got {geometry.geom_type}")
        except Exception as e:
            print(f"Error parsing WKB: {e}")
            return None

    
    def image_to_world_transform(self, image_shape, external_coords):
        """Calculate transformation from image coordinates to world coordinates"""
        height, width = image_shape[:2]
        
        # Get bounding box of external geometry
        x_coords = [coord[0] for coord in external_coords]
        y_coords = [coord[1] for coord in external_coords]
        
        world_min_x, world_max_x = min(x_coords), max(x_coords)
        world_min_y, world_max_y = min(y_coords), max(y_coords)
        
        # Calculate scale factors
        world_width = world_max_x - world_min_x
        world_height = world_max_y - world_min_y
        
        scale_x = world_width / width
        scale_y = world_height / height
        
        print(f"Image dimensions: {width}x{height}")
        print(f"World bounds: X({world_min_x:.6f}, {world_max_x:.6f}), Y({world_min_y:.6f}, {world_max_y:.6f})")
        print(f"Scale factors: X={scale_x:.8f}, Y={scale_y:.8f}")
        
        return {
            'scale_x': scale_x,
            'scale_y': scale_y,
            'offset_x': world_min_x,
            'offset_y': world_min_y,
            'world_bounds': (world_min_x, world_min_y, world_max_x, world_max_y)
        }
    def extract_room_contours(self, masks):
        """Extract contours from room masks"""
        room_contours = []
        
        for i, mask in enumerate(masks):
            if len(mask.shape) == 3:
                mask = mask[0]  # Take first channel
            
            # Threshold mask
            mask_binary = (mask > 0.5).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(
                mask_binary, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            if contours:
                # Get the largest contour (main room boundary)
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Simplify contour to reduce noise
                epsilon = 0.005 * cv2.arcLength(largest_contour, True)
                simplified_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
                
                # Convert to list of points
                points = simplified_contour.reshape(-1, 2).tolist()
                room_contours.append(points)
                
                print(f"Room {i+1}: {len(points)} boundary points")
            else:
                print(f"Room {i+1}: No contours found")
                room_contours.append([])
        
        return room_contours
    
    def transform_points_to_world(self, image_points, transform_params):
        """Transform image coordinates to world coordinates"""
        world_points = []
        
        for point in image_points:
            x_img, y_img = point
            
            # Transform to world coordinates
            x_world = transform_params['offset_x'] + (x_img * transform_params['scale_x'])
            y_world = transform_params['offset_y'] + ((transform_params['offset_y'] + transform_params['scale_y'] * len(image_points)) - y_img) * transform_params['scale_y']
            
            world_points.append([x_world, y_world])
        
        return world_points
    
    def create_room_geometries_wkt(self, room_contours, transform_params):
        """Create WKT geometries for detected rooms"""
        room_geometries = []
        
        for i, contour in enumerate(room_contours):
            if len(contour) < 3:  # Need at least 3 points for a polygon
                print(f"Room {i+1}: Insufficient points for polygon")
                continue
            
            # Transform to world coordinates
            world_contour = self.transform_points_to_world(contour, transform_params)
            
            # Ensure polygon is closed
            if world_contour[0] != world_contour[-1]:
                world_contour.append(world_contour[0])
            
            # Create WKT polygon string
            coords_str = ', '.join([f"{pt[0]:.8f} {pt[1]:.8f}" for pt in world_contour])
            wkt_polygon = f"POLYGON(({coords_str}))"
            
            # Calculate area using Shapely
            try:
                poly = wkt.loads(wkt_polygon)
                area = poly.area
                centroid = poly.centroid
                wkb_hex = self.polygon_to_wkb_hex(wkt_polygon)
                
                room_geometry = {
                    'room_id': i + 1,
                    'wkt_geometry': wkt_polygon,
                    'wkb_hex_geometry': wkb_hex,
                    'area_world_units': area,
                    'centroid_x': centroid.x,
                    'centroid_y': centroid.y,
                    'num_vertices': len(world_contour) - 1,  # Exclude closing point
                    'image_contour': contour,
                    'world_contour': world_contour
                }
                
                room_geometries.append(room_geometry)
                print(f"Room {i+1}: Area = {area:.2f} sq units, Centroid = ({centroid.x:.6f}, {centroid.y:.6f})")
                
            except Exception as e:
                print(f"Room {i+1}: Error creating geometry - {e}")
                continue
        
        return room_geometries
    
    def extract_geometries(self, image_path, external_geometry_wkt, output_path=None):
        """Main function to extract room geometries"""
        print("=" * 60)
        print("ROOM GEOMETRY EXTRACTION")
        print("=" * 60)
        
        # Step 1: Detect rooms
        print("\n1. Detecting rooms...")
        results = self.detect_rooms(image_path)
        
        if results['num_rooms'] == 0:
            print("No rooms detected!")
            return None
        
        # Step 2: Parse external geometry
        print("\n2. Parsing external geometry...")
        external_coords = self.parse_external_geometry_wkb(external_geometry_wkt)
        if external_coords is None:
            print("Failed to parse external geometry!")
            return None
        
        # Step 3: Calculate transformation
        print("\n3. Calculating coordinate transformation...")
        transform_params = self.image_to_world_transform(results['image_shape'], external_coords)
        
        # Step 4: Extract room contours
        print("\n4. Extracting room contours...")
        room_contours = self.extract_room_contours(results['masks'])
        
        # Step 5: Create world geometries
        print("\n5. Creating world coordinate geometries...")
        room_geometries = self.create_room_geometries_wkt(room_contours, transform_params)
        
        # Step 6: Compile results
        extraction_results = {
            'total_rooms_detected': len(room_geometries),
            'external_geometry_wkt': external_geometry_wkt,
            'image_path': image_path,
            'image_dimensions': results['image_shape'],
            'coordinate_transformation': transform_params,
            'room_geometries': room_geometries,
            'detection_confidence_threshold': self.confidence_threshold
        }
        
        # Step 7: Save results
        if output_path:
            print(f"\n6. Saving results to {output_path}...")
            with open(output_path, 'w') as f:
                json.dump(extraction_results, f, indent=2)
            print(f"Results saved successfully!")
        
        # Print summary
        print("\n" + "=" * 60)
        print("EXTRACTION SUMMARY")
        print("=" * 60)
        print(f"Total rooms detected: {extraction_results['total_rooms_detected']}")
        print(f"Image processed: {os.path.basename(image_path)}")
        
        for room in room_geometries:
            print(f"  Room {room['room_id']}: {room['num_vertices']} vertices, Area = {room['area_world_units']:.2f}")
        
        if output_path:
            print(f"\nDetailed results saved to: {output_path}")
        
        return extraction_results

def main():
    parser = argparse.ArgumentParser(description='Extract room geometries from floor plan')
    parser.add_argument('--model_path', required=True, help='Path to trained model weights (.pth file)')
    parser.add_argument('--image_path', required=True, help='Path to input floorplan image')
    parser.add_argument('--external_geometry', required=True, help='External geometry in WKT format')
    parser.add_argument('--output_file', required=True, help='Output JSON file for geometries')
    parser.add_argument('--confidence', type=float, default=0.7, help='Confidence threshold (0.0-1.0)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return
    
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    try:
        # Initialize extractor
        extractor = RoomGeometryExtractor(args.model_path, args.confidence)
        
        # Extract geometries
        results = extractor.extract_geometries(
            args.image_path, 
            args.external_geometry, 
            args.output_file
        )
        
        if results:
            print(f"\n Geometry extraction completed successfully!")
            print(f"{results['total_rooms_detected']} rooms extracted")
            print(f" Results saved to: {args.output_file}")
        else:
            print("Geometry extraction failed!")
    
    except Exception as e:
        print(f"Error during extraction: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()