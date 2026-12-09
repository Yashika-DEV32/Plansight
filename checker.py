import os
import json

def check_json_and_images(json_dir, img_dir, img_exts=(".jpg", ".jpeg", ".png")):
    parsed_files = []
    skipped_files = []
    missing_images = []
    extra_images = []

    # Collect all image base names (without extension)
    image_basenames = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(img_exts)}

    for f in os.listdir(json_dir):
        if f.endswith(".json"):
            file_path = os.path.join(json_dir, f)
            base_name = os.path.splitext(f)[0]

            try:
                with open(file_path, "r", encoding="utf-8") as fp:
                    data = json.load(fp)

                if "shapes" in data and len(data["shapes"]) > 0:
                    if base_name in image_basenames:
                        parsed_files.append(f)
                    else:
                        missing_images.append(f"{f} - NO corresponding image found")
                else:
                    skipped_files.append(f"{f} - no shapes/empty")

            except Exception as e:
                skipped_files.append(f"{f} - error: {e}")

    # Check for images that don’t have a JSON
    json_basenames = {os.path.splitext(f)[0] for f in os.listdir(json_dir) if f.endswith(".json")}
    for img in image_basenames:
        if img not in json_basenames:
            extra_images.append(img)

    print("="*70)
    print(f" Total JSON files: {len(json_basenames)}")
    print(f" Total images: {len(image_basenames)}")
    print(f" Successfully paired JSON+Image: {len(parsed_files)}")
    print(f" Skipped JSON (invalid/empty): {len(skipped_files)}")
    print(f" JSON with no image: {len(missing_images)}")
    print(f" Images with no JSON: {len(extra_images)}")
    print("="*70)

    if skipped_files:
        print("\n⚠️ Skipped JSON files:")
        for s in skipped_files:
            print(" -", s)

    if missing_images:
        print("\n⚠️ JSON without images:")
        for m in missing_images:
            print(" -", m)

    if extra_images:
        print("\n⚠️ Images without JSON:")
        for e in extra_images:
            print(" -", e)

    if not (skipped_files or missing_images or extra_images):
        print("\n✅ All JSON files matched perfectly with images!")

if __name__ == "__main__":
    json_dir = r"C:\Ridhima\aipoc-new\data\labelme-annotations"
    img_dir = r"C:\Ridhima\aipoc-new\data\images"
    check_json_and_images(json_dir, img_dir)