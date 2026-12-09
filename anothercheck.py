import os
import re

def find_missing_images(folder_path, total_expected=1600):
    # Regex to match numbers before .jpg or .png
    pattern = re.compile(r"(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
    
    # Store all found numbers
    found_numbers = set()

    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            found_numbers.add(int(match.group(1)))
    
    # Find missing numbers
    missing = [i for i in range(1, total_expected + 1) if i not in found_numbers]

    # Print results
    print(f"Total images found: {len(found_numbers)}")
    print(f"Missing images: {len(missing)}")
    if missing:
        print("Missing numbers:", missing)
    else:
        print("No images missing! You're all set ✅")

# Example usage
folder = r"C:\\Ridhima\\aipoc-new\\data\\images"
find_missing_images(folder)