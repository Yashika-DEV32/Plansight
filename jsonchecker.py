import os, json
from collections import Counter
from PIL import Image

# ==== TWEAK THESE THRESHOLDS ====
MAX_SIDE = 6000          # flag any image with height or width > this
MAX_AREA = 12_000_000    # flag if H*W > this (e.g., 4000x3000 = 12M)
MAX_INST = 200           # flag images with > this many instances
# ================================

def main(val_json_path, images_dir):
    with open(val_json_path, "r") as f:
        coco = json.load(f)

    images = coco["images"]
    anns = coco["annotations"]

    img_to_anns = {}
    for a in anns:
        img_to_anns.setdefault(a["image_id"], []).append(a)

    inst_hist = Counter()
    suspicious = []

    print(f"[INFO] Scanning {len(images)} images from:", val_json_path)
    for idx, img in enumerate(images):
        file_name = img["file_name"]
        coco_w = img.get("width")
        coco_h = img.get("height")
        path = os.path.join(images_dir, file_name)

        # Load actual image size
        try:
            with Image.open(path) as im:
                act_w, act_h = im.size
        except Exception as e:
            suspicious.append((idx, file_name, "CANNOT_OPEN", str(e)))
            continue

        # Instances
        anns_list = img_to_anns.get(img["id"], [])
        n_inst = len(anns_list)
        inst_hist[n_inst] += 1

        # Checks
        flags = []
        if coco_w is None or coco_h is None:
            flags.append("COCO_H_W_MISSING")
        else:
            if (coco_w, coco_h) != (act_w, act_h):
                flags.append(f"COCO_DIM_MISMATCH(coco={coco_w}x{coco_h}, actual={act_w}x{act_h})")

        if max(act_w, act_h) > MAX_SIDE:
            flags.append(f"HUGE_SIDE({max(act_w,act_h)})")
        if act_w * act_h > MAX_AREA:
            flags.append(f"HUGE_AREA({act_w*act_h})")
        if n_inst > MAX_INST:
            flags.append(f"MANY_INST({n_inst})")

        if flags:
            suspicious.append((idx, file_name, ";".join(flags), f"HxW={act_h}x{act_w}", f"inst={n_inst}"))

    # Summary
    print("\n[SUMMARY]")
    print("Top instance counts:", inst_hist.most_common(10))
    print(f"Suspicious images found: {len(suspicious)}")
    for s in suspicious[:50]:  # print first 50
        print("  ->", s)

    # Optional: write a CSV for convenience
    out_csv = "suspicious_val_images.csv"
    with open(out_csv, "w") as f:
        f.write("index,file,flags,shape,instances\n")
        for s in suspicious:
            f.write(",".join([str(x) for x in s]) + "\n")
    print(f"\nWrote details to: {out_csv}")

if __name__ == "__main__":
    # Example usage:
    # python find_bad_samples.py /path/to/val.json /path/to/images
    import sys
    if len(sys.argv) != 3:
        print("Usage: python find_bad_samples.py VAL_JSON IMAGES_DIR")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])