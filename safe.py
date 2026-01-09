import os
import shutil

# Paths
IMAGE_DIR = r"C:\Users\ACER\Downloads\fast\dataset\train\images"
XML_DIR = r"C:\Users\ACER\Downloads\fast\dataset\train\annotations"
EXTRA_DIR = r"C:\Users\ACER\Downloads\fast\dataset\train\extra"

# Create extra folder if not exists
os.makedirs(EXTRA_DIR, exist_ok=True)

# Get filenames without extension
image_files = {
    os.path.splitext(f)[0]: f
    for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
}

xml_files = {
    os.path.splitext(f)[0]: f
    for f in os.listdir(XML_DIR)
    if f.lower().endswith(".xml")
}

# ---------------------------
# Image present, XML missing
# ---------------------------
for name, img_file in image_files.items():
    if name not in xml_files:
        src = os.path.join(IMAGE_DIR, img_file)
        dst = os.path.join(EXTRA_DIR, img_file)
        shutil.move(src, dst)
        print(f"Moved IMAGE -> {img_file}")

# ---------------------------
# XML present, Image missing
# ---------------------------
for name, xml_file in xml_files.items():
    if name not in image_files:
        src = os.path.join(XML_DIR, xml_file)
        dst = os.path.join(EXTRA_DIR, xml_file)
        shutil.move(src, dst)
        print(f"Moved XML -> {xml_file}")

print("✅ Done! Extra files moved successfully.")
