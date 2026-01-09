import os
import xml.etree.ElementTree as ET
import cv2
import torch
from torch.utils.data import Dataset

CLASSES = [
    "Elephant",
    "Fox",
    "Lion",
    "Tiger",
    "Giraffe",
    "Zebra",
    "Crocodile",
    "Bear",
    "Rhinoceros",
    "Ostrich",
    "Hedgehog",
    "Leopard",
    "Lynx",
    "Cheetah",
    "Human"
]

class VOCDataset(Dataset):
    def __init__(self, image_dir, annotation_dir):
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir

        # ✅ only image files
        self.images = [
            f for f in os.listdir(image_dir)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

    def __len__(self):
        return len(self.images)

    def parse_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):
            name = obj.find("name").text

            if name not in CLASSES:
                continue

            # ✅ correct label mapping
            label = CLASSES.index(name) + 1

            bndbox = obj.find("bndbox")
            xmin = int(bndbox.find("xmin").text)
            ymin = int(bndbox.find("ymin").text)
            xmax = int(bndbox.find("xmax").text)
            ymax = int(bndbox.find("ymax").text)

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        return boxes, labels

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        xml_path = os.path.join(
            self.annotation_dir,
            img_name.rsplit(".", 1)[0] + ".xml"
        )

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        boxes, labels = self.parse_xml(xml_path)

        # ✅ handle images with no annotations
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx])
        }

        return image, target
