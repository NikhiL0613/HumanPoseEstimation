# training/dataset.py
import os
import json
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

class COCOKeypointsDataset(Dataset):
    """Real COCO Keypoints dataset."""

    def __init__(self, root_dir, split="train2017", image_size=(256, 192), augment=False, return_crop_size=False):
        self.root_dir = root_dir
        self.return_crop_size = return_crop_size  # evaluation needs it to measure error in real pixels
        self.image_dir = os.path.join(root_dir, split)
        self.image_size = image_size
        self.augment = augment

        ann_file = os.path.join(root_dir, "annotations", f"person_keypoints_{split}.json")
        print(f"Loading annotations from {ann_file}...")
        with open(ann_file, 'r') as f:
            coco_data = json.load(f)

        self.images = {img['id']: img for img in coco_data['images']}

        self.annotations = [
            ann for ann in coco_data['annotations']
            if ann['num_keypoints'] >= 5
            and ann['iscrowd'] == 0
            and ann['bbox'][2] > 30
            and ann['bbox'][3] > 30
        ]

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        print(f"Loaded {len(self.annotations)} person annotations from {split}")

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_info = self.images[ann['image_id']]

        img_path = os.path.join(self.image_dir, img_info['file_name'])
        image = cv2.imread(img_path)
        if image is None:
            return self.__getitem__((idx + 1) % len(self))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        x, y, w, h = ann['bbox']
        x, y, w, h = int(x), int(y), int(w), int(h)

        pad_x = int(w * 0.15)
        pad_y = int(h * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)

        person_img = image[y1:y2, x1:x2]
        if person_img.size == 0:
            return self.__getitem__((idx + 1) % len(self))

        kps = np.array(ann['keypoints']).reshape(-1, 3)
        orig_h, orig_w = person_img.shape[:2]

        normalized_kps = np.zeros((17, 2), dtype=np.float32)
        visibility = np.zeros(17, dtype=np.float32)

        for i in range(17):
            if kps[i, 2] > 0:
                normalized_kps[i, 0] = np.clip((kps[i, 0] - x1) / orig_w, 0, 1)
                normalized_kps[i, 1] = np.clip((kps[i, 1] - y1) / orig_h, 0, 1)
                visibility[i] = 1.0

        # Data augmentation: random horizontal flip
        if self.augment and np.random.random() > 0.5:
            person_img = np.fliplr(person_img).copy()
            normalized_kps[:, 0] = 1.0 - normalized_kps[:, 0]
            swap_pairs = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]
            for l, r in swap_pairs:
                normalized_kps[l], normalized_kps[r] = normalized_kps[r].copy(), normalized_kps[l].copy()
                visibility[l], visibility[r] = visibility[r], visibility[l]

        image_tensor = self.transform(person_img)
        keypoints_tensor = torch.FloatTensor(normalized_kps)
        visibility_tensor = torch.FloatTensor(visibility)

        if self.return_crop_size:
            return image_tensor, keypoints_tensor, visibility_tensor, torch.FloatTensor([orig_w, orig_h])
        return image_tensor, keypoints_tensor, visibility_tensor


if __name__ == "__main__":
    dataset = COCOKeypointsDataset(root_dir="data/raw", split="train2017", augment=True)
    print(f"\nTotal training samples: {len(dataset)}")
    img, kps, vis = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Keypoints shape: {kps.shape}")
    print(f"Visible joints: {int(vis.sum())}/17")
    
    val_dataset = COCOKeypointsDataset(root_dir="data/raw", split="val2017")
    print(f"Total validation samples: {len(val_dataset)}")
