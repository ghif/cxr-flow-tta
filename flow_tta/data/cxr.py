"""CheXpert sample dataset loader ported from CRL-for-CXR-Classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from skimage.io import imread
from torch.utils.data import Dataset
from tqdm import tqdm


class CXRDataset(Dataset):
    """Dataset for CheXpert sample CSVs and preprocessed 224x224 PNGs."""

    def __init__(
        self,
        csv_file_img,
        image_size,
        img_data_dir,
        augmentation=False,
        pseudo_rgb=True,
        use_cache=False,
        nsamples=2,
        invariant_sampling=False,
        protected_race_set=[0, 1, 2],
        protected_label="race_label",
        disease_name="Pleural Effusion",
    ):
        self.data = pd.read_csv(csv_file_img)
        self.image_size = image_size
        self.do_augment = augmentation
        self.pseudo_rgb = pseudo_rgb
        self.invariant_sampling = invariant_sampling
        self.use_cache = use_cache
        self.protected_race_set = protected_race_set
        self.protected_label = protected_label
        self.nsamples = nsamples
        self.disease_name = disease_name

        self.labels = ["No Finding", self.disease_name]
        data_mask = (
            (self.data[self.labels[0]] == 1) | (self.data[self.labels[1]] == 1)
        ) & ~((self.data[self.labels[0]] == 1) & (self.data[self.labels[1]] == 1))
        self.data = self.data[data_mask].reset_index()

        sex_maps = {"Male": 0, "Female": 1}
        self.data["sex_label"] = self.data["sex"].apply(lambda x: sex_maps[x])

        view_maps = {"AP": 0, "PA": 1}
        view_col = "ViewPosition" if "ViewPosition" in self.data.columns else "AP/PA"
        self.data["view_label"] = self.data[view_col].apply(lambda x: view_maps[x])

        labels_mask = self.data[self.disease_name] == 1
        self.data["label"] = labels_mask.astype(int)

        self.augment = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply(transforms=[T.RandomAffine(degrees=15, scale=(0.9, 1.1))], p=0.5),
        ])

        if self.invariant_sampling:
            protected_race_attributes = np.unique(self.data[self.protected_label].values)
            protected_race_counts = np.ones_like(protected_race_attributes)
            self.attribute_wise_samples = {}
            for race in np.unique(protected_race_attributes):
                self.attribute_wise_samples[race] = {}
                protected_race_counts[race] = np.sum(1.0 * (self.data[self.protected_label].values == race))
            self.protected_race_probs = protected_race_counts / np.sum(protected_race_counts)
            self.label_list = []

        img_root = Path(img_data_dir)
        self.samples = []
        for idx in tqdm(range(len(self.data)), desc="Loading Data"):
            img_path = str(img_root / str(self.data.loc[idx, "path_preproc"]))
            img_label_disease = self.data.loc[idx, "label"]
            img_label_race = int(self.data.loc[idx, self.protected_label])
            if img_label_race not in self.protected_race_set:
                continue

            sample = {
                "image_path": img_path,
                "label": img_label_disease,
                "invariant_attribute": img_label_race,
            }
            self.samples.append(sample)

            if self.invariant_sampling:
                disease_key = str(img_label_disease)
                if disease_key not in self.attribute_wise_samples[img_label_race]:
                    self.attribute_wise_samples[img_label_race][disease_key] = []
                self.attribute_wise_samples[img_label_race][disease_key].append(sample)
                if disease_key not in self.label_list:
                    self.label_list.append(disease_key)

        if self.invariant_sampling:
            self.label_count = {}
            for race in self.attribute_wise_samples:
                for disease in self.attribute_wise_samples[race]:
                    self.label_count[disease] = len(self.attribute_wise_samples[race][disease])

        if self.use_cache:
            self.cache = {}

    def __len__(self):
        return int(len(self.samples))

    def getitem_inv(self, item):
        samples = self.get_samples(item)
        images, labels_disease, labels_race = [], [], []
        for sample in samples:
            image = sample["image"].unsqueeze(0)
            label_disease = torch.tensor(sample["label"])
            label_race = torch.tensor(sample["invariant_attribute"])
            if self.do_augment:
                image = self.augment(image)
            if self.pseudo_rgb:
                image = image.repeat(3, 1, 1)
            images.append(image.unsqueeze(0))
            labels_disease.append(label_disease)
            labels_race.append(label_race.unsqueeze(0))
        return {
            "image": torch.cat(images, 0),
            "label": torch.tensor(labels_disease),
            "invariant_attribute": torch.cat(labels_race, 0),
        }

    def getitem(self, item):
        sample = self.get_sample(item)
        image = sample["image"].unsqueeze(0)
        label_disease = torch.tensor(sample["label"])
        label_race = torch.tensor(sample["invariant_attribute"])
        if self.do_augment:
            image = self.augment(image)
        if self.pseudo_rgb:
            image = image.repeat(3, 1, 1)
        return {
            "image": image,
            "label": label_disease,
            "invariant_attribute": label_race,
        }

    def __getitem__(self, item):
        return self.getitem_inv(item) if self.invariant_sampling else self.getitem(item)

    def get_sample(self, item):
        sample = self.samples[item]
        image = self.cache.get(sample["image_path"]) if self.use_cache else None
        if image is None:
            image = self._read_image(sample["image_path"])
            if self.use_cache:
                self.cache[sample["image_path"]] = image
        return {
            "image": image,
            "label": sample["label"],
            "invariant_attribute": sample["invariant_attribute"],
        }

    def get_samples(self, item):
        diseases = np.array(list(self.label_count.keys()))
        disease = np.random.choice(diseases, size=1)[0]
        race = np.random.choice(self.protected_race_set, self.nsamples)
        info = []
        for si in range(self.nsamples):
            sample = np.random.choice(self.attribute_wise_samples[race[si]][disease])
            image = self.cache.get(sample["image_path"]) if self.use_cache else None
            if image is None:
                image = self._read_image(sample["image_path"])
                if self.use_cache:
                    self.cache[sample["image_path"]] = image
            info.append({
                "image": image,
                "label": sample["label"],
                "invariant_attribute": sample["invariant_attribute"],
            })
        return info

    def _read_image(self, image_path):
        return torch.from_numpy(imread(image_path).astype(np.float32))
