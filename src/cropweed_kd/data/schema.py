"""Canonical on-disk layout shared by every dataset: the official PhenoBench layout.

    <root>/<split>/images/<name>.png
                  /semantics/<name>.png          16-bit, values 0..4 (see SemanticClass)
                  /plant_instances/<name>.png    16-bit instance ids, 0 = no plant
                  /leaf_instances/<name>.png     16-bit instance ids, 0 = no leaf
                  /plant_visibility/<name>.png   8-bit, visibility * 255, constant per plant
                  /leaf_visibility/<name>.png    8-bit, visibility * 255, constant per leaf

The bit depths are not a free choice. The official devkit (``phenobench-eval``) reads
every map with ``torchvision.transforms.ToTensor``, which divides 8-bit images by 255 and
keeps 16-bit values as they are. Semantics and instance ids therefore have to be 16-bit,
and visibility has to be 8-bit so that it arrives in [0, 1].
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

SPLITS = ("train", "val", "test")
LABELED_SPLITS = ("train", "val")

IMAGES = "images"
SEMANTICS = "semantics"
PLANT_INSTANCES = "plant_instances"
LEAF_INSTANCES = "leaf_instances"
PLANT_VISIBILITY = "plant_visibility"
LEAF_VISIBILITY = "leaf_visibility"

LABEL_FOLDERS = (SEMANTICS, PLANT_INSTANCES, LEAF_INSTANCES, PLANT_VISIBILITY, LEAF_VISIBILITY)
ALL_FOLDERS = (IMAGES, *LABEL_FOLDERS)

FOLDER_DTYPE: dict[str, np.dtype] = {
    SEMANTICS: np.dtype(np.uint16),
    PLANT_INSTANCES: np.dtype(np.uint16),
    LEAF_INSTANCES: np.dtype(np.uint16),
    PLANT_VISIBILITY: np.dtype(np.uint8),
    LEAF_VISIBILITY: np.dtype(np.uint8),
}


class SemanticClass(IntEnum):
    SOIL = 0
    CROP = 1
    WEED = 2
    PARTIAL_CROP = 3  # crop plant with less than 50% of its pixels inside the tile
    PARTIAL_WEED = 4


# Label strings used by the FiftyOne export for plant detections.
PLANT_LABEL_TO_SEMANTIC: dict[str, SemanticClass] = {
    "crop": SemanticClass.CROP,
    "weed": SemanticClass.WEED,
    "partial_crop": SemanticClass.PARTIAL_CROP,
    "partial_weed": SemanticClass.PARTIAL_WEED,
}

# Canonical three-class space used for training across datasets.
CANONICAL_CLASSES = ("soil", "crop", "weed")
