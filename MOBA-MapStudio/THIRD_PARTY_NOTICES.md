# Third-party projects and licensing notes

## Ultralytics YOLO (optional backend)

The optional learned detector and integrated tracker are provided by the Ultralytics Python package. Its upstream project offers AGPL-3.0 and enterprise licensing; review the current license terms before distributing this application or using it in a product:

- Project and license: https://github.com/ultralytics/ultralytics
- Tracking API: https://github.com/ultralytics/ultralytics/blob/main/docs/en/modes/track.md
- OC-SORT defaults used as the starting point for `assets/tracking/ocsort_minimap.yaml`: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/ocsort.yaml

The package is optional. It is installed by `setup_and_run.bat` only when `models/moba_minimap.pt` exists. The project does not redistribute Ultralytics source or pretrained weights.

## Algorithm references

- OC-SORT upstream reference implementation: https://github.com/noahcao/OC_SORT (MIT). This project uses the OC-SORT implementation distributed by Ultralytics, not a vendored copy of the upstream repository.
- ByteTrack upstream reference implementation: https://github.com/FoundationVision/ByteTrack (MIT). Ultralytics OC-SORT can use a ByteTrack-style low-confidence association pass; this project does not bundle the standalone ByteTrack repository.
- BoxMOT: https://github.com/mikel-brostrom/boxmot (AGPL-3.0). Researched but not added as a dependency.
- WZ-Agent: https://github.com/QingJ01/WZ-Agent (GPL-3.0). Researched but its source code and model weights are not included or reused.
- HonorOfKings minimap analysis prototype: https://github.com/dayelianxisheng/HonorOfKings. Its repository exposes a small hero-center checkpoint, but no clear repository license or independent-match evaluation was found; neither its source nor checkpoint is included or reused.
- Honor of Kings Minimap dataset: https://universe.roboflow.com/zyhe/honor-of-kings-minimap/dataset/1 (page lists CC BY 4.0). Researched but not downloaded or included. The published split lists only four validation images and no test set; class mapping, source diversity, and the underlying game-image rights need review before reuse.

## Game assets

Hero portraits and other King of Glory / Honor of Kings imagery remain the property of their respective rights holders. The local project is intended for research and demonstration.
