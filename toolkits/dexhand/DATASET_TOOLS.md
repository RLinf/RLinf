# Reward Dataset Review and Crop Tools

Run these tools from the repository root. They work on files only and do not start Ray, a robot, or a reward model. The review window needs a desktop session and OpenCV built with GUI support; `--dry-run` and cropping also run on headless nodes.

## Camera names

Online reward collection names the enabled cameras in the order of the robot's `camera_serials`, looking each serial up in `override_cfg.camera_names`; a camera without a name becomes `wrist_1`, `wrist_2`, and so on. Names that Hydra's dictionary merge keeps for serials that are no longer enabled are ignored. The reward model's `camera_keys` must use these names, and multi-view samples store their views in `camera_keys` order (`[V, H, W, 3]`, uint8 RGB).

## 1. Review labeled frames

Review the raw `episode_*.pt` files, then split them again:

```bash
python -m toolkits.dexhand.review_classifier_data \
  --input logs/dexhand_frames/raw_reward_episodes \
  --output-dir logs/reviewed_reward
```

`--input` also accepts existing `train.pt` / `val.pt` files or a quoted glob. The tool reads `RewardDatasetPayload` files (`images`, `labels`, `metadata`): multi-view `[V, H, W, 3]` samples and single-view HWC or CHW samples.

| Key | Action |
| --- | --- |
| `n` / Right, `p` / Left | Next or previous frame |
| `g`, `b` | Keep or discard the frame, then move to the next one |
| `1`, `2`, `0` | Show only label 1, only label 0, or all frames |
| `s` | Save after confirmation |
| `q` / Esc | Quit; asks whether to save unsaved changes |

The views are shown side by side in metadata order. The banner shows the stored label (`SUCCESS (label=1)` in green or `FAILURE (label=0)` in red), not a model prediction. Frames you do not review are kept, and reviewing never changes a label.

Each save writes `review_<time>/` under `--output-dir` with the original file names, and filters `step_ids` and `episode_ids` to the kept frames. It also writes `review.json` and PNG previews of the kept frames under `images/<success|failure>/view_<index>/`, where the index follows the metadata camera order. `--no-export-images` skips the PNGs.

`--replace-inputs` backs up every input to `review_backup_<time>/` and then overwrites the inputs. `--dry-run` only validates the data and logs the label counts.

## 2. Crop reward or demo data

Edit [config/classifier_crop.yaml](config/classifier_crop.yaml) and give each camera a normalized `[top, left, bottom, right]` region. With `coordinates: stored`, regions are relative to the stored image. The default config keeps the full image.

```yaml
coordinates: stored
cameras:
  wrist_1:
    crop: [0.2, 0.1, 0.9, 0.8]
  global:
    crop: [0.0, 0.0, 1.0, 1.0]
```

Crop reviewed reward data:

```bash
python -m toolkits.dexhand.crop_classifier_data \
  --data-dir logs/reviewed_reward/review_<time> \
  --output-dir logs/cropped_reward \
  --crop-config toolkits/dexhand/config/classifier_crop.yaml
```

Crop demos by passing the camera names with the main camera first. The other cameras map to `extra_view_images` in name order, as `RealWorldEnv` stores them:

```bash
python -m toolkits.dexhand.crop_classifier_data \
  --data-dir logs/dexhand_demos/demos \
  --output-dir logs/cropped_demos \
  --crop-config toolkits/dexhand/config/classifier_crop.yaml \
  --camera-keys wrist_1 global
```

Supported files are reward `.pt` payloads, replay-buffer trajectory `.pt` files with `curr_obs` / `next_obs`, and `CollectEpisode` `.pkl` episodes with `observations`. Each crop is resized back to the stored size with OpenCV bilinear interpolation, so dtype, view order, frame count, labels, actions, and states stay the same. Other files, such as `trajectory_index.json`, are copied unchanged, and `crop_manifest.json` records the crop. Reward metadata also records it under `preprocessing.offline_crops`. Copied PNG previews still show the uncropped images; run the review tool again to export new ones.

The output directory must be absent or empty and must not overlap the input. `--dry-run` validates every file without writing. Inputs are never modified, and a failure publishes no partial output.

### Raw camera coordinates

The env crops and resizes frames before storing them, so a region in raw camera pixels does not apply to stored images directly. Use `coordinates: raw` with `source_region`, the part of the raw frame that the stored image shows, and the new `crop` in raw coordinates:

```yaml
coordinates: raw
cameras:
  wrist_1:
    source_region: [0.0, 0.125, 1.0, 0.875]
    crop: [0.25, 0.3125, 0.75, 0.6875]
```

This `source_region` is the centered square of a 640x480 frame. The tool converts the crop to stored coordinates and rejects a crop that reaches outside `source_region`, since those pixels were never stored. Keep the online `override_cfg.camera_crop_regions` (keyed by camera serial, in raw coordinates) consistent with the offline crop so training and deployment see the same view.

## 3. Split into train and val

Split reviewed or cropped `episode_*.pt` files again with `rlinf.data.reward_collection.split_reward_episodes`, which writes `train.pt` and `val.pt`:

```python
from rlinf.data.reward_collection import split_reward_episodes

split_reward_episodes(
    ["logs/cropped_reward_a", "logs/cropped_reward_b"],
    "logs/processed_reward",
    val_split=0.2,
    seed=42,
)
```

Several directories can be split together if they share `camera_keys` and `preprocessing` (including crops). Episodes from different directories get unique IDs, and `metadata.episode_sources` maps each ID to its source file and original `episode_id`. By default the split keeps every episode in one split and both splits must contain both labels, so `val_split` is a fraction of episodes, not frames. If reviewing removed too many frames, collect more episodes.

`split_by="frame"` instead draws about `val_split` of the frames of each label for validation, keeping every view of a frame together; each label needs at least two frames. Neighboring frames of one episode can then land in both splits, so validation accuracy no longer measures generalization to new episodes.
