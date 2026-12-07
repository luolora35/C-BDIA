# DAVIS60: 8-frame video editing tasks

A custom research collection of **60 distinct DAVIS sequences**, with **8 consecutive frames per sequence** and **one editing prompt per sequence**. Each of the four categories contains 15 tasks:

| Category | Task IDs | Description |
|---|---|---|
| Style | 001–015 | Watercolor, oil painting, cartoon and pencil styles |
| Object | 016–030 | Object category replacement |
| Attribute | 031–045 | Color or appearance changes |
| Background | 046–060 | Changes to scenery, sky or background content |

This is a newly curated set using FateZero-compatible configurations, **not the original FateZero evaluation set**. It contains inputs and configurations, not generated editing results. It should not be assumed to be the dataset underlying the existing results in the repository's main README.

## Files

- [tasks.csv](tasks.csv): source/target prompts, categories and configuration paths.
- [manifest.json](manifest.json): original frame IDs, crops, split membership and input hashes.
- [config](config): 60 YAML configurations.
- [data](data): 480 original DAVIS JPEG frames.
- [preview](preview): eight-frame strips and category contact sheets.
- [gallery.html](gallery.html): download and open locally to browse all tasks.
- [README_zh.md](README_zh.md): detailed Chinese instructions and experiment protocol.

## Sampling and preprocessing

For a sequence containing N frames, the selected frames start at `floor((N-8)/2)` and are consecutive. The original JPEG bytes are preserved. A fixed square crop is chosen from the union of DAVIS foreground masks over these eight frames and stored as `dataset_config.offset`. Masks are used only for offline crop selection, not passed to the editing model. FateZero's data loader resizes the crop to 512×512.

Defaults: SD1.4, 50 inversion steps and 50 editing steps, CFG 7.5, seed 0. Object replacement uses the same SD1.4 backbone as the other categories; it does not reproduce FateZero's per-video Tune-A-Video shape-editing checkpoints. Attention settings are initial configurations, not tuned or guaranteed successful edits.

## Validate and run

From the repository root:

```bash
python benchmarks/davis60_8f/scripts/validate.py
python benchmarks/davis60_8f/scripts/install_fatezero.py --repo .
python test_fatezero.py --config config/davis60_8f/style/001_style_boxing-fisheye.yaml
```

The existing FateZero environment and local model weights are required. The validation script needs Pillow and PyYAML. The YAML files select the DDIM FateZero pipeline; they do not enable caching by themselves.

The optional `run_suite.py` and `run_one.py` adapters support explicit `ddim`, `bdia`, `cddim` and `cbdia` selections. They were prepared against the December 6 experimental snapshot and check for its scheduler corrections. Their reference source hashes are recorded in [docs/compatible_source_sha256.json](docs/compatible_source_sha256.json). A different repository version may need integration work. They do not download weights or modify repository source files. See the Chinese instructions for command examples.

## Validation status

All 60 tasks passed input-file, hash, YAML and command dry-run checks. All eight-frame strips were visually reviewed. **GPU inference and editing quality have not been validated for this collection.** Run one task per category before a full sweep and retain failures in the evaluation record. The `car-turn` sequence was used in earlier development, so this collection is not a fully unseen test set.

## Attribution and data terms

The images come from [DAVIS 2017 TrainVal](https://davischallenge.org/davis2017/code.html). Preserve the original [DAVIS README and terms](docs/DAVIS_README.md) and [video source credits](docs/DAVIS_SOURCES.md). Dataset images remain subject to their original terms and source-specific conditions; the repository's MIT software license does **not** relicense the images. Please cite DAVIS 2016, DAVIS 2017 and [FateZero](https://github.com/ChenyangQiQi/FateZero) when using this collection.
