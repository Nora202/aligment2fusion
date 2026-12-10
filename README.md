# Align2Fusion

Align2Fusion extends [PQ3D](https://github.com/PQ3D/PQ3D) with Triple Alignment (TA) and Orthogonal Fusion (OF). TA adds masked image–point, image–voxel, and point–voxel cosine losses to the training objective. OF applies learned QR-based orthogonal projections and a weighted sum to the modality-specific query updates. The Stage 1 and Stage 2 configurations enable both modules.

## Installation

Use Python 3.10, a CUDA 12.1 toolchain, and an NVIDIA GPU.

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
(cd modules/third_party/pointnet2 && python setup.py install)
export PYTHONPATH="$PWD/data/datasets/volumentations/src${PYTHONPATH:+:$PYTHONPATH}"
```

Install MinkowskiEngine 0.5.4 with CUDA support against the same PyTorch and CUDA toolchain. See the [PQ3D setup instructions](https://github.com/PQ3D/PQ3D#install).

## Data and weights

Download the SceneVerse base, auxiliary, and prediction data from the [PQ3D README](https://github.com/PQ3D/PQ3D#prepare-data). Set `SCENEVERSE_ROOT` to the base directory. The defaults expect `ScanNet`, `scene_verse_aux`, and `scene_verse_pred` under that directory. Use `data.scene_verse_aux` and `data.scene_verse_pred` to override the individual roots.

Stage 2 can initialize from the official Stage 2 checkpoint. For fresh Stage 2 training, set `POINTNET_WEIGHTS` to the PointNet++ tokenizer checkpoint from [PQ3D](https://github.com/PQ3D/PQ3D#prepare-checkpoints). Scan2Cap evaluation requires Java, NLTK Punkt, and METEOR 1.5. Set `METEOR_JAR` to the jar path and keep its `data/paraphrase-en.gz` alongside it under `data/`.

```bash
export SCENEVERSE_ROOT=/path/to/sceneverse
export METEOR_JAR=/path/to/meteor/meteor-1.5.jar
python -m nltk.downloader punkt
```

## Training

```bash
python run.py --config-name instseg_sceneverse_gt exp_dir=outputs/stage1_gt
python run.py --config-name instseg_sceneverse exp_dir=outputs/stage1 pretrain_ckpt_path=outputs/stage1_gt/ckpt/best.pth
python run.py --config-name unified_tasks_sceneverse exp_dir=outputs/stage2 pretrain_ckpt_path=/path/to/official_stage2
```

To resume, run `python run.py resume=true exp_dir=outputs/stage2`. For distributed training, use `accelerate launch --multi_gpu --num_processes 4` in place of `python` and pass `num_gpu=4`. Adjust per-device `dataloader.batchsize` and `solver.gradient_accumulation_steps` for available GPU memory.

## Inference and evaluation

```bash
python run.py --config-name instseg_sceneverse mode=test eval.save=true exp_dir=outputs/stage1_eval pretrain_ckpt_path=outputs/stage1/ckpt/best.pth
python run.py --config-name unified_tasks_sceneverse mode=test exp_dir=outputs/stage2_eval pretrain_ckpt_path=outputs/stage2/ckpt/best.pth
```

Pass `'data.test=[Multi3DReferSceneVerse]'` to evaluate a single Stage 2 dataset. Results are written under `eval_results` in the run directory. To evaluate an official PQ3D checkpoint, set `model.unified_encoder.args.orthogonal_fusion=false` to match its architecture.

## Acknowledgements

This implementation builds on [PQ3D](https://github.com/PQ3D/PQ3D). See [LICENSE](LICENSE) for the original license.
