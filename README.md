# From Alignment to Fusion in 3D Vision-Language

Train and evaluate Align2Fusion on SceneVerse. Stage 1 trains 3D instance segmentation. Stage 2 trains a shared model for 3D visual grounding, question answering, and object captioning. Triple Alignment coordinates point, voxel, and multi-view image features. Orthogonal Fusion combines modality-specific features for each query.

## 🛠️ Installation

Use Python 3.10, an NVIDIA GPU, and a CUDA 12.1 toolchain with `nvcc`. Run the commands from the repository root.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
(cd modules/third_party/pointnet2 && python setup.py install)
export PYTHONPATH="$PWD/data/datasets/volumentations/src${PYTHONPATH:+:$PYTHONPATH}"
```

Build MinkowskiEngine 0.5.4 with CUDA support using the same PyTorch and CUDA versions. See the [MinkowskiEngine installation guide](https://github.com/NVIDIA/MinkowskiEngine#installation).

## 📦 Prepare data

1. Download the [SceneVerse base data](https://github.com/scene-verse/sceneverse?tab=readme-ov-file). Set `data.scene_verse_base` to the extracted root containing the dataset folders, including `ScanNet/`.
2. Download the [segment-level auxiliary data](https://drive.google.com/drive/folders/1em0G5S4aH4lCIfnjLxyFO3DV3Rwuwnqh?usp=share_link). Set `data.scene_verse_aux` to the extracted root containing the segment IDs, segment features, and metadata.
3. Download the [predicted masks and object-level features](https://drive.google.com/drive/folders/12BjbhXzV7lON4X0tx3e7DdvZHhI1Q1f2?usp=share_link). Set `data.scene_verse_pred` to the extracted root for these files.

The configs use this layout by default.

```text
datasets/
├── ScanNet/
├── scene_verse_aux/
└── scene_verse_pred/
```

If the same layout is stored elsewhere, set `SCENEVERSE_ROOT` to its absolute path. For three separate roots, set the following values in the YAML config you run or pass them as command-line overrides.

```yaml
data:
  scene_verse_base: /path/to/sceneverse_base
  scene_verse_aux: /path/to/scene_verse_aux
  scene_verse_pred: /path/to/scene_verse_pred
```

## Prepare checkpoints and evaluation tools

For a fresh Stage 2 run, download the [PointNet++ tokenizer weights](https://drive.google.com/drive/folders/1KSu2z9cOMocQg5yYKUTlk0TlDwJZQMKs?usp=share_link) and set `POINTNET_WEIGHTS` to the checkpoint file. Stage 2 also loads the CLIP and T5 models through Hugging Face on first use.

```bash
export POINTNET_WEIGHTS=/path/to/pointnet_checkpoint.pth
```

To warm-start Stage 2 training with the [compatible upstream initialization weights](https://drive.google.com/drive/folders/1MDt9yaco_TllGfqqt76UOxMV1JMMVsji?usp=share_link), append `pretrain_ckpt_path=/path/to/stage2_initializer` to the Stage 2 training command. The loader accepts a weight file or a directory containing `pytorch_model*.bin`. Use a checkpoint trained with the Align2Fusion configuration for the evaluation commands below.

The default Stage 2 run evaluates Scan2Cap. Install Java, unpack [METEOR 1.5](https://www.cs.cmu.edu/~alavie/METEOR/download/meteor-1.5.tar.gz), and keep the archive's `data/paraphrase-en.gz` alongside the jar in its original directory structure.

```bash
export METEOR_JAR=/path/to/meteor-1.5/meteor-1.5.jar
python -m nltk.downloader punkt
```

## 🚀 Training

### Stage 1 · 3D instance segmentation

Train with ground-truth masks first, then use that checkpoint to initialize the segmentation run.

```bash
python run.py --config-name instseg_sceneverse_gt \
  exp_dir=outputs/stage1_gt
python run.py --config-name instseg_sceneverse \
  exp_dir=outputs/stage1 \
  pretrain_ckpt_path=outputs/stage1_gt/ckpt/best.pth
```

### Stage 2 · 3D vision-language tasks

Stage 2 uses the prepared object-level data and the PointNet++ weights configured above.

```bash
python run.py --config-name unified_tasks_sceneverse \
  exp_dir=outputs/stage2
```

To resume a run, pass `resume=true` and its original `exp_dir`. For four GPUs, replace `python run.py` with `accelerate launch --multi_gpu --num_processes 4 run.py` and add `num_gpu=4`. Set `dataloader.batchsize` per GPU and adjust `solver.gradient_accumulation_steps` for the target effective batch size.

## 📊 Inference and evaluation

```bash
python run.py --config-name instseg_sceneverse mode=test eval.save=true \
  exp_dir=outputs/stage1_eval \
  pretrain_ckpt_path=outputs/stage1/ckpt/best.pth

python run.py --config-name unified_tasks_sceneverse mode=test \
  exp_dir=outputs/stage2_eval \
  pretrain_ckpt_path=outputs/stage2/ckpt/best.pth
```

Append `'data.test=[Multi3DReferSceneVerse]'` to evaluate only Multi3DRefer. Evaluation artifacts are saved under `<exp_dir>/eval_results/` when `eval.save=true`.

## License and acknowledgements

See [LICENSE](LICENSE) for the MIT license and upstream copyright notice. We thank the [PQ3D contributors](https://github.com/PQ3D/PQ3D) for their open-source implementation.
