# Notes2LaTeX OCR

Notes2LaTeX is an open-source PyTorch project for transcribing handwritten math notes in Russian. It treats a line of Cyrillic text and mathematical notation as a single sequence, so each formula stays where it belongs in the sentence.

**Example training pair** · The line below asks the reader to prove that a series converges.

![A Russian math exercise followed by a sum from n equals one to infinity of nine divided by n cubed plus one](docs/examples/series.png)

```latex
Доказать сходимость ряда $\sum_{n=1}^{\infty} \frac{9}{n^3 + 1}$.
```

The [synthetic data generator](generate_synthetic.py) produced this image from the reference text above. It illustrates the training format. Model predictions depend on the checkpoint.

> **Project status** — The repository includes the recognizer, training and evaluation scripts, and a separate tool for splitting pages into lines. Trained weights and tokenizer files are not bundled. You can [check the model](#quick-start) and [generate samples](#generate-sample-lines) on CPU without them.

[Transcribe lines](#transcribe-lines) · [Train from scratch](#train-from-scratch) · [Evaluate a checkpoint](#evaluate-a-checkpoint) · [Contribute](#contributing)

## Quick start

These commands use Python 3.12 and Bash on Linux. Run the remaining commands from the repository root.

```bash
git clone https://github.com/treltalex4/notes2latex-ocr.git
cd notes2latex-ocr
python3.12 -m venv .venv
source .venv/bin/activate
```

Choose one installation path.

**CPU** — Install the packages needed for the examples below.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib tqdm pillow nltk rapidfuzz albumentations pdf2image
```

**NVIDIA GPU** — [requirements.txt](requirements.txt) pins PyTorch `2.10.0+cu130` for CUDA 13.0.

```bash
python -m pip install -r requirements.txt
```

Run a forward and backward pass with random inputs. This checks the model implementation without downloading a dataset.

```bash
python -m model.model
```

Look for `Shape: torch.Size([2, 30, 1000])` and `Backward OK`.

## Generate sample lines

The generator combines Russian text and formulas using 292 templates across eight categories. It can also use handwriting fonts with Cyrillic support. You can inspect the images and their labels before starting a training run.

Rendering uses XeLaTeX with `fontspec`, `varwidth` and `preview`, plus Poppler and the CMU Serif font. On Debian or Ubuntu, install them with the following command.

```bash
sudo apt install texlive-xetex texlive-latex-extra preview-latex-style poppler-utils fonts-cmu
```

Generate a small dataset and inspect two examples before and after augmentation.

```bash
python generate_synthetic.py --count 32 --workers 1
python test_pipeline.py --n 2 --skip im2latex handwritten unimer
```

| Path | Contents |
| --- | --- |
| `data_synthetic/images/` | Rendered line images |
| `data_synthetic/labels.json` | Reference text for each filename |
| `test/synthetic/` | Clean and augmented versions of the same lines |

To add handwriting fonts, place Cyrillic TTF or OTF files in `fonts/handwritten/` and install the LaTeX package `mathastext`. The generator can run with printed fonts alone.

## Transcribe lines

Use a trained `.pth` checkpoint and the **matching `tokenizer.json`**. The tokenizer maps output IDs back to text. Rebuilding it can change the meaning of those IDs even if the vocabulary size stays the same. If you need both files, see [Train from scratch](#train-from-scratch).

Place one line per image in `test_lines/`. Supported formats include PNG, JPEG, WebP, BMP and TIFF. The CLI uses the [rendering dependencies](#generate-sample-lines) above to preview the predicted LaTeX.

```bash
python predict.py --mode folder --input test_lines/ \
  --checkpoint checkpoints/best_pretrain.pth \
  --tokenizer data_cache/tokenizer.json
```

Open `test_lines/results/` to review the input, predicted text and rendered output in one PNG per line. If the predicted LaTeX fails to compile, the PNG still shows the text. The CLI does not write a standalone `.tex` file.

By default, the script sorts filenames and processes the first ten using beam search. Use `--n 1` to inspect a single line or `--decoder greedy` for a faster check.

<details>
<summary>Get editable LaTeX directly in Python</summary>

Save an image as `test_lines/line.png`. This example prints the prediction without invoking XeLaTeX or Poppler.

```python
import torch
from config import load_config
from data.preprocess import preprocess_image
from data.tokenizer import LaTeXTokenizer
from model.model import Notes2LaTeX
from predict import decode_one

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = load_config()
tok = LaTeXTokenizer.load("data_cache/tokenizer.json")
model = Notes2LaTeX(cfg, tok.vocab_size)
state = torch.load("checkpoints/best_pretrain.pth", map_location="cpu")
model.load_state_dict(state["model_state_dict"])
model.to(device).eval()

image = preprocess_image("test_lines/line.png", cfg.target_height, cfg.max_width)
if image is None:
    raise FileNotFoundError("Could not read test_lines/line.png")
print(decode_one(model, image, tok, cfg, device, decoder="greedy"))
```

</details>

<details>
<summary>Start from a full notebook page</summary>

The [line detector](labeling/slicer.py) needs a separate YOLO model trained to locate lines. Place its weights in `labeling/yolo_models/best.pt`. Install Ultralytics separately.

```bash
python -m pip install ultralytics
python -m labeling.slicer --input page.jpg --output test_lines/page \
  --model best.pt --device cpu
```

Check the bounding boxes and reading order in `test_lines/page/debug/`. Then run the transcription command with `--input test_lines/page/crops/`. Increase `--n` for pages with more than ten lines.

</details>

## Train from scratch

The [encoder](model/encoder.py) uses a convolutional network to turn each line into a sequence of visual features. A Transformer processes the sequence, and the [decoder](model/decoder.py) generates text and LaTeX one token at a time. Training examples use `$...$` for inline math and `$$...$$` for display math.

### Prepare the data and vocabulary

Download `UniMER-1M.zip` and `UniMER-Test.zip` from [UniMER on Hugging Face](https://huggingface.co/datasets/wanderkid/UniMER_Dataset/tree/main). Extract both archives into `unimer_download/`. The [adapter](adapt_unimer.py) expects the following layout by default.

```text
unimer_download/
├── UniMER-1M/
│   ├── images/
│   └── train.txt
└── UniMER-Test/
    ├── spe/
    ├── spe.txt
    ├── cpe/
    ├── cpe.txt
    ├── sce/
    └── sce.txt
```

Use the [rendering dependencies](#generate-sample-lines) to generate the Russian examples. In this example, `--count 10000` sets the target size of the synthetic dataset. It does not limit UniMER.

```bash
python adapt_unimer.py
python generate_synthetic.py --count 10000
python prepare_data.py --datasets unimer synthetic
python build_tokenizer.py --datasets unimer synthetic
```

- `prepare_data.py` skips existing caches. After adding synthetic images, rebuild that cache with `python prepare_data.py --datasets synthetic --force`.
- Pass **both dataset names** to `build_tokenizer.py`. Its default is UniMER alone. Keep a copy of `data_cache/tokenizer.json` with each trained model before rebuilding the vocabulary.

### Run training

```bash
python train.py --stages 1
```

Stage 1 samples batches equally from UniMER and the synthetic dataset. Omit `--stages` to run both stages in sequence. Stage 2 loads the best stage 1 checkpoint and increases the share of UniMER batches to 70%.

The default profile is `rtx4060_8gb`. Pass `--profile rtx5090_32gb` to select the other profile. See [config.py](config.py) for model dimensions, image sizes, batch sizes and learning schedules.

| Stage 1 output | Purpose |
| --- | --- |
| `checkpoints/best_pretrain.pth` | Best validation score, minimizing `loss - 0.5 × exact_match + 0.8 × CER` |
| `checkpoints/last_pretrain.pth` | State at the end of the last completed epoch |
| `checkpoints/runs/*.json` | Run settings and per-epoch metrics |

Resume from the last completed epoch with `python train.py --stages 1 --resume-mode last`. Compare runs with `python runs.py`.

## Evaluate a checkpoint

Use the same tokenizer and both dataset caches from training. This command evaluates the stage 1 test split with greedy decoding.

```bash
python evaluate.py --stage 1 --checkpoint checkpoints/best_pretrain.pth \
  --greedy --save-predictions final_eval.json
```

The JSON contains predictions, reference strings and scores before and after LaTeX normalization. The script reports exact match, character error rate (CER), BLEU-4 and normalized edit similarity. Replace `--greedy` with `--compare-greedy` to compare both decoders on the same examples.

## Contributing

Useful contributions include tests for Cyrillic text next to mathematical symbols, examples of incorrect line breaks, and fixes for LaTeX that fails to render. For an OCR issue, include a line image you can share, the expected transcription, the actual prediction and the command you ran.

## License

[MIT](LICENSE)
