# defect-anticipation

Anticipate the defects of a **new industrial product before any defect has occurred**, from how it is made and a few
photos of good units. Given a product process card and good photos, the model writes a ranked, cited list of the
defects the product is likely to have, says where on the product each one should appear and how it can be checked,
draws the visible ones on the good photos, and trains a detector on those drawings.

Prototype of the ICS 619 project *From Product Knowledge to Inspection Coverage* (Muhammad Asad Ejaz, KFUPM). The
technical report gives the method and its results on MVTec AD and VisA.

## How the model works

| Stage | What it does | Trained part |
|---|---|---|
| 1. Knowledge base | 191 product card entries and 319 process-family entries, each citing a source (`data_blind/`, `data_family/`) | none (written knowledge) |
| 2. Ranking | the card's processes pull candidate defects; a small learned ranker orders them | logistic ranker, fitted at run time on `data/glosses/` (seconds, CPU) |
| 3. Final list (mix 20) | product card top 10 plus family only top 10, repeats dropped | none |
| 4. Naming | each entry turned into the 1 to 3 visible forms an inspector would name | written step (`data/naming_prompt.md`) |
| 5. Camera lane | each form is drawn, measured, imaged another way or tested without a camera | none (rules) |
| 6. Parts and region | the part each defect belongs to, from marks, the card's layout, else Grounding DINO + SAM | pre-trained, downloaded |
| 7. Drawing | SDXL inpainting with a **defect LoRA** draws each visible form in its region | **`weights/lora/`** (included) |
| 8. Detector | frozen DINOv2 with a light head, trained on the good photos plus the drawings; PatchCore as reference | head fitted per product at run time |

## Install

```bash
git clone https://github.com/AsadE03/defect-anticipation-model.git
cd defect-anticipation-model
python -m venv .venv
.venv\Scripts\activate                 # Linux / macOS: source .venv/bin/activate
pip install -e ".[dev]"                # CPU stages and the tests
pytest                                 # 41 tests with stand-in models, about a minute
anticipate validate                    # every entry cites a source, no card uses a defect word
pip install -e ".[gpu]"                # GPU stages; install a CUDA build of torch first
```

Python 3.10 or later. Stages 1 to 5 run on any computer; stages 6 to 8 need one GPU with about 24 GB (an NVIDIA A10 is
enough). Grounding DINO, SAM, SDXL inpainting and DINOv2 download from Hugging Face on first use. Tested GPU stack:
Python 3.12, torch 2.5.1 and torchvision 0.20.1 (CUDA 12.1).

## Run it on a new product

Make an input folder:

```
my_product/
  card.yaml      the product process card (see examples/candle_run/input/card.yaml): material, surface finish,
                 parts, handling, imaging and the ordered process route; no defect words
  good/          5 to 20 photos of good units
  marks.yaml     optional: the parts marked on one good photo (format: data/marks/mvtec_ad.yaml)
  defects/       optional: real defect photos, one sub-folder per type, <photo>_mask.png beside a photo for its mask;
                 only used to test the detector
```

Then run the stages. Each writes a numbered file to the run folder.

```bash
python scripts/run.py start --input my_product --out runs/my_product     # 01 card check, writer packet
#   write runs/my_product/02_entries.yaml and 02_sources.yaml, following data/demo/writer_prompt.md
python scripts/run.py rank --run runs/my_product                          # 03 ranked lists, 04 mix 20, naming packets
#   write runs/my_product/naming/names_own.json and names_fam.json, following data/naming_prompt.md
python scripts/run.py plan --run runs/my_product                          # 05 named forms, 06 inspection plan

python scripts/run_gpu.py parts --run runs/my_product                     # 07 parts found on a good photo
python scripts/run_gpu.py draw --run runs/my_product                      # 08 drawings of the visible forms
python scripts/run_gpu.py detect --run runs/my_product                    # 09 detector (if defects/ was given)

python scripts/run.py report --run runs/my_product                        # report.html: every stage on one page
```

The two writing steps (product card entries with cited sources, and the visible forms of each entry) follow the
prompts in `data/`; they can be done by hand or with a language model. A run can also start from a product of MVTec AD
or VisA as if it were new, which removes its own entries and trains the ranker on the other dataset only:
`python scripts/run.py start --as-new visa/candle --bench <benchmark root> --out runs/candle`.

**Example.** `examples/candle_run/` is a finished run on the VisA candle: `input/` is its input folder (card and 20
good photos), and the numbered files and `report.html` are every stage's output. To run it again from the start:
`python scripts/run.py start --input examples/candle_run/input --out runs/candle`.

## The trained weights, and how to retrain them

`weights/lora/<dataset>/pytorch_lora_weights.safetensors` are the defect LoRAs for SDXL inpainting, each trained on
the real defects of one benchmark (`mvtec_ad`: 762 crops, `visa`: 831 crops) on top of
`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`: rank 16 on the UNet attention layers, 1,000 steps, learning rate
1e-4, crops of the same window the drawing step inpaints, captioned the way drawing prompts are written
(`train_meta.json` beside each file has the settings and the loss curve). `run_gpu.py draw` picks the
LoRA of the dataset the product is not in (`--lora mvtec_ad|visa` to choose).

To retrain or fine-tune a LoRA (one GPU, about an hour per dataset):

```bash
python -m anticipate.train_lora prepare --dataset visa --root <VisA root> --out lora_data/visa      # CPU: crops and captions
python -m anticipate.train_lora train --data lora_data/visa --out weights/lora/visa [--steps 1000 --rank 16 --lr 1e-4]
```

`prepare` reads the benchmark in its own layout and captions each crop from `data/glosses/` and the product cards in
`data/cards/`; to train on other defect photos, give them the MVTec AD layout and a card and glosses for each product.
The ranker and the detector head need no separate training: both are fitted when a run is made.

## Repository

| Path | Contents |
|---|---|
| `anticipate/` | the method, one module per stage (`knowledge`, `learn`, `rank`, `compose`, `route`, `regions`, `render`, `synth`, `detect`, `train_lora`) |
| `scripts/run.py`, `scripts/run_gpu.py` | running the model on a product (CPU stages and report; GPU stages) |
| `scripts/family_eval.py`, `scripts/kb_checks.py` | helpers used by the run: the process-family vocabulary and list de-duplication |
| `data/` | product process cards, ontology, label glosses, marks and the two writing prompts |
| `data_blind/`, `data_family/` | the knowledge base: product card entries and process-family entries, with sources |
| `weights/lora/` | the trained defect LoRAs |
| `examples/candle_run/` | an input folder and a finished run (the VisA candle) |
| `tests/` | every stage with small stand-in models |

The example photos come from VisA (CC BY 4.0); the LoRAs are trained on MVTec AD (CC BY-NC-SA 4.0) and VisA.
