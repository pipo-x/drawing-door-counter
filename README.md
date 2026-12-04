# Drawing door counter

Find and count the hinged doors on a floor plan: a vector PDF, an "exploded" PDF, an image or a scan.
One door per opening (a pair of leaves is one door). It gives back a box for every door, the count,
and a marked picture.

![A floor plan with every counted door in a numbered pink box](examples/usace_sac_small_marked.png)
<sub>A U.S. Army standard design: School Age Center, small, sheet A-102, overall floor plan (public;
title block cropped off). Every pink box is a door marked by this counter, read from the PDF. The
sheet has 43 doors. The counter marks 46: all 43 doors, and 3 wrong marks on kitchen equipment (a
two-door refrigerator and two oven doors).</sub>

## What it does

- **A detector reads the page.** A YOLO11s model, fine-tuned on about 25.6k floor-plan tiles, with
  three classes: `door` (hinged, drawn with a swing), `door_other` (sliding, roller, lift) and
  `window`. The page is cut into tiles, each tile is read in four rotations, and a box is kept when
  two rotations agree.
- **Counting rules turn boxes into a count.** One box per opening, a score threshold, and a few
  rules that came out of testing (below). Only `door` boxes are counted.
- **On vector PDFs, the linework is read too.** `swingfit.py` finds door swings in the PDF's own
  lines and curves: a quarter-circle arc with a leaf on its radius. A swing that no box covers is
  added to the count. This works on "exploded" PDFs, where an arc is a chain of short straight lines.
- **On images and scans, the page is read twice:** once as it is, once with the ink darkened.
- **A review page** (`review_app/`) shows the boxes on the sheet. Click a box to count it or stop
  counting it, add a missed door, or switch a whole group of doubtful boxes with one button.

It does not read door tags or schedules, tell door types apart, or check that the sheet is a floor
plan.

## Results

Three numbers are used throughout:

- **found** = share of the true doors that got a box;
- **real** = share of the boxes that are true doors (a second box on the same door counts as wrong);
- **exact** = share of sheets where the count is exactly right.

A box matches a door when its centre is inside the door's box grown by 15%, or the door's centre is
inside the box, or the two overlap with IoU of 0.3 or more.

![Bar charts of found and real shares by kind of input, for test 1 and test 2](docs/results_by_input.png)
<sub>Found and real share by kind of input, copied from the tables below. Grey is my earlier one-class
model; blue is this counter's tested preset `v3`; orange is `v3.2`, which was chosen after its test 2 read
and so is a description, not a test. The scans are made from the vector sheets by code, not scanned.</sub>

### Test 1: sheets from files the model never trained on (11 November 2026, preset `v3`)

Settings were chosen on 19 separate sheets and frozen before this score. The test set was read
twice: once by the earlier model, once with the frozen settings.

| Kind of sheet | Sheets | Doors | Earlier model: found / real / exact | This counter (`v3`): found / real / exact |
|---|---:|---:|---|---|
| CAD PDF (swings are true curves) | 7 | 211 | 96.2% / 83.5% / 14% | **100% / 96.8% / 57%** |
| Exploded PDF (swings are chains of short lines) | 25 | 1,336 | 78.5% / 85.8% / 0% | **99.1% / 94.8% / 48%** |
| **All vector PDFs** | **32** | **1,547** | 80.9% / 85.4% / 1 sheet of 32 | **99.2% / 95.0% / 16 sheets of 32** |
| The same 32 sheets as clean images, 150 dpi | 32 | 1,547 | 73.3% / 88.0% / 0% | 81.3% / 96.8% / 19% |
| The same as a fair scan (150 dpi, skew, fade, grain, JPEG 50) | 32 | 1,547 | 61.0% / 85.1% / 3% | 71.6% / 96.9% / 16% |
| The same as a bad scan (75 dpi, skew, speckles, JPEG 30) | 32 | 1,547 | 20.0% / 88.5% / 6% | 30.4% / 96.3% / 6% |
| Real scans (CubiCasa scanned architect plans, CVC-FP; their own labels) | 45 | 432 | 94.7% / 67.5% / 7% | 98.4% / 85.2% / 47% |
| Real-estate plans (CubiCasa5K public test split; their own labels) | 15 | 130 | 99.2% / 87.2% / 40% | 99.2% / 96.3% / 87% |
| Not a floor plan (notes, details, sections, elevations, civil) | 24 | 0 | not run | 1 false door in 24 sheets |

On the 32 vector sheets the mean count error is 2.4 doors per sheet (earlier model: 9.2), and the
count is within one door on 20 sheets (earlier model: 5). The "earlier model" is my previous
one-class detector; it is not in this repo.

Where the gain on vector files came from:

- the retrained model alone: 99.1% / 96.8% on CAD, 87.1% / 94.2% on exploded;
- swings read from the linework that the model had missed: 174 doors, which lifts exploded sheets
  to 99.1% found;
- the linework alone, with no model, finds 91% (CAD) and 81% (exploded) with almost no false alarms.

**Read this table with four cautions.**

1. It sets aside boxes on cupboards and lockers (swings under 0.56 m): they count as neither right
   nor wrong. Counted the way a user sees them, as wrong, the same 32 sheets give 99.2% found and
   **89.8%** real.
2. "Never trained on" means the files, not always the publisher. 25 of the 32 sheets come from
   sources with nothing in training (schools in New South Wales, a Canadian high school, two US
   city fire stations). The other 7 are US Army and US Air Force standard designs. Those files and
   standard designs were kept out of training, but 102 training sheets come from the same two
   federal libraries, some of them for similar buildings (fire stations, child and youth centres).
3. The answer key was extended after the counter had run. Its 167 boxes that matched no entry of
   the key were reviewed: 48 were real doors and were added, 49 were set aside as unclear, 70 stayed
   wrong. The earlier model was re-scored on the same final key.
4. One sheet's key is known to be wrong: on the sheet pictured above, three kitchen-equipment
   doors are stored as doors. So "real" is slightly overstated.

### Test 2: fresh sheets, counted the way a user sees them (12 November 2026)

25 more sheets from 12 projects not used before, split in two halves: `fresh/A` to tune rules on,
`fresh/B` to confirm them with a single read. Here a box on a cupboard, a locker, a door of a
miniature key plan or any non-door is wrong.

Vector PDFs, found / real:

| | `v3` | `v3.1` (rules tuned on A) | `v3.2` (chosen after B) |
|---|---|---|---|
| fresh/A, tuning half: 12 sheets, 418 doors | 97.6% / 85.2% | 98.8% / 97.6% | 97.6% / 96.2% |
| fresh/B, confirm half: 13 sheets, 457 doors | **95.4% / 96.9%** | 90.8% / 97.0% | 95.2% / 96.9% |
| The 32 sheets of test 1, as a regression check | 99.2% / 89.8% | 98.0% / 98.5% | 99.1% / 90.0% |

- **`v3`, which has no rule tuned on these sheets,** scored 95.4% found and 96.9% real on the
  confirm half. On the tuning half its real share was 85.2%, because of a key plan.
- **`v3.1` failed its confirm read.** Its rules ("no swing in the linework under the box", "swing
  under 0.56 m") removed wrong boxes on the tuning half. On the confirm half there was almost
  nothing to remove, and they switched off real doors instead: toilet-cubicle doors drawn as a
  diagonal leaf, dashed doors on a demolition plan. 21 more doors missed, one wrong box fewer.
- **`v3.2` is not confirmed.** It was chosen after the confirm half had been read. It keeps one
  automatic rule that was harmless on every set (a box far smaller than the sheet's doors is not
  counted: the doors of a key plan). The two failed rules only flag a box as doubtful; it stays
  counted. Its numbers above are a description, not a test.

Images and scans of fresh/B, found / real, one read (`v3`) against two reads (`v3.1` and `v3.2`
share the image settings, and these did hold on the confirm half):

| | One read | Two reads (plain + darkened ink) |
|---|---|---|
| Clean image | 89.9% / 95.6% | 91.9% / 95.7% |
| Fair scan | 86.7% / 96.4% | 90.4% / 96.5% |
| Bad scan | 52.7% / 93.8% | 58.2% / 93.7% |

So on a bad scan it finds about 30% to 58% of the doors, depending on the set and the number of
reads (30.4% in test 1; 52.7% and 58.2% here). The boxes it does report on scans are mostly right.

With the review page, a careful person who switches whole groups of flagged boxes reaches, on
vector PDFs: 99.0% / 97.9% on the 32 sheets (11 clicks over 32 sheets), 99.0% / 96.7% on fresh/A
(3 clicks), 96.3% / 96.9% on fresh/B (2 clicks). This is a ceiling worked out by code that knows
the truth, not a measurement with people.

### Known false alarms and misses

![Close crops of the kitchen equipment marked as doors on the PDF, and of a bad scan with three missed stall doors](docs/where_it_goes_wrong.png)
<sub>The sheet at the top of this page. Left: the three wrong marks on the PDF, on a two-door refrigerator and two
oven doors. Right: a bad scan made from the same PDF by `eval/build_image_tiers.py` and read with `v3`: three
narrow toilet-stall doors are missed and the kitchen equipment is marked again. One sheet drawn at 1:100, from my
own run (`scripts/make_figures.py`); it does not show the small-door losses of 1:200 sheets.</sub>

- **Cupboard, locker and joinery doors.** They are drawn as small swing doors. In test 1, one
  school set of 3 sheets gave 45 false alarms from cupboards drawn as small double doors; without
  that set the result is 99.3% found, 97.5% real. In the user view, 95 of the 175 wrong boxes on
  those 32 sheets are on lockers and cupboards.
- **Key plans.** A small copy of the floor plan in a corner has small doors. On fresh/A they were
  55 of the 71 wrong boxes of `v3`. The "far smaller" rule of `v3.2` handles these.
- **Wrong boxes come in project-sized lumps.** Cupboards on one set, key plans on another, neither
  on the third. A rule that fixes one lump cost doors elsewhere.
- **Curves that are not doors, read as swings from the linework.** On a private set of production
  drawings (not included), boxes added from the linework were mostly wrong: rounded wall corners,
  planting, stair handrails. That set has no answer key, so there is no number. On the public test
  sheets the same step added 174 real doors.
- **Appliance doors.** The three wrong marks in the picture above.
- **One-off look-alikes** with no rule to catch them: stairs, lifts, duct elbows, curved desks,
  leader lines.
- **Small doors in images.** On sheets drawn at 1:200 or 1:250, a door is 20 to 30 px wide at
  150 dpi. Found drops to 29% on the 1:200 school sheets, while 1:96 to 1:100 sheets stay at 96 to
  100%.
- **Doors without a swing** (sliding, roller, lift): none of the 17 labelled ones in test 1 were
  counted. By design they are a separate class, and that class is weak (validation precision 0.39).
- **Dashed swings** (doors to be removed, doors on another level, some sliding doors' break-out
  swings): offered as "not counted" suggestions, never counted.

### What this does not check

- **No person counted every sheet.** The answer key was built from the swing reader's output plus
  review rounds of crops by an AI assistant: about 1,200 crops in test 1, and every candidate box
  in test 2. One reviewer. My own spot check was never done.
- **Doors that nothing proposed.** The key only holds what the linework reader or some model read
  boxed. A door that all of them missed is not in it, so "found" is on the high side.
- **Real scans, mostly.** The "fair" and "bad" scans are the vector sheets rendered and then
  degraded by code. They carry the vector sheet's key, so a correct box found only on the image
  counts as wrong. The 15 real-estate plans and part of the 45 real scans come from CubiCasa5K,
  which is also in training (another split), so they are not an unseen source.
- **`v3.2` on untouched sheets.** Every sheet here has now been read with its rules in view.
- **Other countries and drawing styles.** Test 1 is Australian, Canadian and US sheets. 10 of the
  12 fresh projects are US, 2 are Australian.
- **Box tightness and door type.** The matching rule is loose on purpose; nothing scores whether a
  door is single or double.
- **Whether the sheet is a floor plan.** The only evidence is the 24 non-plan sheets of test 1.
- **People using the review page.** The click results are simulated.

## Quick start

```bash
git clone https://github.com/pipo-x/drawing-door-counter
cd drawing-door-counter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python count_doors.py examples/usace_sac_small.pdf --out out/
```

It prints one summary line and writes `out/usace_sac_small.json` and
`out/usace_sac_small_marked.png`. From a run on a laptop CPU (`--device cpu`; an Apple GPU is used
when there is one and is faster):

```json
{"file": "usace_sac_small.pdf", "page": 1, "preset": "v3.2", "input": "vector pdf", "scale": 100,
 "count": 46, "from_model": 46, "from_linework": 0, "flagged": 1, "seconds": 27.4}
```

The JSON file (shortened):

```json
{"file": "usace_sac_small.pdf", "page": 1, "preset": "v3.2", "input": "vector pdf",
 "width": 3427, "height": 4642, "dpi": 300, "scale": 100, "scale_written": false, "count": 46,
 "doors": [{"n": 1, "box": [2478.7, 100.1, 2703.7, 215.9], "score": 0.9497, "from": "model", "flag": ""}, ...],
 "not_counted": [], "no_swing_doors": [], "notes": ["Vector PDF: 49 door swings read from the linework at 1:100 (no scale is written on the sheet: this one is a guess).", ...]}
```

- `box` is `[x0, y0, x1, y1]` in pixels of the rendered page (`width` x `height`), or of the image
  you gave.
- `from` is `model` or `geometry` (added from the linework). `flag` is empty, or the reason the box
  is doubtful. It is still counted.
- `not_counted` lists boxes that were seen and left out, each with its reason (`why`).
- `no_swing_doors` are sliding, roller and lift doors: shown, never counted.
- `--preset v3` gives the settings of test 1. `v3.2` is the default. `v3.1` is there for the record.
- `--page 3` reads another PDF page. `--scale 96` sets the drawing scale (the N of 1:N) when the
  sheet does not state it. `--device cpu` or `--device 0` picks the device.
- PNG and JPEG files work too: `python count_doors.py examples/usace_sac_small.png --out out/`.

From Python:

```python
from count_doors import read_sheet

result, page_image = read_sheet("examples/usace_sac_small.pdf", preset="v3.2")
print(result["count"], [d["box"] for d in result["doors"]][:3])
```

![A long single-storey plan with 30 doors in numbered pink boxes](examples/army_chaplain_center_marked.png)
<sub>A U.S. Army standard design: Chaplain Family Life Center, sheet A-110 (public; cropped). 30
doors, 30 marks, none wrong. This is one of the best test sheets, not a typical one: the count is
exact on 16 of the 32.</sub>

**The review page:**

```bash
cd review_app
DEMO_PASSWORD=pick-one DEMO_LOCAL=1 uvicorn app:app --host 127.0.0.1 --port 8843
```

Open http://127.0.0.1:8843, enter the passcode you picked, and upload a sheet. Uploads stay in
memory and are dropped after 20 minutes. Without `DEMO_PASSWORD` the page refuses every request.

**The swing reader alone** (no model, vector PDFs only):

```bash
python swingfit.py examples/army_chaplain_center.pdf --out swings.json --draw swings.png
```

![The same kind of plan with each door swing found in the linework boxed in green](examples/army_chaplain_center_swings.png)
<sub>A U.S. Army standard design: Chaplain Family Life Center, sheet A-110, composite first floor
plan (public; cropped). Green boxes are swings found in the PDF's linework, with no model involved.
A blue line joins the two leaves of a double door.</sub>

## How it works

![Four panels: the sheet cut into tiles, the detector boxes with scores, door swings read from the PDF lines, and the numbered count](docs/how_it_works.png)
<sub>One sheet through the steps below, on a crop of the toilets: tiles, detector boxes with their scores, door
swings found in the PDF's own lines, and the final numbered boxes. On this sheet every swing already had a box,
so the linework added no door; three of the stall doors have no swing found in the linework, and the model
boxes them anyway. Drawn by
`scripts/make_figures.py` from its own run of `v3` (data in `docs/figure_data/`).</sub>

| Step | File | What happens |
|---|---|---|
| Render | `count_doors.py` | A PDF page is rendered at up to 300 dpi, long side capped at 9,000 px. An image under 1,536 px on its long side is upscaled. |
| Read | `detect.py` | Darkest colour channel; 1,024 px tiles at stride 896; tiles with under 0.5% ink skipped; each tile read in 4 rotations; a box kept when 2 rotations agree. |
| Linework | `swingfit.py` | Curves, split curves and chains of short lines are fitted with circles. A swing is an arc of 40 to 125 degrees with a radius of 0.5 to 1.35 m at the sheet's scale, and a straight leaf on the radius from the hinge. Two leaves closing on each other are one door. |
| Rules | `pipeline.py` | One box per opening. A box counts at score 0.55 or more. A swing with a leaf, 0.56 m or wider, with no counted box on it adds a box. `v3.2` adds the "far smaller than this sheet's doors" rule and the two flags. Nothing is deleted: a box that is not counted keeps its reason. |

The scale matters for the linework: radii are in metres. It is read from the sheet's text (`1:100`,
`1/8" = 1'-0"`). When none is written, a few common scales are tried and the tool says the scale
is a guess.

### The model

- **Start:** Ultralytics YOLO11s, pretrained weights.
- **Data:** 25,644 tiles of 1,024 px.

  | Source | Tiles | Labels |
  |---|---:|---|
  | CubiCasa5K (train split) | 7,864 | the dataset's own, doors and windows separated |
  | FloorPlanCAD | 5,874 | the dataset's own, swing doors separated from other doors |
  | 105 public US federal and city fire-station plan sheets | 6,840 | made automatically: a swing with a leaf, 0.56 m or wider, found by `swingfit.py` is a door |
  | Sheets from the same sets that are not floor plans | 505 | empty tiles |
  | Scan-like copies of a share of the tiles above | 4,561 | copied |

  124 federal and fire-station plan sheets were labelled this way. 105 went into training; the
  other 19 are the dev sheets used for validation and for choosing the thresholds. Nobody checked
  these automatic labels by eye. 3,593 candidate training tiles were refused because they looked
  like a tile of a test sheet.
- **Settings:** 75 epochs, 1,024 px, batch 16, AdamW, rotations up to 45 degrees, flips both ways,
  mosaic (off for the last 8 epochs); 10.3 hours on two T4 GPUs.
- **Validation, door class:** precision 0.931, recall 0.976.
- **File:** `weights/doors_v3s.pt`, 19 MB, half precision, no training state. Its sha256 starts
  `cd0f89fa76448cb1`.

### Scoring your own sheets

The scripts in `eval/` are the ones that produced the numbers above. The test sheets themselves
are not included (see below), so they need your own sheets and your own answer key.

```bash
python eval/prep_sheets.py picks.json work/            # one-page PDFs, renders, swings
ls work/png/*.png > work/list.txt
python detect.py --weights weights/doors_v3s.pt --out work/det_plain --conf 0.1 --list work/list.txt
python eval/run_pipeline.py work work/count_v3 --preset v3
python eval/score_set.py work/truth work/count_v3 --rule doors --view user
python eval/score_v32.py work                          # v3 against v3.2, and the group clicks
```

`picks.json` is a list of `{"id", "file", "page", "scale"}`. The key is one JSON file per sheet in
`work/truth/`; its format is in the docstring of `eval/score_set.py`.
`eval/build_image_tiers.py` makes the clean-image, fair-scan and bad-scan versions.

## Files

| Path | What |
|---|---|
| `count_doors.py` | The one command: PDF page or image in, JSON and marked picture out. |
| `detect.py` | Tiled reading with rotations. |
| `swingfit.py` | Door swings from PDF linework. Works alone. |
| `pipeline.py` | Counting rules and the three presets. |
| `review_app/` | The review page (FastAPI, one HTML file). |
| `eval/` | Sheet preparation, batch counting and scoring. |
| `scripts/make_figures.py` | Draws the three pictures in `docs/`. `--read` runs `v3` on the first example sheet (and on a bad scan made from it) and saves what it saw to `docs/figure_data/`; without `--read` it only draws. |
| `docs/` | Those pictures, the data they are drawn from, and the corrected answer key of that one sheet. |
| `weights/doors_v3s.pt` | The model. |
| `examples/` | Two public sheets as PDF, as a clean render and as a marked render, and one swing picture. |

## Data and licences

- **Code: [AGPL-3.0](LICENSE).** It imports Ultralytics, which is AGPL-3.0. PyMuPDF, used to read
  PDFs, is AGPL-3.0 as well.
- **Weights: research use only.** They were trained on
  [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k) and
  [FloorPlanCAD](https://floorplancad.github.io/), which are both CC BY-NC 4.0 (non-commercial).
  They also start from Ultralytics' pretrained YOLO11s, so AGPL-3.0 applies to them too. Do not use
  these weights in a product.
- **No training data is in this repo.** Neither dataset is copied here. The federal training
  sheets are public (USACE Centers of Standardization, the WBDG federal libraries, city
  fire-station bid sets) and are not included either.
- **The model has seen FloorPlanCAD's official test archive** during training. Do not report a
  score for it on that split.
- **Example drawings:** U.S. Army Corps of Engineers standard designs, federal government works
  published openly at the
  [USACE Centers of Standardization](https://mrsi.erdc.dren.mil/content/cos/). The two sheets carry
  no copyright or distribution notice.
  - School Age Center (6 to 10 years), small, standard design drawings, September 2022, sheet A-102.
  - Chaplain Family Life Center, FY12 drawings, sheet A-110.

  Both are test sheets: their files were not used in training. The clean renders in `examples/` are
  the exact pictures the counter read. The marked renders were made with preset `v3`.
- **The test sheets are not included.** Most are public bid or planning sets whose sheets say they
  may not be reproduced, or carry a designer's copyright. Their sources, by name:

  | Set | Sources |
  |---|---|
  | Test 1, vector sheets | Five public school projects in New South Wales (Northmead, Dundas, Budawang, Newcastle High, Nglalara); Stratford High School, Prince Edward Island; City of Hayward fire station 6; City of Raleigh fire station 7; US Army (School Age Center, Chaplain Family Life Center, company headquarters and fire station) and US Air Force (flight training center) standard designs |
  | Test 1, scans and real-estate plans | CubiCasa5K; [CVC-FP](https://dag.cvc.uab.es/dataset/cvc-fp-database-for-structural-floor-plan-analysis/) |
  | fresh/A | Moore city hall renovation (Oklahoma); Bloomfield McMahon library; Kirkland virtual service center; Lauderdale County WIC renovation; Purchase College restrooms; USC LeConte math library |
  | fresh/B | Unalaska library; Larimer gym (Pittsburgh); Sorell memorial hall; USC Med Park 15; Stayton Santiam clinic; Muswellbrook depot (New South Wales) |

## Limits and what is next

- **The weights cannot be used commercially.** A retrain on the federal sheets alone, labelled by
  the swing reader, would drop the two non-commercial datasets. It has not been done, and nobody
  knows yet what it would score. The AGPL of Ultralytics would still apply.
- **`v3.2` needs a real test:** sheets from projects not used so far, non-US first.
- **A second look at doubtful boxes.** What is left after the rules is not a group: one-off
  look-alikes and second boxes on one door. A checker that looks at a wide crop around each
  doubtful box is the next step; the reviewed candidates of the fresh sheets (about 1,100) are its
  starting data. A prototype where a language model with tools does this review exists. It is not
  in this repo: it calls a paid API for every sheet and its test material is private.
- **The linework step needs a guard** against planting, handrails and rounded corners, or a switch
  to turn it off on landscaped sheets. Today the only switch is in code (`add_geometry` in
  `pipeline.py`).
- **Small doors in images.** Rescaling the page so that a door is about 90 px wide was tried
  (`detect.py --auto-zoom`). It did not help alone, and with the darkened read it hurt bad scans.
  It is not part of any preset.
- **Cupboards.** Joinery examples as negatives in training, or the leaf length where the scale is
  known.
- **No-swing doors and dashed swings** are shown, not counted.
- **A comparison with published door results on FloorPlanCAD** was run on a small subset the model
  had not seen. It is not reported here because it is not like for like: boxes against CAD
  primitives, a rendered image against CAD input, and not the official split.
- **My spot check of the answer keys** is still to do.

## Credits

Built on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and
[PyMuPDF](https://github.com/pymupdf/PyMuPDF). Trained with CubiCasa5K and FloorPlanCAD; tested with
CVC-FP as well.

```bibtex
@article{kalervo2019cubicasa5k,
  title   = {CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis},
  author  = {Kalervo, Ahti and Ylioinas, Juha and H{\"a}iki{\"o}, Markus and Karhu, Antti and Kannala, Juho},
  journal = {arXiv preprint arXiv:1904.01920},
  year    = {2019}
}

@inproceedings{fan2021floorplancad,
  title     = {FloorPlanCAD: A Large-Scale CAD Drawing Dataset for Panoptic Symbol Spotting},
  author    = {Fan, Zhiwen and Zhu, Lingjie and Li, Honghua and Chen, Xiaohao and Zhu, Siyu and Tan, Ping},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}

@article{delasheras2015cvcfp,
  title   = {CVC-FP and SGT: a new database for structural floor plan analysis and its groundtruthing tool},
  author  = {de las Heras, Llu{\'i}s-Pere and Terrades, Oriol Ramos and Robles, Sergi and S{\'a}nchez, Gemma},
  journal = {International Journal on Document Analysis and Recognition (IJDAR)},
  year    = {2015}
}
```

Maintained by [pipo-x](https://github.com/pipo-x).
