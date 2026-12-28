# Open-pit mine detection from satellite images

Segmenting open-pit mines and tracking their growth between two dates, with **PyTorch** and **Google Earth Engine**.

Research internship (16 weeks, April to July 2026) at the Hanoi University of Mining and Geology (HUMG), Vietnam, supervised by Tran Van Anh. Case study: the Minh Tien coal mine, Thai Nguyen province.

![Minh Tien mine at two dates, and the area detected by the model](docs/minh_tien_change.png)

*Sentinel-2 composites, 10 m/pixel. The model finds the new northern pit but misses the main one: see [Limits](#limits). Contains modified Copernicus Sentinel data (2016-2021).*

## Results

| Model | Parameters | Epochs | Validation IoU |
|---|---:|---:|---:|
| v1: U-Net written from scratch | 31.0 M | 25 | 0.397 |
| v2: U-Net, ResNet34 encoder pretrained on ImageNet | 24.4 M | 40 | **0.508** |

IoU at the epoch with the lowest validation loss, 692 validation images. The two runs used different random splits, and v2 also added color augmentation and weight decay, so the gain does not come from the encoder alone.

![Validation IoU per epoch for both models](docs/validation_iou.png)

## Approach

Each step answers a limit of the previous one.

1. **Pixel classification, Random Forest** (Earth Engine). Simple baseline, but noisy, and it confuses mines with urban areas.
2. **Object-based classification, SNIC superpixels** with spectral indices (NDVI, NDCI, BAI), then Random Forest, SVM or CART. Removes the noise, but still needs hand-drawn samples for each area.
3. **Deep learning, U-Net**. Learns the shape of a mine, then compares the masks predicted at two dates.

```mermaid
flowchart LR
    A[4,617 annotated images] --> B[Masks from LabelMe]
    B --> C[Degraded to look like Sentinel-2]
    C --> D[U-Net training]
    E[Sentinel-2 T1 and T2<br/>from Earth Engine] --> F[Tiled inference]
    D --> F --> G[Change map]
```

Main technical choices:

- **Domain gap.** Training images are much sharper than Sentinel-2, so they are blurred and downsampled before training.
- **Class imbalance.** Mines cover few pixels. The loss is BCE + Dice, and models are compared on IoU, because accuracy would reward predicting "no mine" everywhere.
- **Large images.** Inference uses 256 px tiles with 64 px overlap, and averages the overlapping probabilities.

## Limits

- **The change map is not reliable yet.** On Minh Tien, v2 detects nothing at T1 (maximum probability 0.004), although excavation is already visible. The 12.6 ha of "expansion" is therefore only what the model found at T2, not a measured growth.
- **Coarse labels.** The dataset was annotated with bounding boxes for object detection. Used as masks, they include ground that is not a mine, which limits the reachable IoU.
- **Overfitting.** At the last epoch of v2, training IoU is 0.657 against 0.494 in validation.
- **No field validation**, and no separate test set.

Next steps: annotate a few Sentinel-2 images of Vietnamese mines to measure and reduce the domain gap, replace boxes with polygons, and test a Siamese network that reads both dates together.

## Reports and slides

- [Internship report](docs/internship_report.pdf)
- [Final presentation](docs/final_presentation.pdf)
- [Mid-internship presentation](docs/mid_internship_presentation.pdf)

A few figures in these documents are corrected in [`docs/corrections.md`](docs/corrections.md).

## Repository

| Folder | Content |
|---|---|
| [`U-NET/`](U-NET) | Kaggle notebooks and first Python scripts |
| [`SNIC_algorithms/`](SNIC_algorithms) | Earth Engine scripts: SNIC with Random Forest, SVM or CART |
| [`mining-activities/`](mining-activities) | Earth Engine scripts for the Minh Tien mine |
| [`IntroRS/`](IntroRS) | Exercises done while learning Earth Engine |
| [`docs/`](docs) | Report, slides and figures |

The results above come from two notebooks, saved with their outputs: [v1](U-NET/humg-mining-u-net-kagglev1.ipynb) and [v2](U-NET/humg-mining-u-net-kagglev2.ipynb). They are the reference: the `.py` files are an earlier version of the pipeline.

## Usage

- **Deep learning:** open the [v2 notebook](U-NET/humg-mining-u-net-kagglev2.ipynb) on Kaggle with a GPU, add the dataset below and adapt the paths in cell 2.
- **Earth Engine:** paste a script into the [Code Editor](https://code.earthengine.google.com/). The Minh Tien scripts use a private asset for the study area, to replace with your own.

## Data

[Open Pit Mine Object Detection Dataset](https://doi.org/10.57760/sciencedb.15682), Lin Gang, Science Data Bank, 2024. The dataset and the trained weights are not included here.

## Author

**Emilio Stien**, engineering student in computer science at Polytech Grenoble. AI assistants were used as support for design, debugging and documentation.
