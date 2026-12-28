# Reports and slides

| Document | Content |
|---|---|
| [Internship report](internship_report.pdf) | Full report, July 2026 (36 pages) |
| [Final presentation](final_presentation.pdf) | Slides presented at the end of the internship (12 slides) |
| [Mid-internship presentation](mid_internship_presentation.pdf) | Remote sensing, Earth Engine and machine learning for mining (13 slides) |

## Corrections

Three points in the report and the final slides differ from the notebooks, which are the reference:

- The final model is a U-Net with a pretrained ResNet34 encoder (24.4 M parameters). The 31 M parameter U-Net described in the report is the first version.
- The validation IoU of the selected model is 0.508, not 0.495.
- The value 0.444 is the combined BCE + Dice loss, not the Dice loss alone.
