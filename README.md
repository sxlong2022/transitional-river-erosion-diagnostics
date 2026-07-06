# A Multi-Scalar Diagnostic Framework for Transitional River Bank Erosion

This repository contains the source code, processing workflows, and figure-plotting scripts associated with the manuscript: **"A multi-scalar diagnostic framework for the transfer of hydrodynamic forcing to bank erosion in transitional rivers"** (submitted to *Earth Surface Processes and Landforms*).

---

## 1. Overview

Fluvial morphodynamics historically assumes a linear relationship between near-bank hydrodynamic forcing (shear stress or excess velocity) and channel migration rates. While this linear assumption forms the cornerstone of classical centerline-migration models (e.g., the Hasegawa-Ikeda-Parker-Sawai or HIPS framework), it frequently fails at localized, sub-bend scales in transitional rivers. In these environments, bank retreat is episodic, highly variable in width, and heavily modulated by non-hydraulic filters (such as riparian vegetation, point bar shielding, and geotechnical thresholds).

To address these limitations, we establish a multi-scalar diagnostic framework that couples:
1.  **Physics-based hydrodynamics**: A linearized, variable-curvature, variable-width flow solver based on the Orr-Sommerfeld (OS) stability formulation.
2.  **Satellite remote sensing**: A 25-year (2000–2025) Landsat-derived database of annual bankline migration rates.
3.  **Dimensionless diagnostics**: A suite of transferable metrics including the Directional Consistency Index (DCI), Spatial Coherence Index (SCI) with phase lag ($\tilde{\ell}_{\mathrm{lag}}$), and Quantile Sensitivity ($\beta_q$).

This repository is archived on Zenodo (DOI: 10.5281/zenodo.21211931) and enables full replication of the processing pipeline and manuscript figures.

---

## 2. Directory Structure

```
reproducibility_package/
├── README.md                  # This file
├── requirements.txt           # Python package dependencies
├── src/                       # Core python source code
│   ├── config.py              # Path constants and reach definitions
│   ├── stability/             # Orr-Sommerfeld stability flow solver
│   │   ├── solve_os.py        # Solver for the perturbed flow fields
│   │   └── os_operator_curved.py # OS operator construction
│   ├── morphodynamics/        # Centerline extraction and bend segmentation
│   │   ├── run_rivgraph_batch.py # Batch script to run RivGraph pipeline
│   │   └── extract_banklines.py  # Script for bankline and width profiling
│   ├── bank_erosion/          # Near-bank hydraulics & migration processing
│   │   ├── nearbank_shear_proxy.py # Extracts near-bank excess velocity
│   │   └── bend_aggregation.py     # Aggregates metrics to bend scale
│   ├── diagnostics/           # Statistical diagnostic metrics
│   │   └── diagnose_stability.py  # DCI, SCI, and Quantile Regression
│   ├── spectral/              # FFT, ACF, and cross-correlation tools
│   └── gee_data/              # Google Earth Engine export scripts
├── plotting/                  # Figure generation scripts (plot_fig1_*.py)
├── data/                      # Input datasets (masked channel Geotiffs)
└── results/                   # Output folder for intermediate cache and figures
```

---

## 3. Installation

We recommend using a `conda` virtual environment with Python 3.9+ to manage the dependencies:

```bash
# Create and activate the conda environment
conda create -n riverpiv python=3.9
conda activate riverpiv

# Install dependencies from requirements.txt
pip install -r requirements.txt

# Install RivGraph from source (required for centerline extraction)
pip install git+https://github.com/VeinsOfTheEarth/RivGraph.git
```

---

## 4. Data Availability and Setup

Due to file size limitations, the raw annual active channel masks (GeoTIFF files, totaling several gigabytes) are not hosted directly in this repository or the Zenodo archive. Instead, we provide:
1.  **Google Earth Engine (GEE) export scripts**: Located in `src/gee_data/`, these scripts allow users to export the raw annual channel masks directly from GEE using the JRC Global Surface Water dataset and Landsat imagery.
2.  **Pre-processed intermediate datasets**: Archived on Zenodo (DOI: `10.5281/zenodo.21211950` [Placeholder], size ~200 MB). This archive includes:
    *   **RivGraph Centerlines**: Pre-extracted topological node-link networks (centerlines, nodes, and links in shapefile format).
    *   **Geometry Profiles**: Curvature ($C^*$) and width ($B^*$) anomalies ($
u$) for all reaches (2000–2025) in `.csv` format.
    *   **Bankline Polygons**: Shapefiles containing the annual bankline migration polygons.
    *   **Compiled Databases**: Bend-scale and node-scale tables containing near-bank excess velocity ($\Delta U$), migration rate ($M$), NDVI, and Bar Exposure Ratio (BER) values.

**Setup Instructions**:
To run the analysis pipeline locally without regenerating the topological centerlines from raw GeoTIFF masks, download the pre-processed zip archive from Zenodo, extract it, and place the folders as follows:
- Place the `RivGraph/`, `profiles/`, and `banklines/` directories into the `results/` folder of the repository.

---

## 5. Workflow Execution & Reproducibility Steps

With the pre-processed intermediate datasets in place, you can replicate the analysis and figures of the paper:

### Step 1: Centerline and Geometry Extraction (Optional)
If you have exported the raw GeoTIFF channel masks from GEE and placed them in `data/GEOTIFFS/`, you can extract the centerline networks, channel widths, and curvature profiles from scratch:
```bash
python -m src.morphodynamics.run_rivgraph_batch
```
*Note: If you are using the pre-processed Zenodo dataset, skip Step 1 and proceed directly to Step 2.*

### Step 2: Physics-Based Near-Bank Flow Modeling
Solve the linearized Orr-Sommerfeld equation along each channel link to compute the perturbed velocity fields:
```bash
python -m src.stability.run_beta_sweep
```
*Output*: Generates the near-bank excess velocity ($\Delta U$) profiles.

### Step 3: Migration Measurement & Spatial Mapping
Measure bankline migration rates using the polygon area method and map the centerline-based hydraulic forcing onto the bankline nodes:
```bash
python -m src.bank_erosion.bankline_migration
python -m src.bank_erosion.nearbank_shear_proxy
```
*Output*: Generates co-registered datasets of forcing and response, saved in `results/banklines/`.

### Step 4: Diagnostic Metric Computation
Compute the multi-scalar metrics (DCI, SCI, $	ilde{\ell}_{\mathrm{lag}}$, and quantile sensitivities $eta_q$, $
ho_q$):
```bash
python -m src.diagnostics.diagnose_stability
```
*Output*: Generates statistical diagnostic tables used in the manuscript.

### Step 5: Figure Generation
To generate Figures 1 through 9 presented in the paper, run the plotting scripts in the `plotting/` directory:
```bash
python plotting/plot_fig1_study_area.py
python plotting/plot_fig2_methodology.py
python plotting/plot_fig3_coupling.py
python plotting/plot_fig4_phase_lag.py
python plotting/plot_fig5_amplification.py
python plotting/plot_fig6_vegetation.py
python plotting/plot_fig7_decoupling.py
python plotting/plot_fig8_channel_imagery.py
python plotting/plot_fig9_synthesis.py
```
Figures will be output as high-resolution PDFs and PNGs in the `results/` directory.


## 6. Citation and Author Information

### Authors
*   **Xiaolong Song** $^{1,2,*}$ (State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University / Institute for Sedimentation on River and Coastal Engineering, Tianjin University. Email: `xlsong@tju.edu.cn` / ORCID: `0000-0002-2106-6629`)
*   **Haijue Xu** $^{1,2}$ (State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University / Institute for Sedimentation on River and Coastal Engineering, Tianjin University.)
*   **Yuchuan Bai** $^{1,2}$ (State Key Laboratory of Hydraulic Engineering Intelligent Construction and Operation, Tianjin University / Institute for Sedimentation on River and Coastal Engineering, Tianjin University.)

*\* Corresponding Author*

## 6. Citation and Author Information

### Authors
*   **Xiaolong Song** $^{1,2,*}$ (Email: `xlsong@tju.edu.cn` / ORCID: [0000-0002-2106-6629](https://orcid.org/0000-0002-2106-6629)) — *Corresponding Author*
*   **Haijue Xu** $^{1,2}$
*   **Yuchuan Bai** $^{1,2}$

### Recommended Citations

1. **To cite the scientific paper**:
```bibtex
@article{Song2026_ESPL,
  title={A multi-scalar diagnostic framework for the transfer of hydrodynamic forcing to bank erosion in transitional rivers},
  author={Song, Xiaolong and Xu, Haijue and Bai, Yuchuan},
  journal={Earth Surface Processes and Landforms},
  year={2026},
  note={Under Review}
}
```

2. **To cite the code / software repository**:
```bibtex
@misc{Song2026_code,
  author={Song, Xiaolong and Xu, Haijue and Bai, Yuchuan},
  title={transitional-river-erosion-diagnostics: Reproducibility package for ESPL submission},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.21211931},
  url={https://github.com/sxlong2022/transitional-river-erosion-diagnostics}
}
```

3. **To cite the associated dataset**:
```bibtex
@misc{Song2026_dataset,
  author={Song, Xiaolong and Xu, Haijue and Bai, Yuchuan},
  title={Dataset for: A multi-scalar diagnostic framework for the transfer of hydrodynamic forcing to bank erosion in transitional rivers},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.21211950}
}
```
