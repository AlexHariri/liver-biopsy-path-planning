# Liver Biopsy Trajectory Visualization and Segmentation Pipeline

## Description

This project aims to streamline and enhance the planning process for liver biopsies by integrating advanced medical imaging data with automated segmentation and 3D visualization techniques. By converting raw patient scan data (e.g., DICOM) into standardized formats (NIfTI, VTK) and applying deep learning-based segmentation, the system identifies and highlights critical anatomical structures. These segmented models can then be rendered into interactive 3D environments, allowing clinicians and researchers to evaluate possible needle trajectories, assess tissue accessibility, and anticipate potential collisions with vital vessels or organs. Ultimately, this approach is designed to support more informed, accurate, and efficient decision-making in clinical settings, improving patient outcomes and procedural safety.

## Overview This repository provides a pipeline to: 
- Convert DICOM medical images into NIfTI and VTK formats. 
- Segment anatomical structures (e.g., liver, vessels, body) using deep learning or external masks. 
- Visualize the resulting structures in 3D for planning liver biopsy trajectories. 
- Test various needle lengths, diameters, and other parameters to evaluate accessible areas and collision possibilities.

The code leverages Python scripts and command-line arguments to tailor the processing steps.

## Repository Structure 
```
├─ data/ 
│ ├─ raw/ # Raw input data (NIfTI or DICOM) 
│ ├─ processed/ # Segmentation outputs 
│ └─ converted/ # VTK models generated from segmented data 
├─ images/ 
├─ logs/ 
├─ plots/ 
├─ src/ 
│ ├─ preparation/
│ │ ├─ dicom_to_nifti.py 
│ │ ├─ nifti_to_vtk.py 
│ │ ├─ maps.py # Dynamically updated TUMOR_MAP 
│ │ └─ utils.py 
│ ├─ segmentation/ 
│ │ └─ segment.py 
│ ├─ visualization/ 
│ │ ├─ visualize.py 
│ │ ├─ visualize2.py 
│ │ ├─ visualize3.py 
│ │ ├─ visualize4.py 
│ │ └─ visualize5.py 
├─ tests/ 
├─ analyze.py 
├─ main.py 
├─ requirements.txt 
└─ README.md 
```

## Setup and Usage Guide
This guide provides instructions for setting up the environment, installing dependencies, and running the pipeline for liver biopsy trajectory visualization and segmentation.

## Installation 

### Create a Virtual Environment 

For Linux/Mac: 
```
python3 -m venv venv 
source venv/bin/activate
```

For Windows: 
```
python -m venv venv
venv\Scripts\activate
```

### Install Dependencies With the virtual environment active: 
``` pip install -r requirements.txt ```

## Usage Instructions To run the full pipeline 
- converting DICOM data to NIfTI, performing segmentation, generating VTK models, and visualizing the results 
- use: 
``` python main.py -dicom /path/to/dicom -i "1.1" -v ```

Adjust parameters as needed: Set needle length and diameter: 
``` python main.py -i "1.1" -l 120 -d 2 -v ```

Skip collision calculations and screenshots: 
``` python main.py -i "1.1" -v -nc -nss ```

By mixing and matching these flags, you can tailor the pipeline’s behavior to your specific requirements.

## Example Dataset and Workflow
You can use the 3D-IRCADb-01 liver segmentation dataset (URL omitted here) as an example.

At the start, the directories data/, images/, and logs/ may not exist. 
The pipeline scripts will create and populate them as needed.

After running the pipeline, you can analyze results using: 
``` python analyze.py ```

 This will generate or update plots in the plots/ directory, providing insights into the performance of your runs.

## Full list of parameters

```
usage: main.py [-h] [-dicom DICOMPATH] [-t TUMORINDEX] [-tp TARGETPOINT] [-d DIAMETER] [-l LENGTH] [-v] [-nc] [-sp SPACING] [-nds] [-nss] [-i IMAGE] [-p] [-pro] [-x3d] [-mitk] [-cm {classic,obb,numpy}]

options:
  -h, --help            show this help message and exit
  -dicom DICOMPATH, --dicompath DICOMPATH
                        Path to DICOM directory
  -t TUMORINDEX, --tumorindex TUMORINDEX
                        Index of tumor to target (starting from 1. default: 1)
  -tp TARGETPOINT, --targetpoint TARGETPOINT
                        3D tuple with coordinates of target (in mm). Specify as comma-separated numbers. Cannot be used together with
                        -t/--tumorindex
  -d DIAMETER, --diameter DIAMETER
                        Diameter of the needle for proximity threshold
  -l LENGTH, --length LENGTH
                        Length of the needle for threshold distance
  -v, --visualize       Choose to visualize the scan
  -nc, --nocollisions   Skip calculating collisions
  -sp SPACING, --spacing SPACING
                        Voxel spacing used for resampling of the input DICOM data or None for using the orginal spacing (default).
                        Specify as comma-separated numbers.
  -nds, --no_downsample_to_default_spacing
                        No down sampling to default spacing (3, 3, 3)
  -nss, --noscreenshots
                        Skip taking screenshots
  -i IMAGE, --image IMAGE
                        Image ID as string
  -p, --polygons        Use polygons for skin mesh coloring
  -pro, --process_and_render_only
                        Use polygons for skin mesh coloring
  -x3d, --write_x3d     Write x3d scene
  -mitk, --write_mitkscene
                        Write mitk scene
  -cm {classic,obb,numpy}, --collision_method {classic,obb,numpy}
                        Collision method: 'classic', 'obb' (default), or 'numpy'
```                