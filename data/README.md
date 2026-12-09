\# Dataset Instructions



\## NSCLC-Radiomics Dataset

This dataset is available on Kaggle: https://www.kaggle.com/datasets/umutkrdrms/nsclc-radiomics

This project uses the NSCLC-Radiomics dataset for lung CT image analysis and tumour feature extraction.



The original medical imaging dataset is not distributed with this repository.



Users must obtain the dataset from its authorised source and follow the applicable access, licensing, and usage conditions.



\## Local Directory Structure



After obtaining the dataset, arrange the files locally as follows:



```text

data/

├── NSCLC-Radiomics/

│   └── Patient DICOM folders

├── masks/

│   └── Tumour segmentation masks

├── images/

│   └── Converted CT images

└── lung\_kaggle/

&#x20;   ├── images/

&#x20;   └── masks/

```



\## Dataset Preparation



1\. Place the original DICOM patient folders inside `data/NSCLC-Radiomics/`.

2\. Place the corresponding segmentation masks inside `data/masks/`.

3\. Use the DICOM-to-NIfTI conversion script when converted CT images are required.

4\. Place converted images in `data/images/`.

5\. Place external testing dataset files in `data/lung\_kaggle/` when performing external validation.



\## Important Notes



\- Raw DICOM files are not included in this repository.

\- NIfTI images and segmentation masks are not included.

\- Patient identifiers and patient-level data must remain local.

\- Verify the expected file extensions before executing the scripts.

\- Do not upload private medical data or restricted datasets to public repositories.



The directory structure shown above represents the expected local arrangement. Individual scripts may require additional input files or specific naming conventions.
