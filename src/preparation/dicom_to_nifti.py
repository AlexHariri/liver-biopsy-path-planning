#Hier wird die Größe auf (3mm, 3mm, 3mm) festgelegt

import SimpleITK as sitk
import os
from preparation.utils import timed_function
import numpy as np


def resample_nifti_to_higher_resolution(nifti_path, output_path, args):#=(3, 3, 3)):
    img = sitk.ReadImage(nifti_path)

    original_spacing = img.GetSpacing()
    original_size = img.GetSize()

    new_spacing = args.spacing

    if new_spacing == None or np.array_equal(original_spacing, new_spacing):
        resampled_img = img
        args.spacing = original_spacing
        print(
            f"NIfTI saved at {output_path} with original spacing {original_spacing} and size {original_size}"
        )
    else:    
        # Calculate new size based on the desired spacing
        new_size = [
            int(
                round(original_size[i] * (original_spacing[i] / new_spacing[i]))
            )  # isotrope voxel
            for i in range(3)
        ]

        # Resample the image
        resample = sitk.ResampleImageFilter()
        resample.SetOutputSpacing(new_spacing)
        resample.SetSize(new_size)
        resample.SetInterpolator(sitk.sitkLinear)
        resampled_img = resample.Execute(img)
        print(
            f"Resampled NIfTI saved at {output_path} with spacing {new_spacing} and size {new_size}"
        )

    # Save as new NIfTI file
    sitk.WriteImage(resampled_img, output_path)

@timed_function
def convert_dicom_series_to_nifti(nifti_output, args):
    """
    Load a DICOM series from the specified directory using SimpleITK and save it as a NIfTI file.
    """

    os.makedirs(os.path.dirname(nifti_output), exist_ok=True)

    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(args.dicompath)
    reader.SetFileNames(dicom_files)
    image = reader.Execute()

    sitk.WriteImage(image, nifti_output)
    print(f"NIfTI file saved at: {nifti_output}")

    resample_nifti_to_higher_resolution(
        nifti_output, nifti_output, args=args
    )
