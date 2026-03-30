import os
import nibabel as nib
from totalsegmentator.python_api import totalsegmentator
from preparation.utils import timed_function


@timed_function
def segment_nifti(
    input_file, output_folder, file_name, task_type, fast=False, skin=False
):

    os.makedirs(output_folder, exist_ok=True)

    input_img = nib.load(input_file)

    if skin == True:
        output_img = totalsegmentator(
            input_img,
            task=task_type,
            device="gpu",
            nr_thr_resamp=9,
            nr_thr_saving=9,
            body_seg=True,
            fast=True,
        )

    elif task_type == "total" and fast is True:
        output_img = totalsegmentator(
            input_img,
            task=task_type,
            device="gpu",
            nr_thr_resamp=9,
            nr_thr_saving=9,
            body_seg=True,
            fast=True,
        )

    elif task_type == "liver_vessels" or (task_type == "total" and fast is False):
        output_img = totalsegmentator(
            input_img,
            task=task_type,
            device="gpu",
            body_seg=True,
        )

    else:
        Warning("Task Type doesnt exist")
        return

    nib.save(output_img, os.path.join(output_folder, file_name))
