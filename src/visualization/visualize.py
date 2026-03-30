import vtk
import os

"""
VISUALIZE SCRIPT
- visualize the segmented CT Scans from TotalSegmentator
- segmented data in niigz format
- renders in volumes
"""


def set_color(color_func, opacity_func, label1, label2, c1, c2, c3, opacity):
    # Loop through the labels from label1 to label2 (inclusive)
    for label in range(label1, label2 + 1):
        color_func.AddRGBPoint(label, c1, c2, c3)
        opacity_func.AddPoint(label, opacity)  # Semi-transparent


def visualize_nifti(input_path):

    # nifti_file = os.path.join("data", "processed", "segmented_output.nii.gz")

    # Create a VTK reader to read the NIfTI file
    reader = vtk.vtkNIFTIImageReader()
    reader.SetFileName(input_path)
    reader.Update()

    # Create color mapping function for known labels
    color_func = vtk.vtkColorTransferFunction()

    # Opacity mapping function
    opacity_func = vtk.vtkPiecewiseFunction()

    # Background
    color_func.AddRGBPoint(0, 0.0, 0.0, 0.0)
    opacity_func.AddPoint(0, 0.0)

    # everything
    set_color(color_func, opacity_func, 1, 116, 1, 1, 1, 0.5)

    # BONES
    set_color(color_func, opacity_func, 25, 50, 1, 1, 0.5, 1)
    set_color(color_func, opacity_func, 69, 117, 1, 1, 0.5, 1)

    # IMPORTANT
    set_color(color_func, opacity_func, 51, 68, 1, 0, 0, 0.1)
    set_color(color_func, opacity_func, 8, 9, 1, 0, 0, 0.1)
    # set_color(color_func, opacity_func, 15, 20, 1,0,0,0.1)

    # LUNG
    set_color(color_func, opacity_func, 10, 14, 0, 1, 1, 0.5)

    # LIVER
    set_color(color_func, opacity_func, 5, 5, 0, 1, 0, 0.3)

    # Create a volume property and set the color and opacity mappings
    volume_property = vtk.vtkVolumeProperty()
    volume_property.SetColor(color_func)
    volume_property.SetScalarOpacity(opacity_func)
    volume_property.ShadeOn()

    # Create a volume mapper and volume actor
    volume_mapper = vtk.vtkSmartVolumeMapper()
    volume_mapper.SetInputConnection(reader.GetOutputPort())

    volume = vtk.vtkVolume()
    volume.SetMapper(volume_mapper)
    volume.SetProperty(volume_property)

    # Set up a renderer, render window, and interactor
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_interactor = vtk.vtkRenderWindowInteractor()
    render_interactor.SetRenderWindow(render_window)

    # Add the volume to the renderer
    renderer.AddVolume(volume)
    renderer.SetBackground(0.1, 0.1, 0.1)  # Background color (dark gray)
    renderer.ResetCamera()

    # Start the visualization
    render_window.Render()
    render_interactor.Start()
