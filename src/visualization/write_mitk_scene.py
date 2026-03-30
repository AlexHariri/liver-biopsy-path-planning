from copy import deepcopy
import os
from pathlib import Path
from tempfile import gettempdir
import uuid
from xml.etree.ElementTree import ElementTree, Element, SubElement, Comment, tostring
from xml.dom import minidom
import vtk

import os
import random
import string
import zipfile


def get_random_filename(path, length=6, ext=""):
    if len(ext) > 0 and ext[0] != ".":
        ext = "." + ext
    while True:
        filename = (
            "".join(random.choices(string.ascii_lowercase + string.digits, k=length))
            + ext
        )
        filename = os.path.join(path, filename)
        if not os.path.exists(os.path.join(path, filename)):
            return filename

def add_extension(filename, ext):
    # Split the path into directory, basename, and extension
    dirname, fn = os.path.split(filename)
    basename, fnext = os.path.splitext(fn)

    if not fnext:  # If there is no extension, add '.mitk'
        new_filename = f"{basename}{ext}"
        return os.path.join(dirname, new_filename)
    else:
        return filename  # Return the original file path as it has an extension


def write_mitk_xml(filename, xml_string):
    # Replace '<top>' with an empty string
    xml_string = xml_string.replace("<top>", "")
    # Replace '</top>' with an empty string
    xml_string = xml_string.replace("</top>", "")

    # Split the string into lines and strip leading whitespace from each line
    lines = [
        line[3:] if line.startswith(" " * 3) else line
        for line in xml_string.splitlines()
    ]

    # Join the lines back together into a single string
    xml_string = "\n".join(lines)

    # Define a custom XML header with UTF-8 encoding
    xml_header = '<?xml version="1.0" encoding="UTF-8"?>\n'

    # Save the XML string into a file
    with open(filename, "w") as xml_file:
        xml_file.write(xml_header)
        xml_file.write(
            xml_string[xml_string.index("\n") + 1 :]
        )  # Exclude the default XML declaration from the string


def write_properties_file(filename, actor: vtk.vtkActor = None):
    top = Element("top")
    root = SubElement(
        top,
        "Version",
        Writer="/opt/mitk/Modules/SceneSerializationBase/src/mitkPropertyListSerializer.cpp",
        Revision="$Revision: 17055 $",
        FileVersion="1",
    )

    properties = {
        "Backface Culling": ("BoolProperty", "false"),
        "Depth Sorting": ("BoolProperty", "false"),
        "back color": ("ColorProperty", (1, 0, 0)),
        "back normal length (px)": ("FloatProperty", 10),
        "color": ("ColorProperty", (1, 1, 1)),
        "color mode": ("BoolProperty", "false"),
        "draw normals 2D": ("BoolProperty", "false"),
        "front color": ("ColorProperty", (0, 1, 0)),
        "front normal length (px)": ("FloatProperty", 10),
        "imageForLevelWindow": ("BoolProperty", "false"),
        "invert normals": ("BoolProperty", "false"),
        "layer": ("IntProperty", 4),
        "line width": ("FloatProperty", 2),
        "material.ambientCoefficient": ("FloatProperty", 0.0500000007),
        "material.diffuseCoefficient": ("FloatProperty", 0.899999976),
        "material.interpolation": ("VtkInterpolationProperty", "Gouraud"),
        "material.pointSize": ("FloatProperty", 1),
        "material.representation": ("VtkRepresentationProperty", "Surface"),
        "material.specularCoefficient": ("FloatProperty", 1),
        "material.specularPower": ("FloatProperty", 16),
        "material.wireframeLineWidth": ("FloatProperty", 1),
        "name": ("StringProperty", "skin_colored"),
        "opacity": ("FloatProperty", 0.319999993),
        #"path": ("StringProperty", "/data/data/converted/1.1"),
        "scalar mode": ("VtkScalarModeProperty", "Default"),
        "scalar visibility": ("BoolProperty", "true"),
        "selected": ("BoolProperty", "true"),
        "visible": ("BoolProperty", "true"),
    }

    for key, (type_, value) in properties.items():
        if actor is not None:
            if key == "color":
                value = actor.GetProperty().GetColor()
            elif key == "opacity":
                value = actor.GetProperty().GetOpacity()
            elif key == "scalar visibility":
                value = "true" if actor.GetMapper().GetScalarVisibility() else "false"
            elif key == "name":
                if hasattr(actor, 'mitk_user_data'):
                    userdata = actor.mitk_user_data
                    value = str(os.path.basename(userdata))
                else:
                    value = str(os.path.basename(filename))

        property_elem = SubElement(top, "property", key=key, type=type_)
        if type_ == "BoolProperty":
            bool_elem = SubElement(property_elem, "bool")
            bool_elem.set("value", value)
        elif type_ == "ColorProperty":
            color_elem = SubElement(property_elem, "color")
            r, g, b = value
            color_elem.set("r", str(r))
            color_elem.set("g", str(g))
            color_elem.set("b", str(b))
        elif type_ == "FloatProperty":
            float_elem = SubElement(property_elem, "float")
            float_elem.set("value", str(value))
        elif type_ == "IntProperty":
            int_elem = SubElement(property_elem, "int")
            int_elem.set("value", str(value))
        elif type_ == "StringProperty":
            string_elem = SubElement(property_elem, "string")
            string_elem.set("value", value)
        elif "Vtk" in type_:
            enum_elem = SubElement(property_elem, "enum")
            enum_elem.set("value", value)

    xml_string = minidom.parseString(tostring(top)).toprettyxml(indent="   ")

    write_mitk_xml(filename, xml_string)


def zip_files(files, output_filename):
    with zipfile.ZipFile(output_filename, "w") as zipf:
        for file in files:
            if os.path.isfile(file):  # Check if the file exists
                zipf.write(
                    file, arcname=os.path.basename(file)
                )  # Use basename to remove path information
            else:
                print(f"{file} not found.")

def delete_files(files):
    for file_path in files:
        if os.path.exists(file_path):  # Check if the file exists
            try:
                os.remove(file_path)
                # print(f"Successfully deleted {file_path}")
            except Exception as e:
                print(f"Error occurred while deleting {file_path}:", str(e))
        else:
            print(f"The file {file_path} does not exist")

def get_actors_from_renderwindow(render_window):
    actor_list = []

    # Get the renderers from the render window
    renderers = render_window.GetRenderers()

    for i in range(renderers.GetNumberOfItems()):
        renderer = renderers.GetItemAsObject(i)
        actors = renderer.GetActors()
        actors.InitTraversal()

        for j in range(actors.GetNumberOfItems()):
            actor = actors.GetNextItem()
            mapper = actor.GetMapper()

            if not mapper:
                continue  # Skip if no mapper is found

            actor_list.append(actor)

    return actor_list


def write_mitk_scene(filename, arr, tmp_dir=True):
    filename = add_extension(filename, ".mitk")

    top = Element("top")

    # create an xml file "index.xml" in the current directory that starts with the following two lines:
    root = SubElement(
        top,
        "Version",
        Writer="/opt/mitk/Modules/SceneSerialization/src/mitkSceneIO.cpp",
        Revision="$Revision: 17055 $",
        FileVersion="1",
    )

    if tmp_dir == True:
        tmp_dir = Path(gettempdir())
    else:
        if tmp_dir is None:
            tmp_dir = Path(".")
        if os.path.exists(tmp_dir) and os.path.isdir(tmp_dir):
            tmp_dir = Path(tmp_dir)
        else:
            raise FileNotFoundError(
                f"The provided tmp_dir '{tmp_dir}' is not a valid directory."
            )
        if not os.access(tmp_dir, os.W_OK):
            raise IOError(f"The provided tmp_dir '{tmp_dir}' is not writable.")

    files = [tmp_dir / "index.xml"]
    tmp_files = deepcopy(files)

    if isinstance(arr, vtk.vtkRenderWindow):
        arr_ = get_actors_from_renderwindow(arr)
    else:
        arr_ = arr

    # 3) For each 'surface' in 'surfaces' create an XML node of type 'node' with a unique UID as property and a sub-field of type "data" with property "type" set to "Surface" and proptery "file" set to the filename in 'surface' and another unique UID as property.
    for item in arr_:
        if isinstance(item, vtk.vtkActor):
            actor = item
            mapper = actor.GetMapper()

            poly_data = mapper.GetInput()
            if not poly_data:
                continue  # Skip if no polydata

            fn = get_random_filename(tmp_dir, ext="vtp")
            writer = vtk.vtkXMLPolyDataWriter()
            writer.SetInputData(poly_data)
            writer.SetFileName(fn)
            writer.Write()

            tmp_files.append(fn)
        else:
            fn = item
            actor = None

        basefn = os.path.basename(fn)

        node = SubElement(top, "node", UID=str(uuid.uuid4()))
        data = SubElement(node, "data", type="Surface", file=basefn, UID=str(uuid.uuid4()))

        properties_file = get_random_filename(tmp_dir)
        data = SubElement(node, "properties", file=os.path.basename(properties_file))

        write_properties_file(tmp_dir / properties_file, actor)

        files.append(fn) # do not add this to tmp_files, because it may be an original file. If not, it is added above to tmp_files.
        files.append(tmp_dir / properties_file)
        tmp_files.append(tmp_dir / properties_file)

    # Convert the tree to a string with pretty print
    xml_string = minidom.parseString(tostring(top)).toprettyxml(indent="   ")

    write_mitk_xml(tmp_dir / "index.xml", xml_string)

    zip_files(files, filename)

    delete_files(tmp_files)

if __name__ == "__main__":
    folder_path = Path(
        "/home/iwolf/python/m2olie/liver-biopsy-trajectory-visualization/data/converted/1.1"
    )
    xout_dir = folder_path / "tmp4"
    # 1) get the filenames of all files ending with .vtp in the current directory and store them in a list "surfaces"
    surfaces = [folder_path / f for f in os.listdir(folder_path) if f.endswith(".vtp")]
    write_mitk_scene(folder_path / "tmp4/mynew.mitk", surfaces, tmp_dir=xout_dir)
