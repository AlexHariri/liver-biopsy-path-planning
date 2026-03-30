# Hier wird eine Map erstellt, das Tasks mit Namen verknüpft. Die Anzahl der Tumore ist gleich zur anderen maps.py

TASKS = {
    "task-0": {"name": "GENERAL METRICS"},
    "task-1": {"name": "NIFTI CREATION"},
    "task-2": {"name": "SEGMENTATION [BODY]"},
    "task-3": {"name": "SEGMENTATION [LIVER/ VESSELS/ TUMORS]"},
    "task-4": {"name": "SEGMENTATION [SKIN]"},
    "task-5": {"name": "SEGMENTATION OVERALL"},
    "task-6": {"name": "VTK CREATION [BODY]"},
    "task-7": {"name": "VTK CREATION [LIVER/ VESSEL/ TUMOR]",},
    "task-8": {"name": "VTK CREATION [SKIN]",},
    "task-9": {"name": "VTK CREATION OVERALL"},
    "task-10": {"name": "VTK PROCESSING"},
    "task-11": {"name": "RENDERING"},
    "task-12": {"name": "COLORING TOTAL ACCESS-AREA"},
    "task-12b": {"name": "TOTAL ACCESS-AREA CALCULATION"},
    "task-13": {"name": "COLLISION DETECTION"},
    "task-13b": {"name": "COLLISION-AREA CALCULATION"},
    "task-14": {"name": "TOTAL PIPELINE"},
}

METRICS = {
    "timestamp": "Timestamp",
    "scan": "Scan",
    "tumor": "Tumor Index",
    "spacing": "Spacing",
    "diam": "Diameter (mm)",
    "len": "Length (mm)",
    "task": "Task",
    "time": "Elapsed Time (s)",
    "pts": "Current Points",
    "total_pts": "Total Points",
    "perc": "Percentage (%)",
    "area": "Surface Area (cm\u00B2)",
}

# stores amount of tumors found during segmentation
TUMOR_MAP = {'1.1': 5, '1.10': 4, '1.11': 1, '1.12': 4, '1.13': 6, '1.14': 3, '1.15': 3, '1.17': 3, '1.18': 1, '1.19': 15, '1.2': 1, '1.3': 3, '1.4': 5, '1.5': 1, '1.6': 7, '1.7': 1, '1.8': 2, '1.9': 4}
