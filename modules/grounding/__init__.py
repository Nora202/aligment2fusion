import os
import importlib


files = os.listdir(os.path.dirname(__file__))


for f in files:
    module_name, ext = os.path.splitext(f)
    if ext == ".py" and module_name != "__init__":
        globals()[module_name] = importlib.import_module("." + module_name, package=__name__)
