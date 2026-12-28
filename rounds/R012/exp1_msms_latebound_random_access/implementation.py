"""Load the experiment's codecs.py without shadowing Python's built-in codecs."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

spec = spec_from_file_location("msms_codecs", Path(__file__).with_name("codecs.py"))
codec = module_from_spec(spec)
spec.loader.exec_module(codec)
