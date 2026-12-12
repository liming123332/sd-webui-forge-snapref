"""Run the SnapRef tests with the WebUI's own Python, from anywhere:

    <webui python> -I run_tests.py [repo_root]

The repository root defaults to the WebUI this extension sits in (two folders up). The tests use the WebUI's own
backend and sampling function with toy models; nothing is written to the repository.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(HERE))

sys.path[:0] = [os.path.join(ROOT, "modules_forge", "packages"), ROOT, HERE]  # as modules_forge/initialization.py sets it
sys.argv = sys.argv[:1]  # backend.args reads the command line when imported; launch flags would change what is tested

# the WebUI's folders, as at startup
import modules.paths  # noqa: E402,F401
from modules import cmd_args, shared  # noqa: E402

shared.cmd_opts, _ = cmd_args.parser.parse_known_args([])

# After modules.shared, as at startup: the two import each other.
from modules import options, shared_options  # noqa: E402

# the option store with its defaults, as modules/shared_init.py sets it up; the settings file is not read
shared.options_templates = shared_options.options_templates
shared.opts = options.Options(shared_options.options_templates, shared_options.restricted_opts)
shared.restricted_opts = shared_options.restricted_opts

# imported before any script loads, as at startup
from modules import gradio_extensions, processing, ui  # noqa: E402,F401

suite = unittest.defaultTestLoader.discover(os.path.join(HERE, "forge_snapref", "tests"), top_level_dir=HERE)
sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
