"""Every server argument's help formats, so that launch_server --help prints.

argparse expands each help string with % formatting when it prints the help: one
bare % in a single help string makes --help raise for the whole parser.
"""

import argparse
import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCliHelp(CustomTestCase):
    def test_launch_server_help_formats(self):
        parser = argparse.ArgumentParser(prog="sglang serve")
        ServerArgs.add_cli_args(parser)

        text = " ".join(parser.format_help().split())

        self.assertIn("--mm-attention-backend", text)
        self.assertIn("at least 5 percent faster back to back", text)


if __name__ == "__main__":
    unittest.main()
