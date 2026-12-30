#!/usr/bin/env python3
# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import argparse
from pathlib import Path

from srcnn.utils.checkpoint import convert_legacy_checkpoint


def main() -> None:
    """Parse legacy checkpoint conversion arguments and write standalone weights."""
    parser = argparse.ArgumentParser(description="Convert a legacy SRCNN .pth.tar checkpoint into standalone .pt weights.")
    parser.add_argument("--input", type=Path, required=True, help="Legacy .pth.tar checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .pt file.")
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), default=2, help="Upscaling factor used by the legacy run.")
    parser.add_argument("--channels", type=int, default=64, help="Legacy first-layer channel width.")
    parser.add_argument("--mapping-channels", type=int, default=32, help="Legacy second-layer channel width.")
    args = parser.parse_args()
    print(convert_legacy_checkpoint(args.input, args.output, scale=args.scale, channels=args.channels, mapping_channels=args.mapping_channels))


if __name__ == "__main__":
    main()
