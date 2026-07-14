#!/bin/bash
# Launches a Blender script headless.
# Usage: ./run.sh engine/import_target.py
BLENDER=${BLENDER:-blender}   # override: BLENDER=/path/to/blender ./run.sh <script>
$BLENDER --background --python "$1" -- "${@:2}"
