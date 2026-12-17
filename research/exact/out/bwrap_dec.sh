#!/bin/bash
# decode with the models/ directory hidden (empty tmpfs mounted over it)
bwrap --dev-bind / / --tmpfs /home/ama/Coding_projects/wip/AmaFloat/models --die-with-parent bash -c 'ls /home/ama/Coding_projects/wip/AmaFloat/models | wc -l; ~/.cache/amaf-exact/bin/python codec.py dec /tmp/claude-1000/s/413158424576/scratchpad/struct.amex /tmp/claude-1000/s/413158424576/scratchpad/rec2.safetensors'
