#!/bin/bash
set -x  # Enable debug output

installPreq=$(dirname $(readlink -f "$0"))"/installPrerequisites.sh"
guiScript=$(dirname $(readlink -f "$0"))"/gui.py"
# installs prerequisites + setup pyenv env for 24.04
$installPreq
python3 $guiScript
