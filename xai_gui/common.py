#!/usr/bin/env python

from enum import Enum

LINUX_NEW_TERMINAL_CMD = "xterm"
LINUX_NEW_TERMINAL_ARG = "-e"

class ErrorCode(Enum):
    COM    = 1
    CARLA  = 2
    FILTER = 3
    AUTOWARE = 4
