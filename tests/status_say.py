#!/usr/bin/env python3
import json
import os
import struct
import sys

fd = os.environ.get("DS4_STATUS_FD")
if not fd:
    sys.exit(0)
body = json.loads(sys.argv[1])
data = json.dumps(body, separators=(",", ":")).encode()
os.write(int(fd), struct.pack(">I", len(data)) + data)
