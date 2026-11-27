"""Seekable example inputs for the same validators and workers used for uploads."""
from io import BytesIO
from pathlib import Path


class InternalUploadedFile(BytesIO):
    def __init__(self, path):
        path = Path(path)
        super().__init__(path.read_bytes())
        self.name = path.name

    def __setstate__(self, state):
        # Jobs queued by earlier releases stored these files as plain objects.
        if isinstance(state, dict) and "_data" in state:
            super().__init__(state["_data"])
            self.name = state["name"]
        else:
            super().__setstate__(state)
