"""Write docs/openapi.json from the application."""

import json
import tempfile
from pathlib import Path

from edgegauge.api import create_app
from edgegauge.settings import Settings

with tempfile.TemporaryDirectory() as folder:
    app = create_app(Settings(data_dir=Path(folder), lock_file=Path(folder) / "lock"))
    text = json.dumps(app.openapi(), indent=2) + "\n"
(Path(__file__).parent.parent / "docs" / "openapi.json").write_text(text, encoding="utf-8")
