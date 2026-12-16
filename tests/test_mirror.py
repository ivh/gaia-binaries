import functools
import http.server
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import full_run

GOOD, WRONG, ABSENT = 2**60 + 1, 2**60 + 2, 2**60 + 3


class Mirror(unittest.TestCase):
    """our mirror first, DZA only for files that are absent or not what they claim to be"""

    def test_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            web, root = Path(d) / "web", Path(d) / "run"
            (web / "0013").mkdir(parents=True)
            for name, sid in ((GOOD, GOOD), (WRONG, 7)):
                pq.write_table(pa.table({"source_id": [sid] * 3}), web / "0013" / f"{name}.parquet")
            handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
            handler.func.log_message = lambda *a: None
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            Table(dict(source_id=[GOOD, WRONG, ABSENT], g=[12.] * 3, tile=["0013"] * 3)).write(Path(d) / "l.ecsv")
            a = SimpleNamespace(root=root, list=Path(d) / "l.ecsv", shards=1, shard=0, max_tiles=0, source="mirror")
            with patch.object(full_run, "MIRROR", f"http://127.0.0.1:{srv.server_port}"), patch.object(full_run, "PAUSE", 0), \
                    patch.object(full_run.dza, "fetch") as dza:
                full_run.fetch(a)
            srv.shutdown()
            srv.server_close()
            dza.assert_called_once_with("EpochImage", [WRONG, ABSENT], root / "images" / "0013")
            self.assertEqual([p.name for p in (root / "images" / "0013").iterdir()], [f"{GOOD}.parquet"])
            self.assertTrue((root / "fetched" / "0013.done").exists())


if __name__ == "__main__":
    unittest.main()
