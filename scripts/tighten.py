"""One extra batch of up to 80 nodes for class-unstable objects."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from label_count import OUT, resolve

if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        for path in sorted(OUT.glob("label_*.json")):
            r = json.loads(path.read_text())
            if sys.argv[1:] and str(r["sid"]) not in sys.argv[1:]:
                continue
            record = OUT / f"initial_{r['sid']}.json"
            if r["decision"] == "unstable" and not record.exists():
                resolve(r["sid"], pool, extra=80)
                record.write_text(json.dumps(r))
