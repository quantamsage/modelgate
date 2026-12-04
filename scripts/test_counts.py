"""Print test counts from a JUnit XML file as one parseable line.

CI prints this line so the push script can report counts with `gh run view --log`.
"""

import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
totals = {
    k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")
}
passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
print(
    f"TEST-COUNTS total={totals['tests']} passed={passed} failed={totals['failures']} "
    f"errors={totals['errors']} skipped={totals['skipped']}"
)
