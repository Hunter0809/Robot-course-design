from pathlib import Path
import sys

path = Path(sys.argv[1])
start = int(sys.argv[2])
end = int(sys.argv[3])
for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if start <= number <= end:
        print(f"{number}: {line}")
