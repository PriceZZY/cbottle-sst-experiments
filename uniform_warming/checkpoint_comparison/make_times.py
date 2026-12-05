"""432 mid-month snapshot times, 1979-2014, day 15; hour cycles so every calendar month sees all 8 three-hourly phases.
hour = 3 * ((3*(year-1979) + month-1) % 8); time_index counts 3-hourly steps from 1978-10-01T00 (NVIDIA's START_TIME);
seed = 42_000_000 + time_index (same latent for control and warm arm of a given time)."""
import csv, datetime as dt, sys
t0 = dt.datetime(1978, 10, 1)
rows = []
for y in range(1979, 2015):
    for m in range(1, 13):
        h = 3 * ((3 * (y - 1979) + m - 1) % 8)
        t = dt.datetime(y, m, 15, h)
        idx = int((t - t0).total_seconds() // 10800)
        rows.append((t.strftime('%Y-%m-%dT%H:%M:%S'), idx, 42_000_000 + idx))
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['time', 'time_index', 'seed']); w.writerows(rows)
print(len(rows), rows[0], rows[-1])
