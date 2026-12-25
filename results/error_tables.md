Measured on: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`Windows-10-10.0.26300-SP0`, CPU-only)

Scoring: `dt = 0.01s`, `collar = 0.25s`, overlaps scored (`skip_overlap = False`), Hungarian 1-to-1 speaker mapping.


### Results Table (Aggregate across 3 Test Meetings)

| RUN | MISSED SPEECH | FALSE ALARM | SPEAKER CONFUSION | TOTAL ERROR RATE |
| --- | --- | --- | --- | --- |
| Your full system | 21.56% | 5.53% | 17.49% | 44.58% |
| Perfect speech boundaries | 11.83% | 0.02% | 23.28% | 35.14% |

### Per-Meeting Error Table (Full System vs Perfect Speech Boundaries)

| Meeting | Mode | True/Pred Spks | Missed Speech | False Alarm | Speaker Confusion | Total DER | CPU Time (RTF) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN2002b | Full system | 4/3 | 27.23% | 2.17% | 11.92% | 41.32% | 129.41s (0.0724x) |
| EN2002b | Perfect boundaries | 4/3 | 19.72% | 0.01% | 15.01% | 34.74% | 148.35s (0.083x) |
| TS3003a | Full system | 4/3 | 15.61% | 13.37% | 27.95% | 56.93% | 77.71s (0.0516x) |
| TS3003a | Perfect boundaries | 4/3 | 1.52% | 0.06% | 41.67% | 43.25% | 95.14s (0.0632x) |
| IS1009a | Full system | 4/3 | 15.77% | 1.77% | 15.49% | 33.03% | 50.5s (0.0602x) |
| IS1009a | Perfect boundaries | 4/2 | 7.19% | 0.00% | 15.56% | 22.75% | 58.76s (0.07x) |
