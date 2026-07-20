# Raw data (not committed)

Place CICIDS2017 **MachineLearningCSV** day files here (or under a subdirectory).

Expected files (names may vary slightly by mirror):

- `Monday-WorkingHours.pcap_ISCX.csv`
- `Tuesday-WorkingHours.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
- `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
- `Friday-WorkingHours-Morning.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

**Source:** [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)  
The loader recursively discovers `*.csv` under `data/raw/`.

Raw CSVs are intentionally excluded from git (license + size ≈ 850MB).
