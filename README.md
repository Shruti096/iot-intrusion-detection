# IoT Intrusion Detection System

A two-stage network intrusion detector for IoT traffic, built on the RT-IoT2022 dataset and tested against attacks captured in a virtual lab. It runs on a laptop CPU, explains individual predictions with SHAP, and marks predictions that should not be trusted for review.

 It is a lab study on one dataset, not a production security tool. The limitations are listed below and are part of the result.

## What it does

1. **Stage 1** labels each network flow as normal or attack.
2. **Stage 2** takes the flows labelled as attacks and names the attack type (nine types).
3. **Reliability layer** checks every attack flow for low model confidence and for unusual feature values compared with the training data, and returns a Trust or Review verdict.
4. **Explanation**: for a selected flow, the app shows the five most influential features (SHAP) and a one-sentence note written by a local phi3 model.

Both stages use LightGBM. A Random Forest and a small neural network were trained for comparison.

## Results

All benchmark numbers come from a stratified 80/20 split of RT-IoT2022 (123,117 flows) with a fixed seed.

| Measure | Result |
|---|---|
| Stage 1, normal vs attack | F1 0.99 (normal), 1.00 (attack) |
| Stage 2, nine attack types | macro-F1 0.95, accuracy 0.9987 |
| Stage 2 without imbalance handling | macro-F1 0.23 (accuracy 0.91) |
| Stage 2 with class weights / SMOTE | macro-F1 0.94 / 0.95 |
| Features | 92 reduced to 66, then to 47 (the ones NFStream can compute) |

Model comparison on the deployed 47-feature set (single run, one laptop):

| Model | Accuracy | Macro-F1 | Latency per flow |
|---|---|---|---|
| LightGBM | 0.9987 | 0.9464 | 3.90 ms |
| Random Forest | 0.9988 | 0.9532 | 5.66 ms |
| MLP (scaled + SMOTE) | 0.9981 | 0.9385 | 0.167 ms |

The three models are within noise of each other on this data. LightGBM was kept as the primary model because it needs no synthetic data and is small, not because the numbers clearly favour it.

## Live traffic validation

Attacks were generated from a Kali Linux VM against Metasploitable 2 in an isolated VirtualBox network, captured with Wireshark and converted to flows with NFStream.

| Attack | Flows | Result |
|---|---|---|
| nmap SYN scan | 1,002 | 995 correct (99.3%) |
| nmap FIN scan | 1,000 | 73 correct (7.3%), most labelled ARP_poisioning |
| SSH brute force | 13 | 0 correct, all labelled ARP_poisioning at 97-100% confidence |
| hping3 `--flood` | 65,538 | Stage 1 flagged 5,596 (8.5%); none labelled correctly by Stage 2 |

### What went wrong, and what was learned

- **Shortcut learning.** SHAP showed `service_dns` as the top feature for ARP_poisioning. In the training data, 71.7% of ARP flows have `service_dns = 1` and almost no other class does, so the model had learned a dataset quirk, not an attack signature. Removing it and adding the destination port raised Stage 2 macro-F1 from 0.93 to 0.95, but the live FIN-scan result stayed poor, so the shortcut was only partly removed.
- **Confident but wrong.** The SSH flows were labelled wrongly with very high confidence. A drift check (three or more features beyond three standard deviations from the training mean) flagged all 13, which is why the reliability layer uses both checks.
- **Floods are invisible to a per-flow model.** `hping3 --flood` used 65,536 different source ports, so NFStream produced many small flows (91% had only 2-3 packets) and Stage 1 passed most of them as normal. A flood only shows up in aggregate. The reliability layer cannot help here, because it only sees flows that Stage 1 has already flagged.

## Repository contents

| Path | Purpose |
|---|---|
| `streamlit_app.py` | Interface and inference pipeline |
| `iot_ids.ipynb` | Main development notebook: data, Stage 1 and 2 training, imbalance, feature selection, model comparison |
| `resume.ipynb` | Live-capture scoring, the `service_dns` diagnosis, the retrain, and the drift reference file |
| `saved/` | The four files the app needs: two LightGBM models, the label encoder and the feature ranges |
| `docs/screenshots/` | Screenshots of the application |

The notebooks are experiment logs more than polished pipelines. Some cells depend on variables created in earlier cells, so run them in order within one session.

## Running the application

Requirements: Python 3, and [Ollama](https://ollama.com) with the `phi3` model if you want the plain-English note (the rest of the app works without it).

```bash
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# Linux / macOS:       source venv/bin/activate
pip install -r requirements.txt

ollama pull phi3
streamlit run streamlit_app.py
```

Run the command from the repository folder, because the app loads models from the relative `saved/` path. Then upload an NFStream flow CSV in the browser.

## Producing a flow CSV from a capture

NFStream is used to convert a packet capture into flows. It was run in a separate Python environment on the Kali machine.

```python
from nfstream import NFStreamer

flows = NFStreamer(source="capture.pcapng", statistical_analysis=True).to_pandas()
flows.to_csv("flows.csv", index=False)
```

The application converts the NFStream columns to the 47 model features itself.

## Data

The RT-IoT2022 dataset is downloaded by the notebooks through `ucimlrepo` (UCI dataset ID 942) and is not stored in this repository. Check the dataset page for its terms of use. Packet captures and flow CSVs from the lab are also not included because of their size.

## Limitations

- One dataset and one split; no cross-validation, hyperparameter search or second dataset.
- Rare classes are tiny (SSH has 7 test flows, FIN scan 12), so their scores are fragile.
- RT-IoT2022 and NFStream compute features differently. Only 47 of 66 features overlap, and some are proxies.
- Stage 1 was not retrained after `service_dns` was removed from Stage 2.
- Per-flow detection misses attacks that only appear in aggregate, such as floods.
- Only nine attack types can be named; anything else is forced into the nearest class or passed as normal.
- The Trust/Review thresholds were set by hand and not tuned on separate data.
- The language-model note can state numbers loosely (it rounded 0.52 packets per second to "1"). The SHAP list is the reliable record.
- Latency was measured on a laptop, not on an IoT or edge device. False positives on ordinary traffic were not measured.

## Future work

- Per-destination and per-time-window features so that floods become visible.
- Retrain Stage 1 without `service_dns` and repeat the live tests.
- Train on flows generated by NFStream itself so training and live features share one definition.
- Test the trained models on a second dataset such as CICIoMT2024.
- Cross-validation, several seeds, and tuning of the reliability thresholds on separate captures.

## Ethics

All attack traffic was generated inside an isolated lab, against machines I own. Do not run these tools against systems you do not own or have permission to test.

## References

- H. Ma et al., "An IoT intrusion detection framework based on feature selection and large language models fine-tuning," Scientific Reports, vol. 15, 2025.
- A. J. N. Panopio et al., "From sensor to server: Deployable lightweight ML for IoT intrusion detection across network layers," IEEE Internet of Things Journal, vol. 13, 2026.
- B. S. Sharmila and R. Nagapadma, "Quantized autoencoder (QAE) intrusion detection system for anomaly detection in resource-constrained IoT devices using RT-IoT2022 dataset," Cybersecurity, vol. 6, 2023.
- Z. Aouini and A. Pekar, "NFStream: A flexible network data analysis framework," Computer Networks, vol. 204, 2022.
- R. Geirhos et al., "Shortcut learning in deep neural networks," Nature Machine Intelligence, vol. 2, 2020.

## Authors

Shruti Khandelwal (https://github.com/Shruti096)
