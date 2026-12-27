# Multi-task learning radaralapú kabinmonitorozáshoz

Jankovics Bendegúz BSc szakdolgozatának forráskódja
(Széchenyi István Egyetem, Informatika Tanszék, mérnökinformatikus szak, 2026).

A dolgozat címe: *Multi-task learning architektúra tervezése radar-alapú kabinmonitorozáshoz*

A program egy AWRL6844 radar nyers ADC-felvételeiből öt ülésre (D, FP, RL, RC, RR) becsül két dolgot:

- **occupancy**: foglalt-e az ülés (ember, próbabábu, tárgy vagy gyerekülés),
- **living**: élő ember ül-e rajta.

A fő kérdés az, hogy a két külön hálózat kiváltható-e egy részben közös hálózattal.

## Felépítés

| Mappa | Tartalom |
|---|---|
| `extraction/` | nyers ADC-adat átalakítása 15 s-os ablakok jellemzőivé (V3.3) |
| `occupancy/` | clean occupancy modell; a `v11_original/` az eredeti V11 és elődei |
| `living/` | clean living modell |
| `multitask/` | az MTL modell és az azonos architektúrájú egyfeladatos kontrollok |
| `family_clean/` | másodlagos validáció mérési családok szerint szétválasztott foldokkal |
| `statistics/` | páros bootstrap és előjelpróba |
| `data/` | címkék, foldok, mérési családok |
| `results/` | a dolgozatban közölt futások predikciói és metrikái |

A modellek: `occupancy/occupancy_model.py`, `living/model.py`, `multitask/model.py`.

## Telepítés

Python 3.10 vagy újabb szükséges. A dolgozat mérései Python 3.12.3 és PyTorch 2.14.0 alatt,
NVIDIA RTX A4000 GPU-n készültek.

```bash
python -m venv .venv
source .venv/bin/activate      # Windowson: .venv\Scripts\activate
pip install -r requirements.txt
```

## Futtatás

A nyers felvételek és az NPZ-fájlok nincsenek a repóban, ezért a tanítás csak
ezek birtokában ismételhető meg. A mentett predikciókból viszont az eredmények újraszámolhatók.

Adat nélkül is fut:

```bash
python multitask/test_pipeline.py          # ellenőrzés szintetikus adatokon
python living/test_pipeline.py
python occupancy/test_clean_occupancy.py
python statistics/bootstrap_ci.py          # konfidenciaintervallumok (9.6. és 10.3. alfejezet)
python family_clean/audit_split.py         # a family-clean felosztás ellenőrzése
python multitask/summarize_results.py --mode multitask --out runs/mtl_summary.json \
    --predictions results/multitask/multitask/all_folds_test_predictions_recording.csv
```

A teljes folyamat a nyers adatokból:

```bash
python extraction/adc_extractor_v3_3.py --raw <júliusi mappa> --raw <szeptemberi mappa> \
    --plan-2026-09 <mérési terv.xlsx> --log-2026-07 <mérési napló.xlsx> \
    --out data/processed_v3_3_static3d
python multitask/train_cv.py --check-only  # bemenetek ellenőrzése tanítás nélkül
python occupancy/train_adc_v11_occupancy_only.py
python living/train_cv.py
python multitask/run_ablations.py
python family_clean/run_family_clean.py
```

A tanítás a `data/` mappában lévő címkéket és foldokat használja. Más helyen lévő NPZ-fájlokhoz a
tanítószkriptek `--npz-dir` kapcsolója használható. A futások kimenete az adott mappa `runs/`
almappájába kerül, meglévő kimenetet a programok nem írnak felül.

## Eredmények

Összevont, felvételszintű predikciók 100 felvételen, 0,5-ös küszöbbel:

| Feladat | Modell | Macro ROC-AUC | Macro BA | Exact seat match | Count MAE |
|---|---|---:|---:|---:|---:|
| Occupancy | clean occupancy | 0,8959 | 0,8369 | 0,52 | 0,40 |
| Occupancy | occupancy-only kontroll | 0,9433 | 0,8657 | 0,57 | 0,44 |
| Occupancy | MTL | 0,9400 | 0,8666 | 0,57 | 0,46 |
| Living | clean living | 0,9733 | 0,9256 | 0,79 | 0,18 |
| Living | living-only kontroll | 0,9725 | 0,9247 | 0,81 | 0,15 |
| Living | MTL | 0,9779 | 0,9395 | 0,83 | 0,13 |

| Erőforrás | Két külön modell | MTL |
|---|---:|---:|
| Paraméterszám | 195 086 | 120 124 |
| Részleges MAC | 36,05 M | 29,41 M |
| Medián késleltetés | 3,242 ms | 2,371 ms |
| Csúcs GPU-memória | 21,14 MB | 21,33 MB |

A közös tanítás és az egyfeladatos kontroll között egyik feladatnál sem volt kimutatható
AUC-különbség. Az occupancy javulása a clean modellhez képest az eltérő architektúrából ered.

## Megjegyzések

- A két mérési kampány ugyanabban a járműben készült, a foldokat a fejlesztés során is
  használtuk. Az eredmények ezért nem tekinthetők független külső tesztnek.
- A közölt futások a kód átformázása előtti változattal készültek. A formázás a modelleket és a
  tanítást nem változtatta meg.
- MI-eszközök: a kód átformázása, a megjegyzések egységesítése, ez a README és a
  `statistics/bootstrap_ci.py` Claude segítségével készült. A dolgozathoz tartozó MI-használatot
  a dolgozat MI-nyilatkozata írja le.
