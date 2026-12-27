# Adatok

| Fájl | Tartalom |
|---|---|
| `labels_windows.csv` | ablakonkénti címkék és mérési metaadatok (108 felvétel, 783 ablak) |
| `families_used.csv` | a 100 felhasznált felvétel besorolása 32 mérési családba |
| `folds.json` | az elsődleges öt fold |
| `folds_family_clean.json`, `splits_family_clean.json` | a family-clean felosztás |

A tanítás a 108 felvételből 100-at használ (732 ablak); a bizonytalan címkéjű és a nem
szokásos menetű felvételek kimaradnak. A jellemzőket tartalmazó NPZ-fájlok helye:
`data/processed_v3_3_static3d/`.
