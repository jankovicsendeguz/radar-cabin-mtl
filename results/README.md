# Eredmények

| Mappa | Futás |
|---|---|
| `v11/` | az eredeti V11 metrikái és beállításai |
| `occupancy/` | clean occupancy, elsődleges foldok |
| `living/` | clean living, elsődleges foldok |
| `multitask/occupancy_only/`, `multitask/living_only/` | azonos architektúrájú kontrollok |
| `multitask/multitask/` | MTL modell |
| `family_clean/` | a három modell a family-clean foldokon |

Fájlok futásonként: `cv_summary.json` (metrikák, foldonként is),
`all_folds_test_predictions_recording.csv` (felvételszintű predikciók), `args.json` (beállítások).
Az erőforrásmérések a `multitask/multitask/resource_profile.json` és az
`occupancy/resource_comparison.json` fájlban vannak. A tanított súlyok nincsenek a repóban.
