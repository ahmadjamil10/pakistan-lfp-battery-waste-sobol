# Data sources

## `import_envelope.csv`

Imports of lithium-ion batteries into Pakistan, as the lower and upper bounds of an envelope. Customs records do not separate battery types, so the model treats these imports as LFP, which has replaced lead-acid in Pakistani home storage (see the paper's introduction). Years 2031–2035 have no data and are interpolated in the model.

| Column | Years | Unit | Source |
|---|---|---|---|
| `low_tonnes` | 2018–2025 | t/yr | Pakistan's reported imports, from UN Comtrade (UNSD) |
| `high_tonnes` | 2018–2025 | t/yr | China's reported exports to Pakistan (mirror data), from China Customs Statistics (GACC) |
| `low_gwh` | 2026–2036 | GWh/yr | Shah (2026), Table 7, Scenario 1 (Low) |
| `high_gwh` | 2026–2036 | GWh/yr | Shah (2026), Table 7, Scenario 3 (High) |

The model converts forecast energy to mass at **8.0 kg/kWh** (low) and **11.5 kg/kWh** (high). These bounds come from the datasheets of the residential LFP products that IEEFA lists for the Pakistani market (8.33–11.25 kg/kWh across 13 readings, widened slightly).

## Other inputs (in `lfp_waste/inputs.py`)

| Input | Source |
|---|---|
| Residential share of imports: 43 % (2024), 52 % (2025) and the band around them | Renewables First (2026) |
| Monthly temperature band, seven cities | World Bank Climate Change Knowledge Portal, Pakistan |
| Degradation model and coefficients | Ketjoy et al. (2025), after Xu et al. (2018), with the corrections listed in `CORRECTIONS` |
| Pack mass per kWh | BYD Battery-Box Premium LVS and Huawei LUNA2000 datasheets, among the products listed by IEEFA |

## References

- General Administration of Customs of the People's Republic of China (GACC). *China Customs Statistics.* http://english.customs.gov.cn/statics/report/monthly.html
- Isaad, H.; Shah, S.F.A. *Battery Storage and the Future of Pakistan's Electricity Grid.* IEEFA, 2025. https://ieefa.org/resources/battery-storage-and-future-pakistans-electricity-grid
- Ketjoy, N. et al. Development of a Degradation Model for Lifespan Prediction: A Case Study on Grid-Scale Battery Energy Storage Systems in Thailand. *Batteries* 2025, 11, 429. https://doi.org/10.3390/batteries11110429
- Renewables First. *From Solar Panels to Storage: Pakistan's Battery Boom Begins.* Islamabad, 2026.
- Shah, S.F.A. *Pakistan Li-Ion Battery & BESS Import Analysis 2024–2026.* Independent research, Islamabad, 2026.
- United Nations Statistics Division. *UN Comtrade Database.* https://comtradeplus.un.org/
- World Bank Group. *Climate Change Knowledge Portal — Pakistan.* https://climateknowledgeportal.worldbank.org/country/pakistan
- Xu, B. et al. Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment. *IEEE Trans. Smart Grid* 2018, 9, 1131–1140. https://doi.org/10.1109/TSG.2016.2578950
