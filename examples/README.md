# Upload examples

These are real held-out observations already present in the saved experiment reports. They demonstrate file formats and are not independent validation data.

- `sensor_record.json` / `.csv`: SECOM-1243, observed outcome **failure**, saved score 0.418800950. The row contains 590 anonymous measurements in zero-based sensor order. Empty CSV cells or JSON null indicate missing readings.
- `wafer_map.json` / `.csv`: WM-0007316, observed class **Donut**, spatial-model prediction **Donut**. The map is normalized to 40 × 40. Values: 0 outside, 1 pass, 2 fail.

Use **Sensor intelligence → Analyze sensor file** or **Wafer inspection → Upload wafer map**. The web app treats uploads as having unknown ground truth and computes predictions locally.
